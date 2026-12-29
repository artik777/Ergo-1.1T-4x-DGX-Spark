/*
 * ergo_weights.cu — Fast multi-threaded pread loader for pre-packed `rank{r}.ergo`.
 */
#include "ergo_weights.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <unordered_map>
#include <vector>

static void set_werr(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

struct ReadJob {
    int fd;
    uint8_t *dst_dev;
    uint64_t file_off;
    uint64_t len;
    int err;
};

static void *pread_worker(void *arg) {
    ReadJob *j = (ReadJob *)arg;
    const uint64_t CHUNK = 32ULL << 20; /* 32 MiB pinned staging per thread -> 256 MiB total */
    uint8_t *stage = NULL;
    if (cudaMallocHost((void **)&stage, CHUNK) != cudaSuccess) {
        j->err = ENOMEM;
        return NULL;
    }
    cudaStream_t st = NULL;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    uint64_t done = 0;
    while (done < j->len) {
        uint64_t todo = j->len - done;
        if (todo > CHUNK) todo = CHUNK;
        uint64_t got = 0;
        while (got < todo) {
            ssize_t r = pread(j->fd, stage + got, todo - got, (off_t)(j->file_off + done + got));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                j->err = errno ? errno : EIO;
                cudaStreamDestroy(st);
                cudaFreeHost(stage);
                return NULL;
            }
            got += (uint64_t)r;
        }
        if (cudaMemcpyAsync(j->dst_dev + done, stage, todo, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            j->err = EIO;
            cudaStreamDestroy(st);
            cudaFreeHost(stage);
            return NULL;
        }
        /* Evict chunk from Linux page cache so 86 GiB doesn't trigger kswapd on 128 GiB UMA! */
        posix_fadvise(j->fd, (off_t)(j->file_off + done), (off_t)todo, POSIX_FADV_DONTNEED);
        done += todo;
    }
    cudaStreamDestroy(st);
    cudaFreeHost(stage);
    j->err = 0;
    return NULL;
}

int ergo_weights_load(const char *pack_path, ErgoModelWeights **out, char *err, size_t err_cap) {
    int fd = open(pack_path, O_RDONLY);
    if (fd < 0) {
        set_werr(err, err_cap, "open(%s) failed: %s", pack_path, strerror(errno));
        return -1;
    }
    ErgoPackHeader hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        set_werr(err, err_cap, "failed reading ErgoPackHeader");
        close(fd);
        return -1;
    }
    if (hdr.magic != ERGO_PACK_MAGIC ||
        (hdr.version != ERGO_PACK_VERSION &&
         hdr.version != ERGO_PACK_VERSION_V2 &&
         hdr.version != ERGO_PACK_VERSION_V2_HSTRIPE)) {
        set_werr(err, err_cap, "bad pack magic/version (got 0x%llx v%u)",
                 (unsigned long long)hdr.magic, hdr.version);
        close(fd);
        return -1;
    }
    if (hdr.total_bytes < hdr.data_offset) {
        set_werr(err, err_cap, "corrupt pack header (total_bytes=%llu < data_offset=%llu)",
                 (unsigned long long)hdr.total_bytes, (unsigned long long)hdr.data_offset);
        close(fd);
        return -1;
    }
    std::vector<ErgoTensorDesc> descs(hdr.num_tensors);
    size_t tbl_bytes = (size_t)hdr.num_tensors * sizeof(ErgoTensorDesc);
    if (pread(fd, descs.data(), tbl_bytes, (off_t)sizeof(hdr)) != (ssize_t)tbl_bytes) {
        set_werr(err, err_cap, "failed reading tensor table (%u entries)", hdr.num_tensors);
        close(fd);
        return -1;
    }

    size_t slab_bytes = (size_t)(hdr.total_bytes - hdr.data_offset);
    const int is_v2 = (hdr.version == ERGO_PACK_VERSION_V2 ||
                       hdr.version == ERGO_PACK_VERSION_V2_HSTRIPE) ? 1 : 0;
    const int is_v2_hstripe = (hdr.version == ERGO_PACK_VERSION_V2_HSTRIPE) ? 1 : 0;

    /* Index and validate descriptors up front (fail fast before 84 GiB allocation & pread) */
    std::unordered_map<std::string, const ErgoTensorDesc *> dmap;
    dmap.reserve(descs.size() * 2);
    for (const auto &d : descs) {
        if (d.offset > slab_bytes || d.nbytes > slab_bytes - d.offset) {
            set_werr(err, err_cap, "tensor %s out of slab bounds (off=%llu len=%llu slab=%zu)",
                     d.name, (unsigned long long)d.offset, (unsigned long long)d.nbytes, slab_bytes);
            close(fd);
            return -1;
        }
        dmap.emplace(d.name, &d);
    }

    auto check_desc = [&](const std::string &name, size_t expected_bytes,
                          int check_shape = 0, uint32_t s0 = 0, uint32_t s1 = 0, uint32_t s2 = 0, uint32_t s3 = 0) -> bool {
        auto it = dmap.find(name);
        if (it == dmap.end()) {
            set_werr(err, err_cap, "missing required tensor %s (pack v%u)", name.c_str(), hdr.version);
            return false;
        }
        const ErgoTensorDesc *d = it->second;
        if (d->nbytes != (uint64_t)expected_bytes) {
            set_werr(err, err_cap, "tensor %s size mismatch: got %llu B, expected %zu B (pack v%u)",
                     name.c_str(), (unsigned long long)d->nbytes, expected_bytes, hdr.version);
            return false;
        }
        if (check_shape && (d->shape[0] != s0 || d->shape[1] != s1 || d->shape[2] != s2 || d->shape[3] != s3)) {
            set_werr(err, err_cap, "tensor %s shape mismatch: got [%u,%u,%u,%u], expected [%u,%u,%u,%u] (pack v%u)",
                     name.c_str(), d->shape[0], d->shape[1], d->shape[2], d->shape[3], s0, s1, s2, s3, hdr.version);
            return false;
        }
        return true;
    };

    auto check_exl3 = [&](const std::string &prefix, uint32_t kt, uint32_t nt, uint32_t words_per_tile) -> bool {
        const size_t tr_bytes  = (size_t)kt * nt * words_per_tile * 2ULL;
        const size_t suh_bytes = (size_t)kt * 16ULL * 2ULL;
        const size_t svh_bytes = (size_t)nt * 16ULL * 2ULL;
        return check_desc(prefix + ".trellis", tr_bytes, 1, kt, nt, words_per_tile, 0) &&
               check_desc(prefix + ".suh", suh_bytes) &&
               check_desc(prefix + ".svh", svh_bytes);
    };

    bool valid = check_desc("tok_embeddings", 65536ULL * 8192 * 2) &&
                 check_desc("norm.weight", 8192ULL * 4);
    if (valid) {
        if (is_v2) {
            valid = check_exl3("lm_head", 512, 4096, 96);
        } else {
            valid = check_desc("lm_head.int8", 65536ULL * 8192) &&
                    check_desc("lm_head.scale", 65536ULL * 4);
        }
    }
    const size_t up_t_stride   = is_v2 ? (512ULL * 64 * 40 * 2) : (512ULL * 64 * 32 * 2);
    const size_t up_suh_stride = 8192ULL * 2;
    const size_t up_svh_stride = 1024ULL * 2;
    const size_t dn_t_stride   = is_v2_hstripe ? (256ULL * 128 * 40 * 2)
                                               : (is_v2 ? (64ULL * 512 * 40 * 2) : (64ULL * 512 * 48 * 2));
    const size_t dn_suh_stride = 1024ULL * 2;
    const size_t dn_svh_stride = is_v2_hstripe ? (2048ULL * 2) : (8192ULL * 2);

    for (int L = 0; valid && L < ERGO_NUM_LAYERS; L++) {
        std::string p = "L" + std::to_string(L) + ".";
        valid = check_desc(p + "attn_norm", 8192ULL * 4) &&
                check_desc(p + "q_norm", 128ULL * 4) &&
                check_desc(p + "k_norm", 128ULL * 4) &&
                check_desc(p + "post_attn_norm", 8192ULL * 4) &&
                check_desc(p + "post_attn_branch_coef", 8192ULL * 4) &&
                check_desc(p + "post_attn_res_coef", 8192ULL * 4) &&
                check_desc(p + "ffn_norm", 8192ULL * 4) &&
                check_desc(p + "post_ffn_norm", 8192ULL * 4) &&
                check_desc(p + "post_ffn_branch_coef", 8192ULL * 4) &&
                check_desc(p + "post_ffn_res_coef", 8192ULL * 4);
        if (!valid) break;
        if (is_v2) {
            valid = check_exl3(p + "wqkv", 512, 160, 80) &&
                    check_exl3(p + "wo",   128, 512, 80);
        } else {
            valid = check_desc(p + "wqkv.fp8",   2560ULL * 8192) &&
                    check_desc(p + "wqkv.scale", 2560ULL * 4) &&
                    check_desc(p + "wo.fp8",     8192ULL * 2048) &&
                    check_desc(p + "wo.scale",   8192ULL * 4);
        }
        if (!valid) break;
        if (L == 0) {
            if (is_v2) {
                valid = check_exl3("L0.up",   512, 512, 80) &&
                        check_exl3("L0.down", 512, 512, 80);
            } else {
                valid = check_desc("L0.up.fp8",     8192ULL * 8192) &&
                        check_desc("L0.up.scale",   8192ULL * 4) &&
                        check_desc("L0.down.fp8",   8192ULL * 8192) &&
                        check_desc("L0.down.scale", 8192ULL * 4);
            }
        } else {
            const size_t h_out_local = is_v2_hstripe ? 2048ULL : 8192ULL;
            valid = check_desc(p + "gate_kernel",     256ULL * 8192 * 2) &&
                    check_desc(p + "router_bias",     256ULL * 4) &&
                    check_desc(p + "shared_out_norm", h_out_local * 4) &&
                    check_desc(p + "expert_out_norm", 256ULL * h_out_local * 4);
            if (!valid) break;
            if (is_v2) {
                valid = check_exl3(p + "shared_up", 512, 128, 80) &&
                        (is_v2_hstripe
                            ? check_exl3(p + "shared_down", 512, 128, 80)
                            : check_exl3(p + "shared_down", 128, 512, 80));
            } else {
                valid = check_desc(p + "shared_up.fp8",     2048ULL * 8192) &&
                        check_desc(p + "shared_up.scale",   2048ULL * 4) &&
                        check_desc(p + "shared_down.fp8",   8192ULL * 2048) &&
                        check_desc(p + "shared_down.scale", 8192ULL * 4);
            }
            if (!valid) break;
            valid = check_desc(p + "exp_up_trellis", 256ULL * up_t_stride, 1,
                               256, 512, 64, is_v2 ? 40u : 32u) &&
                    check_desc(p + "exp_up_suh", 256ULL * up_suh_stride) &&
                    check_desc(p + "exp_up_svh", 256ULL * up_svh_stride) &&
                    check_desc(p + "exp_dn_trellis", 256ULL * dn_t_stride, 1,
                               256, is_v2_hstripe ? 256u : 64u, is_v2_hstripe ? 128u : 512u, is_v2 ? 40u : 48u) &&
                    check_desc(p + "exp_dn_suh", 256ULL * dn_suh_stride) &&
                    check_desc(p + "exp_dn_svh", 256ULL * dn_svh_stride);
            if (!valid) break;
            if (is_v2 || dmap.find(p + "exp_inv_scale_sq") != dmap.end()) {
                valid = check_desc(p + "exp_inv_scale_sq", 256ULL * 4);
            }
        }
    }
    if (!valid) {
        close(fd);
        return -1;
    }

    ErgoModelWeights *w = (ErgoModelWeights *)calloc(1, sizeof(ErgoModelWeights));
    if (!w) { close(fd); return -1; }
    w->hdr = hdr;
    w->is_exl3_v2 = is_v2;
    w->is_exl3_v2_hstripe = is_v2_hstripe;
    w->slab_bytes = slab_bytes;

    /* Allocate NATIVE SM121 GPU DRAM via cudaMalloc (full ~240 GB/s GPU bandwidth vs ~162 GB/s sysmem!) */
    w->slab_host = NULL;
    if (cudaMalloc((void **)&w->slab_dev, slab_bytes) != cudaSuccess) {
        set_werr(err, err_cap, "cudaMalloc(%.2f GiB) failed", slab_bytes / (1024.0 * 1024.0 * 1024.0));
        free(w);
        close(fd);
        return -1;
    }

    /* Parallel pread + H2D stream with 8 threads + POSIX_FADV_DONTNEED */
    const int NT = 8;
    pthread_t th[NT];
    ReadJob jobs[NT];
    uint64_t per = (slab_bytes + NT - 1) / NT;
    per = (per + 4095ULL) & ~4095ULL;
    int launched = 0;
    for (int t = 0; t < NT; t++) {
        uint64_t off = (uint64_t)t * per;
        if (off >= slab_bytes) break;
        uint64_t len = (off + per > slab_bytes) ? (slab_bytes - off) : per;
        jobs[t] = {fd, w->slab_dev + off, hdr.data_offset + off, len, 0};
        pthread_create(&th[t], NULL, pread_worker, &jobs[t]);
        launched++;
    }
    int rerr = 0;
    for (int t = 0; t < launched; t++) {
        pthread_join(th[t], NULL);
        if (jobs[t].err) rerr = jobs[t].err;
    }
    close(fd);
    if (rerr) {
        set_werr(err, err_cap, "pread/H2D failed: %s", strerror(rerr));
        cudaFree(w->slab_dev);
        free(w);
        return -1;
    }

    /* Map tensor names -> device pointers */
    auto req = [&](const std::string &name) -> const void * {
        auto it = dmap.find(name);
        return (it != dmap.end()) ? (const void *)(w->slab_dev + it->second->offset) : nullptr;
    };

    auto req_exl3 = [&](const std::string &prefix) -> ErgoExl3Linear {
        ErgoExl3Linear x;
        x.trellis = (const uint16_t *)req(prefix + ".trellis");
        x.suh     = (const __half *)req(prefix + ".suh");
        x.svh     = (const __half *)req(prefix + ".svh");
        return x;
    };

    w->tok_embeddings = (const __nv_bfloat16 *)req("tok_embeddings");
    w->final_norm     = (const float *)req("norm.weight");
    w->lm_head_int8   = (const int8_t *)req("lm_head.int8");
    w->lm_head_scale  = (const float *)req("lm_head.scale");
    if (w->is_exl3_v2) {
        w->lm_head_v2 = req_exl3("lm_head");
    }

    /* Allocate device pointer tables for 63 MoE layers x 256 experts */
    const size_t n_moe = ERGO_NUM_LAYERS - 1;
    const size_t ptr_per_layer =
        6 * ERGO_NUM_EXPERTS * sizeof(void *) +
        2 * ERGO_NUM_EXPERTS * sizeof(int) +
        1 * ERGO_NUM_EXPERTS * sizeof(float);
    std::vector<uint8_t> h_ptrs(n_moe * ptr_per_layer, 0);
    if (cudaMalloc(&w->ptr_tables_dev, h_ptrs.size()) != cudaSuccess) {
        set_werr(err, err_cap, "cudaMalloc(ptr_tables) failed");
        cudaFree(w->slab_dev);
        free(w);
        return -1;
    }

    for (int L = 0; L < ERGO_NUM_LAYERS; L++) {
        ErgoLayerWeights &lw = w->layers[L];
        std::string p = "L" + std::to_string(L) + ".";
        lw.attn_norm           = (const float *)req(p + "attn_norm");
        lw.q_norm              = (const float *)req(p + "q_norm");
        lw.k_norm              = (const float *)req(p + "k_norm");
        lw.post_attn_norm        = (const float *)req(p + "post_attn_norm");
        lw.post_attn_branch_coef = (const float *)req(p + "post_attn_branch_coef");
        lw.post_attn_res_coef    = (const float *)req(p + "post_attn_res_coef");
        lw.ffn_norm              = (const float *)req(p + "ffn_norm");
        lw.post_ffn_norm         = (const float *)req(p + "post_ffn_norm");
        lw.post_ffn_branch_coef  = (const float *)req(p + "post_ffn_branch_coef");
        lw.post_ffn_res_coef     = (const float *)req(p + "post_ffn_res_coef");
        if (w->is_exl3_v2) {
            lw.wqkv_v2 = req_exl3(p + "wqkv");
            lw.wo_v2   = req_exl3(p + "wo");
        } else {
            lw.wqkv_fp8   = (const __nv_fp8_e4m3 *)req(p + "wqkv.fp8");
            lw.wqkv_scale = (const float *)req(p + "wqkv.scale");
            lw.wo_fp8     = (const __nv_fp8_e4m3 *)req(p + "wo.fp8");
            lw.wo_scale   = (const float *)req(p + "wo.scale");
        }

        if (L == 0) {
            if (w->is_exl3_v2) {
                lw.l0_up_v2   = req_exl3("L0.up");
                lw.l0_down_v2 = req_exl3("L0.down");
            } else {
                lw.l0_up_fp8     = (const __nv_fp8_e4m3 *)req("L0.up.fp8");
                lw.l0_up_scale   = (const float *)req("L0.up.scale");
                lw.l0_down_fp8   = (const __nv_fp8_e4m3 *)req("L0.down.fp8");
                lw.l0_down_scale = (const float *)req("L0.down.scale");
            }
        } else {
            lw.gate_kernel       = (const __nv_bfloat16 *)req(p + "gate_kernel");
            lw.router_bias       = (const float *)req(p + "router_bias");
            lw.shared_out_norm   = (const float *)req(p + "shared_out_norm");
            lw.expert_out_norm   = (const float *)req(p + "expert_out_norm");
            if (w->is_exl3_v2) {
                lw.shared_up_v2   = req_exl3(p + "shared_up");
                lw.shared_down_v2 = req_exl3(p + "shared_down");
            } else {
                lw.shared_up_fp8     = (const __nv_fp8_e4m3 *)req(p + "shared_up.fp8");
                lw.shared_up_scale   = (const float *)req(p + "shared_up.scale");
                lw.shared_down_fp8   = (const __nv_fp8_e4m3 *)req(p + "shared_down.fp8");
                lw.shared_down_scale = (const float *)req(p + "shared_down.scale");
            }

            /* Populate contiguous per-expert pointer table for v1 / v2-stock / v2-hstripe MoE kernels */
            size_t loff = (size_t)(L - 1) * ptr_per_layer;
            uint8_t *hb = h_ptrs.data() + loff;
            uint8_t *db = (uint8_t *)w->ptr_tables_dev + loff;

            auto up_t_base   = (const uint8_t *)req(p + "exp_up_trellis");
            auto up_suh_base = (const uint8_t *)req(p + "exp_up_suh");
            lw.up_suh0 = w->is_exl3_v2 ? NULL : (const __half *)up_suh_base;
            auto up_svh_base = (const uint8_t *)req(p + "exp_up_svh");
            auto dn_t_base   = (const uint8_t *)req(p + "exp_dn_trellis");
            auto dn_suh_base = (const uint8_t *)req(p + "exp_dn_suh");
            auto dn_svh_base = (const uint8_t *)req(p + "exp_dn_svh");
            lw.d_inv_scale_sq = (const float *)req(p + "exp_inv_scale_sq");

            size_t cur = 0;
            auto **h_up_t   = (const uint16_t **)(hb + cur); lw.d_up_trellis   = (const uint16_t *const *)(db + cur); cur += ERGO_NUM_EXPERTS * sizeof(void *);
            auto **h_up_suh = (const __half **)(hb + cur);   lw.d_up_suh       = (const __half *const *)(db + cur);   cur += ERGO_NUM_EXPERTS * sizeof(void *);
            auto **h_up_svh = (const __half **)(hb + cur);   lw.d_up_svh       = (const __half *const *)(db + cur);   cur += ERGO_NUM_EXPERTS * sizeof(void *);
            auto **h_dn_t   = (const uint16_t **)(hb + cur); lw.d_down_trellis = (const uint16_t *const *)(db + cur); cur += ERGO_NUM_EXPERTS * sizeof(void *);
            auto **h_dn_suh = (const __half **)(hb + cur);   lw.d_down_suh     = (const __half *const *)(db + cur);   cur += ERGO_NUM_EXPERTS * sizeof(void *);
            auto **h_dn_svh = (const __half **)(hb + cur);   lw.d_down_svh     = (const __half *const *)(db + cur);   cur += ERGO_NUM_EXPERTS * sizeof(void *);
            int *h_up_b     = (int *)(hb + cur);             lw.d_up_bits      = (const int *)(db + cur);             cur += ERGO_NUM_EXPERTS * sizeof(int);
            int *h_dn_b     = (int *)(hb + cur);             lw.d_down_bits    = (const int *)(db + cur);             cur += ERGO_NUM_EXPERTS * sizeof(int);

            for (int e = 0; e < ERGO_NUM_EXPERTS; e++) {
                h_up_t[e]   = (const uint16_t *)(up_t_base + (size_t)e * up_t_stride);
                h_up_suh[e] = (const __half *)(up_suh_base + (size_t)e * up_suh_stride);
                h_up_svh[e] = (const __half *)(up_svh_base + (size_t)e * up_svh_stride);
                h_dn_t[e]   = (const uint16_t *)(dn_t_base + (size_t)e * dn_t_stride);
                h_dn_suh[e] = (const __half *)(dn_suh_base + (size_t)e * dn_suh_stride);
                h_dn_svh[e] = (const __half *)(dn_svh_base + (size_t)e * dn_svh_stride);
                /* Encoded bit widths = 2*bpw: v1 (4=2b up, 6=3b down), v2/v2-hstripe (5=2.5b up, 5=2.5b down) */
                h_up_b[e]   = w->is_exl3_v2 ? 5 : 4;
                h_dn_b[e]   = w->is_exl3_v2 ? 5 : 6;
            }
        }
    }

    cudaMemcpy(w->ptr_tables_dev, h_ptrs.data(), h_ptrs.size(), cudaMemcpyHostToDevice);
    *out = w;
    return 0;
}

void ergo_weights_free(ErgoModelWeights *w) {
    if (!w) return;
    if (w->ptr_tables_dev) cudaFree(w->ptr_tables_dev);
    if (w->slab_host) cudaFreeHost(w->slab_host);
    else if (w->slab_dev) cudaFree(w->slab_dev);
    free(w);
}
