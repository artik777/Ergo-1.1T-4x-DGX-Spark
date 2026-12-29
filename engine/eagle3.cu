/*
 * eagle3.cu — Standalone Pure C++/CUDA SM121 TP4 1-Layer Autoregressive EAGLE-3 Runtime
 * for Amazon Ergo-1.1T (`libergo_fast.so`, 100% Lossless on Target!).
 *
 * Key SM121 / GB10 Performance Features:
 *   - Load-time continuous-BF16-scaled FP4 E2M1 Group-32 (4.50 bpw) Blackwell Tensor Core MMA
 *     (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) with double-buffered
 *     `ld.global.nc.L1::no_allocate.v4.u32` (236 GB/s proven on GB10) + SM121 PDL:
 *       * Context ingest (`fc` 45 MiB + `ctx_kv` 2.25 MiB): ~0.20 ms!
 *       * Per autoregressive depth (`ar_fc` 18 + `qkv` 11.25 + `o` 9 + `gate_up` 36 +
 *         `down` 18 + `lm_head_d2t` 36 = 128.25 MiB/rank): ~0.55 ms/depth -> ~3.36 ms 6-depth tree!
 *   - Batched frontier width `F <= 4` in a SINGLE MMA tile (`M <= 4 <= 8` -> ZERO extra weight reads!).
 *   - Lazy CUDA Graph capture per frontier width `F = 1..4` (`graphs_step[1..4]`) and per decode
 *     ingest batch `c = 1..8` (`ingest_graphs[1..8]`).
 *   - Exact tree-masked GQA-8 shared-KV adaptive split-KV BF16 attention over `[ctx_kv, tree_kv]`.
 *   - L2-resident 8,192-vocab local Top-4 + exact online LSE (`32 KiB/row` -> ~5 us!) mapped
 *     through `d2t[32768]` -> full 262K Ergo token IDs + 1-hop RDMA AllGather (`48*F <= 192 B`).
 *   - Deterministic 4-rank lockstep Spine-First `M=8` `DsTreeOut` planner (primary greedy chain
 *     always placed at indices `0..L_spine` -> ZERO 64-layer KV/Aux compaction when spine wins!).
 */
#include "eagle3.h"
#include "../kernels/fp8_gemv_fast_sm121.cuh"
#include "../pack/ergo_pack_format.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

static void set_e3_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double e3_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* 48 bytes (exact multiple of 16B for `ergo_rdma_allgather_bytes`) */
struct alignas(16) E3Top4Shard {
    float   val[4];
    int32_t id[4];    /* already mapped through d2t -> full Ergo 262K token ID! */
    float   max_v;
    float   sum_exp;
    float   pad0;
    float   pad1;
};
static_assert(sizeof(E3Top4Shard) == 48, "E3Top4Shard must be 48B (multiple of 16B for RDMA AG)");

/* Pinned H2D per-depth frontier control block (64 bytes, 100% CUDA-Graph safe!) */
struct alignas(16) E3StepIn {
    int32_t tok[EAGLE3_MAX_FRONTIER];          /* [4] full 262K token IDs */
    int32_t parent_slot[EAGLE3_MAX_FRONTIER];  /* [4] -1 -> d_last_ctx_h, else slot in d_tree_h[0..31] */
    int32_t dst_slot[EAGLE3_MAX_FRONTIER];     /* [4] slot in d_tree_k/v/h [0..31] */
    uint32_t anc_mask[EAGLE3_MAX_FRONTIER];    /* [4] bit s set iff tree_kv slot s is ancestor (incl. self) */
    int32_t pos;                               /* RoPE position = anchor_pos + depth */
    int32_t ctx_len;                           /* anchor_pos (number of context KV entries [0..ctx_len-1]) */
    int32_t tree_kv_cnt;                       /* max active tree KV slots to scan (<= 32) */
    int32_t pad0;
};
static_assert(sizeof(E3StepIn) == 80, "E3StepIn must be 80B");

struct E3Fp4Mat {
    uint8_t *w;          /* [N/8][K/128][32 lanes][16 B] Blackwell m16n8k16 MMA packed E2M1 */
    uint16_t *s;         /* [N/8][K/128][8 rows][4] continuous BF16 scale * 2^126 */
    const float *rscale; /* [N] per-row F32 outer scale */
    float norm_div;      /* 448.0f for FP8 source, 1.0f for pre-packed FP4_G32, 128.0f for INT8 */
    int N;
    int K;
    int wn;
    int wk;
    int mt;
};

struct Eagle3Engine {
    int rank;
    int world_size;      /* 4 when rdma != NULL, 1 in standalone loopback unit test */
    int local_vocab;     /* draft_vocab / 4 (8192 for 32K, 12288 for 49K, 16384 for 65K) */
    int layers_fp4;      /* 0 (default) = exact FP8 GEMV; 1 = opt-in FP4 E2M1 G32 (ERGO_EAGLE3_LAYERS_FP4=1) */
    int lm_head_fp8_mode;/* 1 = exact FP8 lm_head_d2t (when present & ERGO_EAGLE3_LM_FP4!=1), 0 = FP4 G32 */
    int use_pdl;
    int use_graphs;
    int use_ingest_graphs;
    float tree_prob_gamma;
    ergo_rdma_t *rdma;
    dspark_fp8_gemv_fn_t fn_fp8_gemv;

    /* Shared target embeddings (not owned) */
    const __nv_bfloat16 *tok_embeddings; /* [65536, 8192] BF16 */

    /* Owned raw pack slab (single contiguous GPU buffer) */
    uint8_t *slab_dev;
    size_t slab_bytes;

    /* Exact FP8 E4M3 layer weights + scales inside slab_dev (zero double-quantization!) */
    const __nv_fp8_e4m3 *fc_fp8;
    const float *fc_scale;
    const __nv_fp8_e4m3 *ctx_kv_fp8;
    const float *ctx_kv_scale;
    const __nv_fp8_e4m3 *ar_fc_fp8;
    const float *ar_fc_scale;
    const __nv_fp8_e4m3 *qkv_fp8;
    const float *qkv_scale;
    const __nv_fp8_e4m3 *o_fp8;
    const float *o_scale;
    const __nv_fp8_e4m3 *gate_up_fp8;
    const float *gate_up_scale;
    const __nv_fp8_e4m3 *down_fp8;
    const float *down_scale;
    const __nv_fp8_e4m3 *lm_head_d2t_fp8;
    const float *lm_head_d2t_scale;

    /* Owned Blackwell FP4 E2M1 G32 MMA weight slab (lm_head_d2t only by default, or all if layers_fp4=1) */
    uint8_t *fp4_slab;
    size_t fp4_bytes;
    float *d_lm_rscale_owned; /* only if fallback lm_head built dynamically */

    E3Fp4Mat fc_fp4;          /* [2048, 40960] -> 45.00 MiB */
    E3Fp4Mat ctx_kv_fp4;      /* [512,   8192] ->  2.25 MiB */
    E3Fp4Mat ar_fc_fp4;       /* [2048, 16384] -> 18.00 MiB */
    E3Fp4Mat qkv_fp4;         /* [2560,  8192] -> 11.25 MiB */
    E3Fp4Mat o_fp4;           /* [8192,  2048] ->  9.00 MiB */
    E3Fp4Mat gate_up_fp4;     /* [8192,  8192] -> 36.00 MiB */
    E3Fp4Mat down_fp4;        /* [8192,  4096] -> 18.00 MiB */
    E3Fp4Mat lm_head_d2t_fp4; /* [8192,  8192] -> 36.00 MiB */

    /* Norm & d2t device pointers into slab_dev */
    const int32_t *d_d2t;     /* [32768] int32 */
    const float *hidden_norm; /* [8192] F32 */
    const float *emb_norm;    /* [8192] F32 */
    const float *state_norm;  /* [8192] F32 */
    const float *in_norm;     /* [8192] F32 */
    const float *post_norm;   /* [8192] F32 */
    const float *q_norm;      /* [128]  F32 */
    const float *k_norm;      /* [128]  F32 */
    const float *final_norm;  /* [8192] F32 */

    /* 1-Layer BF16 sliding-window context KV cache: [32768, 2, 128] BF16 (~32 MiB total!) */
    void *kv_slab;
    __nv_bfloat16 *k_cache;
    __nv_bfloat16 *v_cache;

    /* Most recent ingested target fused feature g_{anchor_pos-1} [8192] BF16 */
    __nv_bfloat16 *d_last_ctx_h;

    /* Ingest scratch (max_ctx_chunk = 64) */
    __nv_bfloat16 *d_fc_local;   /* [64, 2048] */
    __nv_bfloat16 *d_fc_ag;      /* [4, 64, 2048] */
    __nv_bfloat16 *d_ctx_norm;   /* [64, 8192] */
    __nv_bfloat16 *d_ctx_kv_out; /* [64, 512] */
    int32_t *h_ingest_pos;       /* pinned [1] */
    int32_t *d_ingest_pos;       /* device [1] */

    /* Autoregressive tree KV & hidden state scratch (up to 32 expanded tree nodes!) */
    __nv_bfloat16 *d_tree_k;     /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    __nv_bfloat16 *d_tree_v;     /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    __nv_bfloat16 *d_tree_h;     /* [EAGLE3_MAX_TREE_KV, 8192] */

    /* Per-depth step scratch (max frontier F = 4) */
    E3StepIn *h_step_in;         /* pinned [1] */
    E3StepIn *d_step_in;         /* device [1] */
    __nv_bfloat16 *d_emb_loc;    /* [4, 8192] */
    __nv_bfloat16 *d_emb_full;   /* [4, 8192] */
    __nv_bfloat16 *d_ar_in;      /* [4, 16384] */
    __nv_bfloat16 *d_ar_loc;     /* [4, 2048] */
    __nv_bfloat16 *d_ar_ag;      /* [4, 4, 2048] */
    __nv_bfloat16 *d_residual;   /* [4, 8192] */
    __nv_bfloat16 *d_normed;     /* [4, 8192] */
    __nv_bfloat16 *d_qkv;        /* [4, 2560] */
    __nv_bfloat16 *d_q;          /* [4, 16, 128] */
    __nv_bfloat16 *d_attn_out;   /* [4, 2048] */
    __nv_bfloat16 *d_o_loc;      /* [4, 8192] */
    __nv_bfloat16 *d_o_full;     /* [4, 8192] */
    __nv_bfloat16 *d_gu;         /* [4, 8192] */
    __nv_bfloat16 *d_act;        /* [4, 4096] */
    __nv_bfloat16 *d_dn_loc;     /* [4, 8192] */
    __nv_bfloat16 *d_dn_full;    /* [4, 8192] */

    float *d_attn_so;            /* [4, 16, 8, 128] */
    float *d_attn_slse;          /* [4, 16, 8, 2] */
    float *d_logits_8k;          /* [4, 8192] F32 */

    E3Top4Shard *d_top4_loc;     /* [4] */
    E3Top4Shard *d_top4_all;     /* [4 * 4] */
    E3Top4Shard *h_top4_all;     /* pinned [4 * 4] */

    /* Captured CUDA Graphs: 1-layer AR step for F=1..4, and decode ingest for c=1..8 */
    cudaGraphExec_t graphs_step[EAGLE3_MAX_FRONTIER + 1];
    cudaGraphExec_t ingest_graphs[9];
    const __nv_bfloat16 *ingest_graph_src;
};

/* ==================== Constant Tables & SM121 Primitives ==================== */

__constant__ float c_e3_rope_inv_freq[64];

template <typename... KArgs, typename... Args>
static inline void e3_launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int pdl, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

static __device__ __forceinline__ void e3_pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

static __device__ __forceinline__ void e3_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

static __device__ __forceinline__ uint4 e3_ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ void e3_mma_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t e3_e2m1x2_pack(float lo, float hi) {
    uint32_t q;
    asm("{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b;}"
        : "=r"(q) : "f"(hi), "f"(lo));
    return q;
}

static __device__ __forceinline__ void e3_widen16_fp4(
    uint32_t lo, uint32_t hi, uint16_t s_bf16, uint32_t (&o)[8]
) {
    const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16(s_bf16));
    const uint32_t v[2] = {lo, hi};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w4 = v[h] >> 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t y = __byte_perm(v[h], w4, ((4 + j) << 12) | ((4 + j) << 8) | (j << 4) | j);
            uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
            __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&b), f);
            o[4 * h + j] = *reinterpret_cast<uint32_t *>(&r);
        }
    }
}

static __device__ __forceinline__ float e3_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float e3_block_sum(float v, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = e3_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = e3_warp_sum(v);
    return v;
}

/* ==================== Load-Time FP4 E2M1 G32 Quantizer & Swizzler ==================== */

template <bool SRC_IS_INT8>
__global__ void __launch_bounds__(256) k_e3_quant_to_fp4_mma(
    const void *__restrict__ w_src,
    uint8_t *__restrict__ out_w,
    uint16_t *__restrict__ out_s,
    int N, int K
) {
    int j = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_n = blockIdx.y * 8 + wid;
    int n_tiles_n = N >> 3;
    if (tile_n >= n_tiles_n) return;

    int g = lane >> 2;
    int t = lane & 3;
    int row = tile_n * 8 + g;
    int J = K >> 7;
    size_t tile = (size_t)tile_n * J + j;

    const float inv_norm = SRC_IS_INT8 ? (1.0f / 128.0f) : (1.0f / 448.0f);
    const float kPow2_126  = 8.5070591730234615865843651857942e37f;
    const float kPow2_m126 = 1.1754943508222875079687365372222e-38f;
    const uint8_t *src_row = reinterpret_cast<const uint8_t *>(w_src) + (size_t)row * K;

    uint32_t packed4[4];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        size_t k0 = (size_t)j * 128 + (size_t)h * 64 + (size_t)t * 16;
        uint4 raw = *reinterpret_cast<const uint4 *>(src_row + k0);
        float wf[16];
        float amax = 0.0f;
        if (SRC_IS_INT8) {
            const int8_t *p = reinterpret_cast<const int8_t *>(&raw);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float v = (float)p[i] * inv_norm;
                wf[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
            const __nv_fp8_e4m3 *p = reinterpret_cast<const __nv_fp8_e4m3 *>(&raw);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float v = (float)p[i] * inv_norm;
                wf[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        float raw_sc = amax * (1.0f / 6.0f);
        __nv_bfloat16 f_bf = __float2bfloat16_rn(raw_sc * kPow2_126);
        uint16_t f_u16 = __bfloat16_as_ushort(f_bf);
        float eff_sc = __bfloat162float(f_bf) * kPow2_m126;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        if ((t & 1) == 0) {
            out_s[tile * 32 + g * 4 + h * 2 + (t >> 1)] = f_u16;
        }

        uint32_t lo = (e3_e2m1x2_pack(wf[0] * inv_sc, wf[1] * inv_sc))
                    | (e3_e2m1x2_pack(wf[2] * inv_sc, wf[3] * inv_sc) << 8)
                    | (e3_e2m1x2_pack(wf[4] * inv_sc, wf[5] * inv_sc) << 16)
                    | (e3_e2m1x2_pack(wf[6] * inv_sc, wf[7] * inv_sc) << 24);
        uint32_t hi = (e3_e2m1x2_pack(wf[8] * inv_sc, wf[9] * inv_sc))
                    | (e3_e2m1x2_pack(wf[10] * inv_sc, wf[11] * inv_sc) << 8)
                    | (e3_e2m1x2_pack(wf[12] * inv_sc, wf[13] * inv_sc) << 16)
                    | (e3_e2m1x2_pack(wf[14] * inv_sc, wf[15] * inv_sc) << 24);
        packed4[h * 2 + 0] = lo;
        packed4[h * 2 + 1] = hi;
    }

    *reinterpret_cast<uint4 *>(out_w + tile * 512 + lane * 16) =
        make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
}

/*
 * Zero-loss swizzle of pre-packed row-major FP4 E2M1 G32 (`pack_eagle3_tp4.py`)
 * directly into Blackwell `m16n8k16` MMA tile layout (< 0.5 ms on GB10!).
 */
__global__ void __launch_bounds__(256) k_e3_swizzle_fp4_rowmajor_to_mma(
    const uint8_t *__restrict__ in_q,   /* [N, K/2] uint8 (lo=even, hi=odd) */
    const uint16_t *__restrict__ in_s,  /* [N, K/32] BF16 raw scales */
    uint8_t *__restrict__ out_w,        /* [N/8][K/128][32][16B] */
    uint16_t *__restrict__ out_s,       /* [N/8][K/128][8][4] BF16 * 2^126 */
    int N, int K
) {
    int j = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_n = blockIdx.y * 8 + wid;
    int n_tiles_n = N >> 3;
    if (tile_n >= n_tiles_n) return;

    int g = lane >> 2;
    int t = lane & 3;
    int row = tile_n * 8 + g;
    int J = K >> 7;
    size_t tile = (size_t)tile_n * J + j;

    const float kPow2_126 = 8.5070591730234615865843651857942e37f;
    const uint8_t *q_row = in_q + (size_t)row * (K >> 1);
    const uint16_t *s_row = in_s + (size_t)row * (K >> 5);

    uint2 h0 = *reinterpret_cast<const uint2 *>(q_row + (size_t)j * 64 + (size_t)t * 8);
    uint2 h1 = *reinterpret_cast<const uint2 *>(q_row + (size_t)j * 64 + 32 + (size_t)t * 8);
    *reinterpret_cast<uint4 *>(out_w + tile * 512 + lane * 16) = make_uint4(h0.x, h0.y, h1.x, h1.y);

    if ((t & 1) == 0) {
        int sub = t >> 1; /* 0 or 1 */
        float s0 = __bfloat162float(__ushort_as_bfloat16(s_row[(size_t)j * 4 + sub]));
        float s1 = __bfloat162float(__ushort_as_bfloat16(s_row[(size_t)j * 4 + 2 + sub]));
        out_s[tile * 32 + g * 4 + 0 + sub] = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * kPow2_126));
        out_s[tile * 32 + g * 4 + 2 + sub] = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * kPow2_126));
    }
}

/* ==================== Blackwell Tensor Core FP4 E2M1 G32 GEMV ==================== */

template <int MT, bool OUT_FP32>
__global__ void __launch_bounds__(512) k_e3_fp4_mma_gemv(
    const __nv_bfloat16 *__restrict__ x,
    int M,
    const uint8_t *__restrict__ W,
    const uint16_t *__restrict__ S,
    const float *__restrict__ rscale,
    float norm_div,
    int N,
    int K,
    void *__restrict__ out,
    int wn,
    int wk
) {
    constexpr int RB = 8;
    constexpr int KU = 2;
    extern __shared__ float red[]; /* [wk][8][rows_cta] */

    const int rows_cta = wn * 8 * MT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wi_n = warp % wn;
    const int wi_k = warp / wn;
    const int n_cta = blockIdx.x * rows_cta;
    const int n0 = n_cta + wi_n * 8 * MT;
    const int J = K >> 7;
    const int j0 = (J * wi_k) / wk;
    const int j1 = (J * (wi_k + 1)) / wk;
    const bool live = (g < M);

    const uint8_t *wrow[MT];
    const uint16_t *srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + (size_t)(n >> 3) * J * 512 + 16 * lane;
        srow[i] = S + (size_t)(n >> 3) * J * 32 + 4 * g;
    }
    const __nv_bfloat16 *xrow = x + (size_t)(live ? g : 0) * K + 16 * t;

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint2 sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = e3_ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
                    s[u][i] = __ldg(reinterpret_cast<const uint2 *>(srow[i] + (size_t)(j + u) * 32));
                }
            }
        }
    };
    auto comp = [&](const uint4 (&b)[KU][MT], const uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 a1 = a0;
                if (live) {
                    a0 = __ldg(reinterpret_cast<const uint4 *>(xrow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4 *>(xrow + k0 + 8));
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t sp = h ? s[u][i].y : s[u][i].x;
                    const uint16_t s_bf16 = (t < 2) ? (uint16_t)(sp & 0xFFFFu) : (uint16_t)(sp >> 16);
                    uint32_t wv[8];
                    e3_widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, s_bf16, wv);
                    e3_mma_bf16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
                    e3_mma_bf16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
                    e3_mma_bf16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
                    e3_mma_bf16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * rows_cta + r]     = c[i][0];
            red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
        const int m = idx / rows_cta;
        const int r = idx - m * rows_cta;
        float v = 0.0f;
        for (int kw = 0; kw < wk; ++kw) v += red[(kw * RB + m) * rows_cta + r];
        v *= __ldg(rscale + n_cta + r) * norm_div;
        if (OUT_FP32) {
            reinterpret_cast<float *>(out)[(size_t)m * N + n_cta + r] = v;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
        }
    }
}

template <bool OUT_FP32>
static void launch_e3_fp4_gemv(
    const __nv_bfloat16 *x, const E3Fp4Mat &mat, void *out, int M, int use_pdl, cudaStream_t st
) {
    const int rows_cta = mat.wn * 8 * mat.mt;
    const dim3 grid(mat.N / rows_cta);
    const dim3 block(32 * mat.wn * mat.wk);
    const size_t smem = (size_t)mat.wk * 8 * rows_cta * sizeof(float);

    int done = 0;
    while (done < M) {
        int c = M - done;
        if (c > 8) c = 8;
        const __nv_bfloat16 *xc = x + (size_t)done * mat.K;
        void *oc = OUT_FP32
            ? (void *)(reinterpret_cast<float *>(out) + (size_t)done * mat.N)
            : (void *)(reinterpret_cast<__nv_bfloat16 *>(out) + (size_t)done * mat.N);
        if (mat.mt == 2) {
            e3_launch_pdl(k_e3_fp4_mma_gemv<2, OUT_FP32>, grid, block, smem, st, use_pdl,
                          xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
        } else {
            e3_launch_pdl(k_e3_fp4_mma_gemv<1, OUT_FP32>, grid, block, smem, st, use_pdl,
                          xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
        }
        done += c;
    }
}

/* ==================== Core EAGLE-3 CUDA Kernels (Zero Spills, PDL) ==================== */

/* Fused TP4 AllGather unshuffle [world_size, M, 2048] + RMSNorm(hidden_norm) -> [M, 8192]
 * AND save the final row `m == M - 1` into `d_last_ctx_h` for depth-0 AR fusion! */
__global__ void __launch_bounds__(512) k_e3_unshuffle_rmsnorm_fc(
    const __nv_bfloat16 *__restrict__ ag,
    const float *__restrict__ w,
    __nv_bfloat16 *__restrict__ out,
    __nv_bfloat16 *__restrict__ last_ctx_h,
    int M, int world_size, int save_last, float eps
) {
    __shared__ float smem[32];
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int m = blockIdx.x;
    const __nv_bfloat162 *ag2 = reinterpret_cast<const __nv_bfloat162 *>(ag);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)m * 8192);
    __nv_bfloat162 *l2 = reinterpret_cast<__nv_bfloat162 *>(last_ctx_h);

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512; /* 0..4095 */
        int r = i >> 10;                  /* 0..3 */
        int li = i & 1023;                /* 0..1023 */
        float2 v = (r < world_size)
            ? __bfloat1622float2(ag2[((size_t)r * M + m) * 1024 + li])
            : make_float2(0.0f, 0.0f);
        reg[iter] = v;
        sq += v.x * v.x + v.y * v.y;
    }
    float tot = e3_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    const bool do_save = (save_last != 0) && (m == M - 1);
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        __nv_bfloat162 bv = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
        o2[i] = bv;
        if (do_save) l2[i] = bv;
    }
}

/* Single-layer Context K/V norm + NeoX RoPE + BF16 SW KV cache store. Grid: (num_ctx, 2), Block: 64. */
__global__ void __launch_bounds__(64) k_e3_ctx_kv_store(
    const __nv_bfloat16 *__restrict__ kv_out, /* [num_ctx, 512] = [K(256), V(256)] */
    const float *__restrict__ k_norm_w,       /* [128] */
    __nv_bfloat16 *__restrict__ k_cache,      /* [EAGLE3_SW_SLOTS, 2, 128] */
    __nv_bfloat16 *__restrict__ v_cache,      /* [EAGLE3_SW_SLOTS, 2, 128] */
    const int32_t *__restrict__ d_start_pos,
    int pos_offset,
    float eps
) {
    e3_pdl_launch_dependents();
    e3_pdl_wait();
    int t = blockIdx.x;
    int kh = blockIdx.y; /* 0..1 */
    int d = threadIdx.x; /* 0..63 */
    int pos = (*d_start_pos) + pos_offset + t;
    int slot = pos & (EAGLE3_SW_SLOTS - 1);

    const __nv_bfloat16 *base = kv_out + (size_t)t * 512;
    const __nv_bfloat16 *k_src = base + kh * 128;
    const __nv_bfloat16 *v_src = base + 256 + kh * 128;

    float k0 = __bfloat162float(k_src[d]);
    float k1 = __bfloat162float(k_src[d + 64]);
    __shared__ float smem[2];
    float sq = e3_warp_sum(k0 * k0 + k1 * k1);
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    k0 *= inv * k_norm_w[d];
    k1 *= inv * k_norm_w[d + 64];

    float freq = (float)pos * c_e3_rope_inv_freq[d];
    float s, c;
    __sincosf(freq, &s, &c);
    __nv_bfloat16 *k_dst = k_cache + ((size_t)slot * 2 + kh) * 128;
    __nv_bfloat16 *v_dst = v_cache + ((size_t)slot * 2 + kh) * 128;
    k_dst[d]      = __float2bfloat16(k0 * c - k1 * s);
    k_dst[d + 64] = __float2bfloat16(k1 * c + k0 * s);
    v_dst[d]      = v_src[d];
    v_dst[d + 64] = v_src[d + 64];
}

/* TP4 embedding lookup for F frontier tokens from E3StepIn. Grid: (F), Block: 256. */
__global__ void __launch_bounds__(256) k_e3_embed_tp4(
    const E3StepIn *__restrict__ in,
    const __nv_bfloat16 *__restrict__ table,
    __nv_bfloat16 *__restrict__ out,
    int vocab_start, int vocab_local, int H
) {
    e3_pdl_launch_dependents();
    e3_pdl_wait();
    int f = blockIdx.x;
    int loc = in->tok[f] - vocab_start;
    uint4 *dst = reinterpret_cast<uint4 *>(out + (size_t)f * H);
    int n8 = H >> 3;
    if (table && loc >= 0 && loc < vocab_local) {
        const uint4 *src = reinterpret_cast<const uint4 *>(table + (size_t)loc * H);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = z;
    }
}

/*
 * Fused EAGLE-3 Autoregressive Input Prep:
 *   dst[f, 0..8191]     = RMSNorm(emb[f], emb_norm)
 *   dst[f, 8192..16383] = RMSNorm(h_prev[f], state_norm)
 * where `h_prev[f]` is `d_last_ctx_h` if `parent_slot[f] < 0` else `d_tree_h[parent_slot[f]]`.
 * Grid: (F, 2), Block: 512 (blockIdx.y == 0 -> emb half, blockIdx.y == 1 -> state half).
 */
__global__ void __launch_bounds__(512) k_e3_ar_norm_concat(
    const E3StepIn *__restrict__ in,
    const __nv_bfloat16 *__restrict__ emb,        /* [F, 8192] */
    const __nv_bfloat16 *__restrict__ last_ctx_h, /* [8192] */
    const __nv_bfloat16 *__restrict__ tree_h,     /* [EAGLE3_MAX_TREE_KV, 8192] */
    const float *__restrict__ emb_norm_w,         /* [8192] */
    const float *__restrict__ state_norm_w,       /* [8192] */
    __nv_bfloat16 *__restrict__ out_ar_in,        /* [F, 16384] */
    float eps
) {
    __shared__ float smem[32];
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int f = blockIdx.x;
    int half = blockIdx.y; /* 0 = emb, 1 = h_prev */
    const __nv_bfloat16 *src;
    const float *nw;
    if (half == 0) {
        src = emb + (size_t)f * 8192;
        nw = emb_norm_w;
    } else {
        int ps = in->parent_slot[f];
        src = (ps < 0) ? last_ctx_h : (tree_h + (size_t)ps * 8192);
        nw = state_norm_w;
    }

    const __nv_bfloat162 *s2 = reinterpret_cast<const __nv_bfloat162 *>(src);
    const float2 *w2 = reinterpret_cast<const float2 *>(nw);
    __nv_bfloat162 *d2 = reinterpret_cast<__nv_bfloat162 *>(out_ar_in + (size_t)f * 16384 + (size_t)half * 8192);

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 v = __bfloat1622float2(s2[i]);
        reg[iter] = v;
        sq += v.x * v.x + v.y * v.y;
    }
    float tot = e3_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        d2[i] = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
    }
}

/* Fused TP4 AllGather unshuffle of `ar_fc` [world_size, F, 2048] -> `res` [F, 8192]
 * AND `normed` = RMSNorm(res, in_norm) in ONE kernel! Grid: (F), Block: 512. */
__global__ void __launch_bounds__(512) k_e3_unshuffle_ar_in_norm(
    const __nv_bfloat16 *__restrict__ ag,
    const float *__restrict__ in_norm_w,
    __nv_bfloat16 *__restrict__ res_out,
    __nv_bfloat16 *__restrict__ normed_out,
    int F, int world_size, float eps
) {
    __shared__ float smem[32];
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int f = blockIdx.x;
    const __nv_bfloat162 *ag2 = reinterpret_cast<const __nv_bfloat162 *>(ag);
    const float2 *w2 = reinterpret_cast<const float2 *>(in_norm_w);
    __nv_bfloat162 *r2 = reinterpret_cast<__nv_bfloat162 *>(res_out + (size_t)f * 8192);
    __nv_bfloat162 *y2 = reinterpret_cast<__nv_bfloat162 *>(normed_out + (size_t)f * 8192);

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        int r = i >> 10;
        int li = i & 1023;
        __nv_bfloat162 b = (r < world_size)
            ? ag2[((size_t)r * F + f) * 1024 + li]
            : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
        r2[i] = b;
        float2 v = __bfloat1622float2(b);
        reg[iter] = v;
        sq += v.x * v.x + v.y * v.y;
    }
    float tot = e3_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        y2[i] = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
    }
}

/* Q/K RMSNorm + NeoX RoPE -> `d_q` [F, 16, 128] AND directly store node K/V into `d_tree_k/v[dst_slot[f]]`!
 * Grid: (F, 20), Block: 64. */
__global__ void __launch_bounds__(64) k_e3_qknorm_rope_store_tree(
    const __nv_bfloat16 *__restrict__ qkv, /* [F, 2560] */
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const E3StepIn *__restrict__ in,
    __nv_bfloat16 *__restrict__ q_out,     /* [F, 16, 128] */
    __nv_bfloat16 *__restrict__ tree_k,    /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    __nv_bfloat16 *__restrict__ tree_v,    /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    float eps
) {
    e3_pdl_launch_dependents();
    e3_pdl_wait();
    int f = blockIdx.x;
    int h = blockIdx.y; /* 0..15 Q, 16..17 K, 18..19 V */
    int d = threadIdx.x;
    int dst_slot = in->dst_slot[f];
    const __nv_bfloat16 *src = qkv + (size_t)f * 2560 + (size_t)h * 128;

    if (h >= 18) {
        int vh = h - 18;
        __nv_bfloat16 *dst = tree_v + ((size_t)dst_slot * 2 + vh) * 128;
        dst[d] = src[d];
        dst[d + 64] = src[d + 64];
        return;
    }

    float a = __bfloat162float(src[d]);
    float b = __bfloat162float(src[d + 64]);
    __shared__ float smem[2];
    float sq = e3_warp_sum(a * a + b * b);
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    const float *nw = (h < 16) ? q_norm_w : k_norm_w;
    a *= inv * nw[d];
    b *= inv * nw[d + 64];

    float freq = (float)in->pos * c_e3_rope_inv_freq[d];
    float s, c;
    __sincosf(freq, &s, &c);
    __nv_bfloat16 *dst = (h < 16)
        ? (q_out + ((size_t)f * 16 + h) * 128)
        : (tree_k + ((size_t)dst_slot * 2 + (h - 16)) * 128);
    dst[d]      = __float2bfloat16(a * c - b * s);
    dst[d + 64] = __float2bfloat16(b * c + a * s);
}

static __device__ __forceinline__ int e3_attn_eff_splits(int total_kv, int max_splits) {
    if (total_kv <= 128) return 1;
    if (total_kv <= 1024) return (max_splits < 4) ? max_splits : 4;
    return max_splits;
}

/*
 * Tree-Masked GQA-8 Shared-KV Vectorized Adaptive Split-KV BF16 Attention:
 *   Frontier node `f` attends to:
 *     - Context KV `[ctx_start .. ctx_len - 1]` (all valid!)
 *     - Tree KV slots `s in [0 .. tree_kv_cnt - 1]` where `(in->anc_mask[f] >> s) & 1u` is set!
 * Grid: (num_splits, 2 kv_heads, F), Block: 256 (8 warps = 8 GQA query heads).
 */
__global__ void __launch_bounds__(256) k_e3_tree_attn_split_gqa8_bf16(
    const __nv_bfloat16 *__restrict__ q,       /* [F, 16, 128] */
    const __nv_bfloat16 *__restrict__ k_cache, /* [EAGLE3_SW_SLOTS, 2, 128] */
    const __nv_bfloat16 *__restrict__ v_cache, /* [EAGLE3_SW_SLOTS, 2, 128] */
    const __nv_bfloat16 *__restrict__ tree_k,  /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    const __nv_bfloat16 *__restrict__ tree_v,  /* [EAGLE3_MAX_TREE_KV, 2, 128] */
    const E3StepIn *__restrict__ in,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ direct_out
) {
    __shared__ __nv_bfloat16 s_k[8][128];
    __shared__ __nv_bfloat16 s_v[8][128];
    __shared__ int s_valid[8];
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int split = blockIdx.x;
    int kvh = blockIdx.y; /* 0..1 */
    int f = blockIdx.z;   /* 0..F-1 */
    int wid = threadIdx.x >> 5; /* 0..7 */
    int lane = threadIdx.x & 31;
    int qh = kvh * 8 + wid;

    int ctx_len = in->ctx_len;
    int tree_cnt = in->tree_kv_cnt;
    uint32_t mask = in->anc_mask[f];
    int ctx_start = (ctx_len + tree_cnt > EAGLE3_SW_SLOTS) ? (ctx_len + tree_cnt - EAGLE3_SW_SLOTS) : 0;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    int ctx_cnt = ctx_len - ctx_start;
    int total_kv = ctx_cnt + tree_cnt;

    int eff_splits = e3_attn_eff_splits(total_kv, num_splits);
    if (split >= eff_splits) return;

    int chunk = (total_kv + eff_splits - 1) / eff_splits;
    int s_beg = split * chunk;
    int s_end = min(total_kv, s_beg + chunk);

    size_t out_idx = ((size_t)f * 16 + qh) * num_splits + split;
    if (s_beg >= s_end) {
        if (lane == 0) {
            scratch_lse[out_idx * 2 + 0] = -1e30f;
            scratch_lse[out_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const float inv_sqrt_d = 0.08838834764831845f;
    uint2 q_raw = *reinterpret_cast<const uint2 *>(q + ((size_t)f * 16 + qh) * 128 + lane * 4);
    const __nv_bfloat162 *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q_raw);
    float2 qa = __bfloat1622float2(q2[0]);
    float2 qb = __bfloat1622float2(q2[1]);
    float q0 = qa.x * inv_sqrt_d;
    float q1 = qa.y * inv_sqrt_d;
    float q2f = qb.x * inv_sqrt_d;
    float q3 = qb.y * inv_sqrt_d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int base = s_beg; base < s_end; base += 8) {
        int tile_n = min(8, s_end - base);
        if (wid < tile_n) {
            int idx = base + wid;
            int valid = 1;
            const uint2 *kp_u2 = nullptr;
            const uint2 *vp_u2 = nullptr;
            if (idx < ctx_cnt) {
                int slot = (ctx_start + idx) & (EAGLE3_SW_SLOTS - 1);
                size_t off = ((size_t)slot * 2 + kvh) * 128 + lane * 4;
                kp_u2 = reinterpret_cast<const uint2 *>(k_cache + off);
                vp_u2 = reinterpret_cast<const uint2 *>(v_cache + off);
            } else {
                int ts = idx - ctx_cnt;
                valid = (int)((mask >> ts) & 1u);
                if (valid) {
                    size_t off = ((size_t)ts * 2 + kvh) * 128 + lane * 4;
                    kp_u2 = reinterpret_cast<const uint2 *>(tree_k + off);
                    vp_u2 = reinterpret_cast<const uint2 *>(tree_v + off);
                }
            }
            if (lane == 0) s_valid[wid] = valid;
            if (valid) {
                *reinterpret_cast<uint2 *>(&s_k[wid][lane * 4]) = *kp_u2;
                *reinterpret_cast<uint2 *>(&s_v[wid][lane * 4]) = *vp_u2;
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_n; t++) {
            if (!s_valid[t]) continue;
            uint2 kr = *reinterpret_cast<const uint2 *>(&s_k[t][lane * 4]);
            const __nv_bfloat162 *k2 = reinterpret_cast<const __nv_bfloat162 *>(&kr);
            float2 ka = __bfloat1622float2(k2[0]);
            float2 kb = __bfloat1622float2(k2[1]);
            float dot = q0 * ka.x + q1 * ka.y + q2f * kb.x + q3 * kb.y;
            dot = e3_warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);

            float new_max = fmaxf(m_max, dot);
            float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
            float exp_cur = __expf(dot - new_max);

            uint2 vr = *reinterpret_cast<const uint2 *>(&s_v[t][lane * 4]);
            const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vr);
            float2 va = __bfloat1622float2(v2[0]);
            float2 vb = __bfloat1622float2(v2[1]);
            o0 = fmaf(o0, exp_old, exp_cur * va.x);
            o1 = fmaf(o1, exp_old, exp_cur * va.y);
            o2 = fmaf(o2, exp_old, exp_cur * vb.x);
            o3 = fmaf(o3, exp_old, exp_cur * vb.y);
            l_sum = fmaf(l_sum, exp_old, exp_cur);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (eff_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
        uint2 u2 = make_uint2(*reinterpret_cast<const uint32_t *>(&b0),
                              *reinterpret_cast<const uint32_t *>(&b1));
        *reinterpret_cast<uint2 *>(direct_out + ((size_t)f * 16 + qh) * 128 + lane * 4) = u2;
        return;
    }

    *reinterpret_cast<float4 *>(scratch_o + out_idx * 128 + lane * 4) = make_float4(o0, o1, o2, o3);
    if (lane == 0) {
        scratch_lse[out_idx * 2 + 0] = m_max;
        scratch_lse[out_idx * 2 + 1] = l_sum;
    }
}

__global__ void __launch_bounds__(128) k_e3_tree_attn_combine(
    const float *__restrict__ so,
    const float *__restrict__ slse,
    const E3StepIn *__restrict__ in,
    __nv_bfloat16 *__restrict__ out,
    int num_splits
) {
    e3_pdl_launch_dependents();
    e3_pdl_wait();
    int qh = blockIdx.x;
    int f = blockIdx.y;
    int ctx_len = in->ctx_len;
    int tree_cnt = in->tree_kv_cnt;
    int ctx_start = (ctx_len + tree_cnt > EAGLE3_SW_SLOTS) ? (ctx_len + tree_cnt - EAGLE3_SW_SLOTS) : 0;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    int total_kv = (ctx_len - ctx_start) + tree_cnt;
    int eff_splits = e3_attn_eff_splits(total_kv, num_splits);
    if (eff_splits == 1) return;

    int d = threadIdx.x;
    size_t base = ((size_t)f * 16 + qh) * num_splits;
    float gmax = -1e30f;
    for (int s = 0; s < eff_splits; s++) {
        if (slse[(base + s) * 2 + 1] > 0.0f && slse[(base + s) * 2 + 0] > gmax)
            gmax = slse[(base + s) * 2 + 0];
    }
    float gsum = 0.0f, acc = 0.0f;
    for (int s = 0; s < eff_splits; s++) {
        float ss = slse[(base + s) * 2 + 1];
        if (ss <= 0.0f) continue;
        float w = __expf(slse[(base + s) * 2 + 0] - gmax);
        gsum += ss * w;
        acc += so[(base + s) * 128 + d] * w;
    }
    out[((size_t)f * 16 + qh) * 128 + d] = __float2bfloat16(gsum > 0.0f ? acc / gsum : 0.0f);
}

/* Single-pass residual add + RMSNorm (optionally also saves updated `res` into `d_tree_h[dst_slot[f]]`!) */
__global__ void __launch_bounds__(512) k_e3_res_rmsnorm(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ res,
    const float *__restrict__ w,
    __nv_bfloat16 *__restrict__ y,
    const E3StepIn *__restrict__ save_in,   /* non-NULL on final_norm to save h_out into tree_h */
    __nv_bfloat16 *__restrict__ tree_h_dst, /* [EAGLE3_MAX_TREE_KV, 8192] */
    float eps
) {
    __shared__ float smem[32];
    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int f = blockIdx.x;
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)f * 8192);
    __nv_bfloat162 *r2 = reinterpret_cast<__nv_bfloat162 *>(res + (size_t)f * 8192);
    __nv_bfloat162 *y2 = reinterpret_cast<__nv_bfloat162 *>(y + (size_t)f * 8192);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);
    __nv_bfloat162 *th2 = (save_in && tree_h_dst)
        ? reinterpret_cast<__nv_bfloat162 *>(tree_h_dst + (size_t)save_in->dst_slot[f] * 8192)
        : nullptr;

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 xv = __bfloat1622float2(x2[i]);
        float2 rv = __bfloat1622float2(r2[i]);
        xv.x += rv.x;
        xv.y += rv.y;
        __nv_bfloat162 rb = __float22bfloat162_rn(xv);
        r2[i] = rb;
        if (th2) th2[i] = rb;
        float2 rf = __bfloat1622float2(rb);
        reg[iter] = rf;
        sq += rf.x * rf.x + rf.y * rf.y;
    }
    float tot = e3_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        y2[i] = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
    }
}

__global__ void __launch_bounds__(256) k_e3_swiglu_bf16(
    const __nv_bfloat16 *__restrict__ gu,
    __nv_bfloat16 *__restrict__ act,
    int inter
) {
    e3_pdl_launch_dependents();
    e3_pdl_wait();
    int f = blockIdx.y;
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int inter2 = inter >> 1;
    if (i2 >= inter2) return;
    const __nv_bfloat162 *g2 = reinterpret_cast<const __nv_bfloat162 *>(gu + (size_t)f * (2 * inter));
    const __nv_bfloat162 *u2 = reinterpret_cast<const __nv_bfloat162 *>(gu + (size_t)f * (2 * inter) + inter);
    __nv_bfloat162 *a2 = reinterpret_cast<__nv_bfloat162 *>(act + (size_t)f * inter);
    float2 gv = __bfloat1622float2(g2[i2]);
    float2 uv = __bfloat1622float2(u2[i2]);
    float sx = gv.x / (1.0f + __expf(-gv.x));
    float sy = gv.y / (1.0f + __expf(-gv.y));
    a2[i2] = __float22bfloat162_rn(make_float2(sx * uv.x, sy * uv.y));
}

/* ==================== L2-Resident 8,192-Vocab Local Top-4 + Exact Online LSE ==================== */

static __device__ __forceinline__ bool e3_top4_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

static __device__ __forceinline__ void e3_top4_insert(
    float tv[4], int32_t ti[4], float v, int32_t id
) {
    if (id < 0) return;
    if (!e3_top4_better(v, id, tv[3], ti[3])) return;
    if (e3_top4_better(v, id, tv[2], ti[2])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        if (e3_top4_better(v, id, tv[1], ti[1])) {
            tv[2] = tv[1]; ti[2] = ti[1];
            if (e3_top4_better(v, id, tv[0], ti[0])) {
                tv[1] = tv[0]; ti[1] = ti[0];
                tv[0] = v;     ti[0] = id;
            } else {
                tv[1] = v;     ti[1] = id;
            }
        } else {
            tv[2] = v;         ti[2] = id;
        }
    } else {
        tv[3] = v;             ti[3] = id;
    }
}

/*
 * Single-launch L2-hot scan of [F, 8192] F32 local draft logits -> exact Top-4 (mapped via `d2t`
 * directly to full Ergo 262K vocab IDs!) + exact online `(max_v, sum_exp)`.
 * Grid: (F), Block: 256 (8 warps, 32 logits/thread = 8 `float4` loads -> ~5 us!).
 */
__global__ void __launch_bounds__(256) k_e3_local_top4_lse(
    const float *__restrict__ logits_loc, /* [F, local_vocab] F32 */
    const int32_t *__restrict__ d2t,      /* [4 * local_vocab] int32 */
    int local_vocab,                      /* 8192 (32K), 12288 (49K), or 16384 (65K) */
    int draft_vocab_start,                /* rank * local_vocab */
    E3Top4Shard *__restrict__ out_loc     /* [F] */
) {
    __shared__ float s_v[256][4];
    __shared__ int32_t s_i[256][4];
    __shared__ float s_m[256];
    __shared__ float s_s[256];

    e3_pdl_launch_dependents();
    e3_pdl_wait();

    int f = blockIdx.x;
    int tid = threadIdx.x;
    const float4 *row4 = reinterpret_cast<const float4 *>(logits_loc + (size_t)f * local_vocab);
    int n4 = local_vocab >> 2;

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    float lse_max = -1e30f;
    float lse_sum = 0.0f;

    #pragma unroll 4
    for (int i = tid; i < n4; i += 256) {
        float4 v4 = row4[i];
        const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = vals[j];
            int32_t col = i * 4 + j;
            e3_top4_insert(tv, ti, v, col);
            if (lse_sum == 0.0f) {
                lse_max = v;
                lse_sum = 1.0f;
            } else if (v > lse_max) {
                lse_sum = lse_sum * __expf(lse_max - v) + 1.0f;
                lse_max = v;
            } else {
                lse_sum += __expf(v - lse_max);
            }
        }
    }

    s_v[tid][0] = tv[0]; s_v[tid][1] = tv[1]; s_v[tid][2] = tv[2]; s_v[tid][3] = tv[3];
    s_i[tid][0] = ti[0]; s_i[tid][1] = ti[1]; s_i[tid][2] = ti[2]; s_i[tid][3] = ti[3];
    s_m[tid] = lse_max;
    s_s[tid] = lse_sum;
    __syncthreads();

    /* 2-stage parallel reduction: 256 -> 32 -> 1 (zero thread divergence!) */
    if (tid < 32) {
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        float bmax = -1e30f;
        for (int k = tid; k < 256; k += 32) {
            if (s_s[k] > 0.0f && s_m[k] > bmax) bmax = s_m[k];
            e3_top4_insert(bv, bi, s_v[k][0], s_i[k][0]);
            e3_top4_insert(bv, bi, s_v[k][1], s_i[k][1]);
            e3_top4_insert(bv, bi, s_v[k][2], s_i[k][2]);
            e3_top4_insert(bv, bi, s_v[k][3], s_i[k][3]);
        }
        float bsum = 0.0f;
        for (int k = tid; k < 256; k += 32) {
            if (s_s[k] > 0.0f) bsum += s_s[k] * __expf(s_m[k] - bmax);
        }
        s_v[tid][0] = bv[0]; s_v[tid][1] = bv[1]; s_v[tid][2] = bv[2]; s_v[tid][3] = bv[3];
        s_i[tid][0] = bi[0]; s_i[tid][1] = bi[1]; s_i[tid][2] = bi[2]; s_i[tid][3] = bi[3];
        s_m[tid] = bmax;
        s_s[tid] = bsum;
    }
    __syncthreads();

    if (tid == 0) {
        float fv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t fi[4] = {-1, -1, -1, -1};
        float fmax = -1e30f;
        for (int k = 0; k < 32; ++k) {
            if (s_s[k] > 0.0f && s_m[k] > fmax) fmax = s_m[k];
            e3_top4_insert(fv, fi, s_v[k][0], s_i[k][0]);
            e3_top4_insert(fv, fi, s_v[k][1], s_i[k][1]);
            e3_top4_insert(fv, fi, s_v[k][2], s_i[k][2]);
            e3_top4_insert(fv, fi, s_v[k][3], s_i[k][3]);
        }
        float fsum = 0.0f;
        for (int k = 0; k < 32; ++k) {
            if (s_s[k] > 0.0f) fsum += s_s[k] * __expf(s_m[k] - fmax);
        }
        E3Top4Shard res;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            res.val[k] = fv[k];
            int32_t col = fi[k];
            res.id[k] = (col >= 0 && col < local_vocab) ? d2t[draft_vocab_start + col] : -1;
        }
        res.max_v = fmax;
        res.sum_exp = fsum;
        res.pad0 = 0.0f;
        res.pad1 = 0.0f;
        out_loc[f] = res;
    }
}

/* ==================== FP4 Layout Helpers ==================== */

static size_t e3_fp4_align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static void e3_fp4_pick_tile(int N, int K, int &wn, int &wk, int &mt) {
    (void)K;
    mt = 1;
    if (N >= 8192) {
        wn = 2; wk = 4; mt = 2; /* rows_cta=32, 256 CTAs (perfect for 48 GB10 SMs) */
    } else if (N >= 2048) {
        wn = 2; wk = 4; mt = 1; /* rows_cta=16, 128-160 CTAs */
    } else {
        wn = 1; wk = 8; mt = 1; /* rows_cta=8, 64 CTAs (ctx_kv N=512) */
    }
}

static size_t e3_fp4_mat_bytes(int N, int K) {
    size_t tiles = (size_t)(N >> 3) * (size_t)(K >> 7);
    return e3_fp4_align256(tiles * 512ULL) + e3_fp4_align256(tiles * 64ULL);
}

static void e3_fp4_bind_slab(
    E3Fp4Mat &mat, uint8_t *slab, size_t &off, const float *rscale, float norm_div, int N, int K
) {
    size_t tiles = (size_t)(N >> 3) * (size_t)(K >> 7);
    size_t wb = e3_fp4_align256(tiles * 512ULL);
    size_t sb = e3_fp4_align256(tiles * 64ULL);
    mat.w = slab + off; off += wb;
    mat.s = reinterpret_cast<uint16_t *>(slab + off); off += sb;
    mat.rscale = rscale;
    mat.norm_div = norm_div;
    mat.N = N;
    mat.K = K;
    e3_fp4_pick_tile(N, K, mat.wn, mat.wk, mat.mt);
}

static void e3_quant_fp8_to_fp4(const __nv_fp8_e4m3 *src, const E3Fp4Mat &mat) {
    dim3 grid(mat.K >> 7, ((mat.N >> 3) + 7) / 8);
    k_e3_quant_to_fp4_mma<false><<<grid, 256>>>(src, mat.w, mat.s, mat.N, mat.K);
}

/* ==================== Init & Destroy ==================== */

static bool e3_read_all(int fd, void *buf, size_t nbytes, off_t offset) {
    uint8_t *p = reinterpret_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, offset + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

int eagle3_init(
    const char *pack_path,
    int rank,
    ergo_rdma_t *rdma,
    dspark_fp8_gemv_fn_t fn_fp8_gemv,
    const __nv_bfloat16 *shared_tok_embeddings,
    const int8_t *shared_lm_head_int8,
    const float *shared_lm_head_scale,
    Eagle3Engine **out_e3,
    char *err_buf,
    size_t err_cap
) {
    if (!pack_path || !out_e3) {
        set_e3_err(err_buf, err_cap, "eagle3_init: invalid arguments");
        return -1;
    }

    int fd = open(pack_path, O_RDONLY);
    if (fd < 0) {
        set_e3_err(err_buf, err_cap, "eagle3_init: failed to open %s: %s", pack_path, strerror(errno));
        return -1;
    }

    ErgoPackHeader hdr{};
    if (!e3_read_all(fd, &hdr, sizeof(hdr), 0)) {
        close(fd);
        set_e3_err(err_buf, err_cap, "eagle3_init: failed to read header from %s", pack_path);
        return -1;
    }
    if (hdr.magic != ERGO_PACK_MAGIC || hdr.version != ERGO_PACK_VERSION || hdr.hidden_size != 8192) {
        close(fd);
        set_e3_err(err_buf, err_cap, "eagle3_init: bad pack header in %s", pack_path);
        return -1;
    }

    std::vector<ErgoTensorDesc> descs(hdr.num_tensors);
    if (!e3_read_all(fd, descs.data(), hdr.num_tensors * sizeof(ErgoTensorDesc), (off_t)sizeof(hdr))) {
        close(fd);
        set_e3_err(err_buf, err_cap, "eagle3_init: failed to read tensor descriptors");
        return -1;
    }

    size_t slab_bytes = (size_t)(hdr.total_bytes - hdr.data_offset);
    uint8_t *h_slab = reinterpret_cast<uint8_t *>(malloc(slab_bytes));
    if (!h_slab) {
        close(fd);
        set_e3_err(err_buf, err_cap, "eagle3_init: host malloc(%zu) failed", slab_bytes);
        return -1;
    }
    if (!e3_read_all(fd, h_slab, slab_bytes, (off_t)hdr.data_offset)) {
        free(h_slab);
        close(fd);
        set_e3_err(err_buf, err_cap, "eagle3_init: failed to read weight slab (%zu B)", slab_bytes);
        return -1;
    }
    close(fd);

    Eagle3Engine *e3 = new Eagle3Engine();
    memset(e3, 0, sizeof(*e3));
    e3->rank = rank;
    e3->world_size = rdma ? 4 : 1;
    e3->local_vocab = (hdr.vocab_local >= 256 && (hdr.vocab_local % 32) == 0 && hdr.vocab_local <= 65536)
        ? (int)hdr.vocab_local : EAGLE3_LOCAL_VOCAB;
    e3->rdma = rdma;
    e3->fn_fp8_gemv = fn_fp8_gemv;
    e3->tok_embeddings = shared_tok_embeddings;

    const char *env_lfp4 = getenv("ERGO_EAGLE3_LAYERS_FP4");
    e3->layers_fp4 = (env_lfp4 && atoi(env_lfp4) == 1) ? 1 : 0;
    const char *env_pdl = getenv("ERGO_EAGLE3_PDL");
    e3->use_pdl = (env_pdl && atoi(env_pdl) == 0) ? 0 : 1;
    const char *env_gr = getenv("ERGO_EAGLE3_GRAPHS");
    e3->use_graphs = (env_gr && atoi(env_gr) == 0) ? 0 : 1;
    e3->use_ingest_graphs = e3->use_graphs;
    const char *env_g = getenv("ERGO_TREE_PROB_GAMMA");
    e3->tree_prob_gamma = (env_g && atof(env_g) > 0.0) ? (float)atof(env_g) : 1.15f;

    /* Precompute NeoX RoPE inv_freq constant table (theta = 1e6, head_dim = 128) */
    float h_inv_freq[64];
    for (int d = 0; d < 64; ++d) {
        h_inv_freq[d] = 1.0f / powf(1000000.0f, (float)(2 * d) / 128.0f);
    }
    cudaMemcpyToSymbol(c_e3_rope_inv_freq, h_inv_freq, sizeof(h_inv_freq));

    if (cudaMalloc(&e3->slab_dev, slab_bytes) != cudaSuccess) {
        free(h_slab);
        delete e3;
        set_e3_err(err_buf, err_cap, "eagle3_init: cudaMalloc slab (%zu B) failed", slab_bytes);
        return -1;
    }
    e3->slab_bytes = slab_bytes;
    cudaMemcpy(e3->slab_dev, h_slab, slab_bytes, cudaMemcpyHostToDevice);
    free(h_slab);

    std::unordered_map<std::string, const ErgoTensorDesc *> tmap;
    for (const auto &d : descs) {
        tmap[std::string(d.name)] = &d;
    }
    auto find_ptr = [&](const char *name) -> const void * {
        auto it = tmap.find(name);
        if (it == tmap.end()) return nullptr;
        return e3->slab_dev + it->second->offset;
    };

    e3->d_d2t       = reinterpret_cast<const int32_t *>(find_ptr("d2t"));
    e3->hidden_norm = reinterpret_cast<const float *>(find_ptr("hidden_norm"));
    e3->emb_norm    = reinterpret_cast<const float *>(find_ptr("emb_norm"));
    e3->state_norm  = reinterpret_cast<const float *>(find_ptr("state_norm"));
    e3->in_norm     = reinterpret_cast<const float *>(find_ptr("L0.in_norm"));
    e3->post_norm   = reinterpret_cast<const float *>(find_ptr("L0.post_norm"));
    e3->q_norm      = reinterpret_cast<const float *>(find_ptr("L0.q_norm"));
    e3->k_norm      = reinterpret_cast<const float *>(find_ptr("L0.k_norm"));
    e3->final_norm  = reinterpret_cast<const float *>(find_ptr("final_norm"));

    e3->fc_fp8        = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("fc.fp8"));
    e3->fc_scale      = reinterpret_cast<const float *>(find_ptr("fc.scale"));
    e3->ctx_kv_fp8    = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("L0.ctx_kv.fp8"));
    e3->ctx_kv_scale  = reinterpret_cast<const float *>(find_ptr("L0.ctx_kv.scale"));
    e3->ar_fc_fp8     = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("ar_fc.fp8"));
    e3->ar_fc_scale   = reinterpret_cast<const float *>(find_ptr("ar_fc.scale"));
    e3->qkv_fp8       = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("L0.qkv.fp8"));
    e3->qkv_scale     = reinterpret_cast<const float *>(find_ptr("L0.qkv.scale"));
    e3->o_fp8         = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("L0.o.fp8"));
    e3->o_scale       = reinterpret_cast<const float *>(find_ptr("L0.o.scale"));
    e3->gate_up_fp8   = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("L0.gate_up.fp8"));
    e3->gate_up_scale = reinterpret_cast<const float *>(find_ptr("L0.gate_up.scale"));
    e3->down_fp8      = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("L0.down.fp8"));
    e3->down_scale    = reinterpret_cast<const float *>(find_ptr("L0.down.scale"));

    if (!e3->d_d2t || !e3->hidden_norm || !e3->emb_norm || !e3->state_norm ||
        !e3->in_norm || !e3->post_norm || !e3->q_norm || !e3->k_norm || !e3->final_norm ||
        !e3->fc_fp8 || !e3->fc_scale || !e3->ctx_kv_fp8 || !e3->ctx_kv_scale ||
        !e3->ar_fc_fp8 || !e3->ar_fc_scale || !e3->qkv_fp8 || !e3->qkv_scale ||
        !e3->o_fp8 || !e3->o_scale || !e3->gate_up_fp8 || !e3->gate_up_scale ||
        !e3->down_fp8 || !e3->down_scale) {
        eagle3_destroy(e3);
        set_e3_err(err_buf, err_cap, "eagle3_init: missing required tensor(s) in %s", pack_path);
        return -1;
    }

    /* Inspect `d2t` draft head format (local_vocab = 8192 / 12288 / 16384 rows/rank!) */
    const auto *lm_fp4_q  = reinterpret_cast<const uint8_t *>(find_ptr("lm_head_d2t.fp4_q"));
    const auto *lm_fp4_s  = reinterpret_cast<const uint16_t *>(find_ptr("lm_head_d2t.fp4_s"));
    const auto *lm_rscale = reinterpret_cast<const float *>(find_ptr("lm_head_d2t.rscale"));
    const auto *lm_fp8    = reinterpret_cast<const __nv_fp8_e4m3 *>(find_ptr("lm_head_d2t.fp8"));
    const auto *lm_scale  = reinterpret_cast<const float *>(find_ptr("lm_head_d2t.scale"));
    const int lv = e3->local_vocab;

    const char *env_lm_fp4 = getenv("ERGO_EAGLE3_LM_FP4");
    const bool force_lm_fp4 = (env_lm_fp4 && atoi(env_lm_fp4) == 1);
    const bool use_lm_fp8 = (!force_lm_fp4 && lm_fp8 && lm_scale);
    e3->lm_head_fp8_mode = use_lm_fp8 ? 1 : 0;
    e3->lm_head_d2t_fp8 = lm_fp8;
    e3->lm_head_d2t_scale = lm_scale;

    if (!use_lm_fp8 && !(lm_fp4_q && lm_fp4_s && lm_rscale) && !(lm_fp8 && lm_scale) &&
        !(shared_lm_head_int8 && shared_lm_head_scale)) {
        eagle3_destroy(e3);
        set_e3_err(err_buf, err_cap, "eagle3_init: lm_head_d2t missing from pack and no fallback lm_head");
        return -1;
    }

    /* Allocate Blackwell FP4 E2M1 G32 MMA slab ONLY for matrices running in FP4!
     * Default: exact FP8 for all 7 layer projections (avoids 10.1% FP4 noise swamping the
     * 3.4-9.2% learned EAGLE-3 delta on Ergo-dspark weights!) + direct FP4 G32 for lm_head_d2t. */
    size_t fp4_need = 0;
    if (e3->layers_fp4) {
        fp4_need += e3_fp4_mat_bytes(2048, 40960); /* fc */
        fp4_need += e3_fp4_mat_bytes(512,   8192); /* ctx_kv */
        fp4_need += e3_fp4_mat_bytes(2048, 16384); /* ar_fc */
        fp4_need += e3_fp4_mat_bytes(2560,  8192); /* qkv */
        fp4_need += e3_fp4_mat_bytes(8192,  2048); /* o */
        fp4_need += e3_fp4_mat_bytes(8192,  8192); /* gate_up */
        fp4_need += e3_fp4_mat_bytes(8192,  4096); /* down */
    }
    if (!use_lm_fp8) {
        fp4_need += e3_fp4_mat_bytes(lv, 8192);    /* lm_head_d2t (8192/12288/16384 rows) */
    }

    if (fp4_need > 0) {
        if (cudaMalloc(&e3->fp4_slab, fp4_need) != cudaSuccess) {
            eagle3_destroy(e3);
            set_e3_err(err_buf, err_cap, "eagle3_init: cudaMalloc fp4_slab (%zu B) failed", fp4_need);
            return -1;
        }
        e3->fp4_bytes = fp4_need;
    }

    size_t off = 0;
    if (e3->layers_fp4) {
        e3_fp4_bind_slab(e3->fc_fp4,      e3->fp4_slab, off, e3->fc_scale,      448.0f, 2048, 40960);
        e3_fp4_bind_slab(e3->ctx_kv_fp4,  e3->fp4_slab, off, e3->ctx_kv_scale,  448.0f,  512,  8192);
        e3_fp4_bind_slab(e3->ar_fc_fp4,   e3->fp4_slab, off, e3->ar_fc_scale,   448.0f, 2048, 16384);
        e3_fp4_bind_slab(e3->qkv_fp4,     e3->fp4_slab, off, e3->qkv_scale,     448.0f, 2560,  8192);
        e3_fp4_bind_slab(e3->o_fp4,       e3->fp4_slab, off, e3->o_scale,       448.0f, 8192,  2048);
        e3_fp4_bind_slab(e3->gate_up_fp4, e3->fp4_slab, off, e3->gate_up_scale, 448.0f, 8192,  8192);
        e3_fp4_bind_slab(e3->down_fp4,    e3->fp4_slab, off, e3->down_scale,    448.0f, 8192,  4096);

        e3_quant_fp8_to_fp4(e3->fc_fp8,      e3->fc_fp4);
        e3_quant_fp8_to_fp4(e3->ctx_kv_fp8,  e3->ctx_kv_fp4);
        e3_quant_fp8_to_fp4(e3->ar_fc_fp8,   e3->ar_fc_fp4);
        e3_quant_fp8_to_fp4(e3->qkv_fp8,     e3->qkv_fp4);
        e3_quant_fp8_to_fp4(e3->o_fp8,       e3->o_fp4);
        e3_quant_fp8_to_fp4(e3->gate_up_fp8, e3->gate_up_fp4);
        e3_quant_fp8_to_fp4(e3->down_fp8,    e3->down_fp4);
    }

    if (!use_lm_fp8) {
        if (lm_fp4_q && lm_fp4_s && lm_rscale) {
            e3_fp4_bind_slab(e3->lm_head_d2t_fp4, e3->fp4_slab, off, lm_rscale, 1.0f, lv, 8192);
            dim3 grid(8192 >> 7, ((lv >> 3) + 7) / 8);
            k_e3_swizzle_fp4_rowmajor_to_mma<<<grid, 256>>>(
                lm_fp4_q, lm_fp4_s, e3->lm_head_d2t_fp4.w, e3->lm_head_d2t_fp4.s, lv, 8192);
        } else if (lm_fp8 && lm_scale) {
            e3_fp4_bind_slab(e3->lm_head_d2t_fp4, e3->fp4_slab, off, lm_scale, 448.0f, lv, 8192);
            e3_quant_fp8_to_fp4(lm_fp8, e3->lm_head_d2t_fp4);
        } else {
            /* Fallback: quantize first `local_vocab` rows of target's local INT8 shard */
            e3_fp4_bind_slab(e3->lm_head_d2t_fp4, e3->fp4_slab, off, shared_lm_head_scale, 128.0f, lv, 8192);
            dim3 grid(8192 >> 7, ((lv >> 3) + 7) / 8);
            k_e3_quant_to_fp4_mma<true><<<grid, 256>>>(
                shared_lm_head_int8, e3->lm_head_d2t_fp4.w, e3->lm_head_d2t_fp4.s, lv, 8192);
        }
    }

    if (rank == 0) {
        fprintf(stderr,
                "[eagle3] init OK: layers=%s lm_head=%s local_vocab=%d (draft_vocab=%d) fp4_slab=%.1f MiB pdl=%d graphs=%d\n",
                e3->layers_fp4 ? "FP4_G32" : "FP8_EXACT",
                use_lm_fp8 ? "FP8_EXACT" : "FP4_G32",
                lv, lv * 4, (double)e3->fp4_bytes / (1024.0 * 1024.0), e3->use_pdl, e3->use_graphs);
        fflush(stderr);
    }

    /* 1-Layer BF16 sliding-window KV cache: 2 * [32768, 2, 128] * 2B = 32 MiB */
    size_t kv_half = (size_t)EAGLE3_SW_SLOTS * 2 * 128 * sizeof(__nv_bfloat16);
    if (cudaMalloc(&e3->kv_slab, 2 * kv_half) != cudaSuccess) {
        eagle3_destroy(e3);
        set_e3_err(err_buf, err_cap, "eagle3_init: cudaMalloc kv_slab failed");
        return -1;
    }
    e3->k_cache = reinterpret_cast<__nv_bfloat16 *>(e3->kv_slab);
    e3->v_cache = reinterpret_cast<__nv_bfloat16 *>(reinterpret_cast<uint8_t *>(e3->kv_slab) + kv_half);

    /* Allocate scratch + pinned host I/O buffers */
    cudaMalloc(&e3->d_last_ctx_h, 8192 * sizeof(__nv_bfloat16));
    cudaMemset(e3->d_last_ctx_h, 0, 8192 * sizeof(__nv_bfloat16));

    cudaMalloc(&e3->d_fc_local,   64 * 2048 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_fc_ag,      4 * 64 * 2048 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_ctx_norm,   64 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_ctx_kv_out, 64 * 512 * sizeof(__nv_bfloat16));
    cudaHostAlloc(&e3->h_ingest_pos, sizeof(int32_t), cudaHostAllocDefault);
    cudaMalloc(&e3->d_ingest_pos, sizeof(int32_t));

    cudaMalloc(&e3->d_tree_k, (size_t)EAGLE3_MAX_TREE_KV * 2 * 128 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_tree_v, (size_t)EAGLE3_MAX_TREE_KV * 2 * 128 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_tree_h, (size_t)EAGLE3_MAX_TREE_KV * 8192 * sizeof(__nv_bfloat16));

    cudaHostAlloc(&e3->h_step_in, sizeof(E3StepIn), cudaHostAllocDefault);
    cudaMalloc(&e3->d_step_in, sizeof(E3StepIn));
    cudaMalloc(&e3->d_emb_loc,  4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_emb_full, 4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_ar_in,    4 * 16384 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_ar_loc,   4 * 2048 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_ar_ag,    4 * 4 * 2048 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_residual, 4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_normed,   4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_qkv,      4 * 2560 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_q,        4 * 16 * 128 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_attn_out, 4 * 2048 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_o_loc,    4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_o_full,   4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_gu,       4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_act,      4 * 4096 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_dn_loc,   4 * 8192 * sizeof(__nv_bfloat16));
    cudaMalloc(&e3->d_dn_full,  4 * 8192 * sizeof(__nv_bfloat16));

    cudaMalloc(&e3->d_attn_so,   4 * 16 * 8 * 128 * sizeof(float));
    cudaMalloc(&e3->d_attn_slse, 4 * 16 * 8 * 2 * sizeof(float));
    cudaMalloc(&e3->d_logits_8k, (size_t)4 * e3->local_vocab * sizeof(float));

    cudaMalloc(&e3->d_top4_loc, 4 * sizeof(E3Top4Shard));
    cudaMalloc(&e3->d_top4_all, 4 * 4 * sizeof(E3Top4Shard));
    cudaHostAlloc(&e3->h_top4_all, 4 * 4 * sizeof(E3Top4Shard), cudaHostAllocDefault);

    cudaDeviceSynchronize();
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        eagle3_destroy(e3);
        set_e3_err(err_buf, err_cap, "eagle3_init: CUDA error after init: %s", cudaGetErrorString(ce));
        return -1;
    }

    *out_e3 = e3;
    return 0;
}

void eagle3_destroy(Eagle3Engine *e3) {
    if (!e3) return;
    for (int f = 1; f <= EAGLE3_MAX_FRONTIER; ++f) {
        if (e3->graphs_step[f]) cudaGraphExecDestroy(e3->graphs_step[f]);
    }
    for (int c = 1; c <= 8; ++c) {
        if (e3->ingest_graphs[c]) cudaGraphExecDestroy(e3->ingest_graphs[c]);
    }
    cudaFree(e3->slab_dev);
    cudaFree(e3->fp4_slab);
    cudaFree(e3->d_lm_rscale_owned);
    cudaFree(e3->kv_slab);
    cudaFree(e3->d_last_ctx_h);
    cudaFree(e3->d_fc_local);
    cudaFree(e3->d_fc_ag);
    cudaFree(e3->d_ctx_norm);
    cudaFree(e3->d_ctx_kv_out);
    if (e3->h_ingest_pos) cudaFreeHost(e3->h_ingest_pos);
    cudaFree(e3->d_ingest_pos);
    cudaFree(e3->d_tree_k);
    cudaFree(e3->d_tree_v);
    cudaFree(e3->d_tree_h);
    if (e3->h_step_in) cudaFreeHost(e3->h_step_in);
    cudaFree(e3->d_step_in);
    cudaFree(e3->d_emb_loc);
    cudaFree(e3->d_emb_full);
    cudaFree(e3->d_ar_in);
    cudaFree(e3->d_ar_loc);
    cudaFree(e3->d_ar_ag);
    cudaFree(e3->d_residual);
    cudaFree(e3->d_normed);
    cudaFree(e3->d_qkv);
    cudaFree(e3->d_q);
    cudaFree(e3->d_attn_out);
    cudaFree(e3->d_o_loc);
    cudaFree(e3->d_o_full);
    cudaFree(e3->d_gu);
    cudaFree(e3->d_act);
    cudaFree(e3->d_dn_loc);
    cudaFree(e3->d_dn_full);
    cudaFree(e3->d_attn_so);
    cudaFree(e3->d_attn_slse);
    cudaFree(e3->d_logits_8k);
    cudaFree(e3->d_top4_loc);
    cudaFree(e3->d_top4_all);
    if (e3->h_top4_all) cudaFreeHost(e3->h_top4_all);
    delete e3;
}

/* ==================== Context Ingest (0.20..0.36 ms for 1..8 Tokens!) ==================== */

static inline void launch_e3_linear(
    Eagle3Engine *e3,
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    const E3Fp4Mat &w_fp4,
    __nv_bfloat16 *out,
    int M, int N, int K,
    cudaStream_t st
) {
    if (e3->layers_fp4 && w_fp4.w) {
        launch_e3_fp4_gemv<false>(x, w_fp4, out, M, e3->use_pdl, st);
    } else {
        ergo_fp8_gemv_fast_sm121_bf16(x, w_fp8, w_scale, out, M, N, K, st, nullptr, e3->use_pdl);
    }
}

static void emit_eagle3_ingest_chunk(
    Eagle3Engine *e3,
    const __nv_bfloat16 *src_aux,
    int c,
    int pos_offset,
    int save_last,
    cudaStream_t st
) {
    const int pdl = e3->use_pdl;
    /* 1. fc [c, 40960] -> [c, 2048] (exact FP8 by default -> ~0.34 ms; FP4 if ERGO_EAGLE3_LAYERS_FP4=1) */
    launch_e3_linear(e3, src_aux, e3->fc_fp8, e3->fc_scale, e3->fc_fp4, e3->d_fc_local, c, 2048, 40960, st);

    /* 2. TP4 AllGather [c, 2048] -> [4, c, 2048] (or local copy in single-rank test) */
    if (e3->rdma) {
        ergo_rdma_allgather_bytes(e3->rdma, e3->d_fc_local, e3->d_fc_ag, (size_t)c * 2048 * 2, st);
    } else {
        cudaMemcpyAsync(e3->d_fc_ag, e3->d_fc_local, (size_t)c * 2048 * 2, cudaMemcpyDeviceToDevice, st);
    }

    /* 3. Fused unshuffle + RMSNorm(hidden_norm) -> d_ctx_norm [c, 8192] + update d_last_ctx_h! */
    e3_launch_pdl(k_e3_unshuffle_rmsnorm_fc, dim3(c), dim3(512), 0, st, pdl,
                  e3->d_fc_ag, e3->hidden_norm, e3->d_ctx_norm, e3->d_last_ctx_h,
                  c, e3->world_size, save_last, 1e-12f);

    /* 4. Layer-0 Context KV projection [c, 8192] -> [c, 512] */
    launch_e3_linear(e3, e3->d_ctx_norm, e3->ctx_kv_fp8, e3->ctx_kv_scale, e3->ctx_kv_fp4, e3->d_ctx_kv_out, c, 512, 8192, st);

    /* 5. K-norm + NeoX RoPE + BF16 SW KV cache write */
    e3_launch_pdl(k_e3_ctx_kv_store, dim3(c, 2), dim3(64), 0, st, pdl,
                  e3->d_ctx_kv_out, e3->k_norm, e3->k_cache, e3->v_cache,
                  e3->d_ingest_pos, pos_offset, 1e-12f);
}

int eagle3_ingest_context(
    Eagle3Engine *e3,
    const __nv_bfloat16 *d_aux_5x8192,
    int num_ctx,
    int start_pos,
    cudaStream_t stream
) {
    if (!e3 || !d_aux_5x8192 || num_ctx <= 0) return 0;

    *e3->h_ingest_pos = start_pos;
    cudaMemcpyAsync(e3->d_ingest_pos, e3->h_ingest_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    /* Fast CUDA-Graph path for decode verify ingest (1..8 tokens at fixed aux pointer) */
    if (e3->use_ingest_graphs && num_ctx <= 8) {
        if (e3->ingest_graph_src != d_aux_5x8192) {
            for (int c = 1; c <= 8; ++c) {
                if (e3->ingest_graphs[c]) {
                    cudaGraphExecDestroy(e3->ingest_graphs[c]);
                    e3->ingest_graphs[c] = nullptr;
                }
            }
            e3->ingest_graph_src = d_aux_5x8192;
        }
        if (e3->ingest_graphs[num_ctx]) {
            cudaGraphLaunch(e3->ingest_graphs[num_ctx], stream);
            return 0;
        }
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            emit_eagle3_ingest_chunk(e3, d_aux_5x8192, num_ctx, 0, 1, stream);
            if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                cudaGraphInstantiate(&e3->ingest_graphs[num_ctx], g, cudaGraphInstantiateFlagUseNodePriority);
                cudaGraphDestroy(g);
            }
        }
        if (e3->ingest_graphs[num_ctx]) {
            cudaGraphLaunch(e3->ingest_graphs[num_ctx], stream);
            return 0;
        }
    }

    int done = 0;
    while (done < num_ctx) {
        int c = num_ctx - done;
        if (c > 64) c = 64;
        int is_last = (done + c == num_ctx) ? 1 : 0;
        emit_eagle3_ingest_chunk(e3, d_aux_5x8192 + (size_t)done * 40960, c, done, is_last, stream);
        done += c;
    }
    return 0;
}

/* ==================== Single-Depth 1-Layer Autoregressive Step (CUDA-Graph Captured!) ==================== */

static void emit_eagle3_ar_step(Eagle3Engine *e3, int F, cudaStream_t st) {
    const int pdl = e3->use_pdl;
    const int v_start = e3->rank * 65536;

    /* 1. Target shared embedding lookup [F, 8192] + TP4 AllReduce */
    e3_launch_pdl(k_e3_embed_tp4, dim3(F), dim3(256), 0, st, pdl,
                  e3->d_step_in, e3->tok_embeddings, e3->d_emb_loc, v_start, 65536, 8192);
    if (e3->rdma) {
        ergo_rdma_allreduce_bf16(e3->rdma, e3->d_emb_loc, e3->d_emb_full, (size_t)F * 8192, st);
    } else {
        cudaMemcpyAsync(e3->d_emb_full, e3->d_emb_loc, (size_t)F * 8192 * 2, cudaMemcpyDeviceToDevice, st);
    }

    /* 2. Fused [RMSNorm(emb, emb_norm), RMSNorm(h_prev, state_norm)] -> d_ar_in [F, 16384] */
    e3_launch_pdl(k_e3_ar_norm_concat, dim3(F, 2), dim3(512), 0, st, pdl,
                  e3->d_step_in, e3->d_emb_full, e3->d_last_ctx_h, e3->d_tree_h,
                  e3->emb_norm, e3->state_norm, e3->d_ar_in, 1e-12f);

    /* 3. ar_fc [F, 16384] -> [F, 2048] + AllGather + fused unshuffle/in_norm -> d_residual, d_normed */
    launch_e3_linear(e3, e3->d_ar_in, e3->ar_fc_fp8, e3->ar_fc_scale, e3->ar_fc_fp4, e3->d_ar_loc, F, 2048, 16384, st);
    if (e3->rdma) {
        ergo_rdma_allgather_bytes(e3->rdma, e3->d_ar_loc, e3->d_ar_ag, (size_t)F * 2048 * 2, st);
    } else {
        cudaMemcpyAsync(e3->d_ar_ag, e3->d_ar_loc, (size_t)F * 2048 * 2, cudaMemcpyDeviceToDevice, st);
    }
    e3_launch_pdl(k_e3_unshuffle_ar_in_norm, dim3(F), dim3(512), 0, st, pdl,
                  e3->d_ar_ag, e3->in_norm, e3->d_residual, e3->d_normed, F, e3->world_size, 1e-12f);

    /* 4. Layer-0 QKV + Q/K RMSNorm + NeoX RoPE + direct store into d_tree_k/v[dst_slot[f]] */
    launch_e3_linear(e3, e3->d_normed, e3->qkv_fp8, e3->qkv_scale, e3->qkv_fp4, e3->d_qkv, F, 2560, 8192, st);
    e3_launch_pdl(k_e3_qknorm_rope_store_tree, dim3(F, 20), dim3(64), 0, st, pdl,
                  e3->d_qkv, e3->q_norm, e3->k_norm, e3->d_step_in,
                  e3->d_q, e3->d_tree_k, e3->d_tree_v, 1e-12f);

    /* 5. Tree-masked GQA-8 adaptive split-KV BF16 Attention */
    constexpr int kSplits = 8;
    e3_launch_pdl(k_e3_tree_attn_split_gqa8_bf16, dim3(kSplits, 2, F), dim3(256), 0, st, pdl,
                  e3->d_q, e3->k_cache, e3->v_cache, e3->d_tree_k, e3->d_tree_v,
                  e3->d_step_in, kSplits, e3->d_attn_so, e3->d_attn_slse, e3->d_attn_out);
    e3_launch_pdl(k_e3_tree_attn_combine, dim3(16, F), dim3(128), 0, st, pdl,
                  e3->d_attn_so, e3->d_attn_slse, e3->d_step_in, e3->d_attn_out, kSplits);

    /* 6. Layer-0 O_proj + TP4 AllReduce + residual add + post_norm */
    launch_e3_linear(e3, e3->d_attn_out, e3->o_fp8, e3->o_scale, e3->o_fp4, e3->d_o_loc, F, 8192, 2048, st);
    if (e3->rdma) {
        ergo_rdma_allreduce_bf16(e3->rdma, e3->d_o_loc, e3->d_o_full, (size_t)F * 8192, st);
    } else {
        cudaMemcpyAsync(e3->d_o_full, e3->d_o_loc, (size_t)F * 8192 * 2, cudaMemcpyDeviceToDevice, st);
    }
    e3_launch_pdl(k_e3_res_rmsnorm, dim3(F), dim3(512), 0, st, pdl,
                  e3->d_o_full, e3->d_residual, e3->post_norm, e3->d_normed,
                  (const E3StepIn *)nullptr, (__nv_bfloat16 *)nullptr, 1e-12f);

    /* 7. Layer-0 SwiGLU MLP + TP4 AllReduce + residual add + save h_out -> d_tree_h + final_norm */
    launch_e3_linear(e3, e3->d_normed, e3->gate_up_fp8, e3->gate_up_scale, e3->gate_up_fp4, e3->d_gu, F, 8192, 8192, st);
    e3_launch_pdl(k_e3_swiglu_bf16, dim3((4096 / 2 + 255) / 256, F), dim3(256), 0, st, pdl,
                  e3->d_gu, e3->d_act, 4096);
    launch_e3_linear(e3, e3->d_act, e3->down_fp8, e3->down_scale, e3->down_fp4, e3->d_dn_loc, F, 8192, 4096, st);
    if (e3->rdma) {
        ergo_rdma_allreduce_bf16(e3->rdma, e3->d_dn_loc, e3->d_dn_full, (size_t)F * 8192, st);
    } else {
        cudaMemcpyAsync(e3->d_dn_full, e3->d_dn_loc, (size_t)F * 8192 * 2, cudaMemcpyDeviceToDevice, st);
    }
    e3_launch_pdl(k_e3_res_rmsnorm, dim3(F), dim3(512), 0, st, pdl,
                  e3->d_dn_full, e3->d_residual, e3->final_norm, e3->d_normed,
                  e3->d_step_in, e3->d_tree_h, 1e-12f);

    /* 8. Draft `d2t` Head (FP8 exact if present & ERGO_EAGLE3_LM_FP4!=1, else direct-packed FP4 G32) */
    if (e3->lm_head_fp8_mode && e3->lm_head_d2t_fp8 && e3->lm_head_d2t_scale) {
        ergo_fp8_gemv_fast_sm121_fp32(
            e3->d_normed, e3->lm_head_d2t_fp8, e3->lm_head_d2t_scale, e3->d_logits_8k,
            F, e3->local_vocab, 8192, st, nullptr, pdl);
    } else {
        launch_e3_fp4_gemv<true>(e3->d_normed, e3->lm_head_d2t_fp4, e3->d_logits_8k, F, pdl, st);
    }

    /* 9. L2-hot local Top-4 (mapped via d2t -> 262K IDs) + exact online LSE + 48*F byte RDMA AG */
    e3_launch_pdl(k_e3_local_top4_lse, dim3(F), dim3(256), 0, st, pdl,
                  e3->d_logits_8k, e3->d_d2t, e3->local_vocab, e3->rank * e3->local_vocab, e3->d_top4_loc);
    if (e3->rdma) {
        ergo_rdma_allgather_bytes(e3->rdma, e3->d_top4_loc, e3->d_top4_all, (size_t)F * sizeof(E3Top4Shard), st);
    } else {
        cudaMemcpyAsync(e3->d_top4_all, e3->d_top4_loc, (size_t)F * sizeof(E3Top4Shard), cudaMemcpyDeviceToDevice, st);
    }
}

static void launch_eagle3_ar_step(Eagle3Engine *e3, int F, cudaStream_t st) {
    cudaMemcpyAsync(e3->d_step_in, e3->h_step_in, sizeof(E3StepIn), cudaMemcpyHostToDevice, st);
    if (e3->use_graphs) {
        if (e3->graphs_step[F]) {
            cudaGraphLaunch(e3->graphs_step[F], st);
            return;
        }
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            emit_eagle3_ar_step(e3, F, st);
            if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) {
                cudaGraphInstantiate(&e3->graphs_step[F], g, cudaGraphInstantiateFlagUseNodePriority);
                cudaGraphDestroy(g);
            }
        }
        if (e3->graphs_step[F]) {
            cudaGraphLaunch(e3->graphs_step[F], st);
            return;
        }
    }
    emit_eagle3_ar_step(e3, F, st);
}

/* ==================== 6-Depth Autoregressive Spine-First M=8 Tree Proposer ==================== */

int eagle3_propose_tree(
    Eagle3Engine *e3,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,
    const int32_t *graft_toks,
    int num_graft,
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream
) {
    if (!e3 || !out_tree) return -1;
    double t0 = e3_now_ms();

    const bool adaptive = (target_nodes <= 0);
    int max_cap;
    if (adaptive) {
        max_cap = (target_nodes == 0) ? 8 : (-target_nodes);
        if (max_cap < 2) max_cap = 2;
        if (max_cap > 12) max_cap = 12;
    } else {
        max_cap = target_nodes;
        if (max_cap < 2) max_cap = 2;
        if (max_cap > DSPARK_MAX_TREE_NODES) max_cap = DSPARK_MAX_TREE_NODES;
    }
    if (!graft_toks || num_graft < 0) num_graft = 0;
    if (num_graft > 4) num_graft = 4;

    const int need = max_cap - 1;
    const int n_ranks = e3->world_size;
    const float frontier_min_p = adaptive ? 0.04f : 0.02f;

    struct E3PoolNode {
        int32_t tok;
        int32_t parent_pool_idx; /* -1 = root */
        int32_t depth;           /* 1..6 */
        int32_t parent_kv_slot;  /* tree_kv slot of parent (0 = root) */
        uint32_t parent_mask;    /* ancestor mask of parent in tree_kv */
        float   cum_p;
        float   cond_p;
    };
    struct E3Cand {
        int32_t tok;
        float   val;
        float   p_cond;
    };

    constexpr int kMaxPool = 256;
    E3PoolNode pool[kMaxPool];
    int pool_n = 0;

    /* Depth 0 frontier: single root node (anchor_tok at slot 0, parent = -1 -> d_last_ctx_h!) */
    int F = 1;
    int next_kv_slot = 1;
    int32_t frontier_pool_idx[EAGLE3_MAX_FRONTIER] = {-1, -1, -1, -1};
    float   frontier_p[EAGLE3_MAX_FRONTIER]        = {1.0f, 0.0f, 0.0f, 0.0f};
    int32_t frontier_kv_slot[EAGLE3_MAX_FRONTIER]  = {0, 0, 0, 0};
    uint32_t frontier_mask[EAGLE3_MAX_FRONTIER]    = {1u, 0u, 0u, 0u};

    memset(e3->h_step_in, 0, sizeof(E3StepIn));
    e3->h_step_in->tok[0] = anchor_tok;
    e3->h_step_in->parent_slot[0] = -1;
    e3->h_step_in->dst_slot[0] = 0;
    e3->h_step_in->anc_mask[0] = 1u;

    for (int d = 0; d < EAGLE3_MAX_DEPTH && F > 0; ++d) {
        e3->h_step_in->pos = anchor_pos + d;
        e3->h_step_in->ctx_len = anchor_pos;
        e3->h_step_in->tree_kv_cnt = next_kv_slot;

        launch_eagle3_ar_step(e3, F, stream);
        cudaMemcpyAsync(
            e3->h_top4_all, e3->d_top4_all, (size_t)(n_ranks * F) * sizeof(E3Top4Shard),
            cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        const int level_start = pool_n;
        for (int f = 0; f < F; ++f) {
            /* Exact global softmax across all ranks in fixed rank order 0..n_ranks-1 */
            float gmax = -1e30f;
            for (int r = 0; r < n_ranks; ++r) {
                const E3Top4Shard &sh = e3->h_top4_all[r * F + f];
                if (sh.sum_exp > 0.0f && sh.max_v > gmax) gmax = sh.max_v;
            }
            double gsum = 0.0;
            for (int r = 0; r < n_ranks; ++r) {
                const E3Top4Shard &sh = e3->h_top4_all[r * F + f];
                if (sh.sum_exp > 0.0f) {
                    gsum += (double)sh.sum_exp * exp((double)sh.max_v - (double)gmax);
                }
            }
            const double inv_gsum = (gsum > 0.0) ? (1.0 / gsum) : 0.0;

            E3Cand cands[16];
            int n_cands = 0;
            for (int r = 0; r < n_ranks; ++r) {
                const E3Top4Shard &sh = e3->h_top4_all[r * F + f];
                for (int k = 0; k < 4; ++k) {
                    int32_t id = sh.id[k];
                    float v = sh.val[k];
                    if (id < 0 || v <= -1e29f) continue;
                    double p = exp((double)v - (double)gmax) * inv_gsum;
                    if (p > 1.0) p = 1.0;
                    if (p < 0.0) p = 0.0;
                    cands[n_cands++] = {id, v, (float)p};
                }
            }
            std::sort(cands, cands + n_cands, [](const E3Cand &a, const E3Cand &b) {
                if (a.val != b.val) return a.val > b.val;
                return a.tok < b.tok;
            });

            int k_keep = (d == 0) ? ((need < 4) ? need : 4) : 4;
            if (k_keep > n_cands) k_keep = n_cands;
            for (int k = 0; k < k_keep && pool_n < kMaxPool; ++k) {
                float cp = (float)((double)frontier_p[f] * (double)cands[k].p_cond);
                pool[pool_n++] = {
                    cands[k].tok,
                    frontier_pool_idx[f],
                    d + 1,
                    frontier_kv_slot[f],
                    frontier_mask[f],
                    cp,
                    cands[k].p_cond
                };
            }
        }
        const int level_end = pool_n;
        if (d + 1 >= EAGLE3_MAX_DEPTH) break;

        /* OPT-Tree branch-and-bound threshold */
        float kth_best_p = -1.0f;
        if (pool_n >= need) {
            float probs[kMaxPool];
            for (int i = 0; i < pool_n; ++i) probs[i] = pool[i].cum_p;
            std::nth_element(probs, probs + (need - 1), probs + pool_n,
                             [](float a, float b) { return a > b; });
            kth_best_p = probs[need - 1];
        }

        int level_idx[kMaxPool];
        int n_level = level_end - level_start;
        for (int i = 0; i < n_level; ++i) level_idx[i] = level_start + i;
        std::sort(level_idx, level_idx + n_level, [&](int a, int b) {
            if (pool[a].cum_p != pool[b].cum_p) return pool[a].cum_p > pool[b].cum_p;
            if (pool[a].parent_pool_idx != pool[b].parent_pool_idx)
                return pool[a].parent_pool_idx < pool[b].parent_pool_idx;
            return pool[a].tok < pool[b].tok;
        });

        if (n_level == 0 || pool[level_idx[0]].cum_p < frontier_min_p) break;

        /* Pick up to F <= 4 frontier nodes for depth d+1, assigning tree_kv slots */
        int next_F = 0;
        memset(e3->h_step_in, 0, sizeof(E3StepIn));
        for (int i = 0; i < n_level && next_F < EAGLE3_MAX_FRONTIER && next_kv_slot < EAGLE3_MAX_TREE_KV; ++i) {
            int pi = level_idx[i];
            if (pool[pi].cum_p < frontier_min_p) break;
            if (pool_n >= need && pool[pi].cum_p <= kth_best_p) break;

            int slot = next_kv_slot++;
            uint32_t amask = pool[pi].parent_mask | (1u << slot);

            e3->h_step_in->tok[next_F] = pool[pi].tok;
            e3->h_step_in->parent_slot[next_F] = pool[pi].parent_kv_slot;
            e3->h_step_in->dst_slot[next_F] = slot;
            e3->h_step_in->anc_mask[next_F] = amask;

            frontier_pool_idx[next_F] = pi;
            frontier_p[next_F] = pool[pi].cum_p;
            frontier_kv_slot[next_F] = slot;
            frontier_mask[next_F] = amask;
            next_F++;
        }
        F = next_F;
    }

    /* Select top OPT-Tree nodes (exact connected rooted optimal tree because cum_p[child] <= cum_p[parent]!) */
    int all_idx[kMaxPool];
    for (int i = 0; i < pool_n; ++i) all_idx[i] = i;
    std::sort(all_idx, all_idx + pool_n, [&](int a, int b) {
        if (pool[a].cum_p != pool[b].cum_p) return pool[a].cum_p > pool[b].cum_p;
        if (pool[a].depth != pool[b].depth) return pool[a].depth < pool[b].depth;
        if (pool[a].parent_pool_idx != pool[b].parent_pool_idx)
            return pool[a].parent_pool_idx < pool[b].parent_pool_idx;
        return pool[a].tok < pool[b].tok;
    });

    int sel_n = (pool_n < need) ? pool_n : need;
    int final_cap = max_cap;
    if (adaptive && sel_n >= 1) {
        /* Calibrated GB10 2.2 GHz TP4 verify cost (ms) + 3.36 ms EAGLE-3 draft cost */
        static constexpr float kVerifyMs[13] = {
            0.0f,
            44.44f, 53.00f, 60.80f, 68.00f, 74.30f, 79.90f,
            84.90f, 89.50f, 93.80f, 97.80f, 101.50f, 105.00f
        };
        const float kDraftMs = e3->layers_fp4 ? 3.36f : 5.80f;
        const float gamma = (e3->tree_prob_gamma > 0.0f) ? e3->tree_prob_gamma : 1.0f;
        double cum_exp = 1.0;
        double best_tps = -1.0;
        int best_M = 2;
        for (int m = 1; m <= sel_n; ++m) {
            float p = pool[all_idx[m - 1]].cum_p;
            if (p > 0.0f) cum_exp += (double)powf(p, gamma);
            int M_cand = m + 1;
            double tps = cum_exp / (double)(kDraftMs + kVerifyMs[M_cand]);
            if (tps > best_tps) {
                best_tps = tps;
                best_M = M_cand;
            }
        }
        sel_n = best_M - 1;
        final_cap = best_M;
    }

    struct E3TmpNode {
        int32_t tok;
        int32_t parent;
        int32_t depth;
        float   prob;
        int32_t child_cnt;
        bool    prot;
        bool    on_spine;
    };

    E3TmpNode tmp[DSPARK_MAX_TREE_NODES];
    int pool_to_tmp[kMaxPool];
    for (int i = 0; i < pool_n; ++i) pool_to_tmp[i] = -1;

    tmp[0] = {anchor_tok, -1, 0, 1.0f, 0, true, true};
    int M = 1;
    for (int i = 0; i < sel_n; ++i) {
        int pi = all_idx[i];
        int pp = pool[pi].parent_pool_idx;
        int p_tmp = (pp < 0) ? 0 : pool_to_tmp[pp];
        if (p_tmp < 0) continue;
        pool_to_tmp[pi] = M;
        tmp[M] = {pool[pi].tok, p_tmp, pool[pi].depth, pool[pi].cum_p, 0, false, false};
        tmp[p_tmp].child_cnt++;
        M++;
    }

    /* Optional SAM/Token-Recycling grafting into lowest-probability leaves (< 0.08) */
    if (num_graft > 0) {
        int cur = 0;
        for (int g = 0; g < num_graft; ++g) {
            int32_t gtok = graft_toks[g];
            if (gtok < 0 || gtok >= 262144) break;
            if (tmp[cur].depth >= EAGLE3_MAX_DEPTH) break;
            int found = -1;
            for (int m = 1; m < M; ++m) {
                if (tmp[m].parent == cur && tmp[m].tok == gtok) { found = m; break; }
            }
            if (found >= 0) { cur = found; tmp[found].prot = true; continue; }
            if (M < final_cap) {
                tmp[M] = {gtok, cur, tmp[cur].depth + 1, 0.0f, 0, true, false};
                tmp[cur].child_cnt++;
                cur = M++;
            } else {
                int evict = -1;
                for (int m = 2; m < M; ++m) {
                    if (tmp[m].prot || tmp[m].child_cnt != 0 || tmp[m].prob >= 0.08f) continue;
                    if (evict < 0 || tmp[m].prob < tmp[evict].prob ||
                        (tmp[m].prob == tmp[evict].prob && tmp[m].depth > tmp[evict].depth)) {
                        evict = m;
                    }
                }
                if (evict < 0) break;
                tmp[tmp[evict].parent].child_cnt--;
                tmp[evict] = {gtok, cur, tmp[cur].depth + 1, 0.0f, 0, true, false};
                tmp[cur].child_cnt++;
                cur = evict;
            }
        }
    }

    /*
     * Spine-First Strict Topological Ordering (`parent[m] < m` guaranteed!):
     *   1. Walk the greedy highest-probability primary spine from root (0):
     *      place spine nodes consecutively at indices `0, 1, ..., L_spine` so `path_idx[i] == i`
     *      -> ZERO 64-layer KV/Aux compaction whenever the primary spine wins!
     *   2. Emit all remaining tree branch nodes in depth-major topological order.
     */
    memset(out_tree, 0, sizeof(*out_tree));
    int new_idx_of_tmp[DSPARK_MAX_TREE_NODES];
    for (int i = 0; i < DSPARK_MAX_TREE_NODES; ++i) new_idx_of_tmp[i] = -1;

    out_tree->tokens[0]        = anchor_tok;
    out_tree->parent[0]        = -1;
    out_tree->depth[0]         = 0;
    out_tree->ancestor_mask[0] = 1u;
    out_tree->node_prob[0]     = 1.0f;
    new_idx_of_tmp[0] = 0;
    int out_n = 1;

    /* 1. Primary greedy spine first */
    int cur_tmp = 0;
    while (true) {
        int best_child = -1;
        for (int m = 1; m < M; ++m) {
            if (tmp[m].parent != cur_tmp) continue;
            if (best_child < 0 || tmp[m].prob > tmp[best_child].prob ||
                (tmp[m].prob == tmp[best_child].prob && tmp[m].tok < tmp[best_child].tok)) {
                best_child = m;
            }
        }
        if (best_child < 0) break;
        tmp[best_child].on_spine = true;
        int p_new = new_idx_of_tmp[cur_tmp];
        int idx = out_n++;
        new_idx_of_tmp[best_child] = idx;
        out_tree->tokens[idx]        = tmp[best_child].tok;
        out_tree->parent[idx]        = p_new;
        out_tree->depth[idx]         = tmp[best_child].depth;
        out_tree->ancestor_mask[idx] = out_tree->ancestor_mask[p_new] | (1u << idx);
        out_tree->node_prob[idx]     = tmp[best_child].prob;
        cur_tmp = best_child;
    }

    /* 2. Remaining off-spine branches in strict depth-major topological order */
    for (int dep = 1; dep <= EAGLE3_MAX_DEPTH; ++dep) {
        int bucket[DSPARK_MAX_TREE_NODES];
        int nb = 0;
        for (int m = 1; m < M; ++m) {
            if (!tmp[m].on_spine && tmp[m].depth == dep) bucket[nb++] = m;
        }
        std::sort(bucket, bucket + nb, [&](int a, int b) {
            if (tmp[a].prob != tmp[b].prob) return tmp[a].prob > tmp[b].prob;
            int pa = new_idx_of_tmp[tmp[a].parent];
            int pb = new_idx_of_tmp[tmp[b].parent];
            if (pa != pb) return pa < pb;
            return tmp[a].tok < tmp[b].tok;
        });
        for (int i = 0; i < nb; ++i) {
            int m = bucket[i];
            int p_new = new_idx_of_tmp[tmp[m].parent];
            int idx = out_n++;
            new_idx_of_tmp[m] = idx;
            out_tree->tokens[idx]        = tmp[m].tok;
            out_tree->parent[idx]        = p_new;
            out_tree->depth[idx]         = dep;
            out_tree->ancestor_mask[idx] = out_tree->ancestor_mask[p_new] | (1u << idx);
            out_tree->node_prob[idx]     = tmp[m].prob;
        }
    }
    out_tree->num_nodes = out_n;

    if (draft_ms_out) *draft_ms_out = (float)(e3_now_ms() - t0);
    return 0;
}
