#pragma once
/*
 * decode_fused_sharded_ops.cuh — Wave 6D 48-SM Fused Decode Ops & Direct-UMA RDMA Consumers
 * for Ergo-1.1T (SM121 / GB10 48 SMs).
 *
 * All kernels tile H = 8192 (1024 vec8 = 16B BF16 / 32B FP32 chunks) cleanly across ALL 48 SMs
 * with zero cross-CTA cache-line sharing (16 CTAs x 24 vec8 + 32 CTAs x 20 vec8 = 1024 vec8;
 * 100% 128B FP32 cache-line aligned and 64B BF16 sector aligned) and zero-reset, wrap-around-safe
 * 48-CTA acquire/release GPU barriers (1 CTA/SM, 100% co-resident, 0 B spills, CUDA-Graph safe):
 *
 *   1. `ergo_decode_r9_combine_resnorm_sharded_h8192`:
 *        Single-launch 48-SM fused `routes9_combine + post_ffn_residual_norm_fp32 (+ aux tap)`
 *        for M <= 2 and sharded-residual (`sh_res=1`) paths.
 *   2. `ergo_decode_r9_combine_fused_48sm`:
 *        Single-pass 48-SM `routes9_combine` (`d_routes9_r -> d_norm_sh`): replaces 2-kernel
 *        `k_r9_rms_parallel (18 CTAs) + k_r9_combine_vec8` (eliminates 2nd DRAM read of routes9
 *        and lifts utilization 18 -> 48 SMs!).
 *   3. `ergo_decode_resnorm_48sm_h8192` (and backward-compatible `ergo_decode_resnorm_sharded_h8192`):
 *        48-SM `residual_norm_fp32` with optional fused DSpark `d_aux_5x8192` tap (`tap_idx >= 0`),
 *        replacing 32-SM `resnorm` + separate `k_tap_aux_fp32_to_bf16` for both `wo` and `moe`.
 *   4. Direct-UMA 48-SM Fused RDMA Consumers (100% bit-exact `(((r0+r1)+r2)+r3)` FP32 -> BF16 rn,
 *      with Block-0-only UMA polling + paced dual-region L2 weight prefetch on follower CTAs):
 *        - `ergo_decode_wait_reduce_r9_combine_ring_ag_48sm`:
 *            Fuses RS wait/prefetch + 4-way UMA BF16 reduce + 48-SM single-pass r9_combine +
 *            direct write to next UMA TX slot + OP_ALLGATHER doorbell (eliminates `d_routes9_r`,
 *            `d_norm_sh`, and `k_copy_and_ring_graph`!).
 *        - `ergo_decode_wait_gather_resnorm_48sm`:
 *            Fuses AG wait/prefetch + direct non-uniform UMA gather + 48-SM resnorm (+ aux tap)
 *            (eliminates `d_moe_out` and `k_compact_nonuniform_ag`!).
 *        - `ergo_decode_wait_reduce_resnorm_48sm`:
 *            Fuses `wo`/L0 AR wait/prefetch + 4-way UMA BF16 reduce + 48-SM resnorm (+ aux tap)
 *            (eliminates `d_wo_red`!).
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Lightweight POD descriptor matching `comm/rdma_fabric.cu`'s small/decode UMA layout so callers
 * can invoke Direct-UMA fused 48-SM kernels without exposing private `ControlBlock` internals.
 */
struct ErgoDecodeUmaDesc {
    void     *ctrl_dev;       /* ControlBlock* on device (UMA mapped) */
    uint32_t *d_gpu_sync;     /* [0]=gpu_ack_seq, [1]=gpu_dev_seq, [2]=gpu_done_counter */
    uint8_t  *uma_tx_dev;     /* r->uma_dev */
    uint8_t  *uma_rx_dev;     /* r->uma_rx_dev */
    size_t    tx_slot_stride; /* r->tx_slot_stride */
    size_t    rx_slot_stride; /* r->rx_slot_stride */
    int       rank;           /* 0..3 */
    uint32_t  pf_sleep_ns;    /* paced L2 prefetch nanosleep (default 256) */
};

namespace ergo_decode_sharded {

static constexpr int      kHidden            = 8192;
static constexpr int      kVec8              = 1024;
static constexpr int      kMaxShardedM       = 16;
static constexpr int      kNumSMs            = 48;
static constexpr uint32_t kUmaSlots          = 2u;
static constexpr uint32_t kUmaMaxWorld       = 4u;
static constexpr uint32_t kUmaPfMaxFollowers = 16u;

/* Exact uint32_t word offsets in `comm/rdma_fabric.cu::ControlBlock` */
static constexpr int      kCtrlReqSeqIdx     = 0;   /* offset 0  */
static constexpr int      kCtrlOpKindIdx     = 1;   /* offset 4  */
static constexpr int      kCtrlNbytesIdx     = 2;   /* offset 8  */
static constexpr int      kCtrlSlotIdx       = 3;   /* offset 12 */
static constexpr int      kCtrlAckSeqIdx     = 16;  /* offset 64 */
static constexpr uint32_t kOpAllGather       = 3u;  /* OP_ALLGATHER */

static __device__ __forceinline__ void tile48_range(int b, int &start, int &len) {
    if (b < 16) {
        start = b * 24;
        len   = 24;
    } else {
        start = 384 + (b - 16) * 20;
        len   = 20;
    }
}

static __device__ __forceinline__ float warp_xor_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float block256_reduce_sum(float v, float *smem) {
    v = warp_xor_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc += smem[w];
    __syncthreads();
    return acc;
}

static __device__ __forceinline__ float bf16r(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 u, float *o) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i + 0] = __uint_as_float(w[i] << 16);
        o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float *f) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    return make_uint4(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1),
        *reinterpret_cast<const uint32_t *>(&b2),
        *reinterpret_cast<const uint32_t *>(&b3));
}

/* 100% bit-exact 4-way BF16 reduce: (((r0 + r1) + r2) + r3) in FP32 -> BF16 (rn),
 * matching `comm/rdma_fabric.cu::bf16_reduce4_vec_body` bit-for-bit! */
static __device__ __forceinline__ uint4 bf16_reduce4_u4_exact(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3
) {
    uint4 res;
    const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&r0);
    const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&r1);
    const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&r2);
    const __nv_bfloat162 *p3 = reinterpret_cast<const __nv_bfloat162 *>(&r3);
    __nv_bfloat162 *po       = reinterpret_cast<__nv_bfloat162 *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(p0[k]);
        const float2 b = __bfloat1622float2(p1[k]);
        const float2 c = __bfloat1622float2(p2[k]);
        const float2 d = __bfloat1622float2(p3[k]);
        const float sx = __fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x);
        const float sy = __fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y);
        po[k] = __floats2bfloat162_rn(sx, sy);
    }
    return res;
}

static __device__ __forceinline__ void prefetch_l2(const void *p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

static __device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t *addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
}

static __device__ __forceinline__ void st_release_gpu(uint32_t *addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(addr), "r"(val)
                 : "memory");
}

static __device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *addr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(addr)
                 : "memory");
    return val;
}

/*
 * Zero-reset, wrap-around-safe monotonic 48-CTA per-token GPU barrier (stride-64 epoch).
 * Requires strict stream ordering (NO PDL overlap between consecutive calls) and co-residency
 * of all 48 CTAs (1 CTA/SM across all 48 GB10 SMs, blockDim <= 512).
 * Each phase occupies 64 values in `bar`: CTAs 0..46 arrive via `atom.acq_rel.gpu(+1)` and spin
 * on `ld.acquire.gpu(bar) >= base + 64`; the 48th CTA (`(old & 63) == 47`) synchronizes-with all
 * 47 prior arrivals via its `acq_rel` RMW and publishes `st.release.gpu(bar, base + 64)`.
 */
static __device__ __forceinline__ void cta48_barrier_gpu(uint32_t *bar, int lane) {
    if (lane == 0) {
        const uint32_t old    = atomic_add_acq_rel_gpu(bar, 1u);
        const uint32_t base   = old & ~63u;
        const uint32_t target = base + 64u;
        if ((old & 63u) == 47u) {
            st_release_gpu(bar, target);
        } else {
            while (static_cast<int32_t>(ld_acquire_gpu(bar) - target) < 0) {}
        }
    }
    __syncwarp();
}

/*
 * Collapsed CTA-level 48-SM GPU barrier: all warps in the CTA sync locally, only warp 0
 * (threadIdx.y == 0) participates in the 48-CTA L2 atomic barrier, then all warps resume.
 * Reduces L2 atomic traffic by up to 16x at M=16 with identical GPU-scope acquire/release ordering.
 */
static __device__ __forceinline__ void cta48_barrier_block_gpu(uint32_t *bar, int lane) {
    __syncthreads();
    if (threadIdx.y == 0) {
        cta48_barrier_gpu(bar, lane);
    }
    __syncthreads();
}

/* Deterministic 48-partial warp sum (identical butterfly order across all 48 CTAs & 4 TP4 ranks). */
static __device__ __forceinline__ float reduce48_sum(const float *part48, int lane) {
    float v = __ldcg(part48 + lane);
    if (lane < 16) v += __ldcg(part48 + lane + 32);
    return warp_xor_sum(v);
}

/* Inverse of `comm/rdma_fabric.cu::nonuniform_slice_inline` for tok in [0..M-1]. */
static __device__ __forceinline__ void nonuniform_tok_owner(
    int tok, int M, int &src_rank, int &src_local_tok
) {
    const int base = M >> 2;
    const int rem  = M & 3;
    const int hi   = rem * (base + 1);
    if (tok < hi) {
        src_rank      = tok / (base + 1);
        src_local_tok = tok - src_rank * (base + 1);
    } else {
        const int t_rem = tok - hi;
        const int q     = t_rem / base;
        src_rank        = rem + q;
        src_local_tok   = t_rem - q * base;
    }
}

/*
 * Block-0-only UMA host polling + optional paced dual-region L2 weight prefetch on up to 16
 * follower CTAs (warp 0 = threadIdx.y == 0), adapted for 2D blocks `(32, blockDim.y)`.
 * Returns the completed monotonic sequence number `target` (`slot = target & 1u`).
 */
static __device__ __forceinline__ uint32_t uma_wait_decode_ack_prefetch(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns,
    uint32_t &s_target
) {
    const size_t n_lines1    = (pf_ptr1 != nullptr && pf_bytes1 > 0) ? ((pf_bytes1 + 127u) >> 7) : 0u;
    const size_t n_lines2    = (pf_ptr2 != nullptr && pf_bytes2 > 0) ? ((pf_bytes2 + 127u) >> 7) : 0u;
    const size_t total_lines = n_lines1 + n_lines2;
    const uint32_t f_bid     = blockIdx.x - 1u;

    if (blockIdx.x == 0) {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_target = target;
            uint32_t ack;
            while (true) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ack) : "l"(ctrl_u32 + kCtrlAckSeqIdx));
                if (static_cast<int32_t>(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[0]), "r"(ack));
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    } else if (total_lines > 0 && f_bid < kUmaPfMaxFollowers) {
        if (threadIdx.y == 0) {
            uint32_t target = 0u;
            if (threadIdx.x == 0) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
                s_target = target;
            }
            const uint8_t *base1     = reinterpret_cast<const uint8_t *>(pf_ptr1);
            const uint8_t *base2     = reinterpret_cast<const uint8_t *>(pf_ptr2);
            const uint32_t avail_f   = gridDim.x - 1u;
            const size_t f_grid      = static_cast<size_t>((avail_f < kUmaPfMaxFollowers) ? avail_f : kUmaPfMaxFollowers);
            size_t line              = static_cast<size_t>(f_bid) * 32u + static_cast<size_t>(threadIdx.x);
            const size_t line_stride = f_grid * 32u;

            while (true) {
                int done = 0;
                if (threadIdx.x == 0) {
                    uint32_t ack;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                    done = (static_cast<int32_t>(ack - target) >= 0) ? 1 : 0;
                }
                done = __shfl_sync(0xffffffffu, done, 0);
                if (done) break;

                const int has_line = (line < total_lines) ? 1 : 0;
                const int any_more = __any_sync(0xffffffffu, has_line);
                if (has_line) {
                    const uint8_t *p = (line < n_lines1)
                        ? (base1 + (line << 7))
                        : (base2 + ((line - n_lines1) << 7));
                    prefetch_l2(p);
                    line += line_stride;
                }
                if (any_more) {
                    if (pf_sleep_ns > 0u) __nanosleep(pf_sleep_ns);
                } else {
                    __nanosleep(4);
                }
            }
            if (threadIdx.x == 0) {
                asm volatile("fence.acq_rel.sys;" ::: "memory");
            }
        }
    } else {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_target = target;
            while (true) {
                uint32_t ack;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                if (static_cast<int32_t>(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();
    return s_target;
}

/* Per-TU device reduction & monotonic barrier state (zero-initialized at load, zero malloc, Graph-safe) */
static __device__ float    g_r9_part_sq[kMaxShardedM][9][kNumSMs];
static __device__ float    g_r9_part_b_sq[kMaxShardedM][kNumSMs];
static __device__ float    g_r9_part_r_sq[kMaxShardedM][kNumSMs];
static __device__ uint32_t g_r9_bar[3];

static __device__ float    g_r9c_part_sq[kMaxShardedM][9][kNumSMs];
static __device__ uint32_t g_r9c_bar;

static __device__ float    g_rn_part_b_sq[kMaxShardedM][kNumSMs];
static __device__ float    g_rn_part_r_sq[kMaxShardedM][kNumSMs];
static __device__ uint32_t g_rn_bar[2];

static __device__ float    g_uma_r9_part_sq[kMaxShardedM][9][kNumSMs];
static __device__ uint32_t g_uma_r9_bar;

static __device__ float    g_uma_grn_part_b_sq[kMaxShardedM][kNumSMs];
static __device__ float    g_uma_grn_part_r_sq[kMaxShardedM][kNumSMs];
static __device__ uint32_t g_uma_grn_bar[2];

static __device__ float    g_uma_rrn_part_b_sq[kMaxShardedM][kNumSMs];
static __device__ float    g_uma_rrn_part_r_sq[kMaxShardedM][kNumSMs];
static __device__ uint32_t g_uma_rrn_bar[2];

static __device__ float    g_uma_r9rn_part_sq[kMaxShardedM][9][kNumSMs];
static __device__ float    g_uma_r9rn_part_b_sq[kMaxShardedM][kNumSMs];
static __device__ float    g_uma_r9rn_part_r_sq[kMaxShardedM][kNumSMs];
static __device__ uint32_t g_uma_r9rn_bar[3];

/* ==================== 1. Single-Launch 48-SM Fused routes9_combine + post_ffn_resnorm (+ aux tap) ==================== */
static __global__ void __launch_bounds__(512, 1)
k_decode_r9_combine_resnorm_48sm_h8192(
    const __nv_bfloat16 *__restrict__ routes9_sh,        /* [M_loc, 9, 8192] BF16 (post-RS/AR) */
    const float *__restrict__ shared_out_norm,           /* [8192] F32 */
    const float *__restrict__ expert_out_norm,           /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,             /* [M_loc, 8] int32 */
    const float *__restrict__ topk_w_sh,                 /* [M_loc, 8] F32 */
    float *__restrict__ residual_sh,                     /* [M_loc, 8192] F32 (in-place update) */
    const float *__restrict__ post_ffn_w,                /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,      /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,         /* [8192] F32 */
    const float *__restrict__ next_norm_w,               /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out_sh,             /* optional [M_loc, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_sh_5x8192,           /* optional [M_loc, 5, 8192] BF16 */
    int tap_idx,                                         /* 0..4 or <0 to skip tap */
    float eps
) {
    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M_loc-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;              /* 0..1023 when active */
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    int ids[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ids[k] = __ldg(topk_ids_sh + static_cast<size_t>(tok) * 8 + k);
    }

    if (active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            prefetch_l2(expert_out_norm + static_cast<size_t>(ids[k]) * kHidden + pf_off);
        }
        if (tok == 0) {
            prefetch_l2(shared_out_norm + pf_off);
            prefetch_l2(post_ffn_w + pf_off);
            prefetch_l2(post_ffn_branch_coef + pf_off);
            prefetch_l2(post_ffn_res_coef + pf_off);
            if (next_norm_w) prefetch_l2(next_norm_w + pf_off);
        }
    }

    /* Stage 1: Read all 9 routes9 slots ONCE into registers + per-CTA sum-of-squares */
    uint4 r9[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        float sq = 0.0f;
        if (active) {
            const uint4 *p4 = reinterpret_cast<const uint4 *>(
                routes9_sh + (static_cast<size_t>(tok) * 9 + s) * kHidden);
            r9[s] = p4[idx];
            float v[8];
            unpack_bf16x8(r9[s], v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        }
        sq = warp_xor_sum(sq);
        if (lane == 0) g_r9_part_sq[tok][s][b] = sq;
    }

    cta48_barrier_block_gpu(&g_r9_bar[0], lane);

    float inv_s[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        const float tot = reduce48_sum(g_r9_part_sq[tok][s], lane);
        inv_s[s] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
    }

    /* Stage 2: Exact BF16-parity routes9 combine directly from registers -> br[8] + branch sum-of-squares */
    float br[8];
    float b_sq = 0.0f;
    if (active) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wk = __ldg(topk_w_sh + static_cast<size_t>(tok) * 8 + k) * inv_s[k + 1];
            const float4 *sc4 = reinterpret_cast<const float4 *>(
                expert_out_norm + static_cast<size_t>(ids[k]) * kHidden);
            float ev[8];
            unpack_bf16x8(r9[k + 1], ev);
            const float4 s0 = __ldg(sc4 + f4_off + 0);
            const float4 s1 = __ldg(sc4 + f4_off + 1);
            acc[0] += (ev[0] * wk) * s0.x;
            acc[1] += (ev[1] * wk) * s0.y;
            acc[2] += (ev[2] * wk) * s0.z;
            acc[3] += (ev[3] * wk) * s0.w;
            acc[4] += (ev[4] * wk) * s1.x;
            acc[5] += (ev[5] * wk) * s1.y;
            acc[6] += (ev[6] * wk) * s1.z;
            acc[7] += (ev[7] * wk) * s1.w;
        }

        float shv[8];
        unpack_bf16x8(r9[0], shv);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
        const float4 ss0 = __ldg(sh_sc4 + f4_off + 0);
        const float4 ss1 = __ldg(sh_sc4 + f4_off + 1);
        const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mf = bf16r(acc[j]);
            const float sf = bf16r(shv[j] * inv_s[0] * ss[j]);
            br[j] = bf16r(mf + sf);
            b_sq = fmaf(br[j], br[j], b_sq);
        }
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_r9_part_b_sq[tok][b] = b_sq;

    cta48_barrier_block_gpu(&g_r9_bar[1], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_r9_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    /* Stage 3: Spherical FP32 residual_sh update + optional DSpark aux_sh tap */
    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

        const float4 r0  = r_f4[f4_off + 0];
        const float4 r1  = r_f4[f4_off + 1];
        const float4 pw0 = __ldg(pw4 + f4_off + 0);
        const float4 pw1 = __ldg(pw4 + f4_off + 1);
        const float4 bc0 = __ldg(bc4 + f4_off + 0);
        const float4 bc1 = __ldg(bc4 + f4_off + 1);
        const float4 rc0 = __ldg(rc4 + f4_off + 0);
        const float4 rc1 = __ldg(rc4 + f4_off + 1);

        nr[0] = bc0.x * (br[0] * inv_b * pw0.x) + rc0.x * r0.x;
        nr[1] = bc0.y * (br[1] * inv_b * pw0.y) + rc0.y * r0.y;
        nr[2] = bc0.z * (br[2] * inv_b * pw0.z) + rc0.z * r0.z;
        nr[3] = bc0.w * (br[3] * inv_b * pw0.w) + rc0.w * r0.w;
        nr[4] = bc1.x * (br[4] * inv_b * pw1.x) + rc1.x * r1.x;
        nr[5] = bc1.y * (br[5] * inv_b * pw1.y) + rc1.y * r1.y;
        nr[6] = bc1.z * (br[6] * inv_b * pw1.z) + rc1.z * r1.z;
        nr[7] = bc1.w * (br[7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[f4_off + 0] = make_float4(nr[0], nr[1], nr[2], nr[3]);
        r_f4[f4_off + 1] = make_float4(nr[4], nr[5], nr[6], nr[7]);

        if (aux_sh_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_sh_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(nr);
        }
    }

    /* Stage 4: Next-layer RMSNorm -> norm_out_sh (uniform branch across all 48 CTAs!) */
    if (norm_out_sh && next_norm_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_r9_part_r_sq[tok][b] = r_sq;

        cta48_barrier_block_gpu(&g_r9_bar[2], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_r9_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_norm_w);
            const float4 nw0  = __ldg(nw4 + f4_off + 0);
            const float4 nw1  = __ldg(nw4 + f4_off + 1);
            const float o[8] = {
                nr[0] * inv_r * nw0.x, nr[1] * inv_r * nw0.y,
                nr[2] * inv_r * nw0.z, nr[3] * inv_r * nw0.w,
                nr[4] * inv_r * nw1.x, nr[5] * inv_r * nw1.y,
                nr[6] * inv_r * nw1.z, nr[7] * inv_r * nw1.w
            };
            uint4 *out_u4 = reinterpret_cast<uint4 *>(norm_out_sh + static_cast<size_t>(tok) * kHidden);
            out_u4[idx] = pack_bf16x8(o);
        }
    }
}

/* Fallback for M_loc > 16: 1 CTA/token (256 threads x 32 elems), 0 inter-CTA barriers, 0 spills */
static __global__ void __launch_bounds__(256, 2)
k_decode_r9_combine_resnorm_1cta_h8192(
    const __nv_bfloat16 *__restrict__ routes9_sh,
    const float *__restrict__ shared_out_norm,
    const float *__restrict__ expert_out_norm,
    const int32_t *__restrict__ topk_ids_sh,
    const float *__restrict__ topk_w_sh,
    float *__restrict__ residual_sh,
    const float *__restrict__ post_ffn_w,
    const float *__restrict__ post_ffn_branch_coef,
    const float *__restrict__ post_ffn_res_coef,
    const float *__restrict__ next_norm_w,
    __nv_bfloat16 *__restrict__ norm_out_sh,
    __nv_bfloat16 *__restrict__ aux_sh_5x8192,
    int tap_idx,
    float eps
) {
    __shared__ float smem[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x);

    float acc[4][8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[k][j] = 0.0f;
    }

    for (int s = 0; s < 8; ++s) {
        const int eid = __ldg(topk_ids_sh + static_cast<size_t>(tok) * 8 + s);
        const float w = __ldg(topk_w_sh + static_cast<size_t>(tok) * 8 + s);
        const uint4 *e_u4 = reinterpret_cast<const uint4 *>(
            routes9_sh + (static_cast<size_t>(tok) * 9 + (s + 1)) * kHidden);
        float v[4][8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unpack_bf16x8(e_u4[k * 256 + t], v[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq += v[k][j] * v[k][j];
        }
        const float fac = w * rsqrtf(block256_reduce_sum(sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 *sc4 = reinterpret_cast<const float4 *>(expert_out_norm + static_cast<size_t>(eid) * kHidden);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 s0 = __ldg(sc4 + idx * 2 + 0);
            const float4 s1 = __ldg(sc4 + idx * 2 + 1);
            acc[k][0] += (v[k][0] * fac) * s0.x;
            acc[k][1] += (v[k][1] * fac) * s0.y;
            acc[k][2] += (v[k][2] * fac) * s0.z;
            acc[k][3] += (v[k][3] * fac) * s0.w;
            acc[k][4] += (v[k][4] * fac) * s1.x;
            acc[k][5] += (v[k][5] * fac) * s1.y;
            acc[k][6] += (v[k][6] * fac) * s1.z;
            acc[k][7] += (v[k][7] * fac) * s1.w;
        }
    }

    const uint4 *sh_u4 = reinterpret_cast<const uint4 *>(
        routes9_sh + (static_cast<size_t>(tok) * 9 + 0) * kHidden);
    float shv[4][8];
    float sh_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unpack_bf16x8(sh_u4[k * 256 + t], shv[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_sq += shv[k][j] * shv[k][j];
    }
    const float sh_inv = rsqrtf(block256_reduce_sum(sh_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);

    float b_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 s0 = __ldg(sh_sc4 + idx * 2 + 0);
        const float4 s1 = __ldg(sh_sc4 + idx * 2 + 1);
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mf = bf16r(acc[k][j]);
            const float sf = bf16r(shv[k][j] * sh_inv * sc[j]);
            const float br = bf16r(mf + sf);
            acc[k][j] = br;
            b_sq += br * br;
        }
    }
    const float inv_b = rsqrtf(block256_reduce_sum(b_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + static_cast<size_t>(tok) * kHidden);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0);
        const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0);
        const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0);
        const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        acc[k][0] = bc0.x * (acc[k][0] * inv_b * pw0.x) + rc0.x * r0.x;
        acc[k][1] = bc0.y * (acc[k][1] * inv_b * pw0.y) + rc0.y * r0.y;
        acc[k][2] = bc0.z * (acc[k][2] * inv_b * pw0.z) + rc0.z * r0.z;
        acc[k][3] = bc0.w * (acc[k][3] * inv_b * pw0.w) + rc0.w * r0.w;
        acc[k][4] = bc1.x * (acc[k][4] * inv_b * pw1.x) + rc1.x * r1.x;
        acc[k][5] = bc1.y * (acc[k][5] * inv_b * pw1.y) + rc1.y * r1.y;
        acc[k][6] = bc1.z * (acc[k][6] * inv_b * pw1.z) + rc1.z * r1.z;
        acc[k][7] = bc1.w * (acc[k][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(acc[k][0], acc[k][1], acc[k][2], acc[k][3]);
        r_f4[idx * 2 + 1] = make_float4(acc[k][4], acc[k][5], acc[k][6], acc[k][7]);

        if (aux_sh_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_sh_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(acc[k]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq += acc[k][j] * acc[k][j];
    }

    if (norm_out_sh && next_norm_w) {
        const float inv_r = rsqrtf(block256_reduce_sum(r_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        uint4 *o_u4       = reinterpret_cast<uint4 *>(norm_out_sh + static_cast<size_t>(tok) * kHidden);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_norm_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 nw0 = __ldg(nw4 + idx * 2 + 0);
            const float4 nw1 = __ldg(nw4 + idx * 2 + 1);
            const float o[8] = {
                acc[k][0] * inv_r * nw0.x, acc[k][1] * inv_r * nw0.y,
                acc[k][2] * inv_r * nw0.z, acc[k][3] * inv_r * nw0.w,
                acc[k][4] * inv_r * nw1.x, acc[k][5] * inv_r * nw1.y,
                acc[k][6] * inv_r * nw1.z, acc[k][7] * inv_r * nw1.w
            };
            o_u4[idx] = pack_bf16x8(o);
        }
    }
}

/* ==================== 2. Single-Pass 48-SM Fused routes9_combine (d_routes9_r -> d_norm_sh) ==================== */
/*
 * Replaces 2-kernel `k_r9_rms_parallel_h8192` (18 CTAs!) + `k_r9_combine_vec8_h8192` (2nd DRAM pass!)
 * with ONE single-pass 48-SM kernel reading `d_routes9_r` ONCE into registers!
 */
static __global__ void __launch_bounds__(512, 1)
k_decode_r9_combine_48sm_h8192(
    const __nv_bfloat16 *__restrict__ routes9_sh,        /* [M_loc, 9, 8192] BF16 */
    const float *__restrict__ shared_out_norm,           /* [8192] F32 */
    const float *__restrict__ expert_out_norm,           /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,             /* [M_loc, 8] int32 */
    const float *__restrict__ topk_w_sh,                 /* [M_loc, 8] F32 */
    __nv_bfloat16 *__restrict__ out_sh,                  /* [M_loc, 8192] BF16 */
    float eps
) {
    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M_loc-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    int ids[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ids[k] = __ldg(topk_ids_sh + static_cast<size_t>(tok) * 8 + k);
    }

    if (active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            prefetch_l2(expert_out_norm + static_cast<size_t>(ids[k]) * kHidden + pf_off);
        }
        if (tok == 0) prefetch_l2(shared_out_norm + pf_off);
    }

    /* Stage 1: Single read of all 9 routes9 slots into registers + 48-SM sum-of-squares */
    uint4 r9[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        float sq = 0.0f;
        if (active) {
            const uint4 *p4 = reinterpret_cast<const uint4 *>(
                routes9_sh + (static_cast<size_t>(tok) * 9 + s) * kHidden);
            r9[s] = p4[idx];
            float v[8];
            unpack_bf16x8(r9[s], v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        }
        sq = warp_xor_sum(sq);
        if (lane == 0) g_r9c_part_sq[tok][s][b] = sq;
    }

    cta48_barrier_block_gpu(&g_r9c_bar, lane);

    float inv_s[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        const float tot = reduce48_sum(g_r9c_part_sq[tok][s], lane);
        inv_s[s] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
    }

    /* Stage 2: Exact BF16-parity routes9 combine directly from registers -> out_sh */
    if (active) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wk = __ldg(topk_w_sh + static_cast<size_t>(tok) * 8 + k) * inv_s[k + 1];
            const float4 *sc4 = reinterpret_cast<const float4 *>(
                expert_out_norm + static_cast<size_t>(ids[k]) * kHidden);
            float ev[8];
            unpack_bf16x8(r9[k + 1], ev);
            const float4 s0 = __ldg(sc4 + f4_off + 0);
            const float4 s1 = __ldg(sc4 + f4_off + 1);
            acc[0] += (ev[0] * wk) * s0.x;
            acc[1] += (ev[1] * wk) * s0.y;
            acc[2] += (ev[2] * wk) * s0.z;
            acc[3] += (ev[3] * wk) * s0.w;
            acc[4] += (ev[4] * wk) * s1.x;
            acc[5] += (ev[5] * wk) * s1.y;
            acc[6] += (ev[6] * wk) * s1.z;
            acc[7] += (ev[7] * wk) * s1.w;
        }

        float shv[8];
        unpack_bf16x8(r9[0], shv);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
        const float4 ss0 = __ldg(sh_sc4 + f4_off + 0);
        const float4 ss1 = __ldg(sh_sc4 + f4_off + 1);
        const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

        float res[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mf = bf16r(acc[j]);
            const float sf = bf16r(shv[j] * inv_s[0] * ss[j]);
            res[j] = mf + sf;
        }
        uint4 *o4 = reinterpret_cast<uint4 *>(out_sh + static_cast<size_t>(tok) * kHidden);
        o4[idx] = pack_bf16x8(res);
    }
}

static __global__ void __launch_bounds__(256, 2)
k_decode_r9_combine_1cta_h8192(
    const __nv_bfloat16 *__restrict__ routes9_sh,
    const float *__restrict__ shared_out_norm,
    const float *__restrict__ expert_out_norm,
    const int32_t *__restrict__ topk_ids_sh,
    const float *__restrict__ topk_w_sh,
    __nv_bfloat16 *__restrict__ out_sh,
    float eps
) {
    __shared__ float smem[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x);

    float acc[4][8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[k][j] = 0.0f;
    }

    for (int s = 0; s < 8; ++s) {
        const int eid = __ldg(topk_ids_sh + static_cast<size_t>(tok) * 8 + s);
        const float w = __ldg(topk_w_sh + static_cast<size_t>(tok) * 8 + s);
        const uint4 *e_u4 = reinterpret_cast<const uint4 *>(
            routes9_sh + (static_cast<size_t>(tok) * 9 + (s + 1)) * kHidden);
        float v[4][8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unpack_bf16x8(e_u4[k * 256 + t], v[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(v[k][j], v[k][j], sq);
        }
        const float fac = w * rsqrtf(block256_reduce_sum(sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 *sc4 = reinterpret_cast<const float4 *>(expert_out_norm + static_cast<size_t>(eid) * kHidden);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 s0 = __ldg(sc4 + idx * 2 + 0);
            const float4 s1 = __ldg(sc4 + idx * 2 + 1);
            acc[k][0] += (v[k][0] * fac) * s0.x;
            acc[k][1] += (v[k][1] * fac) * s0.y;
            acc[k][2] += (v[k][2] * fac) * s0.z;
            acc[k][3] += (v[k][3] * fac) * s0.w;
            acc[k][4] += (v[k][4] * fac) * s1.x;
            acc[k][5] += (v[k][5] * fac) * s1.y;
            acc[k][6] += (v[k][6] * fac) * s1.z;
            acc[k][7] += (v[k][7] * fac) * s1.w;
        }
    }

    const uint4 *sh_u4 = reinterpret_cast<const uint4 *>(
        routes9_sh + (static_cast<size_t>(tok) * 9 + 0) * kHidden);
    float shv[4][8];
    float sh_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unpack_bf16x8(sh_u4[k * 256 + t], shv[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_sq = fmaf(shv[k][j], shv[k][j], sh_sq);
    }
    const float sh_inv   = rsqrtf(block256_reduce_sum(sh_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
    uint4 *o_u4          = reinterpret_cast<uint4 *>(out_sh + static_cast<size_t>(tok) * kHidden);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 s0 = __ldg(sh_sc4 + idx * 2 + 0);
        const float4 s1 = __ldg(sh_sc4 + idx * 2 + 1);
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        float res[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            res[j] = bf16r(acc[k][j]) + bf16r(shv[k][j] * sh_inv * sc[j]);
        }
        o_u4[idx] = pack_bf16x8(res);
    }
}

/* ==================== 3. 48-SM Fused residual_norm_fp32 (+ optional DSpark aux tap) ==================== */
static __global__ void __launch_bounds__(512, 1)
k_decode_resnorm_48sm_h8192(
    float *__restrict__ residual_sh,            /* [M_loc, 8192] F32 */
    const __nv_bfloat16 *__restrict__ branch_sh,/* [M_loc, 8192] BF16 */
    const float *__restrict__ post_w,           /* [8192] F32 */
    const float *__restrict__ branch_coef,      /* [8192] F32 */
    const float *__restrict__ res_coef,         /* [8192] F32 */
    const float *__restrict__ next_w,           /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out_sh,    /* optional [M_loc, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_5x8192,     /* optional [M_loc, 5, 8192] BF16 */
    int tap_idx,                                /* 0..4 or <0 to skip tap */
    float eps
) {
    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M_loc-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    if (tok == 0 && active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        prefetch_l2(post_w + pf_off);
        prefetch_l2(branch_coef + pf_off);
        prefetch_l2(res_coef + pf_off);
        if (next_w) prefetch_l2(next_w + pf_off);
    }

    float br[8];
    float b_sq = 0.0f;
    if (active) {
        const uint4 *b_u4 = reinterpret_cast<const uint4 *>(branch_sh + static_cast<size_t>(tok) * kHidden);
        unpack_bf16x8(b_u4[idx], br);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(br[j], br[j], b_sq);
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_rn_part_b_sq[tok][b] = b_sq;

    cta48_barrier_block_gpu(&g_rn_bar[0], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_rn_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

        const float4 r0  = r_f4[f4_off + 0];
        const float4 r1  = r_f4[f4_off + 1];
        const float4 pw0 = __ldg(pw4 + f4_off + 0);
        const float4 pw1 = __ldg(pw4 + f4_off + 1);
        const float4 bc0 = __ldg(bc4 + f4_off + 0);
        const float4 bc1 = __ldg(bc4 + f4_off + 1);
        const float4 rc0 = __ldg(rc4 + f4_off + 0);
        const float4 rc1 = __ldg(rc4 + f4_off + 1);

        nr[0] = bc0.x * (br[0] * inv_b * pw0.x) + rc0.x * r0.x;
        nr[1] = bc0.y * (br[1] * inv_b * pw0.y) + rc0.y * r0.y;
        nr[2] = bc0.z * (br[2] * inv_b * pw0.z) + rc0.z * r0.z;
        nr[3] = bc0.w * (br[3] * inv_b * pw0.w) + rc0.w * r0.w;
        nr[4] = bc1.x * (br[4] * inv_b * pw1.x) + rc1.x * r1.x;
        nr[5] = bc1.y * (br[5] * inv_b * pw1.y) + rc1.y * r1.y;
        nr[6] = bc1.z * (br[6] * inv_b * pw1.z) + rc1.z * r1.z;
        nr[7] = bc1.w * (br[7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[f4_off + 0] = make_float4(nr[0], nr[1], nr[2], nr[3]);
        r_f4[f4_off + 1] = make_float4(nr[4], nr[5], nr[6], nr[7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(nr);
        }
    }

    if (norm_out_sh && next_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_rn_part_r_sq[tok][b] = r_sq;

        cta48_barrier_block_gpu(&g_rn_bar[1], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_rn_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
            const float4 nw0  = __ldg(nw4 + f4_off + 0);
            const float4 nw1  = __ldg(nw4 + f4_off + 1);
            const float o[8] = {
                nr[0] * inv_r * nw0.x, nr[1] * inv_r * nw0.y,
                nr[2] * inv_r * nw0.z, nr[3] * inv_r * nw0.w,
                nr[4] * inv_r * nw1.x, nr[5] * inv_r * nw1.y,
                nr[6] * inv_r * nw1.z, nr[7] * inv_r * nw1.w
            };
            reinterpret_cast<uint4 *>(norm_out_sh + static_cast<size_t>(tok) * kHidden)[idx] = pack_bf16x8(o);
        }
    }
}

static __global__ void __launch_bounds__(256, 4)
k_decode_resnorm_1cta_h8192(
    float *__restrict__ residual_sh,
    const __nv_bfloat16 *__restrict__ branch_sh,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_out_sh,
    __nv_bfloat16 *__restrict__ aux_5x8192,
    int tap_idx,
    float eps
) {
    __shared__ float smem[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * kHidden;

    const uint4 *b_u4 = reinterpret_cast<const uint4 *>(branch_sh + off);
    float reg[4][8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unpack_bf16x8(b_u4[k * 256 + t], reg[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(reg[k][j], reg[k][j], b_sq);
    }
    const float inv_b = rsqrtf(block256_reduce_sum(b_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + off);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0);
        const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0);
        const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0);
        const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        reg[k][0] = bc0.x * (reg[k][0] * inv_b * pw0.x) + rc0.x * r0.x;
        reg[k][1] = bc0.y * (reg[k][1] * inv_b * pw0.y) + rc0.y * r0.y;
        reg[k][2] = bc0.z * (reg[k][2] * inv_b * pw0.z) + rc0.z * r0.z;
        reg[k][3] = bc0.w * (reg[k][3] * inv_b * pw0.w) + rc0.w * r0.w;
        reg[k][4] = bc1.x * (reg[k][4] * inv_b * pw1.x) + rc1.x * r1.x;
        reg[k][5] = bc1.y * (reg[k][5] * inv_b * pw1.y) + rc1.y * r1.y;
        reg[k][6] = bc1.z * (reg[k][6] * inv_b * pw1.z) + rc1.z * r1.z;
        reg[k][7] = bc1.w * (reg[k][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(reg[k][0], reg[k][1], reg[k][2], reg[k][3]);
        r_f4[idx * 2 + 1] = make_float4(reg[k][4], reg[k][5], reg[k][6], reg[k][7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(reg[k]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq = fmaf(reg[k][j], reg[k][j], r_sq);
    }

    if (norm_out_sh && next_w) {
        const float inv_r = rsqrtf(block256_reduce_sum(r_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        uint4 *o_u4       = reinterpret_cast<uint4 *>(norm_out_sh + off);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 nw0 = __ldg(nw4 + idx * 2 + 0);
            const float4 nw1 = __ldg(nw4 + idx * 2 + 1);
            const float o[8] = {
                reg[k][0] * inv_r * nw0.x, reg[k][1] * inv_r * nw0.y,
                reg[k][2] * inv_r * nw0.z, reg[k][3] * inv_r * nw0.w,
                reg[k][4] * inv_r * nw1.x, reg[k][5] * inv_r * nw1.y,
                reg[k][6] * inv_r * nw1.z, reg[k][7] * inv_r * nw1.w
            };
            o_u4[idx] = pack_bf16x8(o);
        }
    }
}

/* ==================== 4A. Direct-UMA 48-SM Fused Wait + Reduce4 + r9_combine + Ring AG ==================== */
/*
 * Replaces 4 separate launches (`k_wait_reduce_bf16_nu_graph` + `k_r9_rms_parallel_h8192` +
 * `k_r9_combine_vec8_h8192` + `k_copy_and_ring_graph` for AG) with ONE 48-SM kernel!
 *   - Waits for OP_REDUCESCATTER_NU ack (`rs_slot = target & 1`) while pacing L2 prefetch.
 *   - Reduces all 4 peers directly from UMA TX/RX in exact rank order (((r0+r1)+r2)+r3) -> BF16 (rn).
 *   - Computes all c_val x 9 RMS norms + combines experts & shared in-register.
 *   - Writes [c_val, 8192] BF16 directly into the OTHER UMA TX slot (`ag_slot = (target + 1) & 1`).
 *   - Rings OP_ALLGATHER doorbell on the 48th CTA (safe even when c_val == 0, e.g. M=3 rank 3!).
 */
static __global__ void __launch_bounds__(512, 1)
k_decode_wait_reduce_r9_combine_ring_ag_48sm(
    volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    int c_val,                                           /* 0..4 (<= 16) local sharded tokens */
    uint32_t ag_shard_bytes,                             /* ((M + 3) / 4) * 8192 * 2 */
    const float *__restrict__ shared_out_norm,           /* [8192] F32 */
    const float *__restrict__ expert_out_norm,           /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,             /* [c_val, 8] int32 (offset by c_tok_off*8) */
    const float *__restrict__ topk_w_sh,                 /* [c_val, 8] F32   (offset by c_tok_off*8) */
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target   = uma_wait_decode_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t rs_slot  = target & (kUmaSlots - 1u);
    const uint32_t next_seq = target + 1u;
    const uint32_t ag_slot  = next_seq & (kUmaSlots - 1u);

    if (c_val > 0) {
        const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
        const int tok  = static_cast<int>(threadIdx.y);  /* 0..c_val-1 */
        const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
        int start = 0, len = 0;
        tile48_range(b, start, len);
        const bool active   = (lane < len);
        const int idx       = start + lane;
        const size_t f4_off = static_cast<size_t>(idx) * 2;

        int ids[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ids[k] = __ldg(topk_ids_sh + static_cast<size_t>(tok) * 8 + k);
        }

        if (active && (lane & 3) == 0) {
            const size_t pf_off = static_cast<size_t>(idx) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                prefetch_l2(expert_out_norm + static_cast<size_t>(ids[k]) * kHidden + pf_off);
            }
            if (tok == 0) prefetch_l2(shared_out_norm + pf_off);
        }

        const uint8_t *tx_base = uma_tx_dev + static_cast<size_t>(rs_slot) * tx_slot_stride + self_tx_byte_off;
        const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(rs_slot) * kUmaMaxWorld * rx_slot_stride;
        const uint4 *v0 = reinterpret_cast<const uint4 *>((rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride));
        const uint4 *v1 = reinterpret_cast<const uint4 *>((rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride));
        const uint4 *v2 = reinterpret_cast<const uint4 *>((rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride));
        const uint4 *v3 = reinterpret_cast<const uint4 *>((rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride));

        uint4 r9[9];
        #pragma unroll
        for (int s = 0; s < 9; ++s) {
            float sq = 0.0f;
            if (active) {
                const size_t row_off = (static_cast<size_t>(tok) * 9 + s) * kVec8 + idx;
                const uint4 p0 = __ldcg(v0 + row_off);
                const uint4 p1 = __ldcg(v1 + row_off);
                const uint4 p2 = __ldcg(v2 + row_off);
                const uint4 p3 = __ldcg(v3 + row_off);
                r9[s] = bf16_reduce4_u4_exact(p0, p1, p2, p3);
                float fv[8];
                unpack_bf16x8(r9[s], fv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sq = fmaf(fv[j], fv[j], sq);
            }
            sq = warp_xor_sum(sq);
            if (lane == 0) g_uma_r9_part_sq[tok][s][b] = sq;
        }

        cta48_barrier_block_gpu(&g_uma_r9_bar, lane);

        float inv_s[9];
        #pragma unroll
        for (int s = 0; s < 9; ++s) {
            const float tot = reduce48_sum(g_uma_r9_part_sq[tok][s], lane);
            inv_s[s] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
        }

        if (active) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float wk = __ldg(topk_w_sh + static_cast<size_t>(tok) * 8 + k) * inv_s[k + 1];
                const float4 *sc4 = reinterpret_cast<const float4 *>(
                    expert_out_norm + static_cast<size_t>(ids[k]) * kHidden);
                float ev[8];
                unpack_bf16x8(r9[k + 1], ev);
                const float4 s0 = __ldg(sc4 + f4_off + 0);
                const float4 s1 = __ldg(sc4 + f4_off + 1);
                acc[0] += (ev[0] * wk) * s0.x;
                acc[1] += (ev[1] * wk) * s0.y;
                acc[2] += (ev[2] * wk) * s0.z;
                acc[3] += (ev[3] * wk) * s0.w;
                acc[4] += (ev[4] * wk) * s1.x;
                acc[5] += (ev[5] * wk) * s1.y;
                acc[6] += (ev[6] * wk) * s1.z;
                acc[7] += (ev[7] * wk) * s1.w;
            }

            float shv[8];
            unpack_bf16x8(r9[0], shv);
            const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
            const float4 ss0 = __ldg(sh_sc4 + f4_off + 0);
            const float4 ss1 = __ldg(sh_sc4 + f4_off + 1);
            const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

            float res[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                res[j] = bf16r(acc[j]) + bf16r(shv[j] * inv_s[0] * ss[j]);
            }
            uint4 *ag_tx_u4 = reinterpret_cast<uint4 *>(
                uma_tx_dev + static_cast<size_t>(ag_slot) * tx_slot_stride);
            ag_tx_u4[static_cast<size_t>(tok) * kVec8 + idx] = pack_bf16x8(res);
        }
    }

    /* Flush UMA TX writes system-wide and ring OP_ALLGATHER doorbell from the 48th CTA */
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
        if (prev + 1u == gridDim.x) {
            atomicExch(&d_gpu_sync[2], 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq) : "memory");
            ctrl_u32[kCtrlOpKindIdx] = kOpAllGather;
            ctrl_u32[kCtrlNbytesIdx] = ag_shard_bytes;
            ctrl_u32[kCtrlSlotIdx]   = ag_slot;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ctrl_u32 + kCtrlReqSeqIdx), "r"(next_seq) : "memory");
        }
    }
}

/* ==================== 4B. Direct-UMA 48-SM Fused Wait + Non-Uniform Gather + ResNorm (+ Aux Tap) ==================== */
/*
 * Replaces 3-4 launches (`k_gather4_u4_graph_pf` + optional `k_compact_nonuniform_ag` +
 * `k_decode_resnorm_32sm_h8192` + optional `k_tap_aux_fp32_to_bf16`) with ONE 48-SM kernel!
 */
static __global__ void __launch_bounds__(512, 1)
k_decode_wait_gather_resnorm_48sm(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    int M,                                       /* 1..16 total tokens */
    float *__restrict__ residual,                /* [M, 8192] F32 */
    const float *__restrict__ post_w,            /* [8192] F32 */
    const float *__restrict__ branch_coef,       /* [8192] F32 */
    const float *__restrict__ res_coef,          /* [8192] F32 */
    const float *__restrict__ next_w,            /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out,        /* optional [M, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_5x8192,      /* optional [M, 5, 8192] BF16 */
    int tap_idx,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target = uma_wait_decode_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t slot = target & (kUmaSlots - 1u);

    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    if (tok == 0 && active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        prefetch_l2(post_w + pf_off);
        prefetch_l2(branch_coef + pf_off);
        prefetch_l2(res_coef + pf_off);
        if (next_w) prefetch_l2(next_w + pf_off);
    }

    int src_rank = 0, src_local_tok = 0;
    nonuniform_tok_owner(tok, M, src_rank, src_local_tok);

    const uint8_t *tx_base   = uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride;
    const uint8_t *rx_base   = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;
    const uint8_t *peer_base = (src_rank == rank) ? tx_base : (rx_base + static_cast<size_t>(src_rank) * rx_slot_stride);

    float br[8];
    float b_sq = 0.0f;
    if (active) {
        const uint4 *p_u4 = reinterpret_cast<const uint4 *>(peer_base) + static_cast<size_t>(src_local_tok) * kVec8;
        unpack_bf16x8(__ldcg(p_u4 + idx), br);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(br[j], br[j], b_sq);
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_uma_grn_part_b_sq[tok][b] = b_sq;

    cta48_barrier_block_gpu(&g_uma_grn_bar[0], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_uma_grn_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

        const float4 r0  = r_f4[f4_off + 0];
        const float4 r1  = r_f4[f4_off + 1];
        const float4 pw0 = __ldg(pw4 + f4_off + 0);
        const float4 pw1 = __ldg(pw4 + f4_off + 1);
        const float4 bc0 = __ldg(bc4 + f4_off + 0);
        const float4 bc1 = __ldg(bc4 + f4_off + 1);
        const float4 rc0 = __ldg(rc4 + f4_off + 0);
        const float4 rc1 = __ldg(rc4 + f4_off + 1);

        nr[0] = bc0.x * (br[0] * inv_b * pw0.x) + rc0.x * r0.x;
        nr[1] = bc0.y * (br[1] * inv_b * pw0.y) + rc0.y * r0.y;
        nr[2] = bc0.z * (br[2] * inv_b * pw0.z) + rc0.z * r0.z;
        nr[3] = bc0.w * (br[3] * inv_b * pw0.w) + rc0.w * r0.w;
        nr[4] = bc1.x * (br[4] * inv_b * pw1.x) + rc1.x * r1.x;
        nr[5] = bc1.y * (br[5] * inv_b * pw1.y) + rc1.y * r1.y;
        nr[6] = bc1.z * (br[6] * inv_b * pw1.z) + rc1.z * r1.z;
        nr[7] = bc1.w * (br[7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[f4_off + 0] = make_float4(nr[0], nr[1], nr[2], nr[3]);
        r_f4[f4_off + 1] = make_float4(nr[4], nr[5], nr[6], nr[7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(nr);
        }
    }

    if (norm_out && next_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_uma_grn_part_r_sq[tok][b] = r_sq;

        cta48_barrier_block_gpu(&g_uma_grn_bar[1], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_uma_grn_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
            const float4 nw0  = __ldg(nw4 + f4_off + 0);
            const float4 nw1  = __ldg(nw4 + f4_off + 1);
            const float o[8] = {
                nr[0] * inv_r * nw0.x, nr[1] * inv_r * nw0.y,
                nr[2] * inv_r * nw0.z, nr[3] * inv_r * nw0.w,
                nr[4] * inv_r * nw1.x, nr[5] * inv_r * nw1.y,
                nr[6] * inv_r * nw1.z, nr[7] * inv_r * nw1.w
            };
            reinterpret_cast<uint4 *>(norm_out + static_cast<size_t>(tok) * kHidden)[idx] = pack_bf16x8(o);
        }
    }
}

/* ==================== 4C. Direct-UMA 48-SM Fused Wait + Reduce4 + ResNorm (+ Aux Tap) for `wo` / L0 ==================== */
/*
 * Replaces `k_wait_reduce_bf16_nu_graph` (or `k_reduce4_bf16_graph`) + `k_decode_resnorm_32sm_h8192`
 * with ONE 48-SM kernel eliminating the intermediate `d_wo_red` DRAM round-trip!
 */
static __global__ void __launch_bounds__(512, 1)
k_decode_wait_reduce_resnorm_48sm(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,                     /* 0 for OP_ALLREDUCE, c_tok_off*16384 for RS_NU */
    float *__restrict__ residual,                /* [M_loc, 8192] F32 */
    const float *__restrict__ post_w,            /* [8192] F32 */
    const float *__restrict__ branch_coef,       /* [8192] F32 */
    const float *__restrict__ res_coef,          /* [8192] F32 */
    const float *__restrict__ next_w,            /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out,        /* optional [M_loc, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_5x8192,      /* optional [M_loc, 5, 8192] BF16 */
    int tap_idx,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target = uma_wait_decode_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t slot = target & (kUmaSlots - 1u);

    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M_loc-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    if (tok == 0 && active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        prefetch_l2(post_w + pf_off);
        prefetch_l2(branch_coef + pf_off);
        prefetch_l2(res_coef + pf_off);
        if (next_w) prefetch_l2(next_w + pf_off);
    }

    const uint8_t *tx_base = uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride + self_tx_byte_off;
    const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;
    const uint4 *v0 = reinterpret_cast<const uint4 *>((rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride));
    const uint4 *v1 = reinterpret_cast<const uint4 *>((rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride));
    const uint4 *v2 = reinterpret_cast<const uint4 *>((rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride));
    const uint4 *v3 = reinterpret_cast<const uint4 *>((rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride));

    float br[8];
    float b_sq = 0.0f;
    if (active) {
        const size_t row_off = static_cast<size_t>(tok) * kVec8 + idx;
        const uint4 red = bf16_reduce4_u4_exact(
            __ldcg(v0 + row_off), __ldcg(v1 + row_off),
            __ldcg(v2 + row_off), __ldcg(v3 + row_off));
        unpack_bf16x8(red, br);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(br[j], br[j], b_sq);
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_uma_rrn_part_b_sq[tok][b] = b_sq;

    cta48_barrier_block_gpu(&g_uma_rrn_bar[0], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_uma_rrn_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

        const float4 r0  = r_f4[f4_off + 0];
        const float4 r1  = r_f4[f4_off + 1];
        const float4 pw0 = __ldg(pw4 + f4_off + 0);
        const float4 pw1 = __ldg(pw4 + f4_off + 1);
        const float4 bc0 = __ldg(bc4 + f4_off + 0);
        const float4 bc1 = __ldg(bc4 + f4_off + 1);
        const float4 rc0 = __ldg(rc4 + f4_off + 0);
        const float4 rc1 = __ldg(rc4 + f4_off + 1);

        nr[0] = bc0.x * (br[0] * inv_b * pw0.x) + rc0.x * r0.x;
        nr[1] = bc0.y * (br[1] * inv_b * pw0.y) + rc0.y * r0.y;
        nr[2] = bc0.z * (br[2] * inv_b * pw0.z) + rc0.z * r0.z;
        nr[3] = bc0.w * (br[3] * inv_b * pw0.w) + rc0.w * r0.w;
        nr[4] = bc1.x * (br[4] * inv_b * pw1.x) + rc1.x * r1.x;
        nr[5] = bc1.y * (br[5] * inv_b * pw1.y) + rc1.y * r1.y;
        nr[6] = bc1.z * (br[6] * inv_b * pw1.z) + rc1.z * r1.z;
        nr[7] = bc1.w * (br[7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[f4_off + 0] = make_float4(nr[0], nr[1], nr[2], nr[3]);
        r_f4[f4_off + 1] = make_float4(nr[4], nr[5], nr[6], nr[7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(nr);
        }
    }

    if (norm_out && next_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_uma_rrn_part_r_sq[tok][b] = r_sq;

        cta48_barrier_block_gpu(&g_uma_rrn_bar[1], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_uma_rrn_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
            const float4 nw0  = __ldg(nw4 + f4_off + 0);
            const float4 nw1  = __ldg(nw4 + f4_off + 1);
            const float o[8] = {
                nr[0] * inv_r * nw0.x, nr[1] * inv_r * nw0.y,
                nr[2] * inv_r * nw0.z, nr[3] * inv_r * nw0.w,
                nr[4] * inv_r * nw1.x, nr[5] * inv_r * nw1.y,
                nr[6] * inv_r * nw1.z, nr[7] * inv_r * nw1.w
            };
            reinterpret_cast<uint4 *>(norm_out + static_cast<size_t>(tok) * kHidden)[idx] = pack_bf16x8(o);
        }
    }
}

/* ==================== 4D. Direct-UMA 48-SM Fused AR-Wait + Reduce4 + routes9_combine + ResNorm (+ Aux Tap) ==================== */
/*
 * Combines `uma_wait_decode_ack_prefetch` + exact rank-order 4-peer `bf16_reduce4_u4_exact`
 * directly into `routes9_combine + post_ffn_residual_norm_fp32 (+ optional DSpark aux tap)`
 * for `OP_ALLREDUCE` on `[M, 9, 8192]` BF16 (e.g. M <= 2 and M = 3 decode paths):
 * eliminates intermediate `d_routes9` / `d_routes9_r` DRAM passes!
 */
static __global__ void __launch_bounds__(512, 1)
k_decode_wait_reduce_r9_combine_resnorm_48sm(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    const float *__restrict__ shared_out_norm,           /* [8192] F32 */
    const float *__restrict__ expert_out_norm,           /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids,                /* [M, 8] int32 */
    const float *__restrict__ topk_w,                    /* [M, 8] F32 */
    float *__restrict__ residual,                        /* [M, 8192] F32 (in-place update) */
    const float *__restrict__ post_ffn_w,                /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,      /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,         /* [8192] F32 */
    const float *__restrict__ next_norm_w,               /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out,                /* optional [M, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_5x8192,              /* optional [M, 5, 8192] BF16 */
    int tap_idx,                                         /* 0..4 or <0 to skip tap */
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target = uma_wait_decode_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t slot = target & (kUmaSlots - 1u);

    const int b    = static_cast<int>(blockIdx.x);   /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y);  /* 0..M-1 */
    const int lane = static_cast<int>(threadIdx.x);  /* 0..31 */
    int start = 0, len = 0;
    tile48_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane;              /* 0..1023 when active */
    const size_t f4_off = static_cast<size_t>(idx) * 2;

    int ids[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ids[k] = __ldg(topk_ids + static_cast<size_t>(tok) * 8 + k);
    }

    if (active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            prefetch_l2(expert_out_norm + static_cast<size_t>(ids[k]) * kHidden + pf_off);
        }
        if (tok == 0) {
            prefetch_l2(shared_out_norm + pf_off);
            prefetch_l2(post_ffn_w + pf_off);
            prefetch_l2(post_ffn_branch_coef + pf_off);
            prefetch_l2(post_ffn_res_coef + pf_off);
            if (next_norm_w) prefetch_l2(next_norm_w + pf_off);
        }
    }

    const uint8_t *tx_base = uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride;
    const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;
    const uint4 *v0 = reinterpret_cast<const uint4 *>((rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride));
    const uint4 *v1 = reinterpret_cast<const uint4 *>((rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride));
    const uint4 *v2 = reinterpret_cast<const uint4 *>((rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride));
    const uint4 *v3 = reinterpret_cast<const uint4 *>((rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride));

    /* Stage 1: Direct-UMA 4-peer exact BF16 reduce into registers + per-CTA sum-of-squares */
    uint4 r9[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        float sq = 0.0f;
        if (active) {
            const size_t row_off = (static_cast<size_t>(tok) * 9 + s) * kVec8 + idx;
            const uint4 p0 = __ldcg(v0 + row_off);
            const uint4 p1 = __ldcg(v1 + row_off);
            const uint4 p2 = __ldcg(v2 + row_off);
            const uint4 p3 = __ldcg(v3 + row_off);
            r9[s] = bf16_reduce4_u4_exact(p0, p1, p2, p3);
            float v[8];
            unpack_bf16x8(r9[s], v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        }
        sq = warp_xor_sum(sq);
        if (lane == 0) g_uma_r9rn_part_sq[tok][s][b] = sq;
    }

    cta48_barrier_block_gpu(&g_uma_r9rn_bar[0], lane);

    float inv_s[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        const float tot = reduce48_sum(g_uma_r9rn_part_sq[tok][s], lane);
        inv_s[s] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
    }

    /* Stage 2: Exact BF16-parity routes9 combine directly from registers -> br[8] + branch sum-of-squares */
    float br[8];
    float b_sq = 0.0f;
    if (active) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wk = __ldg(topk_w + static_cast<size_t>(tok) * 8 + k) * inv_s[k + 1];
            const float4 *sc4 = reinterpret_cast<const float4 *>(
                expert_out_norm + static_cast<size_t>(ids[k]) * kHidden);
            float ev[8];
            unpack_bf16x8(r9[k + 1], ev);
            const float4 s0 = __ldg(sc4 + f4_off + 0);
            const float4 s1 = __ldg(sc4 + f4_off + 1);
            acc[0] += (ev[0] * wk) * s0.x;
            acc[1] += (ev[1] * wk) * s0.y;
            acc[2] += (ev[2] * wk) * s0.z;
            acc[3] += (ev[3] * wk) * s0.w;
            acc[4] += (ev[4] * wk) * s1.x;
            acc[5] += (ev[5] * wk) * s1.y;
            acc[6] += (ev[6] * wk) * s1.z;
            acc[7] += (ev[7] * wk) * s1.w;
        }

        float shv[8];
        unpack_bf16x8(r9[0], shv);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
        const float4 ss0 = __ldg(sh_sc4 + f4_off + 0);
        const float4 ss1 = __ldg(sh_sc4 + f4_off + 1);
        const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mf = bf16r(acc[j]);
            const float sf = bf16r(shv[j] * inv_s[0] * ss[j]);
            br[j] = bf16r(mf + sf);
            b_sq = fmaf(br[j], br[j], b_sq);
        }
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_uma_r9rn_part_b_sq[tok][b] = b_sq;

    cta48_barrier_block_gpu(&g_uma_r9rn_bar[1], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_uma_r9rn_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    /* Stage 3: Spherical FP32 residual update + optional DSpark aux_5x8192 tap */
    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

        const float4 r0  = r_f4[f4_off + 0];
        const float4 r1  = r_f4[f4_off + 1];
        const float4 pw0 = __ldg(pw4 + f4_off + 0);
        const float4 pw1 = __ldg(pw4 + f4_off + 1);
        const float4 bc0 = __ldg(bc4 + f4_off + 0);
        const float4 bc1 = __ldg(bc4 + f4_off + 1);
        const float4 rc0 = __ldg(rc4 + f4_off + 0);
        const float4 rc1 = __ldg(rc4 + f4_off + 1);

        nr[0] = bc0.x * (br[0] * inv_b * pw0.x) + rc0.x * r0.x;
        nr[1] = bc0.y * (br[1] * inv_b * pw0.y) + rc0.y * r0.y;
        nr[2] = bc0.z * (br[2] * inv_b * pw0.z) + rc0.z * r0.z;
        nr[3] = bc0.w * (br[3] * inv_b * pw0.w) + rc0.w * r0.w;
        nr[4] = bc1.x * (br[4] * inv_b * pw1.x) + rc1.x * r1.x;
        nr[5] = bc1.y * (br[5] * inv_b * pw1.y) + rc1.y * r1.y;
        nr[6] = bc1.z * (br[6] * inv_b * pw1.z) + rc1.z * r1.z;
        nr[7] = bc1.w * (br[7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[f4_off + 0] = make_float4(nr[0], nr[1], nr[2], nr[3]);
        r_f4[f4_off + 1] = make_float4(nr[4], nr[5], nr[6], nr[7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(nr);
        }
    }

    /* Stage 4: Next-layer RMSNorm -> norm_out (uniform branch across all 48 CTAs!) */
    if (norm_out && next_norm_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_uma_r9rn_part_r_sq[tok][b] = r_sq;

        cta48_barrier_block_gpu(&g_uma_r9rn_bar[2], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_uma_r9rn_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_norm_w);
            const float4 nw0  = __ldg(nw4 + f4_off + 0);
            const float4 nw1  = __ldg(nw4 + f4_off + 1);
            const float o[8] = {
                nr[0] * inv_r * nw0.x, nr[1] * inv_r * nw0.y,
                nr[2] * inv_r * nw0.z, nr[3] * inv_r * nw0.w,
                nr[4] * inv_r * nw1.x, nr[5] * inv_r * nw1.y,
                nr[6] * inv_r * nw1.z, nr[7] * inv_r * nw1.w
            };
            reinterpret_cast<uint4 *>(norm_out + static_cast<size_t>(tok) * kHidden)[idx] = pack_bf16x8(o);
        }
    }
}

} /* namespace ergo_decode_sharded */

/* ==================== Host Launch Wrappers ==================== */

/*
 * 1. Single-launch 48-SM fused routes9_combine + post_ffn_residual_norm_fp32 (+ optional DSpark aux tap)
 *    on M_loc tokens (H == 8192). Strictly NO PDL overlap (guarantees zero barrier race).
 */
static inline void ergo_decode_r9_combine_resnorm_sharded_h8192(
    const __nv_bfloat16 *routes9_sh,
    const float *shared_out_norm,
    const float *expert_out_norm,
    const int32_t *topk_ids_sh,
    const float *topk_w_sh,
    float *d_residual_sh,
    const float *post_ffn_norm,
    const float *post_ffn_branch_coef,
    const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_sh,
    __nv_bfloat16 *d_aux_sh,
    int tap_idx,
    int M_loc,
    float eps,
    cudaStream_t stream
) {
    if (M_loc <= 0) return;
    if (M_loc <= ergo_decode_sharded::kMaxShardedM) {
        ergo_decode_sharded::k_decode_r9_combine_resnorm_48sm_h8192
            <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M_loc)), 0, stream>>>(
                routes9_sh, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
                d_residual_sh, post_ffn_norm, post_ffn_branch_coef, post_ffn_res_coef,
                next_norm_w, d_norm_sh, d_aux_sh, tap_idx, eps);
    } else {
        ergo_decode_sharded::k_decode_r9_combine_resnorm_1cta_h8192
            <<<dim3(static_cast<unsigned int>(M_loc)), dim3(256u), 0, stream>>>(
                routes9_sh, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
                d_residual_sh, post_ffn_norm, post_ffn_branch_coef, post_ffn_res_coef,
                next_norm_w, d_norm_sh, d_aux_sh, tap_idx, eps);
    }
}

/*
 * 2. Single-pass 48-SM fused routes9_combine (`d_routes9_r -> d_norm_sh`, H == 8192).
 *    Drop-in replacement for 2-kernel `ergo_moe_routes9_combine_bf16` (18-CTA RMS + re-read combine).
 */
static inline void ergo_decode_r9_combine_fused_48sm(
    const __nv_bfloat16 *routes9_sh,
    const float *shared_out_norm,
    const float *expert_out_norm,
    const int32_t *topk_ids_sh,
    const float *topk_w_sh,
    __nv_bfloat16 *out_sh,
    int M_loc,
    float eps,
    cudaStream_t stream
) {
    if (M_loc <= 0) return;
    if (M_loc <= ergo_decode_sharded::kMaxShardedM) {
        ergo_decode_sharded::k_decode_r9_combine_48sm_h8192
            <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M_loc)), 0, stream>>>(
                routes9_sh, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh, out_sh, eps);
    } else {
        ergo_decode_sharded::k_decode_r9_combine_1cta_h8192
            <<<dim3(static_cast<unsigned int>(M_loc)), dim3(256u), 0, stream>>>(
                routes9_sh, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh, out_sh, eps);
    }
}

/*
 * 3. 48-SM fused residual_norm_fp32 (+ optional DSpark `d_aux_5x8192` tap when `tap_idx >= 0`, H == 8192).
 */
static inline void ergo_decode_resnorm_48sm_h8192(
    float *d_residual_sh,
    const __nv_bfloat16 *d_branch_sh,
    const float *post_norm_w,
    const float *branch_coef,
    const float *res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_sh,
    __nv_bfloat16 *d_aux_5x8192,
    int tap_idx,
    int M_loc,
    float eps,
    cudaStream_t stream
) {
    if (M_loc <= 0) return;
    if (M_loc <= ergo_decode_sharded::kMaxShardedM) {
        ergo_decode_sharded::k_decode_resnorm_48sm_h8192
            <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M_loc)), 0, stream>>>(
                d_residual_sh, d_branch_sh, post_norm_w, branch_coef, res_coef,
                next_norm_w, d_norm_sh, d_aux_5x8192, tap_idx, eps);
    } else {
        ergo_decode_sharded::k_decode_resnorm_1cta_h8192
            <<<dim3(static_cast<unsigned int>(M_loc)), dim3(256u), 0, stream>>>(
                d_residual_sh, d_branch_sh, post_norm_w, branch_coef, res_coef,
                next_norm_w, d_norm_sh, d_aux_5x8192, tap_idx, eps);
    }
}

/*
 * Backward-compatible 48-SM wrapper for existing callers without aux tap.
 */
static inline void ergo_decode_resnorm_sharded_h8192(
    float *d_residual_sh,
    const __nv_bfloat16 *d_branch_sh,
    const float *post_norm_w,
    const float *branch_coef,
    const float *res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_sh,
    int M_loc,
    float eps,
    cudaStream_t stream
) {
    ergo_decode_resnorm_48sm_h8192(
        d_residual_sh, d_branch_sh, post_norm_w, branch_coef, res_coef,
        next_norm_w, d_norm_sh, nullptr, -1, M_loc, eps, stream);
}

/*
 * 4A. Direct-UMA 48-SM Fused RS-Wait + 4-way BF16 Reduce + r9_combine + AG Ring Doorbell.
 *     Requires prior `OP_REDUCESCATTER_NU` copy/ring (slots=9, row_bytes=16384) and M in [1..16].
 */
static inline void ergo_decode_wait_reduce_r9_combine_ring_ag_48sm(
    const ErgoDecodeUmaDesc &uma,
    int M,
    int c_tok_off,
    int c_val,
    const float *shared_out_norm,
    const float *expert_out_norm,
    const int32_t *topk_ids_sh,
    const float *topk_w_sh,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M <= 0 || M > ergo_decode_sharded::kMaxShardedM) return;
    const size_t self_tx_off = static_cast<size_t>(c_tok_off) * 9u * static_cast<size_t>(ergo_decode_sharded::kHidden) * 2u;
    const uint32_t ag_shard_bytes = static_cast<uint32_t>(((M + 3) / 4) * ergo_decode_sharded::kHidden * 2);
    const unsigned int block_y = (c_val > 0) ? static_cast<unsigned int>(c_val) : 1u;
    ergo_decode_sharded::k_decode_wait_reduce_r9_combine_ring_ag_48sm
        <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, block_y), 0, stream>>>(
            reinterpret_cast<volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            self_tx_off,
            c_val,
            ag_shard_bytes,
            shared_out_norm,
            expert_out_norm,
            topk_ids_sh,
            topk_w_sh,
            eps,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}

/*
 * 4B. Direct-UMA 48-SM Fused AG-Wait + Non-Uniform Gather + ResNorm (+ optional DSpark aux tap).
 *     Pairs directly after `ergo_decode_wait_reduce_r9_combine_ring_ag_48sm` for M in [1..16].
 */
static inline void ergo_decode_wait_gather_resnorm_48sm(
    const ErgoDecodeUmaDesc &uma,
    int M,
    float *d_residual,
    const float *post_norm_w,
    const float *branch_coef,
    const float *res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_out,
    __nv_bfloat16 *d_aux_5x8192,
    int tap_idx,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M <= 0 || M > ergo_decode_sharded::kMaxShardedM) return;
    ergo_decode_sharded::k_decode_wait_gather_resnorm_48sm
        <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M)), 0, stream>>>(
            reinterpret_cast<const volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            M,
            d_residual,
            post_norm_w,
            branch_coef,
            res_coef,
            next_norm_w,
            d_norm_out,
            d_aux_5x8192,
            tap_idx,
            eps,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}

/*
 * 4C. Direct-UMA 48-SM Fused AR/RS-Wait + 4-way BF16 Reduce + ResNorm (+ optional DSpark aux tap).
 *     Eliminates `d_wo_red` for `wo` (64x/step) and Layer-0 FFN (1x/step) when M_loc in [1..16].
 */
static inline void ergo_decode_wait_reduce_resnorm_48sm(
    const ErgoDecodeUmaDesc &uma,
    int M_loc,
    size_t self_tx_byte_off,
    float *d_residual,
    const float *post_norm_w,
    const float *branch_coef,
    const float *res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_out,
    __nv_bfloat16 *d_aux_5x8192,
    int tap_idx,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M_loc <= 0 || M_loc > ergo_decode_sharded::kMaxShardedM) return;
    ergo_decode_sharded::k_decode_wait_reduce_resnorm_48sm
        <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M_loc)), 0, stream>>>(
            reinterpret_cast<const volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            self_tx_byte_off,
            d_residual,
            post_norm_w,
            branch_coef,
            res_coef,
            next_norm_w,
            d_norm_out,
            d_aux_5x8192,
            tap_idx,
            eps,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}

/*
 * 4D. Direct-UMA 48-SM Fused AR-Wait + 4-way BF16 Reduce + routes9_combine + post_ffn_resnorm (+ aux tap).
 *     For OP_ALLREDUCE on [M, 9, 8192] BF16 (e.g. M <= 2 and M = 3 non-SP decode paths):
 *     eliminates intermediate `d_routes9` / `d_routes9_r` DRAM passes!
 */
static inline void ergo_decode_wait_reduce_r9_combine_resnorm_48sm(
    const ErgoDecodeUmaDesc &uma,
    int M,
    const float *shared_out_norm,
    const float *expert_out_norm,
    const int32_t *topk_ids,
    const float *topk_w,
    float *d_residual,
    const float *post_ffn_norm,
    const float *post_ffn_branch_coef,
    const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_out,
    __nv_bfloat16 *d_aux_5x8192,
    int tap_idx,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M <= 0 || M > ergo_decode_sharded::kMaxShardedM) return;
    ergo_decode_sharded::k_decode_wait_reduce_r9_combine_resnorm_48sm
        <<<dim3(ergo_decode_sharded::kNumSMs), dim3(32u, static_cast<unsigned int>(M)), 0, stream>>>(
            reinterpret_cast<const volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            shared_out_norm,
            expert_out_norm,
            topk_ids,
            topk_w,
            d_residual,
            post_ffn_norm,
            post_ffn_branch_coef,
            post_ffn_res_coef,
            next_norm_w,
            d_norm_out,
            d_aux_5x8192,
            tap_idx,
            eps,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}
