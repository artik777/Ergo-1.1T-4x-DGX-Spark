#pragma once
/*
 * hstripe_combine_ops.cuh — 48-SM Direct-UMA `hstripe` Decode & Prefill Combine / Gather-ResNorm Kernels
 * for Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (SM121 / GB10, 48 SMs, 24 MiB L2, 273 GB/s UMA).
 *
 * Strictly 100% lossless, STACK:0 LOCAL:0, CUDA-Graph capture & replay safe, zero external headers
 * (no collision with `decode_fused_sharded_ops.cuh` or `prefill_fast_ops.cuh`).
 *
 * Decode `hstripe` Direct-UMA 48-SM Ops (TP4: H=8192, H_local=2048/rank, top_k=8):
 *   1. `ergo_hstripe_wait_ag1_pack_xs_48sm`:
 *        - Block-0 UMA wait for AG1 (`xs_r [M, 2048]` BF16 + `xd_r [M, 8, 1024]` FP16) with paced
 *          dual-region L2 prefetch of `DOWN` weights on up to 16 follower CTAs.
 *        - Optional zero-overhead copy of `xs [4, M, 2048]` BF16 -> contiguous `d_sh_up_full [M, 8192]`
 *          BF16 (<= 256 KiB L2-hot) for `shared_down [8192 -> 2048/rank]`.
 *        - Optional zeroing of `d_sum_sq [M, 9]` F32 before Stage 2 `DOWN` + `shared_down`.
 *   2. `ergo_hstripe_shared_sumsq_kernel` / `ergo_hstripe_shared_sumsq`:
 *        - Computes `sum_sq_r[m, 0]` (`shared_down` `[M, 2048]` BF16) into `d_sum_sq[M, 9]` F32
 *          (works for both decode M=1..16 and prefill M=5360; 0 atomics, 100% deterministic).
 *        - Plus `ergo_hstripe_copy_sumsq_ring_ag2` (1-CTA inline AG2 TX copy + OP_ALLGATHER doorbell).
 *   3. `ergo_hstripe_wait_sumsq_combine_to_tx_48sm`:
 *        - Waits for inline AG2 (`sum_sq [4, M, 9]` F32, 36 B/tok) with optional paced L2 prefetch.
 *        - Computes exact deterministic `inv_rms[m, s] = rsqrtf((((S0+S1)+S2)+S3) / 8192.0f + eps)`
 *          (ZERO inter-CTA GPU barrier needed!).
 *        - Combines L2-hot `y_r [M, 8, 2048]` + `sh_dn_r [M, 2048]` with `expert_out_norm [256, 2048]`
 *          (or `[256, 8192]` via `norm_stride`) + `shared_out_norm [2048]` + `topk_w [M, 8]`.
 *        - Writes `moe_out_r [M, 2048]` BF16 directly into the next `uma_tx_dev` slot (and optionally
 *          rings AG3 `OP_ALLGATHER` doorbell from the 48th CTA!).
 *   4. `ergo_hstripe_wait_ag3_resnorm_48sm`:
 *        - Waits for AG3 (`moe_out [4, M, 2048]` BF16) with paced L2 prefetch of `L+1.wqkv`.
 *        - Concatenates `[4, M, 2048] -> [M, 8192]` directly in registers (zero intermediate buffer!),
 *          applies FP32 residual + `post_ffn_norm` + branch/res coefs + `next_attn_norm` + optional
 *          DSpark aux tap (`d_aux_5x8192`, `tap_idx >= 0`) in ONE 48-SM kernel.
 *
 * Prefill `hstripe` SP Combine & Big-A2A Gather-ResNorm Ops:
 *   5. `ergo_hstripe_prefill_combine_2048`:
 *        - Local `[M, 2048]` combine after `Big-AG(sum_sq)` -> `moe_out_r [M, 2048]` BF16 (1 CTA/tok).
 *   6. `ergo_hstripe_prefill_a2a_gather_resnorm`:
 *        - Gathers `[4, M_sh, 2048] -> [M_sh, 8192]` (from contiguous buffer or 4 peer pointers)
 *          + FP32 residual + `post_ffn_norm` + branch/res coefs + `next_attn_norm` + optional BF16
 *          output + optional per-token FP8 output (`norm_fp8` + `norm_scale`) + optional aux tap!
 */

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Binary-identical 56-byte POD descriptor matching `comm/rdma_fabric.cu::ergo_rdma_fill_decode_uma_desc`
 * and `decode_fused_sharded_ops.cuh::ErgoDecodeUmaDesc` without symbol collision.
 */
struct ErgoHstripeUmaDesc {
    void     *ctrl_dev;       /* ControlBlock* on device (UMA mapped; NULL in standalone offline test) */
    uint32_t *d_gpu_sync;     /* [0]=gpu_ack_seq, [1]=gpu_dev_seq, [2]=gpu_done_counter */
    uint8_t  *uma_tx_dev;     /* r->uma_dev */
    uint8_t  *uma_rx_dev;     /* r->uma_rx_dev */
    size_t    tx_slot_stride; /* r->tx_slot_stride */
    size_t    rx_slot_stride; /* r->rx_slot_stride */
    int       rank;           /* 0..3 */
    uint32_t  pf_sleep_ns;    /* paced L2 prefetch nanosleep (default 256) */
};
static_assert(sizeof(ErgoHstripeUmaDesc) == 56, "ErgoHstripeUmaDesc size mismatch");
static_assert(offsetof(ErgoHstripeUmaDesc, rx_slot_stride) == 40, "rx_slot_stride offset mismatch");

namespace ergo_hstripe_ops {

static constexpr int      kHidden            = 8192;
static constexpr int      kHiddenLocal       = 2048;
static constexpr int      kVec8Full          = 1024; /* 8192 / 8 */
static constexpr int      kVec8Local         = 256;  /* 2048 / 8 */
static constexpr int      kMaxBarM           = 16;
static constexpr int      kNumSMs            = 48;
static constexpr uint32_t kUmaSlots          = 2u;
static constexpr uint32_t kUmaMaxWorld       = 4u;
static constexpr uint32_t kUmaPfMaxFollowers = 16u;

/* Exact uint32_t word offsets in `comm/rdma_fabric.cu::ControlBlock` */
static constexpr int      kCtrlReqSeqIdx     = 0;
static constexpr int      kCtrlOpKindIdx     = 1;
static constexpr int      kCtrlNbytesIdx     = 2;
static constexpr int      kCtrlSlotIdx       = 3;
static constexpr int      kCtrlAckSeqIdx     = 16;
static constexpr uint32_t kOpAllGather       = 3u;

/* 48-SM tile decomposition for H = 8192 (1024 vec8): 16 x 24 + 32 x 20 = 1024 */
static __device__ __forceinline__ void tile48_h8192_range(int b, int &start, int &len) {
    if (b < 16) {
        start = b * 24;
        len   = 24;
    } else {
        start = 384 + (b - 16) * 20;
        len   = 20;
    }
}

/* 48-SM tile decomposition for H_local = 2048 (256 vec8): 16 x 6 + 32 x 5 = 256 */
static __device__ __forceinline__ void tile48_h2048_range(int b, int &start, int &len) {
    if (b < 16) {
        start = b * 6;
        len   = 6;
    } else {
        start = 96 + (b - 16) * 5;
        len   = 5;
    }
}

static __device__ __forceinline__ float warp_xor_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_xor_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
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

static __device__ __forceinline__ float block256_reduce_max(float v, float *smem) {
    v = warp_xor_max(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, smem[w]);
    __syncthreads();
    return m;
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

static __device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

static __device__ __forceinline__ void prefetch_l2(const void *p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

static __device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t *addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

static __device__ __forceinline__ void st_release_gpu(uint32_t *addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

static __device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *addr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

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

static __device__ __forceinline__ float reduce48_sum(const float *part48, int lane) {
    float v = __ldcg(part48 + lane);
    if (lane < 16) v += __ldcg(part48 + lane + 32);
    return warp_xor_sum(v);
}

/*
 * Block-0-only UMA host polling + optional paced dual-region L2 weight prefetch on up to 16
 * follower CTAs. When `ctrl_u32 == nullptr` (standalone test mode), immediately returns
 * `d_gpu_sync ? ld_acquire_gpu(&d_gpu_sync[1]) : 0u`.
 */
static __device__ __forceinline__ uint32_t uma_wait_hstripe_ack_prefetch(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns,
    uint32_t &s_target
) {
    if (ctrl_u32 == nullptr) {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            s_target = d_gpu_sync ? ld_acquire_gpu(&d_gpu_sync[1]) : 0u;
        }
        __syncthreads();
        return s_target;
    }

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

/* Private per-TU device reduction & barrier state for AG3 resnorm (zero collision with decode_fused_sharded_ops.cuh) */
static __device__ float    g_hs_ag3_part_b_sq[kMaxBarM][kNumSMs];
static __device__ float    g_hs_ag3_part_r_sq[kMaxBarM][kNumSMs];
static __device__ uint32_t g_hs_ag3_bar[kMaxBarM][2];

/* ==================== 1. Wait AG1 + Optional Pack xs [4, M, 2048] -> [M, 8192] + Optional Zero sum_sq ==================== */
static __global__ void __launch_bounds__(512, 1)
k_hstripe_wait_ag1_pack_xs_48sm(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    int M,
    __nv_bfloat16 *__restrict__ d_sh_up_full,   /* optional [M, 8192] BF16 */
    float *__restrict__ d_sum_sq,               /* optional [M, 9] F32 to zero before DOWN + shared_down */
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target = uma_wait_hstripe_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t slot = target & (kUmaSlots - 1u);

    if (d_sum_sq != nullptr && blockIdx.x == 0) {
        const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
        const int nthreads = static_cast<int>(blockDim.x * blockDim.y);
        const int total = M * 9;
        for (int i = tid; i < total; i += nthreads) {
            d_sum_sq[i] = 0.0f;
        }
    }

    if (d_sh_up_full != nullptr) {
        const int b    = static_cast<int>(blockIdx.x);
        const int lane = static_cast<int>(threadIdx.x);
        int start = 0, len = 0;
        tile48_h8192_range(b, start, len);
        if (lane < len) {
            const int idx       = start + lane; /* 0..1023 */
            const int src_rank  = idx >> 8;     /* 0..3 */
            const int local_idx = idx & 255;    /* 0..255 */

            const uint8_t *tx_base = uma_tx_dev ? (uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride) : nullptr;
            const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;
            const uint8_t *peer    = (tx_base != nullptr && src_rank == rank)
                ? tx_base
                : (rx_base + static_cast<size_t>(src_rank) * rx_slot_stride);
            const uint4 *src_u4 = reinterpret_cast<const uint4 *>(peer);
            uint4 *dst_u4       = reinterpret_cast<uint4 *>(d_sh_up_full);

            for (int tok = static_cast<int>(threadIdx.y); tok < M; tok += static_cast<int>(blockDim.y)) {
                dst_u4[static_cast<size_t>(tok) * kVec8Full + idx] =
                    __ldcg(src_u4 + static_cast<size_t>(tok) * kVec8Local + local_idx);
            }
        }
    }
}

/* ==================== 2. Shared-Down Local Sum-of-Squares (`sh_dn_r [M, 2048]` -> `d_sum_sq[m, 0]`) ==================== */
static __global__ void __launch_bounds__(256, 4)
ergo_hstripe_shared_sumsq_kernel(
    const __nv_bfloat16 *__restrict__ sh_dn_r,  /* [M, 2048] BF16 */
    float *__restrict__ d_sum_sq,               /* [M, 9] F32 (writes slot 0) */
    int M
) {
    __shared__ float smem[8];
    const int t = static_cast<int>(threadIdx.x);
    for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
        const uint4 *p4 = reinterpret_cast<const uint4 *>(sh_dn_r + static_cast<size_t>(tok) * kHiddenLocal);
        float v[8];
        unpack_bf16x8(p4[t], v);
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        const float tot = block256_reduce_sum(sq, smem);
        if (t == 0) d_sum_sq[static_cast<size_t>(tok) * 9] = tot;
    }
}

/* Optional 1-CTA helper: copy `d_sum_sq [M, 9]` F32 to next UMA TX slot and ring inline OP_ALLGATHER (AG2) */
static __global__ void __launch_bounds__(256, 1)
k_hstripe_copy_sumsq_ring_ag2(
    volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const float *__restrict__ d_sum_sq,
    int M
) {
    __shared__ uint32_t s_next_seq;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const uint32_t cur = ld_acquire_gpu(&d_gpu_sync[1]);
        s_next_seq = cur + 1u;
    }
    __syncthreads();
    const uint32_t next_seq = s_next_seq;
    const uint32_t slot     = next_seq & (kUmaSlots - 1u);
    float *dst              = reinterpret_cast<float *>(uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride);
    const int total         = M * 9;
    for (int i = tid; i < total; i += static_cast<int>(blockDim.x)) {
        dst[i] = d_sum_sq[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq) : "memory");
        if (ctrl_u32 != nullptr) {
            ctrl_u32[kCtrlOpKindIdx] = kOpAllGather;
            ctrl_u32[kCtrlNbytesIdx] = static_cast<uint32_t>(total * sizeof(float));
            ctrl_u32[kCtrlSlotIdx]   = slot;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ctrl_u32 + kCtrlReqSeqIdx), "r"(next_seq) : "memory");
        }
    }
}

/* ==================== 3. Wait AG2 (sum_sq) + Local [M, 2048] Combine -> Next UMA TX Slot (+ Optional Ring AG3) ==================== */
static __global__ void __launch_bounds__(512, 1)
k_hstripe_wait_sumsq_combine_to_tx_48sm(
    volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    int M,
    const __nv_bfloat16 *__restrict__ y_r,              /* [M, 8, 2048] BF16 (or [M, 9, 2048] if y_slot_offset==1) */
    int y_slot_offset,                                  /* 0 for [M, 8, 2048], 1 for [M, 9, 2048] */
    const __nv_bfloat16 *__restrict__ sh_dn_r,          /* [M, 2048] BF16 */
    const float *__restrict__ shared_out_norm,          /* [2048] F32 (or [8192] if norm_stride==8192) */
    const float *__restrict__ expert_out_norm,          /* [256, 2048] F32 (or [256, 8192] if norm_stride==8192) */
    int norm_stride,                                    /* 2048 (pre-sliced) or 8192 (full) */
    const int32_t *__restrict__ topk_ids,               /* [M, 8] int32 */
    const float *__restrict__ topk_w,                   /* [M, 8] F32 */
    __nv_bfloat16 *__restrict__ direct_out_r,           /* optional direct [M, 2048] BF16 when uma_tx_dev==NULL */
    const float *__restrict__ direct_sumsq_4rank,       /* optional [4, M, 9] F32 when uma_rx_dev==NULL */
    int ring_ag3,                                       /* 1: 48th CTA flushes + rings OP_ALLGATHER for AG3 */
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target   = uma_wait_hstripe_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t ag2_slot = target & (kUmaSlots - 1u);
    const uint32_t next_seq = target + 1u;
    const uint32_t ag3_slot = next_seq & (kUmaSlots - 1u);

    const int b    = static_cast<int>(blockIdx.x); /* 0..47 */
    const int lane = static_cast<int>(threadIdx.x); /* 0..31 */
    int start = 0, len = 0;
    tile48_h2048_range(b, start, len);
    const bool active = (lane < len);

    if (active) {
        const int idx       = start + lane; /* 0..255 */
        const int norm_col0 = (norm_stride == kHidden) ? (rank * kHiddenLocal) : 0;
        const size_t f4_off = static_cast<size_t>(norm_col0 + idx * 8) >> 2;
        const int y_row_slots = 8 + y_slot_offset;

        const float *ss0_p, *ss1_p, *ss2_p, *ss3_p;
        if (uma_rx_dev != nullptr) {
            const uint8_t *tx_base = uma_tx_dev ? (uma_tx_dev + static_cast<size_t>(ag2_slot) * tx_slot_stride) : nullptr;
            const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(ag2_slot) * kUmaMaxWorld * rx_slot_stride;
            ss0_p = reinterpret_cast<const float *>((tx_base != nullptr && rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride));
            ss1_p = reinterpret_cast<const float *>((tx_base != nullptr && rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride));
            ss2_p = reinterpret_cast<const float *>((tx_base != nullptr && rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride));
            ss3_p = reinterpret_cast<const float *>((tx_base != nullptr && rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride));
        } else {
            const size_t rank_stride = static_cast<size_t>(M) * 9u;
            ss0_p = direct_sumsq_4rank + 0 * rank_stride;
            ss1_p = direct_sumsq_4rank + 1 * rank_stride;
            ss2_p = direct_sumsq_4rank + 2 * rank_stride;
            ss3_p = direct_sumsq_4rank + 3 * rank_stride;
        }

        uint4 *out_u4 = reinterpret_cast<uint4 *>(
            (direct_out_r != nullptr)
                ? reinterpret_cast<uint8_t *>(direct_out_r)
                : (uma_tx_dev + static_cast<size_t>(ag3_slot) * tx_slot_stride));

        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
        const float4 shs0    = __ldg(sh_sc4 + f4_off + 0);
        const float4 shs1    = __ldg(sh_sc4 + f4_off + 1);
        const float sh_sc[8] = {shs0.x, shs0.y, shs0.z, shs0.w, shs1.x, shs1.y, shs1.z, shs1.w};

        for (int tok = static_cast<int>(threadIdx.y); tok < M; tok += static_cast<int>(blockDim.y)) {
            const size_t ss_tok = static_cast<size_t>(tok) * 9u;
            float inv_s[9];
            #pragma unroll
            for (int s = 0; s < 9; ++s) {
                const float r0 = __ldcg(ss0_p + ss_tok + s);
                const float r1 = __ldcg(ss1_p + ss_tok + s);
                const float r2 = __ldcg(ss2_p + ss_tok + s);
                const float r3 = __ldcg(ss3_p + ss_tok + s);
                const float tot = __fadd_rn(__fadd_rn(__fadd_rn(r0, r1), r2), r3);
                inv_s[s] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
            }

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int eid   = __ldg(topk_ids + static_cast<size_t>(tok) * 8 + k);
                const float wk  = __ldg(topk_w + static_cast<size_t>(tok) * 8 + k) * inv_s[k + 1];
                const uint4 *yp = reinterpret_cast<const uint4 *>(
                    y_r + (static_cast<size_t>(tok) * y_row_slots + k + y_slot_offset) * kHiddenLocal);
                float ev[8];
                unpack_bf16x8(yp[idx], ev);
                const float4 *sc4 = reinterpret_cast<const float4 *>(
                    expert_out_norm + static_cast<size_t>(eid) * norm_stride);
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

            const uint4 *sh_p = reinterpret_cast<const uint4 *>(sh_dn_r + static_cast<size_t>(tok) * kHiddenLocal);
            float shv[8];
            unpack_bf16x8(sh_p[idx], shv);

            float res[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float mf = bf16r(acc[j]);
                const float sf = bf16r(shv[j] * inv_s[0] * sh_sc[j]);
                res[j] = mf + sf;
            }
            out_u4[static_cast<size_t>(tok) * kVec8Local + idx] = pack_bf16x8(res);
        }
    }

    if (ring_ag3 != 0 && ctrl_u32 != nullptr && d_gpu_sync != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            __threadfence_system();
            const uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
            if (prev + 1u == gridDim.x) {
                atomicExch(&d_gpu_sync[2], 0u);
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq) : "memory");
                ctrl_u32[kCtrlOpKindIdx] = kOpAllGather;
                ctrl_u32[kCtrlNbytesIdx] = static_cast<uint32_t>(static_cast<size_t>(M) * kHiddenLocal * 2u);
                ctrl_u32[kCtrlSlotIdx]   = ag3_slot;
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ctrl_u32 + kCtrlReqSeqIdx), "r"(next_seq) : "memory");
            }
        }
    }
}

/* ==================== 4. Wait AG3 (moe_out [4, M, 2048]) + Concat [M, 8192] + ResNorm (+ Aux Tap) ==================== */
static __global__ void __launch_bounds__(512, 1)
k_hstripe_wait_ag3_resnorm_48sm(
    const volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    float *__restrict__ residual,                /* [M, 8192] F32 (in-place update) */
    const float *__restrict__ post_ffn_w,        /* [8192] F32 */
    const float *__restrict__ branch_coef,       /* [8192] F32 */
    const float *__restrict__ res_coef,          /* [8192] F32 */
    const float *__restrict__ next_attn_w,       /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out,        /* optional [M, 8192] BF16 */
    __nv_bfloat16 *__restrict__ aux_5x8192,      /* optional [M, 5, 8192] BF16 */
    int tap_idx,                                 /* 0..4 or <0 to skip */
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_target;
    const uint32_t target = uma_wait_hstripe_ack_prefetch(
        ctrl_u32, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_target);
    const uint32_t slot = target & (kUmaSlots - 1u);

    const int b    = static_cast<int>(blockIdx.x);  /* 0..47 */
    const int tok  = static_cast<int>(threadIdx.y); /* 0..M-1 */
    const int lane = static_cast<int>(threadIdx.x); /* 0..31 */
    int start = 0, len = 0;
    tile48_h8192_range(b, start, len);
    const bool active   = (lane < len);
    const int idx       = start + lane; /* 0..1023 */
    const size_t f4_off = static_cast<size_t>(idx) * 2u;

    if (tok == 0 && active && (lane & 3) == 0) {
        const size_t pf_off = static_cast<size_t>(idx) * 8u;
        prefetch_l2(post_ffn_w + pf_off);
        prefetch_l2(branch_coef + pf_off);
        prefetch_l2(res_coef + pf_off);
        if (next_attn_w) prefetch_l2(next_attn_w + pf_off);
    }

    float br[8];
    float b_sq = 0.0f;
    if (active) {
        const int src_rank  = idx >> 8;  /* 0..3 */
        const int local_idx = idx & 255; /* 0..255 */
        const uint8_t *tx_base = uma_tx_dev ? (uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride) : nullptr;
        const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;
        const uint8_t *peer    = (tx_base != nullptr && src_rank == rank)
            ? tx_base
            : (rx_base + static_cast<size_t>(src_rank) * rx_slot_stride);
        const uint4 *p_u4 = reinterpret_cast<const uint4 *>(peer) + static_cast<size_t>(tok) * kVec8Local;
        unpack_bf16x8(__ldcg(p_u4 + local_idx), br);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(br[j], br[j], b_sq);
    }
    b_sq = warp_xor_sum(b_sq);
    if (lane == 0) g_hs_ag3_part_b_sq[tok][b] = b_sq;

    cta48_barrier_gpu(&g_hs_ag3_bar[tok][0], lane);

    const float inv_b = rsqrtf(
        reduce48_sum(g_hs_ag3_part_b_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);

    float nr[8];
    if (active) {
        float4 *r_f4      = reinterpret_cast<float4 *>(residual + static_cast<size_t>(tok) * kHidden);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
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

    if (norm_out && next_attn_w) {
        float r_sq = 0.0f;
        if (active) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq = fmaf(nr[j], nr[j], r_sq);
        }
        r_sq = warp_xor_sum(r_sq);
        if (lane == 0) g_hs_ag3_part_r_sq[tok][b] = r_sq;

        cta48_barrier_gpu(&g_hs_ag3_bar[tok][1], lane);

        const float inv_r = rsqrtf(
            reduce48_sum(g_hs_ag3_part_r_sq[tok], lane) * (1.0f / static_cast<float>(kHidden)) + eps);
        if (active) {
            const float4 *nw4 = reinterpret_cast<const float4 *>(next_attn_w);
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

/* M > 16 fallback for AG3 resnorm (after wait_ag1-style wait kernel): 1 CTA/tok, 0 inter-CTA barriers */
static __global__ void __launch_bounds__(256, 2)
k_hstripe_ag3_resnorm_1cta(
    const uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    float *__restrict__ residual,
    const float *__restrict__ post_ffn_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_attn_w,
    __nv_bfloat16 *__restrict__ norm_out,
    __nv_bfloat16 *__restrict__ aux_5x8192,
    int tap_idx,
    float eps
) {
    __shared__ float smem[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x); /* 0..255 */
    const uint32_t slot = d_gpu_sync ? (ld_acquire_gpu(&d_gpu_sync[1]) & (kUmaSlots - 1u)) : 0u;

    const uint8_t *tx_base = uma_tx_dev ? (uma_tx_dev + static_cast<size_t>(slot) * tx_slot_stride) : nullptr;
    const uint8_t *rx_base = uma_rx_dev + static_cast<size_t>(slot) * kUmaMaxWorld * rx_slot_stride;

    float reg[4][8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint8_t *peer = (tx_base != nullptr && p == rank)
            ? tx_base
            : (rx_base + static_cast<size_t>(p) * rx_slot_stride);
        const uint4 *p_u4 = reinterpret_cast<const uint4 *>(peer) + static_cast<size_t>(tok) * kVec8Local;
        unpack_bf16x8(__ldcg(p_u4 + t), reg[p]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(reg[p][j], reg[p][j], b_sq);
    }
    const float inv_b = rsqrtf(block256_reduce_sum(b_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

    const size_t off  = static_cast<size_t>(tok) * kHidden;
    float4 *r_f4      = reinterpret_cast<float4 *>(residual + off);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = p * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0);
        const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0);
        const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0);
        const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        reg[p][0] = bc0.x * (reg[p][0] * inv_b * pw0.x) + rc0.x * r0.x;
        reg[p][1] = bc0.y * (reg[p][1] * inv_b * pw0.y) + rc0.y * r0.y;
        reg[p][2] = bc0.z * (reg[p][2] * inv_b * pw0.z) + rc0.z * r0.z;
        reg[p][3] = bc0.w * (reg[p][3] * inv_b * pw0.w) + rc0.w * r0.w;
        reg[p][4] = bc1.x * (reg[p][4] * inv_b * pw1.x) + rc1.x * r1.x;
        reg[p][5] = bc1.y * (reg[p][5] * inv_b * pw1.y) + rc1.y * r1.y;
        reg[p][6] = bc1.z * (reg[p][6] * inv_b * pw1.z) + rc1.z * r1.z;
        reg[p][7] = bc1.w * (reg[p][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(reg[p][0], reg[p][1], reg[p][2], reg[p][3]);
        r_f4[idx * 2 + 1] = make_float4(reg[p][4], reg[p][5], reg[p][6], reg[p][7]);

        if (aux_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(reg[p]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq = fmaf(reg[p][j], reg[p][j], r_sq);
    }

    if (norm_out && next_attn_w) {
        const float inv_r = rsqrtf(block256_reduce_sum(r_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        uint4 *o_u4       = reinterpret_cast<uint4 *>(norm_out + off);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_attn_w);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + t;
            const float4 nw0 = __ldg(nw4 + idx * 2 + 0);
            const float4 nw1 = __ldg(nw4 + idx * 2 + 1);
            const float o[8] = {
                reg[p][0] * inv_r * nw0.x, reg[p][1] * inv_r * nw0.y,
                reg[p][2] * inv_r * nw0.z, reg[p][3] * inv_r * nw0.w,
                reg[p][4] * inv_r * nw1.x, reg[p][5] * inv_r * nw1.y,
                reg[p][6] * inv_r * nw1.z, reg[p][7] * inv_r * nw1.w
            };
            o_u4[idx] = pack_bf16x8(o);
        }
    }
}

/* ==================== 5. Prefill `hstripe` Local [M, 2048] Combine (after Big-AG(sum_sq)) ==================== */
static __global__ void __launch_bounds__(256, 2)
k_hstripe_prefill_combine_2048(
    const __nv_bfloat16 *__restrict__ y_r,              /* [M, 8+y_slot_offset, 2048] BF16 */
    int y_slot_offset,                                  /* 0 or 1 */
    const __nv_bfloat16 *__restrict__ sh_dn_r,          /* [M, 2048] BF16 */
    const float *__restrict__ sum_sq_4rank,             /* [4, M, 9] F32 (contiguous Big-AG output) */
    const float *__restrict__ shared_out_norm,          /* [2048] or [8192] F32 */
    const float *__restrict__ expert_out_norm,          /* [256, 2048] or [256, 8192] F32 */
    int norm_stride,                                    /* 2048 or 8192 */
    int rank,                                           /* 0..3 (used only if norm_stride==8192) */
    const int32_t *__restrict__ topk_ids,               /* [M, 8] int32 */
    const float *__restrict__ topk_w,                   /* [M, 8] F32 */
    __nv_bfloat16 *__restrict__ out_moe_r,              /* [M, 2048] BF16 (e.g. Big-A2A TX bank) */
    int M,
    float eps
) {
    __shared__ float   s_inv[9];
    __shared__ int32_t s_ids[8];
    __shared__ float   s_w[8];

    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x); /* 0..255 -> 256 vec8 = 2048 */

    if (t < 9) {
        const size_t stride = static_cast<size_t>(M) * 9u;
        const size_t off    = static_cast<size_t>(tok) * 9u + t;
        const float r0      = sum_sq_4rank[0 * stride + off];
        const float r1      = sum_sq_4rank[1 * stride + off];
        const float r2      = sum_sq_4rank[2 * stride + off];
        const float r3      = sum_sq_4rank[3 * stride + off];
        const float tot     = __fadd_rn(__fadd_rn(__fadd_rn(r0, r1), r2), r3);
        s_inv[t]            = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
    }
    if (t < 8) {
        s_ids[t] = topk_ids[static_cast<size_t>(tok) * 8u + t];
        s_w[t]   = topk_w[static_cast<size_t>(tok) * 8u + t];
    }
    __syncthreads();

    const int norm_col0   = (norm_stride == kHidden) ? (rank * kHiddenLocal) : 0;
    const size_t f4_off   = static_cast<size_t>(norm_col0 + t * 8) >> 2;
    const int y_row_slots = 8 + y_slot_offset;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int eid   = s_ids[k];
        const float wk  = s_w[k] * s_inv[k + 1];
        const uint4 *yp = reinterpret_cast<const uint4 *>(
            y_r + (static_cast<size_t>(tok) * y_row_slots + k + y_slot_offset) * kHiddenLocal);
        float ev[8];
        unpack_bf16x8(yp[t], ev);
        const float4 *sc4 = reinterpret_cast<const float4 *>(
            expert_out_norm + static_cast<size_t>(eid) * norm_stride);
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

    const uint4 *sh_p = reinterpret_cast<const uint4 *>(sh_dn_r + static_cast<size_t>(tok) * kHiddenLocal);
    float shv[8];
    unpack_bf16x8(sh_p[t], shv);
    const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
    const float4 ss0 = __ldg(sh_sc4 + f4_off + 0);
    const float4 ss1 = __ldg(sh_sc4 + f4_off + 1);
    const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

    float res[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        res[j] = bf16r(acc[j]) + bf16r(shv[j] * s_inv[0] * ss[j]);
    }
    uint4 *o_u4 = reinterpret_cast<uint4 *>(out_moe_r + static_cast<size_t>(tok) * kHiddenLocal);
    o_u4[t] = pack_bf16x8(res);
}

/* ==================== 6. Prefill `hstripe` Big-A2A Gather-ResNorm (`[4, M_sh, 2048] -> [M_sh, 8192]`) ==================== */
/*
 * Single-pass 1-CTA/token kernel for sequence-parallel prefill after `Big-A2A(moe_out_r [M, 2048])`:
 *   - Reads `[4, M_sh, 2048]` BF16 (either contiguous `a2a_in` with `peer_stride_bf16 = M_sh * 2048`,
 *     OR 4 explicit peer pointers `p0..p3` directly from Big-MR TX/RX!) — 100% coalesced 16B loads!
 *   - Updates FP32 `residual_sh [M_sh, 8192]` in-place with `post_ffn_w`, `branch_coef`, `res_coef`.
 *   - Optional DSpark `aux_sh_5x8192` tap (`tap_idx >= 0`).
 *   - Optional next-layer RMSNorm (`next_norm_w`) writing `norm_out_bf16 [M_sh, 8192]` BF16 AND/OR
 *     fused per-token FP8 (`norm_out_fp8 [M_sh, 8192]` + `norm_out_scale [M_sh]` F32)!
 */
static __global__ void __launch_bounds__(256, 2)
k_hstripe_prefill_a2a_gather_resnorm(
    const __nv_bfloat16 *__restrict__ p0,
    const __nv_bfloat16 *__restrict__ p1,
    const __nv_bfloat16 *__restrict__ p2,
    const __nv_bfloat16 *__restrict__ p3,
    float *__restrict__ residual_sh,                /* [M_sh, 8192] F32 */
    const float *__restrict__ post_ffn_w,           /* [8192] F32 */
    const float *__restrict__ branch_coef,          /* [8192] F32 */
    const float *__restrict__ res_coef,             /* [8192] F32 */
    const float *__restrict__ next_norm_w,          /* optional [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_out_bf16,      /* optional [M_sh, 8192] BF16 */
    uint8_t *__restrict__ norm_out_fp8,             /* optional [M_sh, 8192] FP8 E4M3 */
    float *__restrict__ norm_out_scale,             /* optional [M_sh] F32 */
    __nv_bfloat16 *__restrict__ aux_sh_5x8192,      /* optional [M_sh, 5, 8192] BF16 */
    int tap_idx,
    float eps
) {
    __shared__ float smem[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(threadIdx.x); /* 0..255 */

    const __nv_bfloat16 *peers[4] = {p0, p1, p2, p3};
    float reg[4][8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 *pu4 = reinterpret_cast<const uint4 *>(peers[p] + static_cast<size_t>(tok) * kHiddenLocal);
        unpack_bf16x8(pu4[t], reg[p]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq = fmaf(reg[p][j], reg[p][j], b_sq);
    }
    const float inv_b = rsqrtf(block256_reduce_sum(b_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

    const size_t off  = static_cast<size_t>(tok) * kHidden;
    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + off);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = p * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0);
        const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0);
        const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0);
        const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        reg[p][0] = bc0.x * (reg[p][0] * inv_b * pw0.x) + rc0.x * r0.x;
        reg[p][1] = bc0.y * (reg[p][1] * inv_b * pw0.y) + rc0.y * r0.y;
        reg[p][2] = bc0.z * (reg[p][2] * inv_b * pw0.z) + rc0.z * r0.z;
        reg[p][3] = bc0.w * (reg[p][3] * inv_b * pw0.w) + rc0.w * r0.w;
        reg[p][4] = bc1.x * (reg[p][4] * inv_b * pw1.x) + rc1.x * r1.x;
        reg[p][5] = bc1.y * (reg[p][5] * inv_b * pw1.y) + rc1.y * r1.y;
        reg[p][6] = bc1.z * (reg[p][6] * inv_b * pw1.z) + rc1.z * r1.z;
        reg[p][7] = bc1.w * (reg[p][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(reg[p][0], reg[p][1], reg[p][2], reg[p][3]);
        r_f4[idx * 2 + 1] = make_float4(reg[p][4], reg[p][5], reg[p][6], reg[p][7]);

        if (aux_sh_5x8192 && tap_idx >= 0) {
            uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                aux_sh_5x8192 + (static_cast<size_t>(tok) * 5 + static_cast<size_t>(tap_idx)) * kHidden);
            aux_u4[idx] = pack_bf16x8(reg[p]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq = fmaf(reg[p][j], reg[p][j], r_sq);
    }

    const bool want_bf16 = (norm_out_bf16 != nullptr && next_norm_w != nullptr);
    const bool want_fp8  = (norm_out_fp8 != nullptr && norm_out_scale != nullptr && next_norm_w != nullptr);
    if (want_bf16 || want_fp8) {
        const float inv_r = rsqrtf(block256_reduce_sum(r_sq, smem) * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_norm_w);
        float amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx    = p * 256 + t;
            const float4 nw0 = __ldg(nw4 + idx * 2 + 0);
            const float4 nw1 = __ldg(nw4 + idx * 2 + 1);
            reg[p][0] = reg[p][0] * inv_r * nw0.x;
            reg[p][1] = reg[p][1] * inv_r * nw0.y;
            reg[p][2] = reg[p][2] * inv_r * nw0.z;
            reg[p][3] = reg[p][3] * inv_r * nw0.w;
            reg[p][4] = reg[p][4] * inv_r * nw1.x;
            reg[p][5] = reg[p][5] * inv_r * nw1.y;
            reg[p][6] = reg[p][6] * inv_r * nw1.z;
            reg[p][7] = reg[p][7] * inv_r * nw1.w;
            if (want_bf16) {
                reinterpret_cast<uint4 *>(norm_out_bf16 + off)[idx] = pack_bf16x8(reg[p]);
            }
            if (want_fp8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(reg[p][j]));
            }
        }
        if (want_fp8) {
            const float row_max = block256_reduce_max(amax, smem);
            const float scale   = fmaxf(row_max * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f));
            const float inv_sc  = 1.0f / scale;
            uint2 *fp8_u2       = reinterpret_cast<uint2 *>(norm_out_fp8 + off);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 256 + t;
                const uint32_t q0 = pack_e4m3x4(
                    reg[p][0] * inv_sc, reg[p][1] * inv_sc, reg[p][2] * inv_sc, reg[p][3] * inv_sc);
                const uint32_t q1 = pack_e4m3x4(
                    reg[p][4] * inv_sc, reg[p][5] * inv_sc, reg[p][6] * inv_sc, reg[p][7] * inv_sc);
                fp8_u2[idx] = make_uint2(q0, q1);
            }
            if (t == 0) norm_out_scale[tok] = scale;
        }
    }
}

} /* namespace ergo_hstripe_ops */

/* ==================== Public Host Launch Wrappers ==================== */

/*
 * 1. Wait for AG1 (`xd` + `xs`) with paced L2 prefetch of DOWN weights, optional copy of
 *    `xs [4, M, 2048]` BF16 -> `d_sh_up_full [M, 8192]` BF16, and optional zero of `d_sum_sq [M, 9]`.
 */
static inline void ergo_hstripe_wait_ag1_pack_xs_48sm(
    const ErgoHstripeUmaDesc &uma,
    int M,
    __nv_bfloat16 *d_sh_up_full,
    float *d_sum_sq,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const unsigned int block_y = (M <= ergo_hstripe_ops::kMaxBarM)
        ? static_cast<unsigned int>(M)
        : static_cast<unsigned int>(ergo_hstripe_ops::kMaxBarM);
    ergo_hstripe_ops::k_hstripe_wait_ag1_pack_xs_48sm
        <<<dim3(ergo_hstripe_ops::kNumSMs), dim3(32u, block_y), 0, stream>>>(
            reinterpret_cast<const volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            M,
            d_sh_up_full,
            d_sum_sq,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}

/*
 * 2. Compute `sum_sq_r[m, 0]` (`shared_down` `[M, 2048]` BF16) into `d_sum_sq[M, 9]` F32.
 *    Launches `min(M, 16)` CTAs for decode (or `M` CTAs for prefill).
 */
static inline void ergo_hstripe_shared_sumsq(
    const __nv_bfloat16 *sh_dn_r,
    float *d_sum_sq,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const unsigned int grid = static_cast<unsigned int>(M);
    ergo_hstripe_ops::ergo_hstripe_shared_sumsq_kernel
        <<<dim3(grid), dim3(256u), 0, stream>>>(sh_dn_r, d_sum_sq, M);
}

/*
 * 2B. Optional 1-CTA inline AG2 helper: copies `d_sum_sq [M, 9]` F32 to next UMA TX slot and rings OP_ALLGATHER.
 */
static inline void ergo_hstripe_copy_sumsq_ring_ag2(
    const ErgoHstripeUmaDesc &uma,
    const float *d_sum_sq,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    ergo_hstripe_ops::k_hstripe_copy_sumsq_ring_ag2
        <<<dim3(1u), dim3(256u), 0, stream>>>(
            reinterpret_cast<volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            d_sum_sq,
            M);
}

/*
 * 3. Wait for inline AG2 (`sum_sq [4, M, 9]` F32), compute deterministic `inv_rms[m, s]`, combine
 *    L2-hot `y_r [M, 8, 2048]` + `sh_dn_r [M, 2048]`, and write `moe_out_r [M, 2048]` BF16
 *    directly into the next `uma_tx_dev` slot (with optional `ring_ag3` doorbell on 48th CTA).
 */
static inline void ergo_hstripe_wait_sumsq_combine_to_tx_48sm(
    const ErgoHstripeUmaDesc &uma,
    int M,
    const __nv_bfloat16 *y_r,
    int y_slot_offset,
    const __nv_bfloat16 *sh_dn_r,
    const float *shared_out_norm,
    const float *expert_out_norm,
    int norm_stride,
    const int32_t *topk_ids,
    const float *topk_w,
    __nv_bfloat16 *direct_out_r,
    const float *direct_sumsq_4rank,
    int ring_ag3,
    float eps,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const unsigned int block_y = (M <= ergo_hstripe_ops::kMaxBarM)
        ? static_cast<unsigned int>(M)
        : static_cast<unsigned int>(ergo_hstripe_ops::kMaxBarM);
    ergo_hstripe_ops::k_hstripe_wait_sumsq_combine_to_tx_48sm
        <<<dim3(ergo_hstripe_ops::kNumSMs), dim3(32u, block_y), 0, stream>>>(
            reinterpret_cast<volatile uint32_t *>(uma.ctrl_dev),
            uma.d_gpu_sync,
            uma.uma_tx_dev,
            uma.tx_slot_stride,
            uma.uma_rx_dev,
            uma.rx_slot_stride,
            uma.rank,
            M,
            y_r,
            y_slot_offset,
            sh_dn_r,
            shared_out_norm,
            expert_out_norm,
            norm_stride,
            topk_ids,
            topk_w,
            direct_out_r,
            direct_sumsq_4rank,
            ring_ag3,
            eps,
            pf_ptr1,
            pf_bytes1,
            pf_ptr2,
            pf_bytes2,
            uma.pf_sleep_ns);
}

/*
 * 4. Wait for AG3 (`moe_out [4, M, 2048]` BF16) with paced L2 prefetch of `L+1.wqkv`,
 *    concatenate `[4, M, 2048] -> [M, 8192]`, apply FP32 residual + `post_ffn_norm` +
 *    branch/res coefs + `next_attn_norm` + optional DSpark aux tap (`d_aux_5x8192`).
 */
static inline void ergo_hstripe_wait_ag3_resnorm_48sm(
    const ErgoHstripeUmaDesc &uma,
    int M,
    float *d_residual,
    const float *post_ffn_norm,
    const float *post_ffn_branch_coef,
    const float *post_ffn_res_coef,
    const float *next_attn_norm,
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
    if (M <= 0) return;
    if (M <= ergo_hstripe_ops::kMaxBarM) {
        ergo_hstripe_ops::k_hstripe_wait_ag3_resnorm_48sm
            <<<dim3(ergo_hstripe_ops::kNumSMs), dim3(32u, static_cast<unsigned int>(M)), 0, stream>>>(
                reinterpret_cast<const volatile uint32_t *>(uma.ctrl_dev),
                uma.d_gpu_sync,
                uma.uma_tx_dev,
                uma.tx_slot_stride,
                uma.uma_rx_dev,
                uma.rx_slot_stride,
                uma.rank,
                d_residual,
                post_ffn_norm,
                post_ffn_branch_coef,
                post_ffn_res_coef,
                next_attn_norm,
                d_norm_out,
                d_aux_5x8192,
                tap_idx,
                eps,
                pf_ptr1,
                pf_bytes1,
                pf_ptr2,
                pf_bytes2,
                uma.pf_sleep_ns);
    } else {
        ergo_hstripe_wait_ag1_pack_xs_48sm(
            uma, 1, nullptr, nullptr, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, stream);
        ergo_hstripe_ops::k_hstripe_ag3_resnorm_1cta
            <<<dim3(static_cast<unsigned int>(M)), dim3(256u), 0, stream>>>(
                uma.d_gpu_sync,
                uma.uma_tx_dev,
                uma.tx_slot_stride,
                uma.uma_rx_dev,
                uma.rx_slot_stride,
                uma.rank,
                d_residual,
                post_ffn_norm,
                post_ffn_branch_coef,
                post_ffn_res_coef,
                next_attn_norm,
                d_norm_out,
                d_aux_5x8192,
                tap_idx,
                eps);
    }
}

/*
 * 5. Prefill `hstripe` local `[M, 2048]` combine after `Big-AG(sum_sq)` -> `out_moe_r [M, 2048]` BF16.
 */
static inline void ergo_hstripe_prefill_combine_2048(
    const __nv_bfloat16 *y_r,
    int y_slot_offset,
    const __nv_bfloat16 *sh_dn_r,
    const float *sum_sq_4rank,
    const float *shared_out_norm,
    const float *expert_out_norm,
    int norm_stride,
    int rank,
    const int32_t *topk_ids,
    const float *topk_w,
    __nv_bfloat16 *out_moe_r,
    int M,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0) return;
    ergo_hstripe_ops::k_hstripe_prefill_combine_2048
        <<<dim3(static_cast<unsigned int>(M)), dim3(256u), 0, stream>>>(
            y_r, y_slot_offset, sh_dn_r, sum_sq_4rank, shared_out_norm, expert_out_norm,
            norm_stride, rank, topk_ids, topk_w, out_moe_r, M, eps);
}

/*
 * 6A. Prefill `hstripe` SP `Big-A2A` gather-resnorm from 4 explicit peer pointers (`[M_sh, 2048]` each).
 */
static inline void ergo_hstripe_prefill_a2a_gather_resnorm_peers(
    const __nv_bfloat16 *p0,
    const __nv_bfloat16 *p1,
    const __nv_bfloat16 *p2,
    const __nv_bfloat16 *p3,
    float *d_residual_sh,
    const float *post_ffn_norm,
    const float *post_ffn_branch_coef,
    const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_out_bf16,
    uint8_t *d_norm_out_fp8,
    float *d_norm_out_scale,
    __nv_bfloat16 *d_aux_sh_5x8192,
    int tap_idx,
    int M_sh,
    float eps,
    cudaStream_t stream
) {
    if (M_sh <= 0) return;
    ergo_hstripe_ops::k_hstripe_prefill_a2a_gather_resnorm
        <<<dim3(static_cast<unsigned int>(M_sh)), dim3(256u), 0, stream>>>(
            p0, p1, p2, p3, d_residual_sh, post_ffn_norm, post_ffn_branch_coef,
            post_ffn_res_coef, next_norm_w, d_norm_out_bf16, d_norm_out_fp8,
            d_norm_out_scale, d_aux_sh_5x8192, tap_idx, eps);
}

/*
 * 6B. Prefill `hstripe` SP `Big-A2A` gather-resnorm from contiguous `[4, M_sh, 2048]` BF16 buffer.
 */
static inline void ergo_hstripe_prefill_a2a_gather_resnorm(
    const __nv_bfloat16 *a2a_4xMshx2048,
    float *d_residual_sh,
    const float *post_ffn_norm,
    const float *post_ffn_branch_coef,
    const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *d_norm_out_bf16,
    uint8_t *d_norm_out_fp8,
    float *d_norm_out_scale,
    __nv_bfloat16 *d_aux_sh_5x8192,
    int tap_idx,
    int M_sh,
    float eps,
    cudaStream_t stream
) {
    if (M_sh <= 0) return;
    const size_t stride = static_cast<size_t>(M_sh) * ergo_hstripe_ops::kHiddenLocal;
    ergo_hstripe_prefill_a2a_gather_resnorm_peers(
        a2a_4xMshx2048 + 0 * stride,
        a2a_4xMshx2048 + 1 * stride,
        a2a_4xMshx2048 + 2 * stride,
        a2a_4xMshx2048 + 3 * stride,
        d_residual_sh, post_ffn_norm, post_ffn_branch_coef, post_ffn_res_coef,
        next_norm_w, d_norm_out_bf16, d_norm_out_fp8, d_norm_out_scale,
        d_aux_sh_5x8192, tap_idx, M_sh, eps, stream);
}
