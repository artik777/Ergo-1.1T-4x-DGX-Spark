#pragma once
/*
 * fp8_tc_gemm_sm121.cuh — Header-only SM121 Blackwell Tensor Core W8A16 GEMM (M = 1..16+).
 *
 * Designed for Ergo-1.1T dense FP8 projections on NVIDIA DGX Spark (GB10, sm_121a, CUDA 13.0):
 *   wqkv [2560, 8192], wo [8192, 2048], shared_up [2048, 8192], shared_down [8192, 2048],
 *   l0_up/down [8192, 8192], lm_head [65536, 8192].
 *
 * Key architectural features (100% lossless exact FP32 accumulation, zero weight repacking):
 *  - Native Blackwell MMA `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`:
 *    1 M-tile covers ALL M = 1..16 tokens simultaneously in a single MMA instruction!
 *  - Coalesced 128-bit streaming weight loads (`ld.global.nc.L1::no_allocate.v4.u32`) directly
 *    from standard row-major FP8 E4M3 `[N, K]` weights (64 contiguous bytes per row per K-step).
 *  - Hardware `cvt.rn.f16x2.e4m3x2` + bit-exact 0-ULP FP16x2 -> BF16x2 register widen via
 *    `mul.rn.bf16x2(..., 2^112)` (zero scalar FFMA, zero FP32 conversion overhead).
 *  - Double-buffered K-loop + SM121 Programmatic Dependent Launch (`griddepcontrol`):
 *    prefetches first weight batch BEFORE `griddepcontrol.wait;` to hide kernel boundary latency.
 *  - 100% CUDA-Graph capture safe (zero host sync, static launch geometry).
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace ergo_tc_fp8 {

static inline int default_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("ERGO_TARGET_PDL");
        enabled = (env && env[0] != '\0') ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return enabled;
}

template <typename... KArgs, typename... Args>
static inline void launch_pdl(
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

static __device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint4 ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

/*
 * Bit-exact 0-ULP FP8 E4M3x2 -> BF16x2 register widen:
 *   1. Hardware `cvt.rn.f16x2.e4m3x2`: every finite E4M3 (including all subnormals down to 2^-9)
 *      maps to a normal FP16 (exp16 in [6..23], mant[6:0]==0) or exact ±0.0.
 *   2. Sign-preserving >> 3 maps FP16 [s|exp16:5|mant:3] into BF16 = val * 2^-112 (±0 stays ±0).
 *   3. Packed BF16x2 multiply by 2^+112 (0x77807780) recovers exact BF16 value (0 ULP error).
 */
static __device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t e4m3x2) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(e4m3x2));
    uint32_t b = (h & 0x80008000u) | ((h >> 3) & 0x0fff0fffu);
    const uint32_t kScale2p112 = 0x77807780u;
    const __nv_bfloat162 r = __hmul2(
        *reinterpret_cast<const __nv_bfloat162 *>(&b),
        *reinterpret_cast<const __nv_bfloat162 *>(&kScale2p112));
    return *reinterpret_cast<const uint32_t *>(&r);
}

static __device__ __forceinline__ void fp8x16_to_bf16x2x8(uint4 r, uint32_t (&wv)[8]) {
    wv[0] = fp8x2_to_bf16x2((uint16_t)(r.x & 0xffffu));
    wv[1] = fp8x2_to_bf16x2((uint16_t)(r.x >> 16));
    wv[2] = fp8x2_to_bf16x2((uint16_t)(r.y & 0xffffu));
    wv[3] = fp8x2_to_bf16x2((uint16_t)(r.y >> 16));
    wv[4] = fp8x2_to_bf16x2((uint16_t)(r.z & 0xffffu));
    wv[5] = fp8x2_to_bf16x2((uint16_t)(r.z >> 16));
    wv[6] = fp8x2_to_bf16x2((uint16_t)(r.w & 0xffffu));
    wv[7] = fp8x2_to_bf16x2((uint16_t)(r.w >> 16));
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/*
 * Blackwell Tensor Core W8A16 GEMM kernel (K % 64 == 0).
 *   MT: number of 8-row N-tiles per warp (warp owns 8*MT output rows, reusing X across MT tiles)
 *   WN: warps along N per CTA
 *   WK: warps along K per CTA (split-K reduced in SMEM; WK==1 skips SMEM reduction)
 *   KU: K-step unroll factor per double-buffer stage (each step = 64 K elements)
 *   M_GT_8: false -> M <= 8 fast path (skips upper 8 activation rows + half SMEM), true -> M <= 16
 *   OUT_FP32: false -> BF16 output, true -> FP32 output
 */
template <int MT, int WN, int WK, int KU, bool M_GT_8, bool OUT_FP32>
__global__ void __launch_bounds__(WN * WK * 32, 2) k_fp8_tc_gemm_sm121(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_fp8_e4m3 *__restrict__ w_fp8,
    const float *__restrict__ w_scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int M,
    int N,
    int K
) {
    constexpr int ROWS_CTA = WN * 8 * MT;
    constexpr int RB       = M_GT_8 ? 16 : 8;
    extern __shared__ float red[]; /* [WK][RB][ROWS_CTA] when WK > 1 */

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2; /* 0..7 */
    const int t    = lane & 3;  /* 0..3 */

    const int wi_n = (WN == 1) ? 0 : (warp % WN);
    const int wi_k = (WN == 1) ? warp : (warp / WN);

    const int n_cta   = blockIdx.x * ROWS_CTA;
    const int m_cta   = blockIdx.y * 16;
    const int m_valid = min(16, M - m_cta);
    if (m_valid <= 0) return;

    const int n0 = n_cta + wi_n * 8 * MT;
    const int J  = K >> 6; /* K / 64 */
    const int j0 = (J * wi_k) / WK;
    const int j1 = (J * (wi_k + 1)) / WK;

    const bool live0 = (g < m_valid);
    const bool live1 = M_GT_8 && ((g + 8) < m_valid);

    const uint8_t *wrow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row = n0 + 8 * i + g;
        const int safe_row = (row < N) ? row : 0;
        wrow[i] = reinterpret_cast<const uint8_t *>(w_fp8) + (size_t)safe_row * K + 16 * t;
    }

    const __nv_bfloat16 *xrow0 = x + (size_t)(live0 ? (m_cta + g)     : 0) * K;
    const __nv_bfloat16 *xrow1 = x + (size_t)(live1 ? (m_cta + g + 8) : 0) * K;

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        c[i][0] = 0.0f;
        c[i][1] = 0.0f;
        c[i][2] = 0.0f;
        c[i][3] = 0.0f;
    }

    uint4 ba[KU][MT];
    uint4 bb[KU][MT];

    auto load_w = [&](uint4 (&b)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                const size_t k_byte_off = (size_t)(j + u) * 64;
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = ldg_stream128(wrow[i] + k_byte_off);
                }
            }
        }
    };

    auto comp_w = [&](const uint4 (&b)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            const size_t k_off = (size_t)(j + u) * 64 + (size_t)16 * t;
            uint4 a0_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 a0_hi = a0_lo;
            uint4 a1_lo = a0_lo;
            uint4 a1_hi = a0_lo;
            if (live0) {
                a0_lo = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k_off));
                a0_hi = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k_off + 8));
            }
            if constexpr (M_GT_8) {
                if (live1) {
                    a1_lo = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k_off));
                    a1_hi = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k_off + 8));
                }
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t wv[8];
                fp8x16_to_bf16x2x8(b[u][i], wv);
                mma_m16n8k16_bf16(c[i], a0_lo.x, a1_lo.x, a0_lo.y, a1_lo.y, wv[0], wv[1]);
                mma_m16n8k16_bf16(c[i], a0_lo.z, a1_lo.z, a0_lo.w, a1_lo.w, wv[2], wv[3]);
                mma_m16n8k16_bf16(c[i], a0_hi.x, a1_hi.x, a0_hi.y, a1_hi.y, wv[4], wv[5]);
                mma_m16n8k16_bf16(c[i], a0_hi.z, a1_hi.z, a0_hi.w, a1_hi.w, wv[6], wv[7]);
            }
        }
    };

    /* SM121 PDL: prefetch FIRST weight batch from DRAM BEFORE waiting on previous kernel! */
    load_w(ba, j0);
    pdl_launch_dependents();
    pdl_wait();

    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load_w(bb, j + KU);
        comp_w(ba, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load_w(ba, j + 2 * KU);
        comp_w(bb, j + KU);
    }

    if constexpr (WK == 1) {
        /* Direct register epilogue: zero SMEM traffic and zero __syncthreads() */
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int col0 = n0 + 8 * i + 2 * t;
            const int col1 = col0 + 1;
            const float sc0 = (col0 < N) ? __ldg(w_scale + col0) : 0.0f;
            const float sc1 = (col1 < N) ? __ldg(w_scale + col1) : 0.0f;
            const float b0  = (bias && col0 < N) ? __ldg(bias + col0) : 0.0f;
            const float b1  = (bias && col1 < N) ? __ldg(bias + col1) : 0.0f;
            if (live0) {
                const float v0 = c[i][0] * sc0 + b0;
                const float v1 = c[i][1] * sc1 + b1;
                const size_t base0 = (size_t)(m_cta + g) * N;
                if constexpr (OUT_FP32) {
                    if (col0 < N) reinterpret_cast<float *>(out)[base0 + col0] = v0;
                    if (col1 < N) reinterpret_cast<float *>(out)[base0 + col1] = v1;
                } else {
                    if (col1 < N) {
                        *reinterpret_cast<__nv_bfloat162 *>(
                            reinterpret_cast<__nv_bfloat16 *>(out) + base0 + col0) =
                            __floats2bfloat162_rn(v0, v1);
                    } else if (col0 < N) {
                        reinterpret_cast<__nv_bfloat16 *>(out)[base0 + col0] = __float2bfloat16_rn(v0);
                    }
                }
            }
            if constexpr (M_GT_8) {
                if (live1) {
                    const float v2 = c[i][2] * sc0 + b0;
                    const float v3 = c[i][3] * sc1 + b1;
                    const size_t base1 = (size_t)(m_cta + g + 8) * N;
                    if constexpr (OUT_FP32) {
                        if (col0 < N) reinterpret_cast<float *>(out)[base1 + col0] = v2;
                        if (col1 < N) reinterpret_cast<float *>(out)[base1 + col1] = v3;
                    } else {
                        if (col1 < N) {
                            *reinterpret_cast<__nv_bfloat162 *>(
                                reinterpret_cast<__nv_bfloat16 *>(out) + base1 + col0) =
                                __floats2bfloat162_rn(v2, v3);
                        } else if (col0 < N) {
                            reinterpret_cast<__nv_bfloat16 *>(out)[base1 + col0] = __float2bfloat16_rn(v2);
                        }
                    }
                }
            }
        }
        return;
    }

    if (live0) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
            red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
        }
    }
    if constexpr (M_GT_8) {
        if (live1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wi_n * 8 * MT + 8 * i + 2 * t;
                red[(wi_k * RB + g + 8) * ROWS_CTA + r]     = c[i][2];
                red[(wi_k * RB + g + 8) * ROWS_CTA + r + 1] = c[i][3];
            }
        }
    }
    __syncthreads();

    const int total_out = m_valid * ROWS_CTA;
    for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const int lm = idx / ROWS_CTA;
        const int r  = idx - lm * ROWS_CTA;
        const int n_glob = n_cta + r;
        if (n_glob >= N) continue;
        float v = 0.0f;
        #pragma unroll
        for (int kw = 0; kw < WK; ++kw) {
            v += red[(kw * RB + lm) * ROWS_CTA + r];
        }
        v *= __ldg(w_scale + n_glob);
        if (bias) v += __ldg(bias + n_glob);
        const size_t out_off = (size_t)(m_cta + lm) * N + n_glob;
        if constexpr (OUT_FP32) {
            reinterpret_cast<float *>(out)[out_off] = v;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[out_off] = __float2bfloat16_rn(v);
        }
    }
}

/* Generic fallback for unaligned K (not a multiple of 64) */
template <bool OUT_FP32>
__global__ void k_fp8_tc_gemm_fallback(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_fp8_e4m3 *__restrict__ w_fp8,
    const float *__restrict__ w_scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int M, int N, int K
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (n >= N || m >= M) return;

    const __nv_bfloat16 *xm = x + (size_t)m * K;
    const __nv_fp8_e4m3 *wn = w_fp8 + (size_t)n * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __bfloat162float(xm[k]) * (float)wn[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        float v = acc * w_scale[n] + (bias ? bias[n] : 0.0f);
        if constexpr (OUT_FP32) {
            reinterpret_cast<float *>(out)[(size_t)m * N + n] = v;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[(size_t)m * N + n] = __float2bfloat16_rn(v);
        }
    }
}

template <int MT, int WN, int WK, int KU, bool OUT_FP32>
static inline void dispatch_cfg(
    const __nv_bfloat16 *x, const __nv_fp8_e4m3 *w_fp8, const float *w_scale, const float *bias,
    void *out, int M, int N, int K, cudaStream_t stream, int pdl
) {
    constexpr int ROWS_CTA = WN * 8 * MT;
    const dim3 grid((N + ROWS_CTA - 1) / ROWS_CTA, (M + 15) / 16);
    const dim3 block(WN * WK * 32);
    const bool m_gt_8 = (M > 8);
    if (m_gt_8) {
        const size_t smem = (WK > 1) ? ((size_t)WK * 16 * ROWS_CTA * sizeof(float)) : 0;
        launch_pdl(
            k_fp8_tc_gemm_sm121<MT, WN, WK, KU, true, OUT_FP32>,
            grid, block, smem, stream, pdl, x, w_fp8, w_scale, bias, out, M, N, K);
    } else {
        const size_t smem = (WK > 1) ? ((size_t)WK * 8 * ROWS_CTA * sizeof(float)) : 0;
        launch_pdl(
            k_fp8_tc_gemm_sm121<MT, WN, WK, KU, false, OUT_FP32>,
            grid, block, smem, stream, pdl, x, w_fp8, w_scale, bias, out, M, N, K);
    }
}

template <bool OUT_FP32>
static inline void dispatch_auto(
    const __nv_bfloat16 *x, const __nv_fp8_e4m3 *w_fp8, const float *w_scale, const float *bias,
    void *out, int M, int N, int K, cudaStream_t stream, int pdl
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 63) != 0) {
        dim3 grid((N + 7) / 8, M);
        dim3 block(32, 8);
        k_fp8_tc_gemm_fallback<OUT_FP32><<<grid, block, 0, stream>>>(
            x, w_fp8, w_scale, bias, out, M, N, K);
        return;
    }
    const int eff_pdl = (pdl < 0) ? default_pdl_enabled() : (pdl ? 1 : 0);

    /*
     * GB10 (48 SMs, 273 GB/s peak / ~247 GB/s achievable LPDDR5X) shape-aware tile selection:
     *   - Uses KU=4 (256B contiguous per row per stage matching L2::256B) + MT=1 (minimal regs,
     *     max occupancy, only 4 KB SMEM per CTA).
     *   - Small-N, large-K, M>8 (wqkv [2560,8192], shared_up [2048,8192]):
     *       MT=1, WN=2, WK=4, KU=4 -> 239+ GB/s cold DRAM, 2.2x-2.6x faster than GEMV L2-hot.
     *   - All other K >= 512 (wo [8192,2048], shared_down, l0_up/down [8192,8192], lm_head [65536,8192]):
     *       MT=1, WN=1, WK=8, KU=4 -> 241-248 GB/s cold DRAM (90.7% of GB10 peak!), up to 3.4x L2-hot.
     *   - Small K (< 512): MT=1, WN=4, WK=1, KU=2 (zero SMEM, safe down to K=64).
     */
    if (K < 512) {
        dispatch_cfg<1, 4, 1, 2, OUT_FP32>(x, w_fp8, w_scale, bias, out, M, N, K, stream, eff_pdl);
    } else if (N <= 3072 && K >= 4096 && M > 8) {
        dispatch_cfg<1, 2, 4, 4, OUT_FP32>(x, w_fp8, w_scale, bias, out, M, N, K, stream, eff_pdl);
    } else {
        dispatch_cfg<1, 1, 8, 4, OUT_FP32>(x, w_fp8, w_scale, bias, out, M, N, K, stream, eff_pdl);
    }
}

} /* namespace ergo_tc_fp8 */

static inline void ergo_fp8_tc_gemm_bf16(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    __nv_bfloat16 *out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const float *bias = nullptr,
    int pdl = -1
) {
    ergo_tc_fp8::dispatch_auto<false>(x, w_fp8, w_scale, bias, out, M, N, K, stream, pdl);
}

static inline void ergo_fp8_tc_gemm_fp32(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    float *out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const float *bias = nullptr,
    int pdl = -1
) {
    ergo_tc_fp8::dispatch_auto<true>(x, w_fp8, w_scale, bias, out, M, N, K, stream, pdl);
}
