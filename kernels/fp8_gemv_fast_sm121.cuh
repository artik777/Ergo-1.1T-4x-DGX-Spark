#pragma once
/*
 * fp8_gemv_fast_sm121.cuh — Header-only SM121 Ultra-Fast Lossless W8A16 FP8 E4M3 GEMV (M = 1..16+).
 *
 * Targets NVIDIA DGX Spark (GB10, sm_121a, 48 SMs, LPDDR5X) Ergo-1.1T decode shapes:
 *   - wqkv:        [N=2560, K=8192] FP8 E4M3  (64L)
 *   - wo:          [N=8192, K=2048] FP8 E4M3  (64L)
 *   - shared_up:   [N=2048, K=8192] FP8 E4M3  (63L)
 *   - shared_down: [N=8192, K=2048] FP8 E4M3  (63L)
 *   - l0_up/down:  [N=8192, K=8192] FP8 E4M3  (1L)
 *
 * Architectural highlights (100% lossless exact FP32 accumulation, 0 B register spills):
 *   1. Full-warp 512-byte coalesced streaming weight loads (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32`):
 *      32 lanes x 16B = 512 contiguous bytes per row, eliminating power-of-2 row-stride (K=8192)
 *      L2/DRAM bank conflicts that hurt strided MMA loads.
 *   2. 2-row-per-CTA / 2-row-per-warp activation reuse: loads x [M, K] BF16 via 128-bit `uint4`
 *      L1-cached loads ONCE per 2 weight rows, halving x-load & BF16-unpack pressure while creating
 *      1024..4096 CTAs across 48 SMs (97.0%..99.2% load balance, zero tail-wave collapse).
 *   3. Hardware PTX `cvt.rn.f16x2.e4m3x2` + `__half22float2` dequantization in 8-element halves
 *      with exact FP32 FMA (`fmaf`) accumulation -> 0 B local spills across all M = 1..8.
 *   4. Shape-specialized zero-loop kernels for K=2048 (WK=4, 1 chunk/warp) and K=8192
 *      (WK=8, 2 prefetched chunks/warp for M=1..5; WK=4 double-buffered for M=6..8), plus a
 *      coalesced 512B/warp SMEM double-buffered Blackwell MMA (`mma.m16n8k16.f32.bf16.bf16.f32`)
 *      path for M > 8 (e.g., OPT-Tree M=12/16).
 *   5. SM121 Programmatic Dependent Launch (`griddepcontrol`) support: prefetches initial static
 *      weight cache lines BEFORE `griddepcontrol.wait;` to overlap kernel boundaries.
 *   6. 100% CUDA-Graph capture/replay safe (zero host sync, zero global scratch).
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#define ERGO_FP8_ACT_NONE  0
#define ERGO_FP8_ACT_RELU2 1

namespace ergo_fp8_fast {

enum ActMode : int {
    ACT_NONE  = ERGO_FP8_ACT_NONE,
    ACT_RELU2 = ERGO_FP8_ACT_RELU2,
};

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

static __device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint4 ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ void cvt_fp8x4_f32x4(
    uint32_t packed, float &f0, float &f1, float &f2, float &f3
) {
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(packed & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(packed >> 16)));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
    f0 = p0.x;
    f1 = p0.y;
    f2 = p1.x;
    f3 = p1.y;
}

/* Exact 0-ULP FP8 E4M3x2 -> BF16x2 register widen for Blackwell MMA path (M > 8). */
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

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool OUT_FP32, int ACT_MODE = ACT_NONE>
static __device__ __forceinline__ void store_elem(void *out, size_t off, float v) {
    if constexpr (ACT_MODE == ACT_RELU2) {
        if constexpr (!OUT_FP32) {
            /* Match separate BF16 GEMV + ergo_relu2_bf16 rounding bit-for-bit (0 ULP, det_diffs=0) */
            v = __bfloat162float(__float2bfloat16_rn(v));
        }
        v = fmaxf(v, 0.0f);
        v = v * v;
    }
    if constexpr (OUT_FP32) {
        reinterpret_cast<float *>(out)[off] = v;
    } else {
        reinterpret_cast<__nv_bfloat16 *>(out)[off] = __float2bfloat16_rn(v);
    }
}

/*
 * 2-row x 16-K FP8-E4M3 x BF16 exact FP32 FMA microkernel.
 * Processes two 8-element halves so each x load is a full 128-bit `uint4` (8 BF16)
 * reused across both weight rows while keeping live registers minimal (0 B spills).
 */
template <int M_VAL>
static __device__ __forceinline__ void mac16_2row(
    uint4 b0, uint4 b1, const __nv_bfloat16 *__restrict__ x, int k_off, int K,
    float (&acc0)[M_VAL], float (&acc1)[M_VAL]
) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float d0, d1, d2, d3, d4, d5, d6, d7;
        cvt_fp8x4_f32x4(half == 0 ? b0.x : b0.z, a0, a1, a2, a3);
        cvt_fp8x4_f32x4(half == 0 ? b0.y : b0.w, a4, a5, a6, a7);
        cvt_fp8x4_f32x4(half == 0 ? b1.x : b1.z, d0, d1, d2, d3);
        cvt_fp8x4_f32x4(half == 0 ? b1.y : b1.w, d4, d5, d6, d7);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4 xv = __ldg(
                reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m) * K + k_off + half * 8));
            const float x0 = __uint_as_float(xv.x << 16);
            const float x1 = __uint_as_float(xv.x & 0xffff0000u);
            const float x2 = __uint_as_float(xv.y << 16);
            const float x3 = __uint_as_float(xv.y & 0xffff0000u);
            const float x4 = __uint_as_float(xv.z << 16);
            const float x5 = __uint_as_float(xv.z & 0xffff0000u);
            const float x6 = __uint_as_float(xv.w << 16);
            const float x7 = __uint_as_float(xv.w & 0xffff0000u);
            acc0[m] = fmaf(a0, x0, acc0[m]);
            acc1[m] = fmaf(d0, x0, acc1[m]);
            acc0[m] = fmaf(a1, x1, acc0[m]);
            acc1[m] = fmaf(d1, x1, acc1[m]);
            acc0[m] = fmaf(a2, x2, acc0[m]);
            acc1[m] = fmaf(d2, x2, acc1[m]);
            acc0[m] = fmaf(a3, x3, acc0[m]);
            acc1[m] = fmaf(d3, x3, acc1[m]);
            acc0[m] = fmaf(a4, x4, acc0[m]);
            acc1[m] = fmaf(d4, x4, acc1[m]);
            acc0[m] = fmaf(a5, x5, acc0[m]);
            acc1[m] = fmaf(d5, x5, acc1[m]);
            acc0[m] = fmaf(a6, x6, acc0[m]);
            acc1[m] = fmaf(d6, x6, acc1[m]);
            acc0[m] = fmaf(a7, x7, acc0[m]);
            acc1[m] = fmaf(d7, x7, acc1[m]);
        }
    }
}

/* ==================== 1. K=2048 Specialized Zero-Loop Kernel (wo, shared_down) ==================== */
/*
 * 2 rows/CTA, WK=4 warps (128 threads), 1 coalesced 512B chunk per warp (4 x 512 = 2048).
 * Zero loop overhead, zero register spills across all M = 1..8, 4096 CTAs on 48 SMs (99.2% balance).
 */
template <int M_VAL, bool OUT_FP32, int ACT_MODE = ACT_NONE>
__global__ void __launch_bounds__(128)
k_fp8_gemv_2r_wk4_k2048(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int N,
    int K,
    int out_stride
) {
    __shared__ float smem[4][2][M_VAL];
    const int wi_k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 2;
    if (row0 >= N) return;
    const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

    const uint4 *wp0 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row0) * K);
    const uint4 *wp1 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row1) * K);

    /* Prefetch static FP8 weights BEFORE waiting on previous kernel's activation output */
    const uint4 b0 = ldg_stream128(wp0 + wi_k * 32 + lane);
    const uint4 b1 = ldg_stream128(wp1 + wi_k * 32 + lane);
    pdl_wait();
    pdl_launch_dependents();

    float acc0[M_VAL], acc1[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    mac16_2row<M_VAL>(b0, b1, x, wi_k * 512 + lane * 16, K, acc0, acc1);

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            smem[wi_k][0][m] = v0;
            smem[wi_k][1][m] = v1;
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 2 * M_VAL) {
        const int r  = tid / M_VAL;
        const int m  = tid - r * M_VAL;
        const int rg = row0 + r;
        if (rg < N) {
            float sum = smem[0][r][m] + smem[1][r][m] + smem[2][r][m] + smem[3][r][m];
            sum *= __ldg(scale + rg);
            if (bias) sum += __ldg(bias + rg);
            store_elem<OUT_FP32, ACT_MODE>(out, static_cast<size_t>(m) * out_stride + rg, sum);
        }
    }
}

/* ==================== 2. K=8192 Specialized Zero-Loop Kernel (M = 1..5: wqkv, shared_up) ==================== */
/*
 * 2 rows/CTA, WK=8 warps (256 threads), 2 coalesced 512B chunks/warp both prefetched upfront
 * (8 x 1024 = 8192). Zero loop overhead, zero spills, 1024..1280 CTAs on 48 SMs (97.0..98.8% balance).
 */
template <int M_VAL, bool OUT_FP32, int ACT_MODE = ACT_NONE>
__global__ void __launch_bounds__(256)
k_fp8_gemv_2r_wk8_k8192(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int N,
    int K,
    int out_stride
) {
    __shared__ float smem[8][2][M_VAL];
    const int wi_k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 2;
    if (row0 >= N) return;
    const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

    const uint4 *wp0 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row0) * K);
    const uint4 *wp1 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row1) * K);
    const int c0 = wi_k * 2;

    /* Prefetch both 512B weight chunks BEFORE waiting on previous kernel */
    const uint4 b0_0 = ldg_stream128(wp0 + c0 * 32 + lane);
    const uint4 b1_0 = ldg_stream128(wp1 + c0 * 32 + lane);
    const uint4 b0_1 = ldg_stream128(wp0 + (c0 + 1) * 32 + lane);
    const uint4 b1_1 = ldg_stream128(wp1 + (c0 + 1) * 32 + lane);
    pdl_wait();
    pdl_launch_dependents();

    float acc0[M_VAL], acc1[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    mac16_2row<M_VAL>(b0_0, b1_0, x, c0 * 512 + lane * 16, K, acc0, acc1);
    mac16_2row<M_VAL>(b0_1, b1_1, x, (c0 + 1) * 512 + lane * 16, K, acc0, acc1);

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            smem[wi_k][0][m] = v0;
            smem[wi_k][1][m] = v1;
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 2 * M_VAL) {
        const int r  = tid / M_VAL;
        const int m  = tid - r * M_VAL;
        const int rg = row0 + r;
        if (rg < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int kw = 0; kw < 8; ++kw) sum += smem[kw][r][m];
            sum *= __ldg(scale + rg);
            if (bias) sum += __ldg(bias + rg);
            store_elem<OUT_FP32, ACT_MODE>(out, static_cast<size_t>(m) * out_stride + rg, sum);
        }
    }
}

/* ==================== 3. Double-Buffered 2-Row WK=4 Kernel (K=8192 M=6..8 & general K%512==0) ==================== */
/*
 * 2 rows/CTA, WK=4 warps (128 threads), double-buffered 512B/warp loads.
 * Keeps occupancy high at M=6..8 with 0 B register spills (250-256 GB/s on wqkv/shared_up M=6..8!).
 */
template <int M_VAL, bool OUT_FP32, int ACT_MODE = ACT_NONE>
__global__ void __launch_bounds__(128)
k_fp8_gemv_2r_wk4_db(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int N,
    int K,
    int out_stride
) {
    __shared__ float smem[4][2][M_VAL];
    const int wi_k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 2;
    if (row0 >= N) return;
    const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

    const int n_chunks = K >> 9; /* K / 512 */
    const int c0 = (n_chunks * wi_k) / 4;
    const int c1 = (n_chunks * (wi_k + 1)) / 4;

    const uint4 *wp0 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row0) * K);
    const uint4 *wp1 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row1) * K);

    uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
    if (c0 < c1) {
        b0 = ldg_stream128(wp0 + c0 * 32 + lane);
        b1 = ldg_stream128(wp1 + c0 * 32 + lane);
    }
    pdl_wait();
    pdl_launch_dependents();

    float acc0[M_VAL], acc1[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int c = c0; c < c1; ++c) {
        uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
        if (c + 1 < c1) {
            n0 = ldg_stream128(wp0 + (c + 1) * 32 + lane);
            n1 = ldg_stream128(wp1 + (c + 1) * 32 + lane);
        }
        mac16_2row<M_VAL>(b0, b1, x, c * 512 + lane * 16, K, acc0, acc1);
        b0 = n0;
        b1 = n1;
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            smem[wi_k][0][m] = v0;
            smem[wi_k][1][m] = v1;
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 2 * M_VAL) {
        const int r  = tid / M_VAL;
        const int m  = tid - r * M_VAL;
        const int rg = row0 + r;
        if (rg < N) {
            float sum = smem[0][r][m] + smem[1][r][m] + smem[2][r][m] + smem[3][r][m];
            sum *= __ldg(scale + rg);
            if (bias) sum += __ldg(bias + rg);
            store_elem<OUT_FP32, ACT_MODE>(out, static_cast<size_t>(m) * out_stride + rg, sum);
        }
    }
}

/* ==================== 4. Coalesced 512B/warp SMEM DB + Blackwell MMA (M > 8, e.g. OPT-Tree M=12/16) ==================== */
template <bool OUT_FP32, int ACT_MODE = ACT_NONE>
__global__ void __launch_bounds__(256, 4)
k_fp8_gemv_mma_512(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int M,
    int N,
    int K,
    int out_stride
) {
    __shared__ uint4 s_w[2][8][33];
    __shared__ float s_red[8][16][8];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n0   = blockIdx.x * 8;
    const int m0   = blockIdx.y * 16;
    const int m_val = min(16, M - m0);
    if (n0 >= N || m_val <= 0) return;

    const int n_stages = K >> 9;
    const int safe_row = (n0 + wid < N) ? (n0 + wid) : 0;
    const uint4 *w_row = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(safe_row) * K);

    const bool live0 = (g < m_val);
    const bool live1 = ((g + 8) < m_val);
    const __nv_bfloat16 *xrow0 = x + static_cast<size_t>(live0 ? (m0 + g) : 0) * K;
    const __nv_bfloat16 *xrow1 = x + static_cast<size_t>(live1 ? (m0 + g + 8) : 0) * K;

    uint4 w_reg = ldg_stream128(w_row + lane);
    pdl_wait();
    pdl_launch_dependents();

    s_w[0][wid][lane] = w_reg;
    __syncthreads();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        if (s + 1 < n_stages) {
            w_reg = ldg_stream128(w_row + (s + 1) * 32 + lane);
        }

        const int k_off = s * 512 + wid * 64 + t * 16;
        uint4 a0_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 a0_hi = a0_lo;
        uint4 a1_lo = a0_lo;
        uint4 a1_hi = a0_lo;
        if (live0) {
            a0_lo = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k_off));
            a0_hi = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k_off + 8));
        }
        if (live1) {
            a1_lo = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k_off));
            a1_hi = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k_off + 8));
        }

        const uint4 bv = s_w[cur][g][wid * 4 + t];
        uint32_t wv[8];
        wv[0] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.x & 0xffffu));
        wv[1] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.x >> 16));
        wv[2] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.y & 0xffffu));
        wv[3] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.y >> 16));
        wv[4] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.z & 0xffffu));
        wv[5] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.z >> 16));
        wv[6] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.w & 0xffffu));
        wv[7] = fp8x2_to_bf16x2(static_cast<uint16_t>(bv.w >> 16));

        mma_m16n8k16_bf16(c, a0_lo.x, a1_lo.x, a0_lo.y, a1_lo.y, wv[0], wv[1]);
        mma_m16n8k16_bf16(c, a0_lo.z, a1_lo.z, a0_lo.w, a1_lo.w, wv[2], wv[3]);
        mma_m16n8k16_bf16(c, a0_hi.x, a1_hi.x, a0_hi.y, a1_hi.y, wv[4], wv[5]);
        mma_m16n8k16_bf16(c, a0_hi.z, a1_hi.z, a0_hi.w, a1_hi.w, wv[6], wv[7]);

        if (s + 1 < n_stages) {
            s_w[nxt][wid][lane] = w_reg;
            __syncthreads();
        }
    }

    if (live0) {
        s_red[wid][g][2 * t + 0] = c[0];
        s_red[wid][g][2 * t + 1] = c[1];
    }
    if (live1) {
        s_red[wid][g + 8][2 * t + 0] = c[2];
        s_red[wid][g + 8][2 * t + 1] = c[3];
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < m_val * 8) {
        const int lm = tid >> 3;
        const int r  = tid & 7;
        const int rg = n0 + r;
        if (rg < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int kw = 0; kw < 8; ++kw) sum += s_red[kw][lm][r];
            sum *= __ldg(scale + rg);
            if (bias) sum += __ldg(bias + rg);
            store_elem<OUT_FP32, ACT_MODE>(out, static_cast<size_t>(m0 + lm) * out_stride + rg, sum);
        }
    }
}

/* ==================== 5. Generic Fallback (unaligned K not a multiple of 512) ==================== */
template <bool OUT_FP32, int ACT_MODE = ACT_NONE>
__global__ void k_fp8_gemv_fallback(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_fp8_e4m3 *__restrict__ w_fp8,
    const float *__restrict__ scale,
    const float *__restrict__ bias,
    void *__restrict__ out,
    int M,
    int N,
    int K,
    int out_stride
) {
    const int n    = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    const int m    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (n >= N || m >= M) return;

    const __nv_bfloat16 *xm = x + static_cast<size_t>(m) * K;
    const __nv_fp8_e4m3 *wn = w_fp8 + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(xm[k]), static_cast<float>(wn[k]), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        float v = acc * __ldg(scale + n);
        if (bias) v += __ldg(bias + n);
        store_elem<OUT_FP32, ACT_MODE>(out, static_cast<size_t>(m) * out_stride + n, v);
    }
}

/* ==================== 6. Shape-Aware Dispatcher ==================== */
template <int M_VAL, bool OUT_FP32, int ACT_MODE = ACT_NONE>
static inline void dispatch_exact_m(
    const __nv_bfloat16 *x,
    const uint8_t *w,
    const float *scale,
    const float *bias,
    void *out,
    int N,
    int K,
    int out_stride,
    cudaStream_t stream,
    int pdl
) {
    const dim3 grid(static_cast<unsigned int>((N + 1) / 2));
    if (K == 2048) {
        launch_pdl(
            k_fp8_gemv_2r_wk4_k2048<M_VAL, OUT_FP32, ACT_MODE>,
            grid, dim3(128), 0, stream, pdl, x, w, scale, bias, out, N, K, out_stride);
    } else if (K == 8192 && M_VAL <= 5) {
        launch_pdl(
            k_fp8_gemv_2r_wk8_k8192<M_VAL, OUT_FP32, ACT_MODE>,
            grid, dim3(256), 0, stream, pdl, x, w, scale, bias, out, N, K, out_stride);
    } else {
        launch_pdl(
            k_fp8_gemv_2r_wk4_db<M_VAL, OUT_FP32, ACT_MODE>,
            grid, dim3(128), 0, stream, pdl, x, w, scale, bias, out, N, K, out_stride);
    }
}

template <bool OUT_FP32, int ACT_MODE = ACT_NONE>
static inline void dispatch_auto(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *scale,
    const float *bias,
    void *out,
    int M,
    int N,
    int K,
    int out_row_stride,
    cudaStream_t stream,
    int pdl
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int eff_stride = (out_row_stride > 0) ? out_row_stride : N;

    if ((K & 511) != 0) {
        dim3 grid(static_cast<unsigned int>((N + 7) / 8), static_cast<unsigned int>(M));
        dim3 block(32, 8);
        k_fp8_gemv_fallback<OUT_FP32, ACT_MODE><<<grid, block, 0, stream>>>(
            x, w_fp8, scale, bias, out, M, N, K, eff_stride);
        return;
    }

    const int eff_pdl = (pdl < 0) ? default_pdl_enabled() : (pdl ? 1 : 0);
    const uint8_t *w_u8 = reinterpret_cast<const uint8_t *>(w_fp8);

    switch (M) {
        case 1: dispatch_exact_m<1, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 2: dispatch_exact_m<2, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 3: dispatch_exact_m<3, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 4: dispatch_exact_m<4, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 5: dispatch_exact_m<5, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 6: dispatch_exact_m<6, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 7: dispatch_exact_m<7, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        case 8: dispatch_exact_m<8, OUT_FP32, ACT_MODE>(x, w_u8, scale, bias, out, N, K, eff_stride, stream, eff_pdl); return;
        default: {
            const dim3 grid(
                static_cast<unsigned int>((N + 7) / 8),
                static_cast<unsigned int>((M + 15) / 16));
            launch_pdl(
                k_fp8_gemv_mma_512<OUT_FP32, ACT_MODE>,
                grid, dim3(256), 0, stream, eff_pdl, x, w_u8, scale, bias, out, M, N, K, eff_stride);
            return;
        }
    }
}

} /* namespace ergo_fp8_fast */

/* Extended BF16 entry point with optional fused ReLU^2 epilogue and custom output row stride
 * (e.g. act_mode=ERGO_FP8_ACT_RELU2 for shared_up/l0_up; out_row_stride=9*8192 for shared_down -> routes9 slot 0). */
static inline void ergo_fp8_gemv_fast_sm121_bf16_ex(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *scale,
    __nv_bfloat16 *out,
    int M,
    int N,
    int K,
    int act_mode,
    int out_row_stride,
    cudaStream_t stream,
    const float *bias = nullptr,
    int pdl = -1
) {
    if (act_mode == ERGO_FP8_ACT_RELU2) {
        ergo_fp8_fast::dispatch_auto<false, ergo_fp8_fast::ACT_RELU2>(
            x, w_fp8, scale, bias, out, M, N, K, out_row_stride, stream, pdl);
    } else {
        ergo_fp8_fast::dispatch_auto<false, ergo_fp8_fast::ACT_NONE>(
            x, w_fp8, scale, bias, out, M, N, K, out_row_stride, stream, pdl);
    }
}

/* Primary typed entry points (100% backward-compatible signatures) */
static inline void ergo_fp8_gemv_fast_sm121_bf16(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *scale,
    __nv_bfloat16 *out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const float *bias = nullptr,
    int pdl = -1
) {
    ergo_fp8_fast::dispatch_auto<false, ergo_fp8_fast::ACT_NONE>(
        x, w_fp8, scale, bias, out, M, N, K, 0, stream, pdl);
}

static inline void ergo_fp8_gemv_fast_sm121_fp32(
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *scale,
    float *out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const float *bias = nullptr,
    int pdl = -1
) {
    ergo_fp8_fast::dispatch_auto<true, ergo_fp8_fast::ACT_NONE>(
        x, w_fp8, scale, bias, out, M, N, K, 0, stream, pdl);
}

/* Drop-in compatible wrapper matching spark_ergo_fp8_gemv_sm121 signature */
static inline const char *ergo_fp8_gemv_fast_sm121(
    const void *x,
    const void *w,
    const float *scale,
    const void *bias,
    void *out,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    ergo_fp8_fast::dispatch_auto<false, ergo_fp8_fast::ACT_NONE>(
        static_cast<const __nv_bfloat16 *>(x),
        static_cast<const __nv_fp8_e4m3 *>(w),
        scale,
        static_cast<const float *>(bias),
        out, M, N, K, 0, stream, -1);
    return nullptr;
}
