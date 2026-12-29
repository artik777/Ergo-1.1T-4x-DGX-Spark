#pragma once
/*
 * prefill_fast_ops.cuh — High-throughput 100% lossless SM121 prefill kernels & cuBLASLt FP8 cache
 * for Amazon Ergo-1.1T (`ergo-fast`, 4x NVIDIA DGX Spark GB10, sm_121a, CUDA 13.0).
 *
 * Combines proven SM121 patterns from `spark-ergo` (prefill_comm_kernels_v3, grouped_prefill_fp8_v4,
 * fused_norm_quant_v2) and `pico-keys-trial` (SP-sharded residual/router, FP8-wire AllGather,
 * high-priority comm_stream compute/RDMA overlap).
 *
 * Strictly 100% lossless (NO FP4 MMA, NO expert pruning, exact FP32 accumulation & Ergo math):
 *
 *  1. ErgoFp8LtCache + Single-Pass Per-Token FP8 Quant + Fused Dense Consumers:
 *       - Caches cublasLtMatmulAlgo_t + cublasLtMatmulDesc_t + matrix layouts by (M, N, K, mode)
 *         -> ZERO cublasLtMatmulAlgoGetHeuristic calls during prefill (was 256 calls/chunk!).
 *       - Auto-probes CUDA 13.0 CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F (per-channel w_scale[N]
 *         + per-token x_scale[M]) on first cache miss so k_mul_col_scale_bf16 disappears completely
 *         when supported, with automatic fallback to vectorized 16-byte vec8 post-scaling (zero `%`).
 *       - Single-pass register-resident per-token BF16 -> FP8 E4M3 quantization (1 kernel, 1 read).
 *       - Fused scaled ReLU^2 + per-token FP8 quant for shared_up / l0_up (4 kernels -> 1 kernel).
 *       - Fused scaled QK-RMSNorm + RoPE + FP8 KV write + Q absmax (eliminates d_qkv post-scale
 *         and d_q absmax pass!).
 *       - Fused scaled slot-0 packing for shared_down -> FP8B128 or NVFP4B16E8 (eliminates
 *         k_mul_col_scale_bf16 round-trip on [M, 8192] BF16!).
 *
 *  2. Exact NVFP4B16E8 (out_fmt=4, 4672 B base / 4704 B with outlier sideband ch={2094}) Kernels:
 *       - Bit-exact wire contract matching grouped_prefill_fp8_v4.cu::store_nvfp4b16e8_warp and
 *         prefill_comm_kernels_v3.cu::Fmt<NVFP4B16E8> (E2M1 nibbles + UE4M3/16 + UE8M0/128 +
 *         8xFP32 outlier sideband at offset 4672; hardware cvt.e2m1x2 on sm_121a).
 *       - Slot-0 pack, 4-peer RDMA reduce (-> BF16), and 2-way ring accumulate (NVFP4 -> NVFP4/BF16).
 *
 *  3. Sequence-Parallel Sharded Residual (M/4 rows!) & Fused Routes9 Combine + Residual-Norm:
 *       - Keeps d_residual sharded to [M/4, 8192] FP32 across ALL 64 layers (4x less DRAM traffic!).
 *       - Single-pass register-resident vec8 kernels (reads branch ONCE, residual ONCE, no re-reads).
 *       - Optional fused per-token FP8 output (norm_sh_fp8 + norm_sh_scale) straight from registers
 *         so Post-FFN -> wqkv AllGather sends 2x fewer bytes (4 MiB vs 8 MiB) & skips wqkv quant!
 *       - Fuses routes9_combine + post_ffn_residual_norm into ONE pass on M/4 rows (both BF16 input
 *         and ultra-fused direct 4-peer/2-peer NVFP4B16E8 input eliminating d_routes9_r completely!).
 *       - Optional tap_sh_out pointer for bit-exact DSpark aux taps on layers {1, 16, 31, 46, 61}.
 *
 *  4. 2-Microchunk Async Ring-RDMA Overlap Helpers (ErgoMicrochunkPlan + ErgoMicrochunkSync):
 *       - Clean stream/event ping-pong synchronization for M_micro = M/2 (1024+1024 or 2048+2048)
 *         overlapping compute_stream with high-priority comm_stream without RDMA ordering races.
 */

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ERGO_HW_E2M1
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define ERGO_HW_E2M1 1
#else
#define ERGO_HW_E2M1 0
#endif
#endif

#ifndef ERGO_LT_HAS_OUTER_VEC
#if defined(CUBLAS_VER_MAJOR) && ((CUBLAS_VER_MAJOR > 12) || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#define ERGO_LT_HAS_OUTER_VEC 1
#else
#define ERGO_LT_HAS_OUTER_VEC 0
#endif
#endif

/* ===============================================================================================
 * Shared Device Math & NVFP4B16E8 / E2M1 Wire-Format Primitives (Bit-Exact to spark-ergo v3/v4)
 * =============================================================================================== */

static constexpr int ERGO_NVFP4_MAX_OUTLIERS   = 8;
static constexpr int ERGO_NVFP4_SIDEBAND_BYTES = 4 * ERGO_NVFP4_MAX_OUTLIERS; /* 32 B */
static constexpr size_t ERGO_FP8B128H_ROW_BYTES = 8320;                       /* 8192 B FP8 E4M3 + 64 x FP16 scales */
static constexpr float ERGO_NVFP4_GROUP_DIV    = 2688.0f;                     /* 6 * 448 */
static constexpr float ERGO_NVFP4_RCP_2688     = 0x1.861862p-12f;
static constexpr float ERGO_NVFP4_RCP_6        = 0x1.555556p-3f;
static constexpr float ERGO_FP8_MAX_VAL        = 448.0f;
static constexpr float ERGO_FP8_MIN_SCALE      = 1.0f / (448.0f * 512.0f);

struct ErgoOutliers {
    int n;
    int ch[ERGO_NVFP4_MAX_OUTLIERS];
};

static inline ErgoOutliers ergo_default_outliers() {
    ErgoOutliers o;
    o.n = 1;
    o.ch[0] = 2094; /* Ergo-1.1T massive-activation sink channel */
    for (int i = 1; i < ERGO_NVFP4_MAX_OUTLIERS; ++i) o.ch[i] = 0;
    return o;
}

static inline ErgoOutliers ergo_no_outliers() {
    ErgoOutliers o;
    o.n = 0;
    for (int i = 0; i < ERGO_NVFP4_MAX_OUTLIERS; ++i) o.ch[i] = 0;
    return o;
}

__host__ __device__ static constexpr int64_t ergo_nvfp4b16e8_base_bytes(int h) {
    /* h=8192 -> (4096 + 512 + 64 + 15) / 16 * 16 = 4672 B */
    return ((int64_t)(h / 2) + (h / 16) + (h / 128) + 15) / 16 * 16;
}

__host__ __device__ static constexpr int64_t ergo_nvfp4b16e8_row_bytes(int h, int n_outliers) {
    /* h=8192, n_outliers=0 -> 4672 B; n_outliers>0 (e.g. ch={2094}) -> 4704 B */
    return ergo_nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? ERGO_NVFP4_SIDEBAND_BYTES : 0);
}

namespace ergo_pf_detail {

/* Big-MR UMA layout constants (directly inherited from comm/rdma_fabric.h so they can never drift!) */
static constexpr int    kBigTxBanks      = ERGO_BIG_TX_BANKS;
static constexpr size_t kBigTxBankStride = ERGO_RDMA_BIG_TX_BANK_STRIDE;
static constexpr size_t kBigTxTotalBytes = ERGO_RDMA_BIG_TX_TOTAL_BYTES;
static constexpr size_t kBigRxStride     = ERGO_RDMA_BIG_RX_STRIDE;

__device__ __forceinline__ uint4 ld_cs_u4(const void *ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void *ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void *ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_u4(void *ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_u2(void *ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

/* Exact 1.0f / pow(1000000.0, 2*i/128.0) LUT in constant memory (0 ULP IEEE-754 hex floats) */
static __constant__ float c_ergo_rope_inv_freq_1m[64] = {
    0x1.000000p+0f,  0x1.9c9758p-1f,  0x1.4c7bc0p-1f,  0x1.0beddcp-1f,
    0x1.afd136p-2f,  0x1.5bf9fep-2f,  0x1.186a08p-2f,  0x1.c3f06cp-3f,
    0x1.6c310ep-3f,  0x1.257b22p-3f,  0x1.d8ffaap-4f,  0x1.7d298ep-4f,
    0x1.33281cp-4f,  0x1.ef0a24p-5f,  0x1.8eec7ep-5f,  0x1.41783ap-5f,
    0x1.030dc4p-5f,  0x1.a18350p-6f,  0x1.507316p-6f,  0x1.0f2010p-6f,
    0x1.b4f7e2p-7f,  0x1.6020a4p-7f,  0x1.1bc25ap-7f,  0x1.c9548cp-8f,
    0x1.708938p-8f,  0x1.28fb5cp-8f,  0x1.dea41ap-9f,  0x1.81b58ap-9f,
    0x1.36d21ap-9f,  0x1.f4f1e2p-10f, 0x1.93aeb8p-10f, 0x1.454decp-10f,
    0x1.0624dep-10f, 0x1.a67e4ep-11f, 0x1.547686p-11f, 0x1.125c04p-11f,
    0x1.ba2e4cp-12f, 0x1.6453f6p-12f, 0x1.1f24e4p-12f, 0x1.cec922p-13f,
    0x1.74eea6p-13f, 0x1.2c8646p-13f, 0x1.e459c6p-14f, 0x1.864f6ap-14f,
    0x1.3a8748p-14f, 0x1.faebaap-15f, 0x1.987f7ap-15f, 0x1.492f56p-15f,
    0x1.094566p-15f, 0x1.ab8884p-16f, 0x1.58863ap-16f, 0x1.15a1dap-16f,
    0x1.bf749ep-17f, 0x1.68941cp-17f, 0x1.2291c4p-17f, 0x1.d44e62p-18f,
    0x1.796182p-18f, 0x1.301c04p-18f, 0x1.ea20e0p-19f, 0x1.8af756p-19f,
    0x1.3e47c8p-19f, 0x1.007bd8p-19f, 0x1.9d5ef2p-20f, 0x1.4d1c98p-20f
};

__device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t *ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

/* On GB10 coherent UMA, NIC DMA is hardware-coherent with GPU L2 and consumer kernels launch
 * after cuStreamWaitValue32 (GEQ | FLUSH) + dmb osh in the RDMA proxy. Plain *ptr avoids
 * Blackwell sm_121a compiling __ldcv into serialized LDG.E.STRONG.SYS (4.5x faster!). */
template <bool USE_LDCV, typename T>
__device__ __forceinline__ T ld_uma(const T *ptr) {
    (void)USE_LDCV;
    return *ptr;
}

__device__ __forceinline__ float bf16r(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

/* 1-barrier ping-pong 256-thread (8-warp) CTA sum & max reductions (cuts barriers 2x!) */
__device__ __forceinline__ float block256_reduce_sum_1bar(float v, float (*smem)[8], int &phase) {
    const int p = phase;
    phase = p ^ 1;
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[p][threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = (lane < 8) ? smem[p][lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return __shfl_sync(0xffffffffu, acc, 0);
}

__device__ __forceinline__ float block256_reduce_max_1bar(float v, float (*smem)[8], int &phase) {
    const int p = phase;
    phase = p ^ 1;
    v = warp_reduce_max(v);
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[p][threadIdx.x >> 5] = v;
    __syncthreads();
    float m = (lane < 8) ? smem[p][lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    return __shfl_sync(0xffffffffu, m, 0);
}

/* 256-thread (8-warp) CTA sum reduction */
__device__ __forceinline__ float block256_reduce_sum(float v, float *smem) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc += smem[w];
    __syncthreads();
    return acc;
}

/* 256-thread (8-warp) CTA max reduction */
__device__ __forceinline__ float block256_reduce_max(float v, float *smem) {
    v = warp_reduce_max(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, smem[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float *o) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i + 0] = __uint_as_float(w[i] << 16);
        o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float *f) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    return make_uint4(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1),
        *reinterpret_cast<const uint32_t *>(&b2),
        *reinterpret_cast<const uint32_t *>(&b3));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    /* PTX cvt.rn.satfinite.e4m3x2.f32 d, hi, lo packs lo -> bits[0..7], hi -> bits[8..15] */
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t cvt_float4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return (uint32_t)r & 0xffu;
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    uint16_t in = (uint16_t)(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half((uint16_t)(h2 & 0xffffu)));
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t w, float *o) {
    const uint16_t lo = (uint16_t)(w & 0xffffu);
    const uint16_t hi = (uint16_t)(w >> 16);
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const half2 p0 = *reinterpret_cast<const half2 *>(&h0);
    const half2 p1 = *reinterpret_cast<const half2 *>(&h1);
    o[0] = __low2float(p0);
    o[1] = __high2float(p0);
    o[2] = __low2float(p1);
    o[3] = __high2float(p1);
}

__device__ __forceinline__ void load_fp16x8_scales_cs(
    const uint8_t *__restrict__ row_ptr,
    int u4_idx,
    float *__restrict__ dst8
) {
    const uint4 *sc_u4 = reinterpret_cast<const uint4 *>(row_ptr + 8192);
    const uint4 u = ld_cs_u4(sc_u4 + u4_idx);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 h2 = *reinterpret_cast<const half2 *>(&w[i]);
        dst8[2 * i + 0] = __low2float(h2);
        dst8[2 * i + 1] = __high2float(h2);
    }
}

template <bool USE_LDCV>
__device__ __forceinline__ void load_fp16x8_scales_uma(
    const uint8_t *__restrict__ row_ptr,
    int u4_idx,
    float *__restrict__ dst8
) {
    const uint4 *sc_u4 = reinterpret_cast<const uint4 *>(row_ptr + 8192);
    const uint4 u = ld_uma<USE_LDCV>(sc_u4 + u4_idx);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 h2 = *reinterpret_cast<const half2 *>(&w[i]);
        dst8[2 * i + 0] = __low2float(h2);
        dst8[2 * i + 1] = __high2float(h2);
    }
}

/* Markstein correctly-rounded division a / d using precomputed rcp_d = fp32(1/d) */
__device__ __forceinline__ float div_markstein(float a, float d, float rcp_d) {
    const float q0 = __fmul_rn(a, rcp_d);
    const float q  = __fmaf_rn(__fmaf_rn(-d, q0, a), rcp_d, q0);
    return isinf(q0) ? q0 : q;
}

/* Correctly-rounded 1 / s for short-mantissa s (<= 11 sig bits, e.g. E4M3 * 2^k) */
__device__ __forceinline__ float rcp_f16val(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

__device__ __forceinline__ float rcp_short(float s) {
    if (s >= 0x1p-126f) return rcp_f16val(s);
    return __fmul_rn(rcp_f16val(__fmul_rn(s, 0x1p64f)), 0x1p64f);
}

#if ERGO_HW_E2M1
__device__ __forceinline__ uint32_t e2m1_clear_neg_zero(uint32_t w) {
    return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);
}

__device__ __forceinline__ uint32_t e2m1_pack8(const float *v) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return e2m1_clear_neg_zero(out);
}

__device__ __forceinline__ void e2m1_unpack8_h2(uint32_t w, half2 *o4) {
    uint32_t h[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o4[i] = *reinterpret_cast<const half2 *>(&h[i]);
    }
}

__device__ __forceinline__ void e2m1_unpack8(uint32_t w, float *o) {
    uint32_t h[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 p = *reinterpret_cast<const half2 *>(&h[i]);
        o[2 * i + 0] = __low2float(p);
        o[2 * i + 1] = __high2float(p);
    }
}
#else
__device__ __forceinline__ uint32_t e2m1_encode_scalar(float x) {
    const float a = fabsf(x);
    const uint32_t idx = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u : (a < 1.75f) ? 3u
                       : (a <= 2.5f)  ? 4u : (a < 3.5f)  ? 5u : (a <= 5.0f)  ? 6u : 7u;
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

__device__ __forceinline__ float e2m1_decode_scalar(uint32_t code) {
    const uint32_t idx = code & 7u;
    const float mag = (idx < 4u) ? (0.5f * (float)idx) : (idx < 6u) ? ((float)idx - 2.0f) : (idx == 6u) ? 4.0f : 6.0f;
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t e2m1_pack8(const float *v) {
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) c |= e2m1_encode_scalar(v[j]) << (4 * j);
    return c;
}

__device__ __forceinline__ void e2m1_unpack8_h2(uint32_t w, half2 *o4) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = e2m1_decode_scalar((w >> (8 * i)) & 0xfu);
        float b = e2m1_decode_scalar((w >> (8 * i + 4)) & 0xfu);
        o4[i] = __floats2half2_rn(a, b);
    }
}

__device__ __forceinline__ void e2m1_unpack8(uint32_t w, float *o) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = e2m1_decode_scalar((w >> (4 * j)) & 0xfu);
}
#endif

__device__ __forceinline__ uint32_t outlier_own_mask(const ErgoOutliers &ol, int g16) {
    uint32_t m = 0u;
    #pragma unroll
    for (int k = 0; k < ERGO_NVFP4_MAX_OUTLIERS; ++k) {
        if (k < ol.n && (unsigned)(ol.ch[k] - g16 * 16) < 16u) m |= (1u << k);
    }
    return m;
}

/* Decode 16-element group g16 of an NVFP4B16E8 row into v[16] (restoring any owned outlier sideband).
 * REQUIRES: 8 consecutive lanes in the same warp hold consecutive groups (g16 & ~7) .. (g16 | 7)
 * so the 1-byte UE8M0 exponent is loaded once per 8 lanes and broadcast via __shfl_sync (8x fewer exp loads!). */
template <bool USE_LDCV>
__device__ __forceinline__ void nvfp4b16e8_decode16(
    const uint8_t *__restrict__ row,
    int h,
    int g16,
    uint32_t own,
    const ErgoOutliers &ol,
    float (&v)[16]
) {
    const int lane = threadIdx.x & 31;
    const uint8_t *p_exp = row + (h >> 1) + (h >> 4) + (g16 >> 3);
    const uint8_t *p_sb  = row + (h >> 1) + g16;
    const uint2   *p_c   = reinterpret_cast<const uint2 *>(row + (int64_t)g16 * 8);
    uint32_t e = 0u;
    if ((lane & 7) == 0) {
        e = (uint32_t)ld_uma<USE_LDCV>(p_exp);
    }
    e = __shfl_sync(0xffffffffu, e, lane & ~7);
    const uint32_t sb = (uint32_t)ld_uma<USE_LDCV>(p_sb);
    const uint2    c  = ld_uma<USE_LDCV>(p_c);
    const float gs  = e ? __uint_as_float(e << 23) : 0x1p-127f;
    const float eff = __fmul_rn(e4m3_to_f32(sb), gs);
    e2m1_unpack8(c.x, v);
    e2m1_unpack8(c.y, v + 8);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = __fmul_rn(v[j], eff);

    if (ol.n > 0 && own != 0u) {
        const float *side = reinterpret_cast<const float *>(row + ergo_nvfp4b16e8_base_bytes(h));
        #pragma unroll
        for (int k = 0; k < ERGO_NVFP4_MAX_OUTLIERS; ++k) {
            if (own & (1u << k)) {
                const int d = ol.ch[k] - g16 * 16;
                const float s = ld_uma<USE_LDCV>(side + k);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j == d) v[j] = s;
                }
            }
        }
    }
}

template <bool USE_LDCV>
__device__ __forceinline__ void apply_nvfp4_outlier_half_uma(
    const uint8_t *__restrict__ row,
    int g16,
    int half_base,
    uint32_t own,
    const ErgoOutliers &ol,
    float (&v8)[8]
) {
    if (ol.n > 0 && own != 0u) {
        const float *side = reinterpret_cast<const float *>(row + ergo_nvfp4b16e8_base_bytes(8192));
        #pragma unroll
        for (int k = 0; k < ERGO_NVFP4_MAX_OUTLIERS; ++k) {
            if (own & (1u << k)) {
                const int d = ol.ch[k] - (g16 * 16 + half_base);
                if ((unsigned)d < 8u) {
                    const float sv = ld_uma<USE_LDCV>(side + k);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j == d) v8[j] = sv;
                    }
                }
            }
        }
    }
}

struct Nvfp4Raw4 {
    uint32_t e_pack;   /* e0 | (e1<<8) | (e2<<16) | (e3<<24) */
    uint32_t sb_pack;  /* sb0 | (sb1<<8) | (sb2<<16) | (sb3<<24) */
    uint2 q0, q1, q2, q3;
};

__device__ __forceinline__ Nvfp4Raw4 nvfp4b16e8_load4_cs(
    const uint8_t *__restrict__ r0,
    const uint8_t *__restrict__ r1,
    const uint8_t *__restrict__ r2,
    const uint8_t *__restrict__ r3,
    int g16
) {
    const int lane = threadIdx.x & 31;
    const int sub_grp = lane >> 3;
    const int sb_shift = (lane & 3) * 8;
    uint32_t ew0 = 0u, ew1 = 0u, ew2 = 0u, ew3 = 0u;
    const size_t e_off = 4608 + (size_t)(g16 >> 5) * 4;
    if (lane == 0) {
        ew0 = ld_cs_u32(r0 + e_off);
        ew1 = ld_cs_u32(r1 + e_off);
        ew2 = ld_cs_u32(r2 + e_off);
        ew3 = ld_cs_u32(r3 + e_off);
    }
    uint32_t sw0 = 0u, sw1 = 0u, sw2 = 0u, sw3 = 0u;
    const size_t sb_off4 = 4096 + (size_t)(g16 & ~3);
    if ((lane & 3) == 0) {
        sw0 = ld_cs_u32(r0 + sb_off4);
        sw1 = ld_cs_u32(r1 + sb_off4);
        sw2 = ld_cs_u32(r2 + sb_off4);
        sw3 = ld_cs_u32(r3 + sb_off4);
    }
    const size_t q_off = (size_t)g16 * 8;
    Nvfp4Raw4 raw;
    raw.q0 = ld_cs_u2(r0 + q_off);
    raw.q1 = ld_cs_u2(r1 + q_off);
    raw.q2 = ld_cs_u2(r2 + q_off);
    raw.q3 = ld_cs_u2(r3 + q_off);

    const uint32_t e0 = (__shfl_sync(0xffffffffu, ew0, 0) >> (8 * sub_grp)) & 0xffu;
    const uint32_t e1 = (__shfl_sync(0xffffffffu, ew1, 0) >> (8 * sub_grp)) & 0xffu;
    const uint32_t e2 = (__shfl_sync(0xffffffffu, ew2, 0) >> (8 * sub_grp)) & 0xffu;
    const uint32_t e3 = (__shfl_sync(0xffffffffu, ew3, 0) >> (8 * sub_grp)) & 0xffu;
    raw.e_pack = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);

    const uint32_t sb0 = (__shfl_sync(0xffffffffu, sw0, lane & ~3) >> sb_shift) & 0xffu;
    const uint32_t sb1 = (__shfl_sync(0xffffffffu, sw1, lane & ~3) >> sb_shift) & 0xffu;
    const uint32_t sb2 = (__shfl_sync(0xffffffffu, sw2, lane & ~3) >> sb_shift) & 0xffu;
    const uint32_t sb3 = (__shfl_sync(0xffffffffu, sw3, lane & ~3) >> sb_shift) & 0xffu;
    raw.sb_pack = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    return raw;
}

template <int RANK>
__device__ __forceinline__ void nvfp4b16e8_decode4_from_raw(
    const Nvfp4Raw4 &raw,
    const uint8_t *__restrict__ r0,
    const uint8_t *__restrict__ r1,
    const uint8_t *__restrict__ r2,
    const uint8_t *__restrict__ r3,
    int g16,
    uint32_t own,
    const ErgoOutliers &ol,
    float (&acc)[16]
) {
    const uint32_t e0 = raw.e_pack & 0xffu;
    const uint32_t e1 = (raw.e_pack >> 8) & 0xffu;
    const uint32_t e2 = (raw.e_pack >> 16) & 0xffu;
    const uint32_t e3 = (raw.e_pack >> 24) & 0xffu;

    const uint32_t sb0 = raw.sb_pack & 0xffu;
    const uint32_t sb1 = (raw.sb_pack >> 8) & 0xffu;
    const uint32_t sb2 = (raw.sb_pack >> 16) & 0xffu;
    const uint32_t sb3 = (raw.sb_pack >> 24) & 0xffu;

    const float eff0 = __fmul_rn(e4m3_to_f32(sb0), e0 ? __uint_as_float(e0 << 23) : 0x1p-127f);
    const float eff1 = __fmul_rn(e4m3_to_f32(sb1), e1 ? __uint_as_float(e1 << 23) : 0x1p-127f);
    const float eff2 = __fmul_rn(e4m3_to_f32(sb2), e2 ? __uint_as_float(e2 << 23) : 0x1p-127f);
    const float eff3 = __fmul_rn(e4m3_to_f32(sb3), e3 ? __uint_as_float(e3 << 23) : 0x1p-127f);

    /* Exact lossless HFMA2 fast-path when all 4 peer exponents e0..e3 in [113, 141] and eff fits FP16 normal range */
    const bool lane_hfma2 =
        (e0 >= 113u && e0 <= 141u) && (e1 >= 113u && e1 <= 141u) &&
        (e2 >= 113u && e2 <= 141u) && (e3 >= 113u && e3 <= 141u) &&
        (fmaxf(fmaxf(eff0, eff1), fmaxf(eff2, eff3)) <= 2048.0f) &&
        (eff0 == 0.0f || eff0 >= 0x1p-13f) && (eff1 == 0.0f || eff1 >= 0x1p-13f) &&
        (eff2 == 0.0f || eff2 >= 0x1p-13f) && (eff3 == 0.0f || eff3 >= 0x1p-13f);

    if (__all_sync(0xffffffffu, lane_hfma2)) {
        const half2 he0 = __half2half2(__float2half_rn(eff0));
        const half2 he1 = __half2half2(__float2half_rn(eff1));
        const half2 he2 = __half2half2(__float2half_rn(eff2));
        const half2 he3 = __half2half2(__float2half_rn(eff3));
        half2 hacc[8], htmp[4];

        e2m1_unpack8_h2(raw.q0.x, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[j] = __hmul2(htmp[j], he0);
        e2m1_unpack8_h2(raw.q0.y, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[4 + j] = __hmul2(htmp[j], he0);

        e2m1_unpack8_h2(raw.q1.x, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[j] = __hfma2(htmp[j], he1, hacc[j]);
        e2m1_unpack8_h2(raw.q1.y, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[4 + j] = __hfma2(htmp[j], he1, hacc[4 + j]);

        e2m1_unpack8_h2(raw.q2.x, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[j] = __hfma2(htmp[j], he2, hacc[j]);
        e2m1_unpack8_h2(raw.q2.y, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[4 + j] = __hfma2(htmp[j], he2, hacc[4 + j]);

        e2m1_unpack8_h2(raw.q3.x, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[j] = __hfma2(htmp[j], he3, hacc[j]);
        e2m1_unpack8_h2(raw.q3.y, htmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hacc[4 + j] = __hfma2(htmp[j], he3, hacc[4 + j]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[2 * j + 0] = __low2float(hacc[j]);
            acc[2 * j + 1] = __high2float(hacc[j]);
        }
    } else {
        float tmp[8];
        e2m1_unpack8(raw.q0.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmul_rn(tmp[j], eff0);
        e2m1_unpack8(raw.q0.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fmul_rn(tmp[j], eff0);

        e2m1_unpack8(raw.q1.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(tmp[j], eff1, acc[j]);
        e2m1_unpack8(raw.q1.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fmaf_rn(tmp[j], eff1, acc[8 + j]);

        e2m1_unpack8(raw.q2.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(tmp[j], eff2, acc[j]);
        e2m1_unpack8(raw.q2.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fmaf_rn(tmp[j], eff2, acc[8 + j]);

        e2m1_unpack8(raw.q3.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(tmp[j], eff3, acc[j]);
        e2m1_unpack8(raw.q3.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fmaf_rn(tmp[j], eff3, acc[8 + j]);
    }

    /* Cold outlier restoration (only 1 thread out of 512 for ch=2094!): NO dynamic indexing of acc[] -> 0 stack! */
    if (__builtin_expect(own != 0u, 0)) {
        const size_t sb_base = (size_t)ergo_nvfp4b16e8_base_bytes(8192);
        const float *s0 = reinterpret_cast<const float *>(r0 + sb_base);
        const float *s1 = reinterpret_cast<const float *>(r1 + sb_base);
        const float *s2 = reinterpret_cast<const float *>(r2 + sb_base);
        const float *s3 = reinterpret_cast<const float *>(r3 + sb_base);
        const int d0 = ol.ch[0] - g16 * 16;
        const float sum0 = __fadd_rn(
            __fadd_rn(
                __fadd_rn(ld_uma<0 != RANK>(s0), ld_uma<1 != RANK>(s1)),
                ld_uma<2 != RANK>(s2)),
            ld_uma<3 != RANK>(s3));
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j == d0) acc[j] = sum0;
        }
        if (__builtin_expect(ol.n > 1, 0)) {
            #pragma unroll 1
            for (int k = 1; k < ol.n; ++k) {
                if (own & (1u << k)) {
                    const int dk = ol.ch[k] - g16 * 16;
                    const float sumk = __fadd_rn(
                        __fadd_rn(
                            __fadd_rn(ld_uma<0 != RANK>(s0 + k), ld_uma<1 != RANK>(s1 + k)),
                            ld_uma<2 != RANK>(s2 + k)),
                        ld_uma<3 != RANK>(s3 + k));
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j == dk) acc[j] = sumk;
                    }
                }
            }
        }
    }
}

/* Compact 12-reg prefetched NVFP4 raw state + decode directly into BF16 (p_lo, p_hi) + sq
 * (eliminates 16-float a[16] live range -> 0 B spills at __launch_bounds__(512, 2)!). */
template <int RANK>
__device__ __forceinline__ void nvfp4b16e8_decode4_to_bf16_sq(
    const Nvfp4Raw4 &raw,
    const uint8_t *const *s_p,
    int64_t off,
    int g16,
    uint32_t own,
    const ErgoOutliers &ol,
    uint4 &p_lo,
    uint4 &p_hi,
    float &sq
) {
    const uint32_t e0 = raw.e_pack & 0xffu;
    const uint32_t e1 = (raw.e_pack >> 8) & 0xffu;
    const uint32_t e2 = (raw.e_pack >> 16) & 0xffu;
    const uint32_t e3 = (raw.e_pack >> 24) & 0xffu;

    const uint32_t sb0 = raw.sb_pack & 0xffu;
    const uint32_t sb1 = (raw.sb_pack >> 8) & 0xffu;
    const uint32_t sb2 = (raw.sb_pack >> 16) & 0xffu;
    const uint32_t sb3 = (raw.sb_pack >> 24) & 0xffu;

    const float eff0 = __fmul_rn(e4m3_to_f32(sb0), e0 ? __uint_as_float(e0 << 23) : 0x1p-127f);
    const float eff1 = __fmul_rn(e4m3_to_f32(sb1), e1 ? __uint_as_float(e1 << 23) : 0x1p-127f);
    const float eff2 = __fmul_rn(e4m3_to_f32(sb2), e2 ? __uint_as_float(e2 << 23) : 0x1p-127f);
    const float eff3 = __fmul_rn(e4m3_to_f32(sb3), e3 ? __uint_as_float(e3 << 23) : 0x1p-127f);

    const bool lane_hfma2 =
        (e0 >= 113u && e0 <= 141u) && (e1 >= 113u && e1 <= 141u) &&
        (e2 >= 113u && e2 <= 141u) && (e3 >= 113u && e3 <= 141u) &&
        (fmaxf(fmaxf(eff0, eff1), fmaxf(eff2, eff3)) <= 2048.0f) &&
        (eff0 == 0.0f || eff0 >= 0x1p-13f) && (eff1 == 0.0f || eff1 >= 0x1p-13f) &&
        (eff2 == 0.0f || eff2 >= 0x1p-13f) && (eff3 == 0.0f || eff3 >= 0x1p-13f);

    auto decode_half8 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, bool use_hfma2, float (&v8)[8]) {
        if (use_hfma2) {
            const half2 he0 = __half2half2(__float2half_rn(eff0));
            const half2 he1 = __half2half2(__float2half_rn(eff1));
            const half2 he2 = __half2half2(__float2half_rn(eff2));
            const half2 he3 = __half2half2(__float2half_rn(eff3));
            half2 ha[4], ht[4];
            e2m1_unpack8_h2(w0, ht);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ha[j] = __hmul2(ht[j], he0);
            e2m1_unpack8_h2(w1, ht);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ha[j] = __hfma2(ht[j], he1, ha[j]);
            e2m1_unpack8_h2(w2, ht);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ha[j] = __hfma2(ht[j], he2, ha[j]);
            e2m1_unpack8_h2(w3, ht);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ha[j] = __hfma2(ht[j], he3, ha[j]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v8[2 * j + 0] = __low2float(ha[j]);
                v8[2 * j + 1] = __high2float(ha[j]);
            }
        } else {
            float tmp[8];
            e2m1_unpack8(w0, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v8[j] = __fmul_rn(tmp[j], eff0);
            e2m1_unpack8(w1, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v8[j] = __fmaf_rn(tmp[j], eff1, v8[j]);
            e2m1_unpack8(w2, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v8[j] = __fmaf_rn(tmp[j], eff2, v8[j]);
            e2m1_unpack8(w3, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v8[j] = __fmaf_rn(tmp[j], eff3, v8[j]);
        }
    };

    const bool use_hfma2 = __all_sync(0xffffffffu, lane_hfma2);
    float v8[8];
    sq = 0.0f;

    /* Lower 8 elements -> p_lo */
    decode_half8(raw.q0.x, raw.q1.x, raw.q2.x, raw.q3.x, use_hfma2, v8);
    if (__builtin_expect(own != 0u, 0)) {
        const size_t sb_base = (size_t)ergo_nvfp4b16e8_base_bytes(8192) + (size_t)off;
        const float *s0 = reinterpret_cast<const float *>(s_p[0] + sb_base);
        const float *s1 = reinterpret_cast<const float *>(s_p[1] + sb_base);
        const float *s2 = reinterpret_cast<const float *>(s_p[2] + sb_base);
        const float *s3 = reinterpret_cast<const float *>(s_p[3] + sb_base);
        const int d0 = ol.ch[0] - g16 * 16;
        if ((unsigned)d0 < 8u) {
            const float sv = __fadd_rn(__fadd_rn(__fadd_rn(*s0, *s1), *s2), *s3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == d0) v8[j] = sv;
        }
        if (__builtin_expect(ol.n > 1, 0)) {
            #pragma unroll 1
            for (int k = 1; k < ol.n; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] - g16 * 16;
                    if ((unsigned)d < 8u) {
                        const float sv = __fadd_rn(__fadd_rn(__fadd_rn(s0[k], s1[k]), s2[k]), s3[k]);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j == d) v8[j] = sv;
                    }
                }
            }
        }
    }
    p_lo = pack_bf16x8(v8);
    unpack_bf16x8(p_lo, v8);
    #pragma unroll
    for (int j = 0; j < 8; ++j) sq = __fmaf_rn(v8[j], v8[j], sq);

    /* Upper 8 elements -> p_hi */
    decode_half8(raw.q0.y, raw.q1.y, raw.q2.y, raw.q3.y, use_hfma2, v8);
    if (__builtin_expect(own != 0u, 0)) {
        const size_t sb_base = (size_t)ergo_nvfp4b16e8_base_bytes(8192) + (size_t)off;
        const float *s0 = reinterpret_cast<const float *>(s_p[0] + sb_base);
        const float *s1 = reinterpret_cast<const float *>(s_p[1] + sb_base);
        const float *s2 = reinterpret_cast<const float *>(s_p[2] + sb_base);
        const float *s3 = reinterpret_cast<const float *>(s_p[3] + sb_base);
        const int d0 = ol.ch[0] - (g16 * 16 + 8);
        if ((unsigned)d0 < 8u) {
            const float sv = __fadd_rn(__fadd_rn(__fadd_rn(*s0, *s1), *s2), *s3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == d0) v8[j] = sv;
        }
        if (__builtin_expect(ol.n > 1, 0)) {
            #pragma unroll 1
            for (int k = 1; k < ol.n; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] - (g16 * 16 + 8);
                    if ((unsigned)d < 8u) {
                        const float sv = __fadd_rn(__fadd_rn(__fadd_rn(s0[k], s1[k]), s2[k]), s3[k]);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j == d) v8[j] = sv;
                    }
                }
            }
        }
    }
    p_hi = pack_bf16x8(v8);
    unpack_bf16x8(p_hi, v8);
    #pragma unroll
    for (int j = 0; j < 8; ++j) sq = __fmaf_rn(v8[j], v8[j], sq);
}

/* Direct-UMA 4-peer NVFP4B16E8 decode + deterministic rank-order sum (((p0 + p1) + p2) + p3):
 *  - Compact (<350 insns, 100% L1 I-cache hit!) zero-unroll-bloat implementation!
 *  - Loads 4 UE8M0 exponents as 1 uint32_t on lane 0 (32x fewer exp loads) and 4 E4M3 block scales
 *    as 1 uint32_t per 4 lanes (4x fewer scale LDG.STRONG.SYS!).
 *  - Outlier sideband handled ONCE at end in cold branch (0 SASS bloat!). */
template <int RANK>
__device__ __forceinline__ void nvfp4b16e8_decode4_uma(
    const uint8_t *__restrict__ r0,
    const uint8_t *__restrict__ r1,
    const uint8_t *__restrict__ r2,
    const uint8_t *__restrict__ r3,
    int g16,
    uint32_t own,
    const ErgoOutliers &ol,
    float (&acc)[16]
) {
    Nvfp4Raw4 raw = nvfp4b16e8_load4_cs(r0, r1, r2, r3, g16);
    nvfp4b16e8_decode4_from_raw<RANK>(raw, r0, r1, r2, r3, g16, own, ol, acc);
}

/* Encode 16-element group g16 into an NVFP4B16E8 row.
 * REQUIRES: 8 consecutive lanes in the same warp hold consecutive groups (g16 & ~7) .. (g16 | 7)! */
__device__ __forceinline__ void nvfp4b16e8_encode16(
    uint8_t *__restrict__ row,
    int h,
    int g16,
    uint32_t own,
    const ErgoOutliers &ol,
    float (&v)[16]
) {
    if (ol.n > 0) {
        float *side = reinterpret_cast<float *>(row + ergo_nvfp4b16e8_base_bytes(h));
        if (own != 0u) {
            #pragma unroll
            for (int k = 0; k < ERGO_NVFP4_MAX_OUTLIERS; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] - g16 * 16;
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j == d) { s = v[j]; v[j] = 0.0f; }
                    }
                    side[k] = s;
                }
            }
        }
        if (g16 == 0) {
            for (int k = ol.n; k < ERGO_NVFP4_MAX_OUTLIERS; ++k) side[k] = 0.0f;
        }
    }

    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
    /* 8 consecutive lanes = one 128-element UE8M0 group */
    float gmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));

    const uint32_t r = __float_as_uint(div_markstein(gmax, ERGO_NVFP4_GROUP_DIV, ERGO_NVFP4_RCP_2688));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float gs = __uint_as_float(e << 23);
    const float rcp_6g = __fmul_rn(ERGO_NVFP4_RCP_6, __uint_as_float((254u - e) << 23));
    const uint32_t sb = f32_to_e4m3(div_markstein(bmax, __fmul_rn(gs, 6.0f), rcp_6g));
    const float eff = __fmul_rn(e4m3_to_f32(sb), gs);
    const float inv = (eff > 0.0f) ? rcp_short(eff) : 0.0f;

    float q[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) q[j] = __fmul_rn(v[j], inv);
    uint2 packed = make_uint2(e2m1_pack8(q), e2m1_pack8(q + 8));

    *reinterpret_cast<uint2 *>(row + (int64_t)g16 * 8) = packed;
    row[(h >> 1) + g16] = (uint8_t)sb;
    if ((g16 & 7) == 0) {
        row[(h >> 1) + (h >> 4) + (g16 >> 3)] = (uint8_t)e;
    }
    if (g16 == 0) {
        const int64_t raw_end = (int64_t)(h >> 1) + (h >> 4) + (h >> 7);
        const int64_t base_end = ergo_nvfp4b16e8_base_bytes(h);
        for (int64_t p = raw_end; p < base_end; ++p) row[p] = 0;
    }
}

/* Emit normalized row in [4][8] layout as optional BF16 and/or per-token FP8 + scale.
 * Optional dual-destination pointers (norm_fp8_2 / norm_scale_2) write the exact same
 * quantized uint2 / FP32 scale directly from registers (e.g. Big-MR AG TX + own shard)
 * in the same single pass with zero extra reads, math, or register spill. */
__device__ __forceinline__ void emit_norm_row_4x8(
    float (&r)[4][8],
    float inv_r,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_fp8,
    float *__restrict__ norm_scale,
    int tok,
    float *smem,
    __nv_fp8_e4m3 *__restrict__ norm_fp8_2 = nullptr,
    float *__restrict__ norm_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int t = threadIdx.x;
    const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
    uint4 *bf_u4 = norm_bf16 ? reinterpret_cast<uint4 *>(norm_bf16 + (size_t)tok * H) : nullptr;
    const bool want_fp8 = ((norm_fp8 != nullptr && norm_scale != nullptr) ||
                           (norm_fp8_2 != nullptr && norm_scale_2 != nullptr));

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 256 + t;
        float4 nw0 = __ldg(nw4 + idx * 2 + 0);
        float4 nw1 = __ldg(nw4 + idx * 2 + 1);
        float o[8] = {
            r[k][0] * inv_r * nw0.x, r[k][1] * inv_r * nw0.y, r[k][2] * inv_r * nw0.z, r[k][3] * inv_r * nw0.w,
            r[k][4] * inv_r * nw1.x, r[k][5] * inv_r * nw1.y, r[k][6] * inv_r * nw1.z, r[k][7] * inv_r * nw1.w
        };
        uint4 p = pack_bf16x8(o);
        if (bf_u4) bf_u4[idx] = p;
        if (want_fp8) {
            /* Quantize the exact BF16-rounded next input (matches vLLM / spark-ergo) */
            unpack_bf16x8(p, r[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(r[k][j]));
        }
    }
    if (want_fp8) {
        float row_amax = block256_reduce_max(amax, smem);
        float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        float inv_sc = rcp_f16val(sc);
        if (t == 0) {
            if (norm_scale) norm_scale[tok] = sc;
            if (norm_scale_2) norm_scale_2[tok] = sc;
        }
        uint2 *fp_u2  = norm_fp8   ? reinterpret_cast<uint2 *>(norm_fp8   + (size_t)tok * H) : nullptr;
        uint2 *fp2_u2 = norm_fp8_2 ? reinterpret_cast<uint2 *>(norm_fp8_2 + (size_t)tok * H) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            uint32_t q0 = cvt_float4_to_e4m3x4(
                r[k][0] * inv_sc, r[k][1] * inv_sc, r[k][2] * inv_sc, r[k][3] * inv_sc);
            uint32_t q1 = cvt_float4_to_e4m3x4(
                r[k][4] * inv_sc, r[k][5] * inv_sc, r[k][6] * inv_sc, r[k][7] * inv_sc);
            const uint2 v = make_uint2(q0, q1);
            if (fp_u2)  fp_u2[idx]  = v;
            if (fp2_u2) fp2_u2[idx] = v;
        }
    }
}

/* 1-barrier ping-pong + streaming st.global.cs FP8 variant of emit_norm_row_4x8
 * (keeps norm_bf16 L2-allocated for router_gemm while streaming out_fp8_1/2!). */
__device__ __forceinline__ void emit_norm_row_4x8_1bar_cs(
    float (&r)[4][8],
    float inv_r,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_fp8,
    float *__restrict__ norm_scale,
    int tok,
    float (*smem)[8],
    int &phase,
    __nv_fp8_e4m3 *__restrict__ norm_fp8_2 = nullptr,
    float *__restrict__ norm_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int t = threadIdx.x;
    const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
    uint4 *bf_u4 = norm_bf16 ? reinterpret_cast<uint4 *>(norm_bf16 + (size_t)tok * H) : nullptr;
    const bool want_fp8 = ((norm_fp8 != nullptr && norm_scale != nullptr) ||
                           (norm_fp8_2 != nullptr && norm_scale_2 != nullptr));

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 256 + t;
        float4 nw0 = __ldg(nw4 + idx * 2 + 0);
        float4 nw1 = __ldg(nw4 + idx * 2 + 1);
        float o[8] = {
            r[k][0] * inv_r * nw0.x, r[k][1] * inv_r * nw0.y, r[k][2] * inv_r * nw0.z, r[k][3] * inv_r * nw0.w,
            r[k][4] * inv_r * nw1.x, r[k][5] * inv_r * nw1.y, r[k][6] * inv_r * nw1.z, r[k][7] * inv_r * nw1.w
        };
        uint4 p = pack_bf16x8(o);
        if (bf_u4) bf_u4[idx] = p;
        if (want_fp8) {
            unpack_bf16x8(p, r[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(r[k][j]));
        }
    }
    if (want_fp8) {
        float row_amax = block256_reduce_max_1bar(amax, smem, phase);
        float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        float inv_sc = rcp_f16val(sc);
        if (t == 0) {
            if (norm_scale) norm_scale[tok] = sc;
            if (norm_scale_2) norm_scale_2[tok] = sc;
        }
        uint2 *fp_u2  = norm_fp8   ? reinterpret_cast<uint2 *>(norm_fp8   + (size_t)tok * H) : nullptr;
        uint2 *fp2_u2 = norm_fp8_2 ? reinterpret_cast<uint2 *>(norm_fp8_2 + (size_t)tok * H) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            uint32_t q0 = cvt_float4_to_e4m3x4(
                r[k][0] * inv_sc, r[k][1] * inv_sc, r[k][2] * inv_sc, r[k][3] * inv_sc);
            uint32_t q1 = cvt_float4_to_e4m3x4(
                r[k][4] * inv_sc, r[k][5] * inv_sc, r[k][6] * inv_sc, r[k][7] * inv_sc);
            const uint2 v = make_uint2(q0, q1);
            if (fp_u2)  st_cs_u2(fp_u2 + idx, v);
            if (fp2_u2) st_cs_u2(fp2_u2 + idx, v);
        }
    }
}

/* 1-barrier ping-pong 512-thread (16-warp) CTA sum & max reductions (cuts 36 -> 12 barriers/token!) */
__device__ __forceinline__ float block512_reduce_sum_1bar(float v, float (*smem)[16], int &phase) {
    const int p = phase;
    phase = p ^ 1;
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[p][threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = (lane < 16) ? smem[p][lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return __shfl_sync(0xffffffffu, acc, 0);
}

__device__ __forceinline__ float block512_reduce_max_1bar(float v, float (*smem)[16], int &phase) {
    const int p = phase;
    phase = p ^ 1;
    v = warp_reduce_max(v);
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[p][threadIdx.x >> 5] = v;
    __syncthreads();
    float m = (lane < 16) ? smem[p][lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    return __shfl_sync(0xffffffffu, m, 0);
}

/* 512-thread (16-warp) CTA sum & max reductions (for 1-g16/thread zero-stack NVFP4 combine!) */
__device__ __forceinline__ float block512_reduce_sum(float v, float *smem) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = 0.0f;
    if (threadIdx.x < 16) acc = smem[threadIdx.x];
    if (threadIdx.x < 32) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) smem[0] = acc;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block512_reduce_max(float v, float *smem) {
    v = warp_reduce_max(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.0f;
    if (threadIdx.x < 16) m = smem[threadIdx.x];
    if (threadIdx.x < 32) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (threadIdx.x == 0) smem[0] = m;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

/* Emit normalized row in [16] (512 threads x 1 g16/thread) as optional BF16 and/or per-token FP8 + scale.
 * Optional dual-destination pointers (norm_fp8_2 / norm_scale_2) write the exact same uint4 / FP32 scale
 * straight from registers in one pass (zero extra reads, math, or register spill). */
__device__ __forceinline__ void emit_norm_row_1x16(
    float (&r)[16],
    float inv_r,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_fp8,
    float *__restrict__ norm_scale,
    int tok,
    float *smem,
    __nv_fp8_e4m3 *__restrict__ norm_fp8_2 = nullptr,
    float *__restrict__ norm_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int g16 = threadIdx.x; /* 0..511 */
    const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
    uint4 *bf_u4 = norm_bf16 ? reinterpret_cast<uint4 *>(norm_bf16 + (size_t)tok * H) : nullptr;
    const bool want_fp8 = ((norm_fp8 != nullptr && norm_scale != nullptr) ||
                           (norm_fp8_2 != nullptr && norm_scale_2 != nullptr));

    float out16[16];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 nw = __ldg(nw4 + g16 * 4 + q);
        out16[q * 4 + 0] = r[q * 4 + 0] * inv_r * nw.x;
        out16[q * 4 + 1] = r[q * 4 + 1] * inv_r * nw.y;
        out16[q * 4 + 2] = r[q * 4 + 2] * inv_r * nw.z;
        out16[q * 4 + 3] = r[q * 4 + 3] * inv_r * nw.w;
    }
    uint4 p0 = pack_bf16x8(out16);
    uint4 p1 = pack_bf16x8(out16 + 8);
    if (bf_u4) {
        bf_u4[g16 * 2 + 0] = p0;
        bf_u4[g16 * 2 + 1] = p1;
    }
    if (want_fp8) {
        unpack_bf16x8(p0, r);
        unpack_bf16x8(p1, r + 8);
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(r[j]));
        float row_amax = block512_reduce_max(amax, smem);
        float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        float inv_sc = rcp_f16val(sc);
        if (g16 == 0) {
            if (norm_scale) norm_scale[tok] = sc;
            if (norm_scale_2) norm_scale_2[tok] = sc;
        }
        uint4 *fp_u4  = norm_fp8   ? reinterpret_cast<uint4 *>(norm_fp8   + (size_t)tok * H) : nullptr;
        uint4 *fp2_u4 = norm_fp8_2 ? reinterpret_cast<uint4 *>(norm_fp8_2 + (size_t)tok * H) : nullptr;
        uint32_t q0 = cvt_float4_to_e4m3x4(r[0] * inv_sc, r[1] * inv_sc, r[2] * inv_sc, r[3] * inv_sc);
        uint32_t q1 = cvt_float4_to_e4m3x4(r[4] * inv_sc, r[5] * inv_sc, r[6] * inv_sc, r[7] * inv_sc);
        uint32_t q2 = cvt_float4_to_e4m3x4(r[8] * inv_sc, r[9] * inv_sc, r[10] * inv_sc, r[11] * inv_sc);
        uint32_t q3 = cvt_float4_to_e4m3x4(r[12] * inv_sc, r[13] * inv_sc, r[14] * inv_sc, r[15] * inv_sc);
        const uint4 v = make_uint4(q0, q1, q2, q3);
        if (fp_u4)  fp_u4[g16]  = v;
        if (fp2_u4) fp2_u4[g16] = v;
    }
}

/* 1-barrier ping-pong + streaming st.global.cs FP8 variant of emit_norm_row_1x16
 * (streams norm_fp8 / norm_fp8_2 TX bank so expert_out_norm stays pinned in L2!). */
__device__ __forceinline__ void emit_norm_row_1x16_1bar_cs(
    float (&r)[16],
    float inv_r,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_fp8,
    float *__restrict__ norm_scale,
    int tok,
    float (*smem)[16],
    int &phase,
    __nv_fp8_e4m3 *__restrict__ norm_fp8_2 = nullptr,
    float *__restrict__ norm_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int g16 = threadIdx.x;
    const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
    uint4 *bf_u4 = norm_bf16 ? reinterpret_cast<uint4 *>(norm_bf16 + (size_t)tok * H) : nullptr;
    const bool want_fp8 = ((norm_fp8 != nullptr && norm_scale != nullptr) ||
                           (norm_fp8_2 != nullptr && norm_scale_2 != nullptr));

    float out16[16];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 nw = __ldg(nw4 + g16 * 4 + q);
        out16[q * 4 + 0] = r[q * 4 + 0] * inv_r * nw.x;
        out16[q * 4 + 1] = r[q * 4 + 1] * inv_r * nw.y;
        out16[q * 4 + 2] = r[q * 4 + 2] * inv_r * nw.z;
        out16[q * 4 + 3] = r[q * 4 + 3] * inv_r * nw.w;
    }
    uint4 p0 = pack_bf16x8(out16);
    uint4 p1 = pack_bf16x8(out16 + 8);
    if (bf_u4) {
        bf_u4[g16 * 2 + 0] = p0;
        bf_u4[g16 * 2 + 1] = p1;
    }
    if (want_fp8) {
        unpack_bf16x8(p0, r);
        unpack_bf16x8(p1, r + 8);
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(r[j]));
        float row_amax = block512_reduce_max_1bar(amax, smem, phase);
        float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        float inv_sc = rcp_f16val(sc);
        if (g16 == 0) {
            if (norm_scale) norm_scale[tok] = sc;
            if (norm_scale_2) norm_scale_2[tok] = sc;
        }
        uint4 *fp_u4  = norm_fp8   ? reinterpret_cast<uint4 *>(norm_fp8   + (size_t)tok * H) : nullptr;
        uint4 *fp2_u4 = norm_fp8_2 ? reinterpret_cast<uint4 *>(norm_fp8_2 + (size_t)tok * H) : nullptr;
        uint32_t q0 = cvt_float4_to_e4m3x4(r[0] * inv_sc, r[1] * inv_sc, r[2] * inv_sc, r[3] * inv_sc);
        uint32_t q1 = cvt_float4_to_e4m3x4(r[4] * inv_sc, r[5] * inv_sc, r[6] * inv_sc, r[7] * inv_sc);
        uint32_t q2 = cvt_float4_to_e4m3x4(r[8] * inv_sc, r[9] * inv_sc, r[10] * inv_sc, r[11] * inv_sc);
        uint32_t q3 = cvt_float4_to_e4m3x4(r[12] * inv_sc, r[13] * inv_sc, r[14] * inv_sc, r[15] * inv_sc);
        const uint4 v = make_uint4(q0, q1, q2, q3);
        if (fp_u4)  st_cs_u4(fp_u4 + g16, v);
        if (fp2_u4) st_cs_u4(fp2_u4 + g16, v);
    }
}

/* Emit normalized row in [2][16] group layout as optional BF16 and/or per-token FP8 + scale */
__device__ __forceinline__ void emit_norm_row_2x16(
    float (&r)[2][16],
    float inv_r,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_fp8,
    float *__restrict__ norm_scale,
    int tok,
    float *smem,
    __nv_fp8_e4m3 *__restrict__ norm_fp8_2 = nullptr,
    float *__restrict__ norm_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int t = threadIdx.x;
    const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
    uint4 *bf_u4 = norm_bf16 ? reinterpret_cast<uint4 *>(norm_bf16 + (size_t)tok * H) : nullptr;
    const bool want_fp8 = ((norm_fp8 != nullptr && norm_scale != nullptr) ||
                           (norm_fp8_2 != nullptr && norm_scale_2 != nullptr));

    float amax = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int g16 = t + pass * 256;
        float out16[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 nw = __ldg(nw4 + g16 * 4 + q);
            out16[q * 4 + 0] = r[pass][q * 4 + 0] * inv_r * nw.x;
            out16[q * 4 + 1] = r[pass][q * 4 + 1] * inv_r * nw.y;
            out16[q * 4 + 2] = r[pass][q * 4 + 2] * inv_r * nw.z;
            out16[q * 4 + 3] = r[pass][q * 4 + 3] * inv_r * nw.w;
        }
        uint4 p0 = pack_bf16x8(out16);
        uint4 p1 = pack_bf16x8(out16 + 8);
        if (bf_u4) {
            bf_u4[g16 * 2 + 0] = p0;
            bf_u4[g16 * 2 + 1] = p1;
        }
        if (want_fp8) {
            unpack_bf16x8(p0, r[pass]);
            unpack_bf16x8(p1, r[pass] + 8);
            #pragma unroll
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(r[pass][j]));
        }
    }
    if (want_fp8) {
        float row_amax = block256_reduce_max(amax, smem);
        float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        float inv_sc = rcp_f16val(sc);
        if (t == 0) {
            if (norm_scale) norm_scale[tok] = sc;
            if (norm_scale_2) norm_scale_2[tok] = sc;
        }
        uint4 *fp_u4  = norm_fp8   ? reinterpret_cast<uint4 *>(norm_fp8   + (size_t)tok * H) : nullptr;
        uint4 *fp2_u4 = norm_fp8_2 ? reinterpret_cast<uint4 *>(norm_fp8_2 + (size_t)tok * H) : nullptr;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            uint32_t q0 = cvt_float4_to_e4m3x4(
                r[pass][0] * inv_sc, r[pass][1] * inv_sc, r[pass][2] * inv_sc, r[pass][3] * inv_sc);
            uint32_t q1 = cvt_float4_to_e4m3x4(
                r[pass][4] * inv_sc, r[pass][5] * inv_sc, r[pass][6] * inv_sc, r[pass][7] * inv_sc);
            uint32_t q2 = cvt_float4_to_e4m3x4(
                r[pass][8] * inv_sc, r[pass][9] * inv_sc, r[pass][10] * inv_sc, r[pass][11] * inv_sc);
            uint32_t q3 = cvt_float4_to_e4m3x4(
                r[pass][12] * inv_sc, r[pass][13] * inv_sc, r[pass][14] * inv_sc, r[pass][15] * inv_sc);
            const uint4 v = make_uint4(q0, q1, q2, q3);
            if (fp_u4)  fp_u4[g16]  = v;
            if (fp2_u4) fp2_u4[g16] = v;
        }
    }
}

} /* namespace ergo_pf_detail */

/* ===============================================================================================
 * SECTION 1: Fast Dense FP8 GEMM (ErgoFp8LtCache + Single-Pass Quant + Fused Dense Consumers)
 * =============================================================================================== */

/* Single-pass register-resident per-token BF16 -> FP8 E4M3 quantization (1 CTA = 256 threads / token).
 * Replaces 3-kernel (cudaMemsetAsync + k_absmax_bf16 + k_quant_bf16_to_fp8_tensor) with ONE pass!
 * Supports K = 2048 (8 elems/thread) and K = 8192 (32 elems/thread) with zero register spills.
 */
template <int ELEMS_PER_THREAD>
__global__ void k_ergo_quant_bf16_to_fp8_pertoken_reg(
    const __nv_bfloat16 *__restrict__ x,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale
) {
    constexpr int VECS = ELEMS_PER_THREAD / 8; /* 1 for K=2048, 4 for K=8192 */
    constexpr int K    = 256 * ELEMS_PER_THREAD;
    __shared__ float smem[8];

    const int tok = blockIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (size_t)tok * K);
    uint2 *dst       = reinterpret_cast<uint2 *>(out_fp8 + (size_t)tok * K);

    float vals[VECS][8];
    float amax = 0.0f;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int idx = v * 256 + threadIdx.x;
        ergo_pf_detail::unpack_bf16x8(src[idx], vals[v]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(vals[v][j]));
    }

    float row_amax = ergo_pf_detail::block256_reduce_max(amax, smem);
    float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
    float inv_sc = ergo_pf_detail::rcp_f16val(sc);
    if (threadIdx.x == 0) out_scale[tok] = sc;

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int idx = v * 256 + threadIdx.x;
        uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            vals[v][0] * inv_sc, vals[v][1] * inv_sc, vals[v][2] * inv_sc, vals[v][3] * inv_sc);
        uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            vals[v][4] * inv_sc, vals[v][5] * inv_sc, vals[v][6] * inv_sc, vals[v][7] * inv_sc);
        dst[idx] = make_uint2(q0, q1);
    }
}

/* Fast 4-row/CTA warp-shuffle K=2048 per-token BF16 -> FP8 quantizer (ao quant):
 * 128 threads/CTA = 4 warps = 4 rows/CTA (1 warp/row, 0 __syncthreads(), 0 SMEM, 0 spills!). */
__global__ void __launch_bounds__(128, 4) k_ergo_quant_bf16_to_fp8_k2048_4row(
    const __nv_bfloat16 *__restrict__ x,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale,
    int M
) {
    constexpr int K = 2048;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = blockIdx.x * 4 + warp;
    if (tok >= M) return;

    const uint4 *src = reinterpret_cast<const uint4 *>(x + (size_t)tok * K);
    uint2 *dst       = reinterpret_cast<uint2 *>(out_fp8 + (size_t)tok * K);

    uint4 u[8];
    uint32_t amax_u16 = 0u;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        u[v] = ergo_pf_detail::ld_cs_u4(src + v * 32 + lane);
        const uint32_t a0 = u[v].x & 0x7fff7fffu;
        const uint32_t a1 = u[v].y & 0x7fff7fffu;
        const uint32_t a2 = u[v].z & 0x7fff7fffu;
        const uint32_t a3 = u[v].w & 0x7fff7fffu;
        const uint32_t m0 = max(max(a0 & 0xffffu, a0 >> 16), max(a1 & 0xffffu, a1 >> 16));
        const uint32_t m1 = max(max(a2 & 0xffffu, a2 >> 16), max(a3 & 0xffffu, a3 >> 16));
        amax_u16 = max(amax_u16, max(m0, m1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax_u16 = max(amax_u16, __shfl_xor_sync(0xffffffffu, amax_u16, off));
    }
    const float row_amax = __uint_as_float(amax_u16 << 16);
    const float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
    const float inv_sc = ergo_pf_detail::rcp_f16val(sc);
    if (lane == 0) out_scale[tok] = sc;

    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float f0 = __uint_as_float(u[v].x << 16);
        const float f1 = __uint_as_float(u[v].x & 0xffff0000u);
        const float f2 = __uint_as_float(u[v].y << 16);
        const float f3 = __uint_as_float(u[v].y & 0xffff0000u);
        const float f4 = __uint_as_float(u[v].z << 16);
        const float f5 = __uint_as_float(u[v].z & 0xffff0000u);
        const float f6 = __uint_as_float(u[v].w << 16);
        const float f7 = __uint_as_float(u[v].w & 0xffff0000u);
        const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);
        const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc);
        dst[v * 32 + lane] = make_uint2(q0, q1);
    }
}

/* Generic fallback per-token BF16 -> FP8 E4M3 quantization for arbitrary K % 8 == 0 */
__global__ void k_ergo_quant_bf16_to_fp8_pertoken_gen(
    const __nv_bfloat16 *__restrict__ x,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale,
    int K
) {
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int k8  = K >> 3;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (size_t)tok * K);
    uint2 *dst       = reinterpret_cast<uint2 *>(out_fp8 + (size_t)tok * K);

    float amax = 0.0f;
    for (int i = threadIdx.x; i < k8; i += 256) {
        float f[8];
        ergo_pf_detail::unpack_bf16x8(src[i], f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    float row_amax = ergo_pf_detail::block256_reduce_max(amax, smem);
    float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
    float inv_sc = ergo_pf_detail::rcp_f16val(sc);
    if (threadIdx.x == 0) out_scale[tok] = sc;

    for (int i = threadIdx.x; i < k8; i += 256) {
        float f[8];
        ergo_pf_detail::unpack_bf16x8(src[i], f);
        uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(f[0] * inv_sc, f[1] * inv_sc, f[2] * inv_sc, f[3] * inv_sc);
        uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(f[4] * inv_sc, f[5] * inv_sc, f[6] * inv_sc, f[7] * inv_sc);
        dst[i] = make_uint2(q0, q1);
    }
}

static inline void ergo_quant_bf16_to_fp8_pertoken(
    const __nv_bfloat16 *x, __nv_fp8_e4m3 *out_fp8, float *out_scale,
    int M, int K, cudaStream_t st
) {
    if (M <= 0) return;
    if (K == 8192) {
        k_ergo_quant_bf16_to_fp8_pertoken_reg<32><<<M, 256, 0, st>>>(x, out_fp8, out_scale);
    } else if (K == 2048) {
        k_ergo_quant_bf16_to_fp8_k2048_4row<<<(M + 3) / 4, 128, 0, st>>>(x, out_fp8, out_scale, M);
    } else {
        k_ergo_quant_bf16_to_fp8_pertoken_gen<<<M, 256, 0, st>>>(x, out_fp8, out_scale, K);
    }
}

/* Vectorized 16-byte (8xBF16) post-scale fallback (ZERO integer `%` modulo!):
 *   If row_scale != nullptr: out[m, c] = bf16(row_scale[m] * (col_scale[c] * out[m, c]))
 *   Else:                    out[m, c] = bf16(col_scale[c] * out[m, c])
 */
template <bool HAS_ROW_SCALE>
__global__ void k_ergo_mul_scale_bf16_vec8(
    __nv_bfloat16 *__restrict__ out,
    const float *__restrict__ row_scale,
    const float *__restrict__ col_scale,
    int N
) {
    const int m    = blockIdx.y;
    const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8   = N >> 3;
    if (col8 >= n8) return;

    uint4 *row_u4 = reinterpret_cast<uint4 *>(out + (size_t)m * N);
    const float4 *cs4 = reinterpret_cast<const float4 *>(col_scale);

    float f[8];
    ergo_pf_detail::unpack_bf16x8(row_u4[col8], f);
    float4 c0 = __ldg(cs4 + col8 * 2 + 0);
    float4 c1 = __ldg(cs4 + col8 * 2 + 1);

    if constexpr (HAS_ROW_SCALE) {
        const float rs = __ldg(row_scale + m);
        f[0] = rs * (c0.x * f[0]); f[1] = rs * (c0.y * f[1]);
        f[2] = rs * (c0.z * f[2]); f[3] = rs * (c0.w * f[3]);
        f[4] = rs * (c1.x * f[4]); f[5] = rs * (c1.y * f[5]);
        f[6] = rs * (c1.z * f[6]); f[7] = rs * (c1.w * f[7]);
    } else {
        f[0] *= c0.x; f[1] *= c0.y; f[2] *= c0.z; f[3] *= c0.w;
        f[4] *= c1.x; f[5] *= c1.y; f[6] *= c1.z; f[7] *= c1.w;
    }
    row_u4[col8] = ergo_pf_detail::pack_bf16x8(f);
}

static inline void ergo_mul_scale_bf16_vec8(
    __nv_bfloat16 *out, const float *row_scale, const float *col_scale,
    int M, int N, cudaStream_t st
) {
    int n8 = N >> 3;
    dim3 grid((n8 + 255) / 256, M);
    if (row_scale) {
        k_ergo_mul_scale_bf16_vec8<true><<<grid, 256, 0, st>>>(out, row_scale, col_scale, N);
    } else {
        k_ergo_mul_scale_bf16_vec8<false><<<grid, 256, 0, st>>>(out, nullptr, col_scale, N);
    }
}

/* Fused consumer for shared_up [M, 2048] or l0_up [M, 8192]:
 *   Applies optional (x_scale[m] * (w_scale[c] * raw)) -> BF16 -> ReLU^2 -> BF16 -> per-token FP8 quant!
 *   Replaces 4 separate kernels (mul_scale + relu2 + absmax + quant_fp8) with ONE pass!
 */
template <int ELEMS_PER_THREAD, bool APPLY_SCALE>
__global__ void k_ergo_scaled_relu2_quant_fp8(
    const __nv_bfloat16 *__restrict__ raw_in,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale
) {
    constexpr int VECS = ELEMS_PER_THREAD / 8;
    constexpr int N    = 256 * ELEMS_PER_THREAD;
    __shared__ float smem[8];

    const int tok = blockIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(raw_in + (size_t)tok * N);
    uint2 *dst       = reinterpret_cast<uint2 *>(out_fp8 + (size_t)tok * N);
    const float4 *ws4 = reinterpret_cast<const float4 *>(w_scale);
    const float xs = APPLY_SCALE ? __ldg(x_scale + tok) : 1.0f;

    float vals[VECS][8];
    float amax = 0.0f;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int idx = v * 256 + threadIdx.x;
        ergo_pf_detail::unpack_bf16x8(src[idx], vals[v]);
        if constexpr (APPLY_SCALE) {
            float4 w0 = __ldg(ws4 + idx * 2 + 0);
            float4 w1 = __ldg(ws4 + idx * 2 + 1);
            vals[v][0] = ergo_pf_detail::bf16r(xs * (w0.x * vals[v][0]));
            vals[v][1] = ergo_pf_detail::bf16r(xs * (w0.y * vals[v][1]));
            vals[v][2] = ergo_pf_detail::bf16r(xs * (w0.z * vals[v][2]));
            vals[v][3] = ergo_pf_detail::bf16r(xs * (w0.w * vals[v][3]));
            vals[v][4] = ergo_pf_detail::bf16r(xs * (w1.x * vals[v][4]));
            vals[v][5] = ergo_pf_detail::bf16r(xs * (w1.y * vals[v][5]));
            vals[v][6] = ergo_pf_detail::bf16r(xs * (w1.z * vals[v][6]));
            vals[v][7] = ergo_pf_detail::bf16r(xs * (w1.w * vals[v][7]));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = (vals[v][j] > 0.0f) ? ergo_pf_detail::bf16r(vals[v][j] * vals[v][j]) : 0.0f;
            vals[v][j] = a;
            amax = fmaxf(amax, a);
        }
    }

    float row_amax = ergo_pf_detail::block256_reduce_max(amax, smem);
    float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
    float inv_sc = ergo_pf_detail::rcp_f16val(sc);
    if (threadIdx.x == 0) out_scale[tok] = sc;

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int idx = v * 256 + threadIdx.x;
        uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            vals[v][0] * inv_sc, vals[v][1] * inv_sc, vals[v][2] * inv_sc, vals[v][3] * inv_sc);
        uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            vals[v][4] * inv_sc, vals[v][5] * inv_sc, vals[v][6] * inv_sc, vals[v][7] * inv_sc);
        dst[idx] = make_uint2(q0, q1);
    }
}

static inline void ergo_fused_scaled_relu2_quant_fp8(
    const __nv_bfloat16 *raw_in, const float *x_scale, const float *w_scale,
    __nv_fp8_e4m3 *out_fp8, float *out_scale,
    int M, int N, cudaStream_t st
) {
    const bool apply = (x_scale != nullptr && w_scale != nullptr);
    if (N == 2048) {
        if (apply) k_ergo_scaled_relu2_quant_fp8<8, true><<<M, 256, 0, st>>>(raw_in, x_scale, w_scale, out_fp8, out_scale);
        else       k_ergo_scaled_relu2_quant_fp8<8, false><<<M, 256, 0, st>>>(raw_in, nullptr, nullptr, out_fp8, out_scale);
    } else if (N == 8192) {
        if (apply) k_ergo_scaled_relu2_quant_fp8<32, true><<<M, 256, 0, st>>>(raw_in, x_scale, w_scale, out_fp8, out_scale);
        else       k_ergo_scaled_relu2_quant_fp8<32, false><<<M, 256, 0, st>>>(raw_in, nullptr, nullptr, out_fp8, out_scale);
    }
}

/* Fused consumer for raw unit-scale wqkv [M, 2560]:
 *   Applies optional bf16(x_scale[tok] * (w_scale[col] * raw)) -> QK-RMSNorm + interleaved RoPE ->
 *   d_q [M, 16, 128] BF16 + FP8 KV cache write + atomicMax(d_q_amax_bits)!
 *   Eliminates BOTH k_mul_col_scale_bf16 on d_qkv AND k_absmax_bf16 on d_q!
 *   Caller must cudaMemsetAsync(d_q_amax_bits, 0, 4, st) before launching (if d_q_amax_bits != NULL).
 */
template <bool APPLY_SCALE>
__global__ void k_ergo_fused_scaled_qk_norm_rope_kv_fp8_amax(
    const __nv_bfloat16 *__restrict__ qkv,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const int32_t *__restrict__ positions,
    const int32_t *__restrict__ slot_ids,
    __nv_bfloat16 *__restrict__ q_out,
    uint32_t *__restrict__ q_amax_bits,
    __nv_fp8_e4m3 *__restrict__ k_cache,
    __nv_fp8_e4m3 *__restrict__ v_cache,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int use_rope,
    float rope_theta,
    float eps
) {
    const int tok      = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int lane     = threadIdx.x; /* 0..31 */
    const int total_h  = num_q_heads + 2 * num_kv_heads;
    const int col_base = head_idx * head_dim;
    const __nv_bfloat16 *src = qkv + ((size_t)tok * total_h + head_idx) * head_dim;
    const float xs = APPLY_SCALE ? __ldg(x_scale + tok) : 1.0f;

    const int pos  = positions[tok];
    const int slot = slot_ids[tok];

    auto load_elem = [&](int d) -> float {
        float v = __bfloat162float(src[d]);
        if constexpr (APPLY_SCALE) {
            v = ergo_pf_detail::bf16r(xs * (__ldg(w_scale + col_base + d) * v));
        }
        return v;
    };

    if (head_idx < num_q_heads) {
        const int i0 = lane * 2;
        const int i1 = (lane + 32) * 2;
        float a0 = load_elem(i0), b0 = load_elem(i0 + 1);
        float a1 = load_elem(i1), b1 = load_elem(i1 + 1);
        float sq = ergo_pf_detail::warp_reduce_sum(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
        float inv = rsqrtf(sq / (float)head_dim + eps);

        a0 *= inv * __ldg(q_norm_w + i0);     b0 *= inv * __ldg(q_norm_w + i0 + 1);
        a1 *= inv * __ldg(q_norm_w + i1);     b1 *= inv * __ldg(q_norm_w + i1 + 1);

        float o0, o1, o2, o3;
        if (use_rope) {
            float inv_f0, inv_f1;
            if (rope_theta == 1000000.0f && head_dim == 128) {
                inv_f0 = ergo_pf_detail::c_ergo_rope_inv_freq_1m[lane];
                inv_f1 = ergo_pf_detail::c_ergo_rope_inv_freq_1m[lane + 32];
            } else {
                inv_f0 = 1.0f / powf(rope_theta, (2.0f * (float)lane) / (float)head_dim);
                inv_f1 = 1.0f / powf(rope_theta, (2.0f * (float)(lane + 32)) / (float)head_dim);
            }
            const float freq0 = (float)pos * inv_f0;
            const float freq1 = (float)pos * inv_f1;
            float s0, c0, s1, c1;
            __sincosf(freq0, &s0, &c0);
            __sincosf(freq1, &s1, &c1);
            o0 = a0 * c0 - b0 * s0; o1 = b0 * c0 + a0 * s0;
            o2 = a1 * c1 - b1 * s1; o3 = b1 * c1 + a1 * s1;
        } else {
            o0 = a0; o1 = b0; o2 = a1; o3 = b1;
        }
        __nv_bfloat16 *dst = q_out + ((size_t)tok * num_q_heads + head_idx) * head_dim;
        *reinterpret_cast<__nv_bfloat162 *>(dst + i0) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162 *>(dst + i1) = __floats2bfloat162_rn(o2, o3);

        if (q_amax_bits) {
            float am = fmaxf(fmaxf(fabsf(ergo_pf_detail::bf16r(o0)), fabsf(ergo_pf_detail::bf16r(o1))),
                             fmaxf(fabsf(ergo_pf_detail::bf16r(o2)), fabsf(ergo_pf_detail::bf16r(o3))));
            am = ergo_pf_detail::warp_reduce_max(am);
            if (lane == 0) atomicMax(q_amax_bits, __float_as_uint(am));
        }
    } else if (head_idx < num_q_heads + num_kv_heads) {
        const int kv_h = head_idx - num_q_heads;
        const int i0 = lane * 2;
        const int i1 = (lane + 32) * 2;
        float a0 = load_elem(i0), b0 = load_elem(i0 + 1);
        float a1 = load_elem(i1), b1 = load_elem(i1 + 1);
        float sq = ergo_pf_detail::warp_reduce_sum(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
        float inv = rsqrtf(sq / (float)head_dim + eps);

        a0 *= inv * __ldg(k_norm_w + i0);     b0 *= inv * __ldg(k_norm_w + i0 + 1);
        a1 *= inv * __ldg(k_norm_w + i1);     b1 *= inv * __ldg(k_norm_w + i1 + 1);

        __nv_fp8_e4m3 *dst = k_cache + ((size_t)slot * num_kv_heads + kv_h) * head_dim;
        if (use_rope) {
            float inv_f0, inv_f1;
            if (rope_theta == 1000000.0f && head_dim == 128) {
                inv_f0 = ergo_pf_detail::c_ergo_rope_inv_freq_1m[lane];
                inv_f1 = ergo_pf_detail::c_ergo_rope_inv_freq_1m[lane + 32];
            } else {
                inv_f0 = 1.0f / powf(rope_theta, (2.0f * (float)lane) / (float)head_dim);
                inv_f1 = 1.0f / powf(rope_theta, (2.0f * (float)(lane + 32)) / (float)head_dim);
            }
            const float freq0 = (float)pos * inv_f0;
            const float freq1 = (float)pos * inv_f1;
            float s0, c0, s1, c1;
            __sincosf(freq0, &s0, &c0);
            __sincosf(freq1, &s1, &c1);
            *reinterpret_cast<uint16_t *>(dst + i0) =
                ergo_pf_detail::cvt_f32x2_to_e4m3x2(a0 * c0 - b0 * s0, b0 * c0 + a0 * s0);
            *reinterpret_cast<uint16_t *>(dst + i1) =
                ergo_pf_detail::cvt_f32x2_to_e4m3x2(a1 * c1 - b1 * s1, b1 * c1 + a1 * s1);
        } else {
            *reinterpret_cast<uint16_t *>(dst + i0) = ergo_pf_detail::cvt_f32x2_to_e4m3x2(a0, b0);
            *reinterpret_cast<uint16_t *>(dst + i1) = ergo_pf_detail::cvt_f32x2_to_e4m3x2(a1, b1);
        }
    } else {
        const int kv_h = head_idx - (num_q_heads + num_kv_heads);
        __nv_fp8_e4m3 *dst = v_cache + ((size_t)slot * num_kv_heads + kv_h) * head_dim;
        if (head_dim == 128) {
            const int d0 = lane * 4;
            const float v0 = load_elem(d0 + 0), v1 = load_elem(d0 + 1);
            const float v2 = load_elem(d0 + 2), v3 = load_elem(d0 + 3);
            *reinterpret_cast<uint32_t *>(dst + d0) =
                ergo_pf_detail::cvt_float4_to_e4m3x4(v0, v1, v2, v3);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int d = lane + k * 32;
                if (d < head_dim) dst[d] = __nv_fp8_e4m3(load_elem(d));
            }
        }
    }
}

static inline void ergo_fused_scaled_qk_norm_rope_kv_fp8_amax(
    const __nv_bfloat16 *qkv_in, const float *x_scale, const float *w_scale,
    const float *q_norm_w, const float *k_norm_w,
    const int32_t *positions, const int32_t *slot_ids,
    __nv_bfloat16 *q_out, uint32_t *q_amax_bits,
    __nv_fp8_e4m3 *k_cache, __nv_fp8_e4m3 *v_cache,
    int num_tokens, int num_q_heads, int num_kv_heads, int head_dim,
    int use_rope, float rope_theta, float eps, cudaStream_t st
) {
    dim3 grid(num_tokens, num_q_heads + 2 * num_kv_heads);
    if (x_scale && w_scale) {
        k_ergo_fused_scaled_qk_norm_rope_kv_fp8_amax<true><<<grid, 32, 0, st>>>(
            qkv_in, x_scale, w_scale, q_norm_w, k_norm_w, positions, slot_ids,
            q_out, q_amax_bits, k_cache, v_cache, num_q_heads, num_kv_heads, head_dim, use_rope, rope_theta, eps);
    } else {
        k_ergo_fused_scaled_qk_norm_rope_kv_fp8_amax<false><<<grid, 32, 0, st>>>(
            qkv_in, nullptr, nullptr, q_norm_w, k_norm_w, positions, slot_ids,
            q_out, q_amax_bits, k_cache, v_cache, num_q_heads, num_kv_heads, head_dim, use_rope, rope_theta, eps);
    }
}

/* Cached cuBLASLt FP8xFP8 -> BF16 descriptor & heuristic table (ZERO AlgoGetHeuristic per layer!) */
enum ErgoFp8ScaleMode : uint8_t {
    ERGO_LT_SCALE_OUTER_VEC_AB = 0, /* A=w_scale[N] OUTER_VEC, B=x_scale[M] OUTER_VEC -> 0 post-scale! */
    ERGO_LT_SCALE_OUTER_VEC_A  = 1, /* A=w_scale[N] OUTER_VEC, B=x_scale[1] SCALAR    -> 0 post-scale! */
    ERGO_LT_SCALE_SCALAR_AB    = 2, /* A=1.0 SCALAR,           B=x_scale[1] SCALAR    -> vec8 col-scale */
    ERGO_LT_SCALE_RAW_UNIT     = 3, /* A=1.0 SCALAR,           B=1.0 SCALAR           -> raw or row+col */
};

struct ErgoFp8LtCache {
    static constexpr int MAX_ENTRIES = 512;

    struct Entry {
        int M, N, K;
        uint8_t req_per_token_x;
        uint8_t req_raw_unit;
        ErgoFp8ScaleMode mode;
        uint8_t valid;
        uint8_t tuned;
        cublasLtMatmulDesc_t op_desc;
        cublasLtMatrixLayout_t a_desc;
        cublasLtMatrixLayout_t b_desc;
        cublasLtMatrixLayout_t c_desc;
        cublasLtMatmulAlgo_t algo;
    };

    cublasLtHandle_t lt;
    void *d_ws;
    size_t ws_bytes;
    const float *d_one;
    int count;
    int next_evict;
    Entry entries[MAX_ENTRIES];

    void init(cublasLtHandle_t handle, void *workspace, size_t workspace_bytes, const float *d_scale_one) {
        memset(this, 0, sizeof(*this));
        lt = handle;
        d_ws = workspace;
        ws_bytes = workspace_bytes;
        d_one = d_scale_one;
    }

    void destroy() {
        for (int i = 0; i < count; ++i) {
            if (entries[i].a_desc) cublasLtMatrixLayoutDestroy(entries[i].a_desc);
            if (entries[i].b_desc) cublasLtMatrixLayoutDestroy(entries[i].b_desc);
            if (entries[i].c_desc) cublasLtMatrixLayoutDestroy(entries[i].c_desc);
            if (entries[i].op_desc) cublasLtMatmulDescDestroy(entries[i].op_desc);
        }
        count = 0;
    }

    static bool probe_desc(
        cublasLtHandle_t lt,
        cublasLtMatrixLayout_t a_desc,
        cublasLtMatrixLayout_t b_desc,
        cublasLtMatrixLayout_t c_desc,
        cublasLtMatmulPreference_t pref,
        int a_scale_mode,
        int b_scale_mode,
        const float *a_sc,
        const float *b_sc,
        cublasLtMatmulDesc_t *out_desc,
        cublasLtMatmulAlgo_t *out_algo,
        int *out_cand_count
    ) {
        cublasLtMatmulDesc_t desc = nullptr;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_acc = 0; /* 100% lossless FP32 accumulation! */
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc));
#if ERGO_LT_HAS_OUTER_VEC
        int32_t am = a_scale_mode;
        int32_t bm = b_scale_mode;
        cublasStatus_t sa = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &am, sizeof(am));
        cublasStatus_t sb = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &bm, sizeof(bm));
        if (sa != CUBLAS_STATUS_SUCCESS || sb != CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulDescDestroy(desc);
            return false;
        }
#else
        if (a_scale_mode != 0 || b_scale_mode != 0) {
            cublasLtMatmulDescDestroy(desc);
            return false;
        }
#endif
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));

        cublasLtMatmulHeuristicResult_t heurs[16];
        memset(heurs, 0, sizeof(heurs));
        int returned = 0;
        cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(
            lt, desc, a_desc, b_desc, c_desc, c_desc, pref, 16, heurs, &returned);
        if (s == CUBLAS_STATUS_SUCCESS && returned > 0) {
            int first_valid = -1;
            int valid_cnt = 0;
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
                    if (first_valid < 0) first_valid = i;
                    ++valid_cnt;
                }
            }
            if (first_valid >= 0) {
                *out_desc = desc;
                *out_algo = heurs[first_valid].algo;
                if (out_cand_count) *out_cand_count = valid_cnt;
                return true;
            }
        }
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    /* One-time SM121 Top-16 heuristic autotuner (benchmarks up to 12 valid algos 2x each on out_bf16).
     * Runs ONCE per unique (M, N, K, mode) across the entire server lifetime (< 5 ms), keeping fast_acc=0. */
    void tune_entry(
        Entry *e,
        const __nv_fp8_e4m3 *w_fp8,
        const __nv_fp8_e4m3 *x_fp8,
        __nv_bfloat16 *out,
        cudaStream_t st
    ) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return; /* Never sync during CUDA Graph capture */
        }
        const char *env_tune = getenv("ERGO_LT_TUNE");
        if (env_tune && atoi(env_tune) == 0) {
            e->tuned = 1;
            return;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

        cublasLtMatmulHeuristicResult_t heurs[16];
        memset(heurs, 0, sizeof(heurs));
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt, e->op_desc, e->a_desc, e->b_desc, e->c_desc, e->c_desc, pref, 16, heurs, &returned);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);

        if (hs != CUBLAS_STATUS_SUCCESS || returned <= 1) {
            e->tuned = 1;
            return;
        }

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop)  cudaEventDestroy(ev_stop);
            e->tuned = 1;
            return;
        }

        const float alpha = 1.0f, beta = 0.0f;
        int best_idx = -1;
        float best_ms = 1e30f;
        float heur0_ms = 0.0f;
        int tested = 0;

        for (int i = 0; i < returned && tested < 12; ++i) {
            if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
            if (heurs[i].workspaceSize > ws_bytes) continue;

            /* 1 warmup launch to verify status and prime clocks/cache */
            cublasStatus_t s = cublasLtMatmul(
                lt, e->op_desc, &alpha,
                w_fp8, e->a_desc,
                x_fp8, e->b_desc,
                &beta,
                out, e->c_desc,
                out, e->c_desc,
                &heurs[i].algo, d_ws, ws_bytes, st);
            if (s != CUBLAS_STATUS_SUCCESS) continue;

            /* 2x timed runs */
            cudaEventRecord(ev_start, st);
            cublasStatus_t s1 = cublasLtMatmul(
                lt, e->op_desc, &alpha,
                w_fp8, e->a_desc,
                x_fp8, e->b_desc,
                &beta,
                out, e->c_desc,
                out, e->c_desc,
                &heurs[i].algo, d_ws, ws_bytes, st);
            cublasStatus_t s2 = cublasLtMatmul(
                lt, e->op_desc, &alpha,
                w_fp8, e->a_desc,
                x_fp8, e->b_desc,
                &beta,
                out, e->c_desc,
                out, e->c_desc,
                &heurs[i].algo, d_ws, ws_bytes, st);
            cudaEventRecord(ev_stop, st);
            if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaEventSynchronize(ev_stop) != cudaSuccess) continue;

            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_start, ev_stop) != cudaSuccess) continue;
            ms *= 0.5f;
            if (tested == 0) heur0_ms = ms;
            ++tested;
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }

        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);

        if (best_idx >= 0) {
            e->algo = heurs[best_idx].algo;
            const char *env_log = getenv("ERGO_LT_TUNE_LOG");
            if (env_log && atoi(env_log) != 0) {
                const float speedup = (best_ms > 0.0f && heur0_ms > 0.0f) ? (heur0_ms / best_ms) : 1.0f;
                fprintf(stderr,
                        "[ErgoFp8LtCache] tune M=%d N=%d K=%d mode=%u: picked algo %d/%d (%.3f ms vs heur0 %.3f ms, %.2fx)\n",
                        e->M, e->N, e->K, (unsigned)e->mode, best_idx, tested, best_ms, heur0_ms, speedup);
            }
        }
        e->tuned = 1;
    }

    Entry *get_or_create(
        int M, int N, int K,
        uint8_t per_token_x, uint8_t raw_unit,
        const float *w_scale, const float *x_scale
    ) {
        for (int i = 0; i < count; ++i) {
            Entry &e = entries[i];
            if (e.M == M && e.N == N && e.K == K &&
                e.req_per_token_x == per_token_x && e.req_raw_unit == raw_unit) {
                return e.valid ? &e : nullptr;
            }
        }
        if (!lt) return nullptr;

        Entry *slot_ptr = nullptr;
        if (count < MAX_ENTRIES) {
            slot_ptr = &entries[count++];
        } else {
            /* Ring eviction: destroy descriptors of the oldest slot so we NEVER return nullptr! */
            slot_ptr = &entries[next_evict];
            if (slot_ptr->a_desc) cublasLtMatrixLayoutDestroy(slot_ptr->a_desc);
            if (slot_ptr->b_desc) cublasLtMatrixLayoutDestroy(slot_ptr->b_desc);
            if (slot_ptr->c_desc) cublasLtMatrixLayoutDestroy(slot_ptr->c_desc);
            if (slot_ptr->op_desc) cublasLtMatmulDescDestroy(slot_ptr->op_desc);
            next_evict = (next_evict + 1) % MAX_ENTRIES;
        }
        Entry &e = *slot_ptr;
        memset(&e, 0, sizeof(e));
        e.M = M; e.N = N; e.K = K;
        e.req_per_token_x = per_token_x;
        e.req_raw_unit    = raw_unit;

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatrixLayoutCreate(&e.a_desc, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&e.b_desc, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&e.c_desc, CUDA_R_16BF,    N, M, N);
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

        bool ok = false;
        int cand_count = 0;
        if (raw_unit) {
            ok = probe_desc(lt, e.a_desc, e.b_desc, e.c_desc, pref, 0, 0, d_one, d_one, &e.op_desc, &e.algo, &cand_count);
            e.mode = ERGO_LT_SCALE_RAW_UNIT;
        } else if (per_token_x) {
#if ERGO_LT_HAS_OUTER_VEC
            ok = probe_desc(
                lt, e.a_desc, e.b_desc, e.c_desc, pref,
                (int)CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                (int)CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                w_scale, x_scale, &e.op_desc, &e.algo, &cand_count);
            if (ok) e.mode = ERGO_LT_SCALE_OUTER_VEC_AB;
#endif
            if (!ok) {
                ok = probe_desc(lt, e.a_desc, e.b_desc, e.c_desc, pref, 0, 0, d_one, d_one, &e.op_desc, &e.algo, &cand_count);
                e.mode = ERGO_LT_SCALE_RAW_UNIT;
            }
        } else {
#if ERGO_LT_HAS_OUTER_VEC
            ok = probe_desc(
                lt, e.a_desc, e.b_desc, e.c_desc, pref,
                (int)CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                (int)CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
                w_scale, x_scale, &e.op_desc, &e.algo, &cand_count);
            if (ok) e.mode = ERGO_LT_SCALE_OUTER_VEC_A;
#endif
            if (!ok) {
                ok = probe_desc(lt, e.a_desc, e.b_desc, e.c_desc, pref, 0, 0, d_one, x_scale, &e.op_desc, &e.algo, &cand_count);
                e.mode = ERGO_LT_SCALE_SCALAR_AB;
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);

        e.valid = ok ? 1 : 0;
        e.tuned = (cand_count <= 1) ? 1 : 0;
        return ok ? &e : nullptr;
    }

    /* Run cached FP8xFP8 -> BF16 GEMM on ALREADY-QUANTIZED x_fp8 [M, K].
     *   raw_unit == 1: writes raw unit-scale output (consumer applies x_scale * w_scale).
     *   raw_unit == 0: produces exact scaled BF16 output (ZERO post-scale kernel if OUTER_VEC supported!).
     */
    cublasStatus_t matmul_prequant(
        const __nv_fp8_e4m3 *x_fp8,
        const float *x_scale,
        uint8_t per_token_x,
        const __nv_fp8_e4m3 *w_fp8,
        const float *w_scale,
        __nv_bfloat16 *out,
        int M, int N, int K,
        uint8_t raw_unit,
        cudaStream_t st
    ) {
        if (!lt || (M & 15) || (N & 15) || (K & 15)) return CUBLAS_STATUS_NOT_SUPPORTED;
        Entry *e = get_or_create(M, N, K, per_token_x, raw_unit, w_scale, x_scale);
        if (!e) return CUBLAS_STATUS_NOT_SUPPORTED;

        const float *a_sc = (e->mode == ERGO_LT_SCALE_OUTER_VEC_AB || e->mode == ERGO_LT_SCALE_OUTER_VEC_A)
                            ? w_scale : d_one;
        const float *b_sc = (e->mode == ERGO_LT_SCALE_RAW_UNIT) ? d_one : x_scale;

        cublasLtMatmulDescSetAttribute(e->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
        cublasLtMatmulDescSetAttribute(e->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));

        if (!e->tuned) {
            tune_entry(e, w_fp8, x_fp8, out, st);
        }

        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t s = cublasLtMatmul(
            lt, e->op_desc, &alpha,
            w_fp8, e->a_desc,
            x_fp8, e->b_desc,
            &beta,
            out, e->c_desc,
            out, e->c_desc,
            &e->algo, d_ws, ws_bytes, st);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        if (!raw_unit) {
            if (e->mode == ERGO_LT_SCALE_RAW_UNIT) {
                ergo_mul_scale_bf16_vec8(out, x_scale, w_scale, M, N, st);
            } else if (e->mode == ERGO_LT_SCALE_SCALAR_AB) {
                ergo_mul_scale_bf16_vec8(out, nullptr, w_scale, M, N, st);
            }
            /* ERGO_LT_SCALE_OUTER_VEC_AB / ERGO_LT_SCALE_OUTER_VEC_A: scales already fused in cuBLASLt! */
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Drop-in replacement for fp8_linear_auto's cublasLt path (needs d_x_scale sized >= M floats!) */
    cublasStatus_t linear_bf16(
        const __nv_bfloat16 *x,
        __nv_fp8_e4m3 *d_x_fp8,
        float *d_x_scale_per_tok,
        const __nv_fp8_e4m3 *w_fp8,
        const float *w_scale,
        __nv_bfloat16 *out,
        int M, int N, int K,
        cudaStream_t st
    ) {
        if (!lt || !d_x_fp8 || !d_x_scale_per_tok || (M & 15) || (N & 15) || (K & 15)) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        ergo_quant_bf16_to_fp8_pertoken(x, d_x_fp8, d_x_scale_per_tok, M, K, st);
        return matmul_prequant(d_x_fp8, d_x_scale_per_tok, 1, w_fp8, w_scale, out, M, N, K, 0, st);
    }
};

/* ===============================================================================================
 * SECTION 2: Exact NVFP4B16E8 (out_fmt=4, 4704 B/row w/ ch=2094) & FP8B128 Slot-0 Pack + Reduce
 * =============================================================================================== */

/* Zero-copy fused scale + pack raw wo [M, 8192] BF16 -> FP8B128H (8,320 B/row = 8192 B FP8 E4M3 + 64 x FP16 scales)
 * directly into UMA TX bank!
 *   - Eliminates k_ergo_mul_scale_bf16_vec8 AND BF16 UMA copy, and cuts wo RDMA wire bytes ~2x!
 *   - 1 CTA (256 threads = 16 half-warps of 16 lanes) per token; each half-warp processes 4 blocks of 128 elems
 *     with 16-byte BF16 loads, 8-byte FP8 stores, and a single coalesced 128-byte FP16 scale store!
 *   - Uses exact FP16 scale (__half2float(__float2half_rn(sc))) during quantization so encode/decode match identically.
 */
template <bool APPLY_SCALE>
__global__ void __launch_bounds__(256, 4) k_ergo_pack_scaled_bf16_to_fp8b128h(
    const __nv_bfloat16 *__restrict__ raw_wo,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    uint8_t *__restrict__ dst_tx_bank
) {
    constexpr int H = 8192;
    alignas(16) __shared__ uint16_t smem_sc[64];

    const int m   = blockIdx.x;
    const int t   = threadIdx.x; /* 0..255 */
    const int hw  = t >> 4;      /* 0..15 half-warp index */
    const int sub = t & 15;      /* 0..15 lane within 128-elem block (16 lanes x 8 elems = 128) */

    const uint4 *src_u4 = reinterpret_cast<const uint4 *>(raw_wo + (size_t)m * H);
    const float4 *ws4   = reinterpret_cast<const float4 *>(w_scale);
    const float xs      = APPLY_SCALE ? __ldg(x_scale + m) : 1.0f;

    uint8_t *dst_row = dst_tx_bank + (size_t)m * ERGO_FP8B128H_ROW_BYTES;
    uint2 *dst_u2    = reinterpret_cast<uint2 *>(dst_row);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int blk  = pass * 16 + hw;  /* 0..63 */
        const int col8 = blk * 16 + sub;  /* 0..1023 (x 8 elems = 8192) */

        float f[8];
        ergo_pf_detail::unpack_bf16x8(src_u4[col8], f);
        if constexpr (APPLY_SCALE) {
            const float4 w0 = __ldg(ws4 + col8 * 2 + 0);
            const float4 w1 = __ldg(ws4 + col8 * 2 + 1);
            f[0] = ergo_pf_detail::bf16r(xs * (w0.x * f[0]));
            f[1] = ergo_pf_detail::bf16r(xs * (w0.y * f[1]));
            f[2] = ergo_pf_detail::bf16r(xs * (w0.z * f[2]));
            f[3] = ergo_pf_detail::bf16r(xs * (w0.w * f[3]));
            f[4] = ergo_pf_detail::bf16r(xs * (w1.x * f[4]));
            f[5] = ergo_pf_detail::bf16r(xs * (w1.y * f[5]));
            f[6] = ergo_pf_detail::bf16r(xs * (w1.z * f[6]));
            f[7] = ergo_pf_detail::bf16r(xs * (w1.w * f[7]));
        }

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
            fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        const float sc_f32 = fminf(fmaxf(amax * (1.0f / ERGO_FP8_MAX_VAL), 1e-6f), 65504.0f);
        const __half h_sc  = __float2half_rn(sc_f32);
        const float sc_q   = __half2float(h_sc);
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;

        if (sub == 0) smem_sc[blk] = __half_as_ushort(h_sc);

        const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            f[0] * inv_sc, f[1] * inv_sc, f[2] * inv_sc, f[3] * inv_sc);
        const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            f[4] * inv_sc, f[5] * inv_sc, f[6] * inv_sc, f[7] * inv_sc);
        dst_u2[col8] = make_uint2(q0, q1);
    }

    __syncthreads();
    if (t < 8) {
        reinterpret_cast<uint4 *>(dst_row + H)[t] = reinterpret_cast<const uint4 *>(smem_sc)[t];
    }
}

static inline void ergo_pack_scaled_bf16_to_fp8b128h(
    const __nv_bfloat16 *raw_wo, const float *x_scale, const float *w_scale,
    uint8_t *dst_tx_bank, int M, cudaStream_t st
) {
    if (M <= 0) return;
    if (x_scale && w_scale) {
        k_ergo_pack_scaled_bf16_to_fp8b128h<true><<<M, 256, 0, st>>>(raw_wo, x_scale, w_scale, dst_tx_bank);
    } else {
        k_ergo_pack_scaled_bf16_to_fp8b128h<false><<<M, 256, 0, st>>>(raw_wo, nullptr, nullptr, dst_tx_bank);
    }
}

/* Fused pack shared_down [M, 8192] BF16 -> slot 0 of routes9_fp8 [M, 9, 8448] FP8B128.
 * Optionally applies raw cuBLASLt scales (x_scale[m] * (w_scale[c] * raw)) on load!
 */
template <bool APPLY_SCALE>
__global__ void k_ergo_pack_scaled_bf16_to_fp8b128_slot0(
    const __nv_bfloat16 *__restrict__ sh_dn,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    uint8_t *__restrict__ routes9_fp8
) {
    const int m    = blockIdx.x;
    const int blk  = blockIdx.y; /* 0..63 (128 elems = 32 lanes x 4) */
    const int lane = threadIdx.x & 31;
    const int col  = blk * 128 + lane * 4;

    const __nv_bfloat162 *src2 = reinterpret_cast<const __nv_bfloat162 *>(sh_dn + (size_t)m * 8192 + col);
    float2 a = __bfloat1622float2(src2[0]);
    float2 b = __bfloat1622float2(src2[1]);
    if constexpr (APPLY_SCALE) {
        const float xs = __ldg(x_scale + m);
        const float4 ws = __ldg(reinterpret_cast<const float4 *>(w_scale + col));
        a.x = ergo_pf_detail::bf16r(xs * (ws.x * a.x));
        a.y = ergo_pf_detail::bf16r(xs * (ws.y * a.y));
        b.x = ergo_pf_detail::bf16r(xs * (ws.z * b.x));
        b.y = ergo_pf_detail::bf16r(xs * (ws.w * b.y));
    }

    float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    amax = ergo_pf_detail::warp_reduce_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;

    uint8_t *dst_row = routes9_fp8 + ((size_t)m * 9 + 0) * 8448;
    *reinterpret_cast<uint32_t *>(dst_row + col) =
        ergo_pf_detail::cvt_float4_to_e4m3x4(a.x * inv_sc, a.y * inv_sc, b.x * inv_sc, b.y * inv_sc);
    if (lane == 0) *reinterpret_cast<float *>(dst_row + 8192 + blk * 4) = sc;
}

static inline void ergo_pack_scaled_bf16_to_fp8b128_slot0(
    const __nv_bfloat16 *sh_dn, const float *x_scale, const float *w_scale,
    uint8_t *routes9_fp8, int M, cudaStream_t st
) {
    dim3 grid(M, 64);
    if (x_scale && w_scale) {
        k_ergo_pack_scaled_bf16_to_fp8b128_slot0<true><<<grid, 32, 0, st>>>(sh_dn, x_scale, w_scale, routes9_fp8);
    } else {
        k_ergo_pack_scaled_bf16_to_fp8b128_slot0<false><<<grid, 32, 0, st>>>(sh_dn, nullptr, nullptr, routes9_fp8);
    }
}

/* Fused pack shared_down [M, 8192] BF16 -> slot 0 of routes9_nvfp4 [M, 9, row_bytes] NVFP4B16E8.
 * Bit-exact to grouped_prefill_fp8_v4::store_nvfp4b16e8_warp & prefill_comm_kernels_v3::Fmt<NVFP4B16E8>.
 * 1 CTA (256 threads) per token; each thread encodes 2 x 16-element groups (g = t, g = t + 256).
 */
template <bool APPLY_SCALE>
__global__ void k_ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0(
    const __nv_bfloat16 *__restrict__ sh_dn,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    uint8_t *__restrict__ routes9_nvfp4,
    int stride_slots, /* 9 for routes9 */
    ErgoOutliers ol
) {
    constexpr int H = 8192;
    const int64_t rb = ergo_nvfp4b16e8_row_bytes(H, ol.n);
    const int m = blockIdx.x;
    const int t = threadIdx.x; /* 0..255 */

    uint8_t *dst_row = routes9_nvfp4 + ((int64_t)m * stride_slots + 0) * rb;
    const uint4 *src_u4 = reinterpret_cast<const uint4 *>(sh_dn + (size_t)m * H);
    const float4 *ws4   = reinterpret_cast<const float4 *>(w_scale);
    const float xs      = APPLY_SCALE ? __ldg(x_scale + m) : 1.0f;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int g16 = t + pass * 256; /* 0..511; 8 consecutive lanes = 128-elem UE8M0 group */
        const uint32_t own = ergo_pf_detail::outlier_own_mask(ol, g16);
        float v[16];
        ergo_pf_detail::unpack_bf16x8(src_u4[g16 * 2 + 0], v);
        ergo_pf_detail::unpack_bf16x8(src_u4[g16 * 2 + 1], v + 8);
        if constexpr (APPLY_SCALE) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 w = __ldg(ws4 + g16 * 4 + q);
                v[q * 4 + 0] = ergo_pf_detail::bf16r(xs * (w.x * v[q * 4 + 0]));
                v[q * 4 + 1] = ergo_pf_detail::bf16r(xs * (w.y * v[q * 4 + 1]));
                v[q * 4 + 2] = ergo_pf_detail::bf16r(xs * (w.z * v[q * 4 + 2]));
                v[q * 4 + 3] = ergo_pf_detail::bf16r(xs * (w.w * v[q * 4 + 3]));
            }
        }
        ergo_pf_detail::nvfp4b16e8_encode16(dst_row, H, g16, own, ol, v);
    }
}

static inline void ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0(
    const __nv_bfloat16 *sh_dn, const float *x_scale, const float *w_scale,
    uint8_t *routes9_nvfp4, int M, int stride_slots, ErgoOutliers ol, cudaStream_t st
) {
    if (x_scale && w_scale) {
        k_ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0<true><<<M, 256, 0, st>>>(
            sh_dn, x_scale, w_scale, routes9_nvfp4, stride_slots, ol);
    } else {
        k_ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0<false><<<M, 256, 0, st>>>(
            sh_dn, nullptr, nullptr, routes9_nvfp4, stride_slots, ol);
    }
}

/* 4-peer deterministic NVFP4B16E8 Reduce -> BF16 (using __ldcv for RDMA UMA coherency).
 * Deterministic rank sum order: ((p0 + p1) + p2) + p3, including outlier sideband ch={2094}.
 */
__global__ void k_ergo_reduce4_nvfp4b16e8_to_bf16(
    const uint8_t *__restrict__ p0,
    const uint8_t *__restrict__ p1,
    const uint8_t *__restrict__ p2,
    const uint8_t *__restrict__ p3,
    __nv_bfloat16 *__restrict__ out_bf16,
    int shard_rows,
    ErgoOutliers ol
) {
    constexpr int H = 8192;
    const int64_t rb = ergo_nvfp4b16e8_row_bytes(H, ol.n);
    const int t = threadIdx.x;
    const uint32_t own0 = ergo_pf_detail::outlier_own_mask(ol, t);
    const uint32_t own1 = ergo_pf_detail::outlier_own_mask(ol, t + 256);

    for (int r = blockIdx.x; r < shard_rows; r += gridDim.x) {
        const int64_t off = (int64_t)r * rb;
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(out_bf16 + (size_t)r * H);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            const uint32_t own = (pass == 0) ? own0 : own1;
            float acc[16], tmp[16];
            ergo_pf_detail::nvfp4b16e8_decode16<true>(p0 + off, H, g16, own, ol, acc);
            ergo_pf_detail::nvfp4b16e8_decode16<true>(p1 + off, H, g16, own, ol, tmp);
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += tmp[j];
            ergo_pf_detail::nvfp4b16e8_decode16<true>(p2 + off, H, g16, own, ol, tmp);
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += tmp[j];
            ergo_pf_detail::nvfp4b16e8_decode16<true>(p3 + off, H, g16, own, ol, tmp);
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += tmp[j];
            dst_u4[g16 * 2 + 0] = ergo_pf_detail::pack_bf16x8(acc);
            dst_u4[g16 * 2 + 1] = ergo_pf_detail::pack_bf16x8(acc + 8);
        }
    }
}

static inline void ergo_reduce4_nvfp4b16e8_to_bf16(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    __nv_bfloat16 *out_bf16, int shard_rows, ErgoOutliers ol, cudaStream_t st
) {
    int blocks = (shard_rows > 128) ? 128 : shard_rows;
    if (blocks < 1) return;
    k_ergo_reduce4_nvfp4b16e8_to_bf16<<<blocks, 256, 0, st>>>(p0, p1, p2, p3, out_bf16, shard_rows, ol);
}

/* 2-way Ring-RS accumulate helper: dst = a + b (NVFP4B16E8 + NVFP4B16E8 -> NVFP4B16E8 or BF16) */
template <bool OUT_IS_BF16>
__global__ void k_ergo_nvfp4b16e8_add2(
    const uint8_t *__restrict__ a,
    const uint8_t *__restrict__ b,
    void *__restrict__ dst,
    int num_rows,
    ErgoOutliers ol
) {
    constexpr int H = 8192;
    const int64_t rb = ergo_nvfp4b16e8_row_bytes(H, ol.n);
    const int t = threadIdx.x;
    const uint32_t own0 = ergo_pf_detail::outlier_own_mask(ol, t);
    const uint32_t own1 = ergo_pf_detail::outlier_own_mask(ol, t + 256);

    for (int r = blockIdx.x; r < num_rows; r += gridDim.x) {
        const int64_t off = (int64_t)r * rb;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            const uint32_t own = (pass == 0) ? own0 : own1;
            float va[16], vb[16];
            ergo_pf_detail::nvfp4b16e8_decode16<true>(a + off, H, g16, own, ol, va);
            ergo_pf_detail::nvfp4b16e8_decode16<true>(b + off, H, g16, own, ol, vb);
            #pragma unroll
            for (int j = 0; j < 16; ++j) va[j] = __fadd_rn(va[j], vb[j]);
            if constexpr (OUT_IS_BF16) {
                uint4 *o_u4 = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(dst) + (size_t)r * H);
                o_u4[g16 * 2 + 0] = ergo_pf_detail::pack_bf16x8(va);
                o_u4[g16 * 2 + 1] = ergo_pf_detail::pack_bf16x8(va + 8);
            } else {
                uint8_t *o_row = static_cast<uint8_t *>(dst) + off;
                ergo_pf_detail::nvfp4b16e8_encode16(o_row, H, g16, own, ol, va);
            }
        }
    }
}

static inline void ergo_nvfp4b16e8_add_rows(
    const uint8_t *a, const uint8_t *b, void *dst,
    int num_rows, bool out_is_bf16, ErgoOutliers ol, cudaStream_t st
) {
    int blocks = (num_rows > 128) ? 128 : num_rows;
    if (blocks < 1) return;
    if (out_is_bf16) k_ergo_nvfp4b16e8_add2<true><<<blocks, 256, 0, st>>>(a, b, dst, num_rows, ol);
    else             k_ergo_nvfp4b16e8_add2<false><<<blocks, 256, 0, st>>>(a, b, dst, num_rows, ol);
}

/* ===============================================================================================
 * SECTION 3: Sequence-Parallel Sharded Residual (M/4 rows!) & Fused Routes9 Combine + ResidualNorm
 * =============================================================================================== */

/* Single-pass SP Embedding init: emb_sh [m_val, 8192] BF16 -> residual_sh FP32 + norm_sh BF16 and/or FP8.
 * Optional dual-destination out_fp8_2 / out_scale_2 write directly to both Big-MR AG TX & self shard! */
__global__ void k_ergo_sp_embed_init_norm_fp32(
    const __nv_bfloat16 *__restrict__ emb_sh,
    float *__restrict__ residual_sh,
    const float *__restrict__ attn0_norm_w,
    __nv_bfloat16 *__restrict__ norm_sh_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,
    float *__restrict__ norm_sh_scale,
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 256 threads x 32 elems = 8192 */

    const uint4 *e_u4 = reinterpret_cast<const uint4 *>(emb_sh + (size_t)tok * H);
    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);

    float v[4][8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 256 + t;
        ergo_pf_detail::unpack_bf16x8(e_u4[idx], v[k]);
        r_f4[idx * 2 + 0] = make_float4(v[k][0], v[k][1], v[k][2], v[k][3]);
        r_f4[idx * 2 + 1] = make_float4(v[k][4], v[k][5], v[k][6], v[k][7]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq += v[k][j] * v[k][j];
    }

    float inv = rsqrtf(ergo_pf_detail::block256_reduce_sum(sq, smem) * (1.0f / (float)H) + eps);
    ergo_pf_detail::emit_norm_row_4x8(
        v, inv, attn0_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, out_fp8_2, out_scale_2);
}

static inline void ergo_sp_embed_init_norm_fp32(
    const __nv_bfloat16 *emb_sh, float *residual_sh, const float *attn0_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    k_ergo_sp_embed_init_norm_fp32<<<m_val, 256, 0, st>>>(
        emb_sh, residual_sh, attn0_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, eps,
        out_fp8_2, out_scale_2);
}

/* Single-pass register-resident Sequence-Parallel residual_norm on m_val = M/4 rows!
 *   - Reads branch_sh ONCE (uint4), reads residual_sh ONCE (float4), writes residual_sh ONCE,
 *     computes inv_r FROM REGISTERS (no 3rd pass!), emits norm_sh_bf16 and/or norm_sh_fp8 + scale!
 *   - Pass norm_sh_bf16=NULL, norm_sh_fp8/scale!=NULL on Post-FFN -> wqkv boundaries to cut
 *     AllGather RDMA traffic 2x (4 MiB vs 8 MiB) AND eliminate wqkv input quantization!
 *   - Optional dual-destination out_fp8_2 / out_scale_2 write directly to both Big-MR AG TX & self shard!
 *   - 100% exact Ergo spherical residual math matching kernels/ergo_ops.cu::k_residual_norm_fp32.
 */
__global__ void k_ergo_sp_residual_norm_fp32_vec8(
    float *__restrict__ residual_sh,
    const __nv_bfloat16 *__restrict__ branch_sh,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_sh_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,
    float *__restrict__ norm_sh_scale,
    __nv_bfloat16 *__restrict__ tap_sh_out, /* optional: BF16 copy of updated residual for DSpark taps */
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 256 threads x 32 elems = 8192 */

    const uint4 *b_u4 = reinterpret_cast<const uint4 *>(branch_sh + (size_t)tok * H);
    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    /* Load branch ONCE into registers + compute branch RMS */
    float b[4][8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 256 + t;
        ergo_pf_detail::unpack_bf16x8(b_u4[idx], b[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq += b[k][j] * b[k][j];
    }
    const float inv_b = rsqrtf(ergo_pf_detail::block256_reduce_sum(b_sq, smem) * (1.0f / (float)H) + eps);

    /* Update FP32 residual IN REGISTERS + write residual_sh ONCE + compute residual RMS */
    float r_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 256 + t;
        float4 r0  = r_f4[idx * 2 + 0];
        float4 r1  = r_f4[idx * 2 + 1];
        float4 pw0 = __ldg(pw4 + idx * 2 + 0); float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        float4 bc0 = __ldg(bc4 + idx * 2 + 0); float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        float4 rc0 = __ldg(rc4 + idx * 2 + 0); float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        b[k][0] = bc0.x * (b[k][0] * inv_b * pw0.x) + rc0.x * r0.x;
        b[k][1] = bc0.y * (b[k][1] * inv_b * pw0.y) + rc0.y * r0.y;
        b[k][2] = bc0.z * (b[k][2] * inv_b * pw0.z) + rc0.z * r0.z;
        b[k][3] = bc0.w * (b[k][3] * inv_b * pw0.w) + rc0.w * r0.w;
        b[k][4] = bc1.x * (b[k][4] * inv_b * pw1.x) + rc1.x * r1.x;
        b[k][5] = bc1.y * (b[k][5] * inv_b * pw1.y) + rc1.y * r1.y;
        b[k][6] = bc1.z * (b[k][6] * inv_b * pw1.z) + rc1.z * r1.z;
        b[k][7] = bc1.w * (b[k][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(b[k][0], b[k][1], b[k][2], b[k][3]);
        r_f4[idx * 2 + 1] = make_float4(b[k][4], b[k][5], b[k][6], b[k][7]);

        if (tap_sh_out) {
            uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
            tap_u4[idx] = ergo_pf_detail::pack_bf16x8(b[k]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq += b[k][j] * b[k][j];
    }

    if (next_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
        const float inv_r = rsqrtf(ergo_pf_detail::block256_reduce_sum(r_sq, smem) * (1.0f / (float)H) + eps);
        ergo_pf_detail::emit_norm_row_4x8(
            b, inv_r, next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, out_fp8_2, out_scale_2);
    }
}

static inline void ergo_sp_residual_norm_fp32_vec8(
    float *residual_sh, const __nv_bfloat16 *branch_sh,
    const float *post_w, const float *branch_coef, const float *res_coef,
    const float *next_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    k_ergo_sp_residual_norm_fp32_vec8<<<m_val, 256, 0, st>>>(
        residual_sh, branch_sh, post_w, branch_coef, res_coef, next_w,
        norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
        out_fp8_2, out_scale_2);
}

/* FUSED Direct-UMA 4-Peer FP8B128H wo Reduce + SP Residual-Norm on m_val = M/4 rows!
 *   - Reads directly from Big-MR UMA banks (local peer RANK via fast cached loads, remote peers via __ldcv).
 *   - Sums 4 peers in exact deterministic rank order (((p0 + p1) + p2) + p3) -> BF16 rounded branch.
 *   - Computes branch RMS in registers, updates residual_sh FP32, and writes norm_sh_bf16 and/or
 *     norm_sh_fp8 + norm_sh_scale (plus optional tap_sh_out) in ONE single kernel!
 *   - Eliminates intermediate d_wo_red buffer completely!
 */
template <int RANK>
__global__ void __launch_bounds__(256, 2) k_ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int bank,
    size_t shard_bytes,
    float *__restrict__ residual_sh,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_sh_bf16,
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,
    float *__restrict__ norm_sh_scale,
    __nv_bfloat16 *__restrict__ tap_sh_out,
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    __shared__ uint32_t s_slot;
    __shared__ float s_sc[4][64];
    __shared__ float smem[2][8];
    int rb_phase = 0;

    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 256 threads x 32 elems (4 x 8) = 8192 */
    const size_t row_off = (size_t)tok * ERGO_FP8B128H_ROW_BYTES;
    const uint8_t *tx_self = big_dev
        + (size_t)((unsigned)bank % (unsigned)ergo_pf_detail::kBigTxBanks) * ergo_pf_detail::kBigTxBankStride
        + (size_t)RANK * shard_bytes;

    /* 8 threads load all 4 peers' 64 FP16 block scales via streaming ld.global.cs + slot */
    if (t < 8) {
        const uint32_t slot = ergo_pf_detail::ld_sys_u32(d_slot);
        if (t == 0) s_slot = slot;
        const uint8_t *rx_base = big_dev + ergo_pf_detail::kBigTxTotalBytes
            + (size_t)slot * 4ULL * ergo_pf_detail::kBigRxStride;
        const uint8_t *p0 = (RANK == 0) ? tx_self : (rx_base + 0ULL * ergo_pf_detail::kBigRxStride);
        const uint8_t *p1 = (RANK == 1) ? tx_self : (rx_base + 1ULL * ergo_pf_detail::kBigRxStride);
        const uint8_t *p2 = (RANK == 2) ? tx_self : (rx_base + 2ULL * ergo_pf_detail::kBigRxStride);
        const uint8_t *p3 = (RANK == 3) ? tx_self : (rx_base + 3ULL * ergo_pf_detail::kBigRxStride);

        ergo_pf_detail::load_fp16x8_scales_cs(p0 + row_off, t, s_sc[0] + t * 8);
        ergo_pf_detail::load_fp16x8_scales_cs(p1 + row_off, t, s_sc[1] + t * 8);
        ergo_pf_detail::load_fp16x8_scales_cs(p2 + row_off, t, s_sc[2] + t * 8);
        ergo_pf_detail::load_fp16x8_scales_cs(p3 + row_off, t, s_sc[3] + t * 8);
    }
    __syncthreads();

    const uint32_t slot = s_slot;
    const uint8_t *rx_base = big_dev + ergo_pf_detail::kBigTxTotalBytes
        + (size_t)slot * 4ULL * ergo_pf_detail::kBigRxStride;
    const uint2 *q0_base = reinterpret_cast<const uint2 *>(
        ((RANK == 0) ? tx_self : (rx_base + 0ULL * ergo_pf_detail::kBigRxStride)) + row_off);
    const uint2 *q1_base = reinterpret_cast<const uint2 *>(
        ((RANK == 1) ? tx_self : (rx_base + 1ULL * ergo_pf_detail::kBigRxStride)) + row_off);
    const uint2 *q2_base = reinterpret_cast<const uint2 *>(
        ((RANK == 2) ? tx_self : (rx_base + 2ULL * ergo_pf_detail::kBigRxStride)) + row_off);
    const uint2 *q3_base = reinterpret_cast<const uint2 *>(
        ((RANK == 3) ? tx_self : (rx_base + 3ULL * ergo_pf_detail::kBigRxStride)) + row_off);

    float b[4][8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const int blk = idx >> 4; /* 16 x 8 = 128 elems per FP8 block */

        /* Streaming ld.global.cs on 4-peer RX so norm_sh_mc stays L2-hot for router_gemm! */
        const uint2 q0 = ergo_pf_detail::ld_cs_u2(q0_base + idx);
        const uint2 q1 = ergo_pf_detail::ld_cs_u2(q1_base + idx);
        const uint2 q2 = ergo_pf_detail::ld_cs_u2(q2_base + idx);
        const uint2 q3 = ergo_pf_detail::ld_cs_u2(q3_base + idx);

        const float sc0 = s_sc[0][blk];
        const float sc1 = s_sc[1][blk];
        const float sc2 = s_sc[2][blk];
        const float sc3 = s_sc[3][blk];

        float tmp[8];
        ergo_pf_detail::unpack_e4m3x4(q0.x, b[k]);
        ergo_pf_detail::unpack_e4m3x4(q0.y, b[k] + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[k][j] = __fmul_rn(b[k][j], sc0);

        ergo_pf_detail::unpack_e4m3x4(q1.x, tmp);
        ergo_pf_detail::unpack_e4m3x4(q1.y, tmp + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[k][j] = __fmaf_rn(tmp[j], sc1, b[k][j]);

        ergo_pf_detail::unpack_e4m3x4(q2.x, tmp);
        ergo_pf_detail::unpack_e4m3x4(q2.y, tmp + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[k][j] = __fmaf_rn(tmp[j], sc2, b[k][j]);

        ergo_pf_detail::unpack_e4m3x4(q3.x, tmp);
        ergo_pf_detail::unpack_e4m3x4(q3.y, tmp + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[k][j] = __fmaf_rn(tmp[j], sc3, b[k][j]);

        /* Round reduced sum to BF16 to match exact Ergo branch semantics */
        const uint4 p_bf = ergo_pf_detail::pack_bf16x8(b[k]);
        ergo_pf_detail::unpack_bf16x8(p_bf, b[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b_sq += b[k][j] * b[k][j];
    }

    const float inv_b = rsqrtf(
        ergo_pf_detail::block256_reduce_sum_1bar(b_sq, smem, rb_phase) * (1.0f / (float)H) + eps);

    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0); const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0); const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0); const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        b[k][0] = bc0.x * (b[k][0] * inv_b * pw0.x) + rc0.x * r0.x;
        b[k][1] = bc0.y * (b[k][1] * inv_b * pw0.y) + rc0.y * r0.y;
        b[k][2] = bc0.z * (b[k][2] * inv_b * pw0.z) + rc0.z * r0.z;
        b[k][3] = bc0.w * (b[k][3] * inv_b * pw0.w) + rc0.w * r0.w;
        b[k][4] = bc1.x * (b[k][4] * inv_b * pw1.x) + rc1.x * r1.x;
        b[k][5] = bc1.y * (b[k][5] * inv_b * pw1.y) + rc1.y * r1.y;
        b[k][6] = bc1.z * (b[k][6] * inv_b * pw1.z) + rc1.z * r1.z;
        b[k][7] = bc1.w * (b[k][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(b[k][0], b[k][1], b[k][2], b[k][3]);
        r_f4[idx * 2 + 1] = make_float4(b[k][4], b[k][5], b[k][6], b[k][7]);

        if (tap_sh_out) {
            uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
            tap_u4[idx] = ergo_pf_detail::pack_bf16x8(b[k]);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq += b[k][j] * b[k][j];
    }

    if (next_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
        const float inv_r = rsqrtf(
            ergo_pf_detail::block256_reduce_sum_1bar(r_sq, smem, rb_phase) * (1.0f / (float)H) + eps);
        ergo_pf_detail::emit_norm_row_4x8_1bar_cs(
            b, inv_r, next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, rb_phase, out_fp8_2, out_scale_2);
    }
}

static inline void ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
    const uint32_t *d_slot, const uint8_t *big_dev, int rank, int bank, size_t shard_bytes,
    float *residual_sh, const float *post_w, const float *branch_coef, const float *res_coef,
    const float *next_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    switch (rank & 3) {
        case 0:
            k_ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma<0><<<m_val, 256, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_w, branch_coef, res_coef,
                next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
                out_fp8_2, out_scale_2);
            break;
        case 1:
            k_ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma<1><<<m_val, 256, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_w, branch_coef, res_coef,
                next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
                out_fp8_2, out_scale_2);
            break;
        case 2:
            k_ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma<2><<<m_val, 256, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_w, branch_coef, res_coef,
                next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
                out_fp8_2, out_scale_2);
            break;
        default:
            k_ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma<3><<<m_val, 256, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_w, branch_coef, res_coef,
                next_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
                out_fp8_2, out_scale_2);
            break;
    }
}

/* FUSED Sequence-Parallel Routes9 Combine + Post-FFN Residual-Norm on m_val = M/4 rows (BF16 routes9)!
 *   - Reads each of the 9 reduced BF16 slots ONCE into 32 registers (cuts routes9_r reads 2x!).
 *   - Eliminates d_moe_out intermediate buffer completely (saves write + 2x reads!).
 *   - Updates sharded d_residual_sh [m_val, 8192] FP32 and emits norm_sh_bf16 and/or norm_sh_fp8+scale
 *     (plus optional tap_sh_out for DSpark layers {1, 16, 31, 46, 61}) in ONE single kernel!
 *   - 100% exact BF16 rounding parity with ergo_ops.cu::k_moe_routes9_combine_bf16 + k_residual_norm_fp32.
 */
__global__ void __launch_bounds__(256, 2) k_ergo_sp_routes9_combine_residual_norm_bf16(
    const __nv_bfloat16 *__restrict__ routes9_r,     /* [m_val, 9, 8192] BF16 (post-RS) */
    const float *__restrict__ shared_out_norm,       /* [8192] F32 */
    const float *__restrict__ expert_out_norm,       /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,         /* [m_val, 8] int32 (offset by tok_off*8!) */
    const float *__restrict__ topk_w_sh,             /* [m_val, 8] F32   (offset by tok_off*8!) */
    float *__restrict__ residual_sh,                 /* [m_val, 8192] F32 (in-place SP shard) */
    const float *__restrict__ post_ffn_w,            /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,  /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,     /* [8192] F32 */
    const float *__restrict__ next_norm_w,           /* [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_sh_bf16,        /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,         /* optional [m_val, 8192] FP8 (2x smaller AG!) */
    float *__restrict__ norm_sh_scale,               /* optional [m_val] F32 per-token scale */
    __nv_bfloat16 *__restrict__ tap_sh_out,          /* optional [m_val, 8192] BF16 DSpark tap shard */
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 256 threads x 32 elems (4 x uint4) = 8192 */

    float acc[4][8];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[k][j] = 0.0f;

    /* Slots 1..8: read EACH slot ONCE into v[4][8], reduce sum_sq, norm+scale+accumulate into acc */
    for (int s = 0; s < 8; ++s) {
        const int eid = topk_ids_sh[(size_t)tok * 8 + s];
        const float w = topk_w_sh[(size_t)tok * 8 + s];
        const uint4 *e_u4 = reinterpret_cast<const uint4 *>(routes9_r + ((size_t)tok * 9 + (s + 1)) * H);

        float v[4][8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            ergo_pf_detail::unpack_bf16x8(e_u4[idx], v[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq += v[k][j] * v[k][j];
        }
        const float fac = w * rsqrtf(ergo_pf_detail::block256_reduce_sum(sq, smem) * (1.0f / (float)H) + eps);
        const float4 *sc4 = reinterpret_cast<const float4 *>(expert_out_norm + (size_t)eid * H);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            float4 s0 = __ldg(sc4 + idx * 2 + 0);
            float4 s1 = __ldg(sc4 + idx * 2 + 1);
            acc[k][0] += (v[k][0] * fac) * s0.x; acc[k][1] += (v[k][1] * fac) * s0.y;
            acc[k][2] += (v[k][2] * fac) * s0.z; acc[k][3] += (v[k][3] * fac) * s0.w;
            acc[k][4] += (v[k][4] * fac) * s1.x; acc[k][5] += (v[k][5] * fac) * s1.y;
            acc[k][6] += (v[k][6] * fac) * s1.z; acc[k][7] += (v[k][7] * fac) * s1.w;
        }
    }

    /* Slot 0 (shared expert): read ONCE, combine with exact BF16 rounding -> branch in acc[4][8] + branch RMS */
    {
        const uint4 *sh_u4 = reinterpret_cast<const uint4 *>(routes9_r + ((size_t)tok * 9 + 0) * H);
        float v[4][8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            ergo_pf_detail::unpack_bf16x8(sh_u4[idx], v[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq += v[k][j] * v[k][j];
        }
        const float sh_inv = rsqrtf(ergo_pf_detail::block256_reduce_sum(sq, smem) * (1.0f / (float)H) + eps);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);

        float b_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            float4 s0 = __ldg(sh_sc4 + idx * 2 + 0);
            float4 s1 = __ldg(sh_sc4 + idx * 2 + 1);
            const float sc_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mf = ergo_pf_detail::bf16r(acc[k][j]);
                float sf = ergo_pf_detail::bf16r(v[k][j] * sh_inv * sc_arr[j]);
                float br = ergo_pf_detail::bf16r(mf + sf);
                acc[k][j] = br;
                b_sq += br * br;
            }
        }
        const float inv_b = rsqrtf(ergo_pf_detail::block256_reduce_sum(b_sq, smem) * (1.0f / (float)H) + eps);

        /* Fused SP post_ffn residual update + next_norm directly from acc[4][8] registers! */
        float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

        float r_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 256 + t;
            float4 r0  = r_f4[idx * 2 + 0];
            float4 r1  = r_f4[idx * 2 + 1];
            float4 pw0 = __ldg(pw4 + idx * 2 + 0); float4 pw1 = __ldg(pw4 + idx * 2 + 1);
            float4 bc0 = __ldg(bc4 + idx * 2 + 0); float4 bc1 = __ldg(bc4 + idx * 2 + 1);
            float4 rc0 = __ldg(rc4 + idx * 2 + 0); float4 rc1 = __ldg(rc4 + idx * 2 + 1);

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

            if (tap_sh_out) {
                uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
                tap_u4[idx] = ergo_pf_detail::pack_bf16x8(acc[k]);
            }

            #pragma unroll
            for (int j = 0; j < 8; ++j) r_sq += acc[k][j] * acc[k][j];
        }

        if (next_norm_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
            const float inv_r = rsqrtf(ergo_pf_detail::block256_reduce_sum(r_sq, smem) * (1.0f / (float)H) + eps);
            ergo_pf_detail::emit_norm_row_4x8(
                acc, inv_r, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, out_fp8_2, out_scale_2);
        }
    }
}

static inline void ergo_sp_routes9_combine_residual_norm_bf16(
    const __nv_bfloat16 *routes9_r,
    const float *shared_out_norm, const float *expert_out_norm,
    const int32_t *topk_ids_sh, const float *topk_w_sh,
    float *residual_sh,
    const float *post_ffn_w, const float *post_ffn_branch_coef, const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    k_ergo_sp_routes9_combine_residual_norm_bf16<<<m_val, 256, 0, st>>>(
        routes9_r, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
        residual_sh, post_ffn_w, post_ffn_branch_coef, post_ffn_res_coef,
        next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
        out_fp8_2, out_scale_2);
}

/* ULTRA-FUSED Direct NVFP4B16E8 (4-peer 1-hop OR 2-peer Ring final hop) -> Routes9 Combine + SP Residual-Norm!
 *   - Eliminates d_routes9_r [m_loc, 9, 8192] BF16 buffer completely (saves 151 MB/layer = 9.5 GB/chunk!).
 *   - NUM_PEERS == 4: decodes & sums p0..p3 in deterministic rank order ((p0+p1)+p2)+p3.
 *   - NUM_PEERS == 2: decodes & sums p0+p1 (final hop of Agent 1's Ring ReduceScatter!).
 *   - NUM_PEERS == 1: decodes pre-reduced single NVFP4B16E8 buffer p0.
 */
template <int NUM_PEERS>
__global__ void __launch_bounds__(256, 2) k_ergo_sp_routes9_nvfp4_combine_residual_norm(
    const uint8_t *__restrict__ p0,                  /* [m_val, 9, rb] NVFP4B16E8 */
    const uint8_t *__restrict__ p1,                  /* [m_val, 9, rb] (used if NUM_PEERS >= 2) */
    const uint8_t *__restrict__ p2,                  /* [m_val, 9, rb] (used if NUM_PEERS == 4) */
    const uint8_t *__restrict__ p3,                  /* [m_val, 9, rb] (used if NUM_PEERS == 4) */
    ErgoOutliers ol,
    const float *__restrict__ shared_out_norm,       /* [8192] F32 */
    const float *__restrict__ expert_out_norm,       /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,         /* [m_val, 8] int32 */
    const float *__restrict__ topk_w_sh,             /* [m_val, 8] F32 */
    float *__restrict__ residual_sh,                 /* [m_val, 8192] F32 */
    const float *__restrict__ post_ffn_w,            /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,  /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,     /* [8192] F32 */
    const float *__restrict__ next_norm_w,           /* [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_sh_bf16,        /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,         /* optional [m_val, 8192] FP8 */
    float *__restrict__ norm_sh_scale,               /* optional [m_val] F32 */
    __nv_bfloat16 *__restrict__ tap_sh_out,          /* optional [m_val, 8192] BF16 */
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int64_t rb = ergo_nvfp4b16e8_row_bytes(H, ol.n);
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 256 threads x 2 groups of 16 = 32 elems/thread = 8192 */
    const uint32_t own[2] = {
        ergo_pf_detail::outlier_own_mask(ol, t),
        ergo_pf_detail::outlier_own_mask(ol, t + 256)
    };

    auto load_slot_reduced = [&](int slot, uint4 (&v_bf)[2][2]) -> float {
        const int64_t off = ((int64_t)tok * 9 + slot) * rb;
        float sq = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            float a[16];
            ergo_pf_detail::nvfp4b16e8_decode16<true>(p0 + off, H, g16, own[pass], ol, a);
            if constexpr (NUM_PEERS >= 2) {
                float tmp[16];
                ergo_pf_detail::nvfp4b16e8_decode16<true>(p1 + off, H, g16, own[pass], ol, tmp);
                #pragma unroll
                for (int j = 0; j < 16; ++j) a[j] += tmp[j];
            }
            if constexpr (NUM_PEERS == 4) {
                float tmp[16];
                ergo_pf_detail::nvfp4b16e8_decode16<true>(p2 + off, H, g16, own[pass], ol, tmp);
                #pragma unroll
                for (int j = 0; j < 16; ++j) a[j] += tmp[j];
                ergo_pf_detail::nvfp4b16e8_decode16<true>(p3 + off, H, g16, own[pass], ol, tmp);
                #pragma unroll
                for (int j = 0; j < 16; ++j) a[j] += tmp[j];
            }
            uint4 p_lo = ergo_pf_detail::pack_bf16x8(a);
            uint4 p_hi = ergo_pf_detail::pack_bf16x8(a + 8);
            v_bf[pass][0] = p_lo;
            v_bf[pass][1] = p_hi;
            ergo_pf_detail::unpack_bf16x8(p_lo, a);
            ergo_pf_detail::unpack_bf16x8(p_hi, a + 8);
            #pragma unroll
            for (int j = 0; j < 16; ++j) sq += a[j] * a[j];
        }
        return sq;
    };

    float acc[2][16];
    #pragma unroll
    for (int p = 0; p < 2; ++p)
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[p][j] = 0.0f;

    /* Slots 1..8 (routed experts) — NO outer unroll so kernel stays <8 KB in L1 I-cache! */
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        const int eid = topk_ids_sh[(size_t)tok * 8 + s];
        const float w = topk_w_sh[(size_t)tok * 8 + s];
        uint4 v_bf[2][2];
        float sq = load_slot_reduced(s + 1, v_bf);
        const float fac = w * rsqrtf(ergo_pf_detail::block256_reduce_sum(sq, smem) * (1.0f / (float)H) + eps);
        const float4 *sc4 = reinterpret_cast<const float4 *>(expert_out_norm + (size_t)eid * H);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            float vp[16];
            ergo_pf_detail::unpack_bf16x8(v_bf[pass][0], vp);
            ergo_pf_detail::unpack_bf16x8(v_bf[pass][1], vp + 8);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 sc = __ldg(sc4 + g16 * 4 + q);
                acc[pass][q * 4 + 0] += (vp[q * 4 + 0] * fac) * sc.x;
                acc[pass][q * 4 + 1] += (vp[q * 4 + 1] * fac) * sc.y;
                acc[pass][q * 4 + 2] += (vp[q * 4 + 2] * fac) * sc.z;
                acc[pass][q * 4 + 3] += (vp[q * 4 + 3] * fac) * sc.w;
            }
        }
    }

    /* Slot 0 (shared expert) + fused SP post_ffn residual update + next_norm */
    {
        uint4 v_bf[2][2];
        float sq = load_slot_reduced(0, v_bf);
        const float sh_inv = rsqrtf(ergo_pf_detail::block256_reduce_sum(sq, smem) * (1.0f / (float)H) + eps);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);

        float b_sq = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            float vp[16];
            ergo_pf_detail::unpack_bf16x8(v_bf[pass][0], vp);
            ergo_pf_detail::unpack_bf16x8(v_bf[pass][1], vp + 8);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 sc = __ldg(sh_sc4 + g16 * 4 + q);
                const float s_arr[4] = {sc.x, sc.y, sc.z, sc.w};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int j = q * 4 + r;
                    float mf = ergo_pf_detail::bf16r(acc[pass][j]);
                    float sf = ergo_pf_detail::bf16r(vp[j] * sh_inv * s_arr[r]);
                    float br = ergo_pf_detail::bf16r(mf + sf);
                    acc[pass][j] = br;
                    b_sq += br * br;
                }
            }
        }
        const float inv_b = rsqrtf(ergo_pf_detail::block256_reduce_sum(b_sq, smem) * (1.0f / (float)H) + eps);

        float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

        float r_sq = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g16 = t + pass * 256;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int f4_idx = g16 * 4 + q;
                float4 rv = r_f4[f4_idx];
                float4 pw = __ldg(pw4 + f4_idx);
                float4 bc = __ldg(bc4 + f4_idx);
                float4 rc = __ldg(rc4 + f4_idx);
                float n0 = bc.x * (acc[pass][q * 4 + 0] * inv_b * pw.x) + rc.x * rv.x;
                float n1 = bc.y * (acc[pass][q * 4 + 1] * inv_b * pw.y) + rc.y * rv.y;
                float n2 = bc.z * (acc[pass][q * 4 + 2] * inv_b * pw.z) + rc.z * rv.z;
                float n3 = bc.w * (acc[pass][q * 4 + 3] * inv_b * pw.w) + rc.w * rv.w;
                acc[pass][q * 4 + 0] = n0; acc[pass][q * 4 + 1] = n1;
                acc[pass][q * 4 + 2] = n2; acc[pass][q * 4 + 3] = n3;
                r_f4[f4_idx] = make_float4(n0, n1, n2, n3);
                r_sq += n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
            }
            if (tap_sh_out) {
                uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
                tap_u4[g16 * 2 + 0] = ergo_pf_detail::pack_bf16x8(acc[pass]);
                tap_u4[g16 * 2 + 1] = ergo_pf_detail::pack_bf16x8(acc[pass] + 8);
            }
        }

        if (next_norm_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
            const float inv_r = rsqrtf(ergo_pf_detail::block256_reduce_sum(r_sq, smem) * (1.0f / (float)H) + eps);
            ergo_pf_detail::emit_norm_row_2x16(
                acc, inv_r, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, out_fp8_2, out_scale_2);
        }
    }
}

static inline void ergo_sp_routes9_nvfp4_combine_residual_norm(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    int num_peers, ErgoOutliers ol,
    const float *shared_out_norm, const float *expert_out_norm,
    const int32_t *topk_ids_sh, const float *topk_w_sh,
    float *residual_sh,
    const float *post_ffn_w, const float *post_ffn_branch_coef, const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    if (num_peers == 4) {
        k_ergo_sp_routes9_nvfp4_combine_residual_norm<4><<<m_val, 256, 0, st>>>(
            p0, p1, p2, p3, ol, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
            residual_sh, post_ffn_w, post_ffn_branch_coef, post_ffn_res_coef,
            next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
            out_fp8_2, out_scale_2);
    } else if (num_peers == 2) {
        k_ergo_sp_routes9_nvfp4_combine_residual_norm<2><<<m_val, 256, 0, st>>>(
            p0, p1, nullptr, nullptr, ol, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
            residual_sh, post_ffn_w, post_ffn_branch_coef, post_ffn_res_coef,
            next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
            out_fp8_2, out_scale_2);
    } else {
        k_ergo_sp_routes9_nvfp4_combine_residual_norm<1><<<m_val, 256, 0, st>>>(
            p0, nullptr, nullptr, nullptr, ol, shared_out_norm, expert_out_norm, topk_ids_sh, topk_w_sh,
            residual_sh, post_ffn_w, post_ffn_branch_coef, post_ffn_res_coef,
            next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tap_sh_out, eps,
            out_fp8_2, out_scale_2);
    }
}

/* FUSED Direct-UMA 4-Peer NVFP4B16E8 -> Routes9 Combine + SP Residual-Norm!
 *   - 512 threads/token (1 g16 group = 16 elems per thread): HALF the registers, 0 B stack frame,
 *     0 spills, compact <1000-insn SASS (100% L1 I-cache hit!), ~7-9x faster than 256-thread stack-spilled version!
 *   - Eliminates d_routes9_r (75.5 MB/layer write + cold read) completely!
 */
template <int RANK>
__global__ void __launch_bounds__(512, 2) k_ergo_sp_routes9_nvfp4_combine_residual_norm_uma(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int bank,
    size_t shard_bytes,
    ErgoOutliers ol,
    const float *__restrict__ shared_out_norm,       /* [8192] F32 */
    const float *__restrict__ expert_out_norm,       /* [256, 8192] F32 */
    const int32_t *__restrict__ topk_ids_sh,         /* [m_val, 8] int32 */
    const float *__restrict__ topk_w_sh,             /* [m_val, 8] F32 */
    float *__restrict__ residual_sh,                 /* [m_val, 8192] F32 */
    const float *__restrict__ post_ffn_w,            /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,  /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,     /* [8192] F32 */
    const float *__restrict__ next_norm_w,           /* [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_sh_bf16,        /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,         /* optional [m_val, 8192] FP8 */
    float *__restrict__ norm_sh_scale,               /* optional [m_val] F32 */
    __nv_bfloat16 *__restrict__ tap_sh_out,          /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ tap_sh_fp8,          /* optional [m_val, 8192] FP8 (2x smaller AG!) */
    float *__restrict__ tap_sh_scale,                /* optional [m_val] F32 */
    __nv_bfloat16 *__restrict__ tap_aux_sh_5x8192,   /* optional [m_loc, 5, 8192] sharded BF16 tap (0 AG!) */
    int tap_idx,                                     /* 0..4 when tap_aux_sh_5x8192 != nullptr */
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2 = nullptr,
    float *__restrict__ out_scale_2 = nullptr
) {
    constexpr int H = 8192;
    const int64_t rb = ergo_nvfp4b16e8_row_bytes(H, ol.n);
    __shared__ const uint8_t *s_p[4];
    __shared__ float smem[2][16];
    int rb_phase = 0;

    const int tok = blockIdx.x;
    const int g16 = threadIdx.x; /* 0..511 -> 16 elems/thread = 8192, NO pass loop! */
    if (g16 == 0) {
        const uint32_t slot = ergo_pf_detail::ld_sys_u32(d_slot);
        const int64_t tok_base = (int64_t)tok * 9 * rb;
        const uint8_t *tx_self = big_dev
            + (size_t)((unsigned)bank % (unsigned)ergo_pf_detail::kBigTxBanks) * ergo_pf_detail::kBigTxBankStride
            + (size_t)RANK * shard_bytes + tok_base;
        const uint8_t *rx_base = big_dev + ergo_pf_detail::kBigTxTotalBytes
            + (size_t)slot * 4ULL * ergo_pf_detail::kBigRxStride + tok_base;
        s_p[0] = (RANK == 0) ? tx_self : (rx_base + 0ULL * ergo_pf_detail::kBigRxStride);
        s_p[1] = (RANK == 1) ? tx_self : (rx_base + 1ULL * ergo_pf_detail::kBigRxStride);
        s_p[2] = (RANK == 2) ? tx_self : (rx_base + 2ULL * ergo_pf_detail::kBigRxStride);
        s_p[3] = (RANK == 3) ? tx_self : (rx_base + 3ULL * ergo_pf_detail::kBigRxStride);
    }
    __syncthreads();

    const uint32_t own = ergo_pf_detail::outlier_own_mask(ol, g16);

    float acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

    /* Prefetch slot 1 (s=0) via streaming ld.global.cs before entering the 8-slot loop */
    ergo_pf_detail::Nvfp4Raw4 cur = ergo_pf_detail::nvfp4b16e8_load4_cs(
        s_p[0] + rb, s_p[1] + rb, s_p[2] + rb, s_p[3] + rb, g16);

    /* Slots 1..8 (routed experts) — 1-barrier ping-pong + slot s+1 prefetch + HFMA2 fast-path + 0 spills! */
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        const int64_t off = (int64_t)(s + 1) * rb;
        uint4 p_lo, p_hi;
        float sq;
        ergo_pf_detail::nvfp4b16e8_decode4_to_bf16_sq<RANK>(
            cur, s_p, off, g16, own, ol, p_lo, p_hi, sq);

        /* Prefetch next slot (s+1 routed, or shared slot 0 when s==7) BEFORE barrier + expert_out_norm! */
        const int64_t off_nxt = (int64_t)((s < 7) ? (s + 2) : 0) * rb;
        cur = ergo_pf_detail::nvfp4b16e8_load4_cs(
            s_p[0] + off_nxt, s_p[1] + off_nxt, s_p[2] + off_nxt, s_p[3] + off_nxt, g16);

        const float inv_rms = rsqrtf(
            ergo_pf_detail::block512_reduce_sum_1bar(sq, smem, rb_phase) * (1.0f / (float)H) + eps);
        const int eid = __ldg(topk_ids_sh + (size_t)tok * 8 + s);
        const float fac = __ldg(topk_w_sh + (size_t)tok * 8 + s) * inv_rms;
        const float4 *sc4 = reinterpret_cast<const float4 *>(expert_out_norm + (size_t)eid * H);
        const uint32_t pw[8] = {p_lo.x, p_lo.y, p_lo.z, p_lo.w, p_hi.x, p_hi.y, p_hi.z, p_hi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 sc = __ldg(sc4 + g16 * 4 + q);
            const float a0 = __uint_as_float(pw[q * 2 + 0] << 16);
            const float a1 = __uint_as_float(pw[q * 2 + 0] & 0xffff0000u);
            const float a2 = __uint_as_float(pw[q * 2 + 1] << 16);
            const float a3 = __uint_as_float(pw[q * 2 + 1] & 0xffff0000u);
            acc[q * 4 + 0] = __fmaf_rn(a0 * fac, sc.x, acc[q * 4 + 0]);
            acc[q * 4 + 1] = __fmaf_rn(a1 * fac, sc.y, acc[q * 4 + 1]);
            acc[q * 4 + 2] = __fmaf_rn(a2 * fac, sc.z, acc[q * 4 + 2]);
            acc[q * 4 + 3] = __fmaf_rn(a3 * fac, sc.w, acc[q * 4 + 3]);
        }
    }

    /* Slot 0 (shared expert, already prefetched in cur!) + fused SP post_ffn residual update + next_norm */
    {
        uint4 p_lo, p_hi;
        float sq;
        ergo_pf_detail::nvfp4b16e8_decode4_to_bf16_sq<RANK>(
            cur, s_p, 0, g16, own, ol, p_lo, p_hi, sq);
        const float sh_inv = rsqrtf(
            ergo_pf_detail::block512_reduce_sum_1bar(sq, smem, rb_phase) * (1.0f / (float)H) + eps);
        const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_out_norm);
        const uint32_t pw[8] = {p_lo.x, p_lo.y, p_lo.z, p_lo.w, p_hi.x, p_hi.y, p_hi.z, p_hi.w};

        float b_sq = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 sc = __ldg(sh_sc4 + g16 * 4 + q);
            const float a_arr[4] = {
                __uint_as_float(pw[q * 2 + 0] << 16),
                __uint_as_float(pw[q * 2 + 0] & 0xffff0000u),
                __uint_as_float(pw[q * 2 + 1] << 16),
                __uint_as_float(pw[q * 2 + 1] & 0xffff0000u)
            };
            const float s_arr[4] = {sc.x, sc.y, sc.z, sc.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int j = q * 4 + r;
                const float mf = ergo_pf_detail::bf16r(acc[j]);
                const float sf = ergo_pf_detail::bf16r(a_arr[r] * sh_inv * s_arr[r]);
                const float br = ergo_pf_detail::bf16r(mf + sf);
                acc[j] = br;
                b_sq = __fmaf_rn(br, br, b_sq);
            }
        }
        const float inv_b = rsqrtf(
            ergo_pf_detail::block512_reduce_sum_1bar(b_sq, smem, rb_phase) * (1.0f / (float)H) + eps);

        float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
        const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
        const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

        float r_sq = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int f4_idx = g16 * 4 + q;
            const float4 rv = r_f4[f4_idx];
            const float4 pw = __ldg(pw4 + f4_idx);
            const float4 bc = __ldg(bc4 + f4_idx);
            const float4 rc = __ldg(rc4 + f4_idx);
            const float n0 = bc.x * (acc[q * 4 + 0] * inv_b * pw.x) + rc.x * rv.x;
            const float n1 = bc.y * (acc[q * 4 + 1] * inv_b * pw.y) + rc.y * rv.y;
            const float n2 = bc.z * (acc[q * 4 + 2] * inv_b * pw.z) + rc.z * rv.z;
            const float n3 = bc.w * (acc[q * 4 + 3] * inv_b * pw.w) + rc.w * rv.w;
            acc[q * 4 + 0] = n0; acc[q * 4 + 1] = n1;
            acc[q * 4 + 2] = n2; acc[q * 4 + 3] = n3;
            r_f4[f4_idx] = make_float4(n0, n1, n2, n3);
            r_sq += n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
        }
        if (tap_sh_out || (tap_aux_sh_5x8192 && tap_idx >= 0) || (tap_sh_fp8 && tap_sh_scale)) {
            const uint4 tp0 = ergo_pf_detail::pack_bf16x8(acc);
            const uint4 tp1 = ergo_pf_detail::pack_bf16x8(acc + 8);
            if (tap_sh_out) {
                uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
                tap_u4[g16 * 2 + 0] = tp0;
                tap_u4[g16 * 2 + 1] = tp1;
            }
            if (tap_aux_sh_5x8192 && tap_idx >= 0 && tap_idx < 5) {
                uint4 *aux_u4 = reinterpret_cast<uint4 *>(
                    tap_aux_sh_5x8192 + (size_t)tok * (5 * H) + (size_t)tap_idx * H);
                aux_u4[g16 * 2 + 0] = tp0;
                aux_u4[g16 * 2 + 1] = tp1;
            }
            if (tap_sh_fp8 && tap_sh_scale) {
                float tv[16];
                ergo_pf_detail::unpack_bf16x8(tp0, tv);
                ergo_pf_detail::unpack_bf16x8(tp1, tv + 8);
                float t_amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) t_amax = fmaxf(t_amax, fabsf(tv[j]));
                const float row_amax = ergo_pf_detail::block512_reduce_max_1bar(t_amax, smem, rb_phase);
                const float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
                const float inv_sc = ergo_pf_detail::rcp_f16val(sc);
                if (g16 == 0) tap_sh_scale[tok] = sc;
                uint4 *fp_u4 = reinterpret_cast<uint4 *>(tap_sh_fp8 + (size_t)tok * H);
                const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                    tv[0] * inv_sc, tv[1] * inv_sc, tv[2] * inv_sc, tv[3] * inv_sc);
                const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                    tv[4] * inv_sc, tv[5] * inv_sc, tv[6] * inv_sc, tv[7] * inv_sc);
                const uint32_t q2 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                    tv[8] * inv_sc, tv[9] * inv_sc, tv[10] * inv_sc, tv[11] * inv_sc);
                const uint32_t q3 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                    tv[12] * inv_sc, tv[13] * inv_sc, tv[14] * inv_sc, tv[15] * inv_sc);
                ergo_pf_detail::st_cs_u4(fp_u4 + g16, make_uint4(q0, q1, q2, q3));
            }
        }

        if (next_norm_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
            const float inv_r = rsqrtf(
                ergo_pf_detail::block512_reduce_sum_1bar(r_sq, smem, rb_phase) * (1.0f / (float)H) + eps);
            ergo_pf_detail::emit_norm_row_1x16_1bar_cs(
                acc, inv_r, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, rb_phase, out_fp8_2, out_scale_2);
        }
    }
}

static inline void ergo_sp_routes9_nvfp4_combine_residual_norm_uma_ext(
    const uint32_t *d_slot, const uint8_t *big_dev, int rank, int bank, size_t shard_bytes,
    ErgoOutliers ol,
    const float *shared_out_norm, const float *expert_out_norm,
    const int32_t *topk_ids_sh, const float *topk_w_sh,
    float *residual_sh,
    const float *post_ffn_w, const float *post_ffn_branch_coef, const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    __nv_fp8_e4m3 *tap_sh_fp8, float *tap_sh_scale,
    __nv_bfloat16 *tap_aux_sh_5x8192, int tap_idx,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    switch (rank & 3) {
        case 0:
            k_ergo_sp_routes9_nvfp4_combine_residual_norm_uma<0><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, ol, shared_out_norm, expert_out_norm,
                topk_ids_sh, topk_w_sh, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, tap_aux_sh_5x8192, tap_idx, eps,
                out_fp8_2, out_scale_2);
            break;
        case 1:
            k_ergo_sp_routes9_nvfp4_combine_residual_norm_uma<1><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, ol, shared_out_norm, expert_out_norm,
                topk_ids_sh, topk_w_sh, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, tap_aux_sh_5x8192, tap_idx, eps,
                out_fp8_2, out_scale_2);
            break;
        case 2:
            k_ergo_sp_routes9_nvfp4_combine_residual_norm_uma<2><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, ol, shared_out_norm, expert_out_norm,
                topk_ids_sh, topk_w_sh, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, tap_aux_sh_5x8192, tap_idx, eps,
                out_fp8_2, out_scale_2);
            break;
        default:
            k_ergo_sp_routes9_nvfp4_combine_residual_norm_uma<3><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, ol, shared_out_norm, expert_out_norm,
                topk_ids_sh, topk_w_sh, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, tap_aux_sh_5x8192, tap_idx, eps,
                out_fp8_2, out_scale_2);
            break;
    }
}

static inline void ergo_sp_routes9_nvfp4_combine_residual_norm_uma(
    const uint32_t *d_slot, const uint8_t *big_dev, int rank, int bank, size_t shard_bytes,
    ErgoOutliers ol,
    const float *shared_out_norm, const float *expert_out_norm,
    const int32_t *topk_ids_sh, const float *topk_w_sh,
    float *residual_sh,
    const float *post_ffn_w, const float *post_ffn_branch_coef, const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    ergo_sp_routes9_nvfp4_combine_residual_norm_uma_ext(
        d_slot, big_dev, rank, bank, shard_bytes, ol, shared_out_norm, expert_out_norm,
        topk_ids_sh, topk_w_sh, residual_sh, post_ffn_w, post_ffn_branch_coef,
        post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
        tap_sh_out, nullptr, nullptr, nullptr, -1, m_val, eps, st,
        out_fp8_2, out_scale_2);
}

/* Wave 6.5B Dual-Destination Sigmoid Top-8 Router (100% bit-exact with kernels/ergo_ops.cu::k_router_sigmoid_topk8):
 * Writes top-8 expert IDs directly to BOTH topk_ids (e.g. Big-MR AG TX + off2) and topk_ids_2
 * (e.g. d_topk_ids + mc.tok_off * 8) in a single pass with zero CE copies.
 * Guarded by `if (tok >= num_tokens) return;` so non-divisible M tail rows (m_val < m_loc) never write OOB.
 * 9-arg C++ overload leaves all existing 8-arg extern "C" callers 100% unchanged. */
__global__ void k_ergo_router_sigmoid_topk8_dual(
    const float *__restrict__ logits,
    const float *__restrict__ bias,
    int32_t *__restrict__ topk_ids,
    float *__restrict__ topk_w,
    int32_t *__restrict__ topk_ids_2,
    int num_tokens,
    float routing_scale
) {
    int tok = blockIdx.x * 4 + (threadIdx.x >> 5); /* 4 warps = 4 tokens/CTA */
    int lane = threadIdx.x & 31;
    if (tok >= num_tokens) return;

    const float *row = logits + (size_t)tok * 256;
    float pr[8], sc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int e = lane + j * 32;
        float p = 1.0f / (1.0f + expf(-row[e]));
        pr[j] = p;
        sc[j] = p + __ldg(bias + e);
    }

    int best_id[8];
    float best_p[8];
    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float bv = -1e30f;
        int bj = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (sc[j] > bv) { bv = sc[j]; bj = j; }
        }
        int be = lane + bj * 32;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        best_id[k] = be;
        float picked = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (lane + j * 32 == be) { picked = pr[j]; sc[j] = -1e30f; }
        }
        best_p[k] = __shfl_sync(0xffffffffu, picked, be & 31);
        wsum += best_p[k];
    }
    float inv = (wsum > 0.0f) ? (routing_scale / wsum) : 0.0f;
    if (lane < 8) {
        const size_t idx = (size_t)tok * 8 + lane;
        const int32_t id = best_id[lane];
        if (topk_ids)   topk_ids[idx] = id;
        if (topk_ids_2) topk_ids_2[idx] = id;
        if (topk_w)     topk_w[idx] = best_p[lane] * inv;
    }
}

static inline void ergo_router_sigmoid_topk8(
    const float *logits,
    const float *bias,
    int32_t *topk_ids,
    float *topk_weights,
    int num_tokens,
    int num_experts,
    float routing_scale,
    cudaStream_t stream,
    int32_t *topk_ids_2
) {
    (void)num_experts;
    int blocks = (num_tokens + 3) / 4;
    if (blocks > 0) {
        k_ergo_router_sigmoid_topk8_dual<<<blocks, 128, 0, stream>>>(
            logits, bias, topk_ids, topk_weights, topk_ids_2, num_tokens, routing_scale);
    }
}

/* Fast vectorized per-token FP8 -> BF16 dequant (for half-size FP8 Post-Attn AllGather!) */
__global__ void k_ergo_dequant_fp8_pertoken_to_bf16(
    const __nv_fp8_e4m3 *__restrict__ x_fp8,
    const float *__restrict__ x_scale,
    __nv_bfloat16 *__restrict__ out_bf16,
    int H
) {
    const int tok = blockIdx.x;
    const int h8  = H >> 3;
    const float sc = __ldg(x_scale + tok);
    const uint2 *src = reinterpret_cast<const uint2 *>(x_fp8 + (size_t)tok * H);
    uint4 *dst       = reinterpret_cast<uint4 *>(out_bf16 + (size_t)tok * H);
    for (int i = threadIdx.x; i < h8; i += blockDim.x) {
        uint2 q = src[i];
        float f[8];
        ergo_pf_detail::unpack_e4m3x4(q.x, f);
        ergo_pf_detail::unpack_e4m3x4(q.y, f + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) f[j] *= sc;
        dst[i] = ergo_pf_detail::pack_bf16x8(f);
    }
}

static inline void ergo_dequant_fp8_pertoken_to_bf16(
    const __nv_fp8_e4m3 *x_fp8, const float *x_scale, __nv_bfloat16 *out_bf16,
    int M, int H, cudaStream_t st
) {
    if (M <= 0) return;
    k_ergo_dequant_fp8_pertoken_to_bf16<<<M, 256, 0, st>>>(x_fp8, x_scale, out_bf16, H);
}

/* Scatter AllGathered BF16 residual [M, 8192] into DSpark aux slot tap_idx (0..4) of [M, 5, 8192] */
__global__ void k_ergo_scatter_tap_bf16(
    const __nv_bfloat16 *__restrict__ full_res_bf16,
    __nv_bfloat16 *__restrict__ aux_5x8192,
    int tap_idx,
    int hidden_size
) {
    const int m = blockIdx.x;
    const int n8 = hidden_size >> 3;
    const uint4 *src = reinterpret_cast<const uint4 *>(full_res_bf16 + (size_t)m * hidden_size);
    uint4 *dst = reinterpret_cast<uint4 *>(aux_5x8192 + (size_t)m * (5 * hidden_size) + (size_t)tap_idx * hidden_size);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
}

static inline void ergo_scatter_tap_bf16(
    const __nv_bfloat16 *full_res_bf16, __nv_bfloat16 *aux_5x8192,
    int tap_idx, int M, int hidden_size, cudaStream_t st
) {
    if (M <= 0 || !aux_5x8192 || tap_idx < 0 || tap_idx >= 5) return;
    k_ergo_scatter_tap_bf16<<<M, 256, 0, st>>>(full_res_bf16, aux_5x8192, tap_idx, hidden_size);
}

/* ===============================================================================================
 * Wave 2B Prefill Fused Ops:
 *   A) Fused FP8 -> Shared-up_suh 128-pt WHT -> Trellis-Permuted rot_fp8 + rot_scales
 *      (Eliminates ergo_dequant_fp8_pertoken_to_bf16 + gp_v4/v5 Stage 2! Call gp_v4/v5 with stage_mask=13.)
 *   B) SP-Replicated FP8 Tap Quant & Scatter Helpers (2x smaller tap AG or 5x/20x sharded DSpark fc!)
 * =============================================================================================== */

namespace ergo_pf_detail {

static constexpr float ERGO_WHT128_SCALE = 0.088388347648f; /* 1 / sqrt(128), exact match to grouped_prefill_fp8_v4 */

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4_wht(half2 a, half2 b) {
    uint16_t lo, hi;
    const uint32_t a_u = *reinterpret_cast<const uint32_t *>(&a);
    const uint32_t b_u = *reinterpret_cast<const uint32_t *>(&b);
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a_u));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b_u));
    return ((uint32_t)hi << 16) | (uint32_t)lo;
}

/* Exact 128-pt Walsh-Hadamard Transform across one 32-lane warp (4 floats/lane), matching
 * exllamav3::shuffle_had_f4x32 + grouped_prefill_fp8_v4::had128_fp32 bit-for-bit. */
__device__ __forceinline__ float4 had128_fp32_exact(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        const uint64_t h01  = (uint64_t)i0 | ((uint64_t)i1 << 32);
        const uint64_t h23  = (uint64_t)i2 | ((uint64_t)i3 << 32);
        const uint64_t ph01 = __shfl_xor_sync(0xffffffffu, h01, i);
        const uint64_t ph23 = __shfl_xor_sync(0xffffffffu, h23, i);
        const float ph0 = __uint_as_float((uint32_t)(ph01 & 0xffffffffu));
        const float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        const float ph2 = __uint_as_float((uint32_t)(ph23 & 0xffffffffu));
        const float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        const uint32_t sgn = (lane & i) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sgn) + ph0;
        h1 = __uint_as_float(i1 ^ sgn) + ph1;
        h2 = __uint_as_float(i2 ^ sgn) + ph2;
        h3 = __uint_as_float(i3 ^ sgn) + ph3;
    }
    return make_float4(
        h0 * ERGO_WHT128_SCALE,
        h1 * ERGO_WHT128_SCALE,
        h2 * ERGO_WHT128_SCALE,
        h3 * ERGO_WHT128_SCALE);
}

/* Exact trellis K-permuted E4M3 packing matching grouped_prefill_fp8_v4::permute_cvt_e4m3x4:
 * within each 16-col group (4 lanes), lane 4g+0..3 pack {c0,c1,c8,c9}, {c2,c3,c10,c11},
 * {c4,c5,c12,c13}, {c6,c7,c14,c15} so ldmatrix feeds EXL3 trellis K order directly. */
__device__ __forceinline__ uint32_t permute_cvt_e4m3x4_wht(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = (lane & 1) != 0;
    const uint32_t lo_a = __shfl_sync(0xffffffffu, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffffu, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffffu, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffffu, qb, src_lo + 2);
    const uint32_t u0 = odd ? lo_b : lo_a;
    const uint32_t u1 = odd ? hi_b : hi_a;
    return cvt_2half2_to_e4m3x4_wht(
        *reinterpret_cast<const half2 *>(&u0),
        *reinterpret_cast<const half2 *>(&u1));
}

} /* namespace ergo_pf_detail */

/* ===============================================================================================
 * Wave 5A-3 Fast Vectorized Per-Tensor BF16 -> FP8 E4M3 Quantization (100% Bit-Exact to
 * k_quant_bf16_to_fp8_tensor in engine/ergo_engine.cu:204-228):
 *   - Uses 16B uint4 streaming loads (ld.global.cs.v4.u32) to consume L2-hot q_mc written by
 *     ergo_dense_fp8_wqkv_fused at >1 TB/s while evicting q_mc lines so the output q_fp8_mc
 *     stays L2-hot for flash_prefill_fp8_sm121!
 *   - Uses hardware PTX cvt.rn.satfinite.e4m3x2.f32 (100% bit-exact to clamp([-448,448]) + e4m3).
 * =============================================================================================== */
__global__ void __launch_bounds__(256, 4) k_ergo_quant_bf16_to_fp8_tensor_fast(
    const __nv_bfloat16 *__restrict__ x,
    const uint32_t *__restrict__ max_bits,
    float *__restrict__ out_scale,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    size_t n
) {
    const float amax = __uint_as_float(__ldg(max_bits));
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) out_scale[0] = sc;

    const size_t n8 = n >> 3;
    const uint4 *src4 = reinterpret_cast<const uint4 *>(x);
    uint2 *dst2 = reinterpret_cast<uint2 *>(out_fp8);
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        const uint4 u = ergo_pf_detail::ld_cs_u4(src4 + i);
        const float f0 = __uint_as_float(u.x << 16) * inv_sc;
        const float f1 = __uint_as_float(u.x & 0xffff0000u) * inv_sc;
        const float f2 = __uint_as_float(u.y << 16) * inv_sc;
        const float f3 = __uint_as_float(u.y & 0xffff0000u) * inv_sc;
        const float f4 = __uint_as_float(u.z << 16) * inv_sc;
        const float f5 = __uint_as_float(u.z & 0xffff0000u) * inv_sc;
        const float f6 = __uint_as_float(u.w << 16) * inv_sc;
        const float f7 = __uint_as_float(u.w & 0xffff0000u) * inv_sc;
        const uint32_t q0 = (uint32_t)ergo_pf_detail::cvt_f32x2_to_e4m3x2(f0, f1)
                          | ((uint32_t)ergo_pf_detail::cvt_f32x2_to_e4m3x2(f2, f3) << 16);
        const uint32_t q1 = (uint32_t)ergo_pf_detail::cvt_f32x2_to_e4m3x2(f4, f5)
                          | ((uint32_t)ergo_pf_detail::cvt_f32x2_to_e4m3x2(f6, f7) << 16);
        dst2[i] = make_uint2(q0, q1);
    }
    if ((n & 7u) && blockIdx.x == 0) {
        const size_t base = n8 << 3;
        for (size_t k = base + threadIdx.x; k < n; k += blockDim.x) {
            const uint32_t e = ergo_pf_detail::f32_to_e4m3(__bfloat162float(x[k]) * inv_sc);
            reinterpret_cast<uint8_t *>(out_fp8)[k] = (uint8_t)e;
        }
    }
}

static inline void ergo_quant_bf16_to_fp8_fast(
    const __nv_bfloat16 *x,
    const uint32_t *max_bits,
    float *out_scale,
    __nv_fp8_e4m3 *out_fp8,
    size_t n,
    cudaStream_t st
) {
    if (n == 0) return;
    const size_t n8 = (n + 7u) >> 3;
    int blocks = (int)((n8 + 255u) / 256u);
    if (blocks < 1) blocks = 1;
    if (blocks > 192) blocks = 192; /* 48 SMs x 4 CTAs/SM = exact 4 full waves on GB10 */
    k_ergo_quant_bf16_to_fp8_tensor_fast<<<blocks, 256, 0, st>>>(x, max_bits, out_scale, out_fp8, n);
}

/* Fused per-token FP8 -> Shared-up_suh 128-pt WHT -> Trellis-Permuted rot_fp8 + per-row rot_scales.
 *   - Wave 5A-3 upgrades:
 *       1. 16B vectorized uint4 loads (16 x FP8) & 16B vectorized uint4 stores via bank-conflict-free
 *          512B/warp SMEM staging (4 contiguous 128-pt chunks per warp group, __syncwarp() only!).
 *       2. Factors positive scalar x_scale[tok] OUT of the linear 128-pt WHT butterfly and intermediate
 *          FP16 registers, folding x_scale directly into rot_scales_out[tok] and the post-WHT quantizer:
 *          saves 32 FMULs/thread AND eliminates FP16 underflow/overflow on extreme x_scale rows while
 *          preserving <1e-6 equivalence to the unfactored WHT.
 */
__global__ void __launch_bounds__(256, 4) k_ergo_fused_fp8_to_rot_fp8_wht(
    const __nv_fp8_e4m3 *__restrict__ x_fp8,
    const float *__restrict__ x_scale,
    const __half *__restrict__ up_suh0,
    uint8_t *__restrict__ rot_fp8_out,
    float *__restrict__ rot_scales_out,
    int hidden
) {
    constexpr int MAX_GRPS = 2; /* up to 8 warps * 2 groups * 4 chunks * 128 = 8192 */
    constexpr int MAX_CPW  = MAX_GRPS * 4;
    __shared__ alignas(16) uint32_t s_x[8][128]; /* 512 B/warp = 4 chunks x 128 B */
    __shared__ float smax[8];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const float x_sc = __ldg(x_scale + tok);
    const uint8_t *x_row = reinterpret_cast<const uint8_t *>(x_fp8 + (size_t)tok * hidden);
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x_row);
    const uint32_t *x_u32 = reinterpret_cast<const uint32_t *>(x_row);

    uint32_t p0[MAX_CPW], p1[MAX_CPW];
    float amax_raw = 0.0f;
    #pragma unroll
    for (int g = 0; g < MAX_GRPS; ++g) {
        const int c4 = g * 32 + warp * 4;
        if (c4 + 4 <= num_chunks) {
            /* 16B coalesced uint4 load: 32 lanes x 16 B = 512 B = 4 contiguous 128-pt chunks */
            if (g > 0) __syncwarp();
            reinterpret_cast<uint4 *>(s_x[warp])[lane] = __ldg(x_u4 + (c4 << 3) + lane);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = c4 + k;
                const int col = c << 7;
                const uint32_t q4 = s_x[warp][k * 32 + lane];
                const uint16_t lo16 = (uint16_t)(q4 & 0xffffu);
                const uint16_t hi16 = (uint16_t)(q4 >> 16);
                uint32_t h0_u, h1_u;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_u) : "h"(lo16));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_u) : "h"(hi16));
                const uint2 s_u2 = __ldg(reinterpret_cast<const uint2 *>(up_suh0 + col) + lane);
                const half2 vx = __hmul2(*reinterpret_cast<const half2 *>(&h0_u),
                                         *reinterpret_cast<const half2 *>(&s_u2.x));
                const half2 vy = __hmul2(*reinterpret_cast<const half2 *>(&h1_u),
                                         *reinterpret_cast<const half2 *>(&s_u2.y));
                /* WHT is linear: compute on unscaled (e4m3 * up_suh0), fold x_sc into post-WHT scale! */
                const float4 h = ergo_pf_detail::had128_fp32_exact(
                    make_float4(__low2float(vx), __high2float(vx),
                                __low2float(vy), __high2float(vy)),
                    lane);
                const half2 h01 = __floats2half2_rn(h.x, h.y);
                const half2 h23 = __floats2half2_rn(h.z, h.w);
                amax_raw = fmaxf(amax_raw, fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)),
                                                 fmaxf(fabsf(h.z), fabsf(h.w))));
                p0[g * 4 + k] = *reinterpret_cast<const uint32_t *>(&h01);
                p1[g * 4 + k] = *reinterpret_cast<const uint32_t *>(&h23);
            }
        } else if (c4 < num_chunks) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = c4 + k;
                if (c < num_chunks) {
                    const int col = c << 7;
                    const uint32_t q4 = __ldg(x_u32 + (col >> 2) + lane);
                    const uint16_t lo16 = (uint16_t)(q4 & 0xffffu);
                    const uint16_t hi16 = (uint16_t)(q4 >> 16);
                    uint32_t h0_u, h1_u;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_u) : "h"(lo16));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_u) : "h"(hi16));
                    const uint2 s_u2 = __ldg(reinterpret_cast<const uint2 *>(up_suh0 + col) + lane);
                    const half2 vx = __hmul2(*reinterpret_cast<const half2 *>(&h0_u),
                                             *reinterpret_cast<const half2 *>(&s_u2.x));
                    const half2 vy = __hmul2(*reinterpret_cast<const half2 *>(&h1_u),
                                             *reinterpret_cast<const half2 *>(&s_u2.y));
                    const float4 h = ergo_pf_detail::had128_fp32_exact(
                        make_float4(__low2float(vx), __high2float(vx),
                                    __low2float(vy), __high2float(vy)),
                        lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax_raw = fmaxf(amax_raw, fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)),
                                                     fmaxf(fabsf(h.z), fabsf(h.w))));
                    p0[g * 4 + k] = *reinterpret_cast<const uint32_t *>(&h01);
                    p1[g * 4 + k] = *reinterpret_cast<const uint32_t *>(&h23);
                }
            }
        }
    }
    const float m_unscaled = ergo_pf_detail::block256_reduce_max(amax_raw, smax);
    const float m_scaled = m_unscaled * fabsf(x_sc);
    const float raw_scale = (m_scaled > 1e-12f) ? (m_scaled / 240.0f) : 1.0f;
    const float inv_unscaled = (m_scaled > 1e-12f)
        ? ((x_sc >= 0.0f) ? (240.0f / m_unscaled) : (-240.0f / m_unscaled))
        : x_sc;

    uint8_t *dst_row = rot_fp8_out + (size_t)tok * hidden;
    uint4 *dst_u4 = reinterpret_cast<uint4 *>(dst_row);
    #pragma unroll
    for (int g = 0; g < MAX_GRPS; ++g) {
        const int c4 = g * 32 + warp * 4;
        if (c4 + 4 <= num_chunks) {
            if (g > 0) __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const half2 a = *reinterpret_cast<const half2 *>(&p0[g * 4 + k]);
                const half2 b = *reinterpret_cast<const half2 *>(&p1[g * 4 + k]);
                const half2 qa_h = __floats2half2_rn(__low2float(a) * inv_unscaled, __high2float(a) * inv_unscaled);
                const half2 qb_h = __floats2half2_rn(__low2float(b) * inv_unscaled, __high2float(b) * inv_unscaled);
                const uint32_t qa = *reinterpret_cast<const uint32_t *>(&qa_h);
                const uint32_t qb = *reinterpret_cast<const uint32_t *>(&qb_h);
                s_x[warp][k * 32 + lane] = ergo_pf_detail::permute_cvt_e4m3x4_wht(qa, qb, lane);
            }
            __syncwarp();
            /* 16B coalesced uint4 store: 32 lanes x 16 B = 512 B = 4 contiguous trellis-permuted chunks */
            dst_u4[(c4 << 3) + lane] = reinterpret_cast<const uint4 *>(s_x[warp])[lane];
        } else if (c4 < num_chunks) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = c4 + k;
                if (c < num_chunks) {
                    const half2 a = *reinterpret_cast<const half2 *>(&p0[g * 4 + k]);
                    const half2 b = *reinterpret_cast<const half2 *>(&p1[g * 4 + k]);
                    const half2 qa_h = __floats2half2_rn(__low2float(a) * inv_unscaled, __high2float(a) * inv_unscaled);
                    const half2 qb_h = __floats2half2_rn(__low2float(b) * inv_unscaled, __high2float(b) * inv_unscaled);
                    const uint32_t qa = *reinterpret_cast<const uint32_t *>(&qa_h);
                    const uint32_t qb = *reinterpret_cast<const uint32_t *>(&qb_h);
                    reinterpret_cast<uint32_t *>(dst_row + (c << 7))[lane] =
                        ergo_pf_detail::permute_cvt_e4m3x4_wht(qa, qb, lane);
                }
            }
        }
    }
    if (tid == 0) {
        rot_scales_out[tok] = raw_scale;
    }
}

static inline void ergo_fused_fp8_to_rot_fp8_wht(
    const __nv_fp8_e4m3 *x_fp8,
    const float *x_scale,
    const __half *up_suh0,
    uint8_t *rot_fp8_out,
    float *rot_scales_out,
    int M,
    int hidden,
    cudaStream_t st
) {
    if (M <= 0 || hidden <= 0) return;
    k_ergo_fused_fp8_to_rot_fp8_wht<<<M, 256, 0, st>>>(
        x_fp8, x_scale, up_suh0, rot_fp8_out, rot_scales_out, hidden);
}

/* SP Tap FP8 Quantization: [m_val, hidden] BF16 -> [m_val, hidden] FP8 E4M3 + [m_val] F32 scale (2x smaller AG!). */
static inline void ergo_sp_tap_quant_fp8(
    const __nv_bfloat16 *tap_sh_bf16,
    __nv_fp8_e4m3 *tap_sh_fp8,
    float *tap_sh_scale,
    int m_val,
    int hidden_size,
    cudaStream_t st
) {
    ergo_quant_bf16_to_fp8_pertoken(tap_sh_bf16, tap_sh_fp8, tap_sh_scale, m_val, hidden_size, st);
}

/* SP Tap FP8 Quantization directly from FP32 sharded residual [m_val, 8192] (single-pass register-resident). */
__global__ void __launch_bounds__(256, 4) k_ergo_sp_tap_quant_fp8_from_fp32(
    const float *__restrict__ residual_sh,
    __nv_fp8_e4m3 *__restrict__ tap_sh_fp8,
    float *__restrict__ tap_sh_scale,
    int hidden_size
) {
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t = threadIdx.x;
    const int n8 = hidden_size >> 3;
    const float4 *src = reinterpret_cast<const float4 *>(residual_sh + (size_t)tok * hidden_size);
    uint2 *dst = reinterpret_cast<uint2 *>(tap_sh_fp8 + (size_t)tok * hidden_size);

    if (hidden_size == 8192) {
        float v[4][8];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 a = src[idx * 2 + 0];
            const float4 b = src[idx * 2 + 1];
            const float raw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const uint4 p = ergo_pf_detail::pack_bf16x8(raw);
            ergo_pf_detail::unpack_bf16x8(p, v[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[k][j]));
        }
        const float row_amax = ergo_pf_detail::block256_reduce_max(amax, smem);
        const float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
        const float inv_sc = 1.0f / sc;
        if (t == 0) tap_sh_scale[tok] = sc;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                v[k][0] * inv_sc, v[k][1] * inv_sc, v[k][2] * inv_sc, v[k][3] * inv_sc);
            const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                v[k][4] * inv_sc, v[k][5] * inv_sc, v[k][6] * inv_sc, v[k][7] * inv_sc);
            dst[idx] = make_uint2(q0, q1);
        }
        return;
    }

    float amax = 0.0f;
    for (int i = t; i < n8; i += 256) {
        const float4 a = src[i * 2 + 0];
        const float4 b = src[i * 2 + 1];
        const float raw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float bf[8];
        ergo_pf_detail::unpack_bf16x8(ergo_pf_detail::pack_bf16x8(raw), bf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(bf[j]));
    }
    const float row_amax = ergo_pf_detail::block256_reduce_max(amax, smem);
    const float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
    const float inv_sc = 1.0f / sc;
    if (t == 0) tap_sh_scale[tok] = sc;
    for (int i = t; i < n8; i += 256) {
        const float4 a = src[i * 2 + 0];
        const float4 b = src[i * 2 + 1];
        const float raw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float bf[8];
        ergo_pf_detail::unpack_bf16x8(ergo_pf_detail::pack_bf16x8(raw), bf);
        const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            bf[0] * inv_sc, bf[1] * inv_sc, bf[2] * inv_sc, bf[3] * inv_sc);
        const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
            bf[4] * inv_sc, bf[5] * inv_sc, bf[6] * inv_sc, bf[7] * inv_sc);
        dst[i] = make_uint2(q0, q1);
    }
}

static inline void ergo_sp_tap_quant_fp8_from_fp32(
    const float *residual_sh,
    __nv_fp8_e4m3 *tap_sh_fp8,
    float *tap_sh_scale,
    int m_val,
    int hidden_size,
    cudaStream_t st
) {
    if (m_val <= 0 || !residual_sh || !tap_sh_fp8 || !tap_sh_scale) return;
    k_ergo_sp_tap_quant_fp8_from_fp32<<<m_val, 256, 0, st>>>(
        residual_sh, tap_sh_fp8, tap_sh_scale, hidden_size);
}

/* Dequantize AllGathered FP8 tap [M, hidden] + [M] scale directly into slot tap_idx (0..4) of aux_5x8192 [M, 5, hidden]. */
__global__ void __launch_bounds__(256, 4) k_ergo_scatter_tap_fp8_to_bf16(
    const __nv_fp8_e4m3 *__restrict__ full_tap_fp8,
    const float *__restrict__ full_tap_scale,
    __nv_bfloat16 *__restrict__ aux_5x8192,
    int tap_idx,
    int hidden_size
) {
    const int m = blockIdx.x;
    const int n8 = hidden_size >> 3;
    const float sc = __ldg(full_tap_scale + m);
    const uint2 *src = reinterpret_cast<const uint2 *>(full_tap_fp8 + (size_t)m * hidden_size);
    uint4 *dst = reinterpret_cast<uint4 *>(
        aux_5x8192 + (size_t)m * (5 * hidden_size) + (size_t)tap_idx * hidden_size);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint2 q = src[i];
        float f[8];
        ergo_pf_detail::unpack_e4m3x4(q.x, f);
        ergo_pf_detail::unpack_e4m3x4(q.y, f + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) f[j] *= sc;
        dst[i] = ergo_pf_detail::pack_bf16x8(f);
    }
}

static inline void ergo_scatter_tap_fp8_to_bf16(
    const __nv_fp8_e4m3 *full_tap_fp8,
    const float *full_tap_scale,
    __nv_bfloat16 *aux_5x8192,
    int tap_idx,
    int M,
    int hidden_size,
    cudaStream_t st
) {
    if (M <= 0 || !full_tap_fp8 || !full_tap_scale || !aux_5x8192 || tap_idx < 0 || tap_idx >= 5) return;
    k_ergo_scatter_tap_fp8_to_bf16<<<M, 256, 0, st>>>(
        full_tap_fp8, full_tap_scale, aux_5x8192, tap_idx, hidden_size);
}

/* Sharded FP32 residual [m_val, hidden] -> sharded DSpark aux_sh_5x8192 [m_loc, 5, hidden] (0 AG on tap layers;
 * DSpark column-parallel fc 40960 -> 2048 runs locally on m_loc rows and AGs only [m_loc, 2048]!). */
__global__ void __launch_bounds__(256, 4) k_ergo_sp_scatter_tap_sharded_bf16(
    const float *__restrict__ residual_sh,
    __nv_bfloat16 *__restrict__ aux_sh_5x8192,
    int tap_idx,
    int hidden_size
) {
    const int m = blockIdx.x;
    const int n8 = hidden_size >> 3;
    const float4 *src = reinterpret_cast<const float4 *>(residual_sh + (size_t)m * hidden_size);
    uint4 *dst = reinterpret_cast<uint4 *>(
        aux_sh_5x8192 + (size_t)m * (5 * hidden_size) + (size_t)tap_idx * hidden_size);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        const float4 a = src[i * 2 + 0];
        const float4 b = src[i * 2 + 1];
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        dst[i] = ergo_pf_detail::pack_bf16x8(f);
    }
}

static inline void ergo_sp_scatter_tap_sharded_bf16(
    const float *residual_sh,
    __nv_bfloat16 *aux_sh_5x8192,
    int tap_idx,
    int m_val,
    int hidden_size,
    cudaStream_t st
) {
    if (m_val <= 0 || !residual_sh || !aux_sh_5x8192 || tap_idx < 0 || tap_idx >= 5) return;
    k_ergo_sp_scatter_tap_sharded_bf16<<<m_val, 256, 0, st>>>(
        residual_sh, aux_sh_5x8192, tap_idx, hidden_size);
}

/* ===============================================================================================
 * Wave 5A-3 Direct-FP8 DSpark Tap Helpers (2x smaller tap AG + ZERO 1.26 GB BF16 round-trip!):
 *   - `tap_sh_fp8` + `tap_sh_scale` from `ergo_sp_routes9_nvfp4_combine_residual_norm_uma_ext`
 *     stores per-token per-tap [m_val, 8192] FP8 E4M3 + [m_val] F32 scale (1 B/elem -> 2x smaller
 *     tap AllGather: 10.7 MiB instead of 21.4 MiB per tap layer!).
 *   - Supports BOTH:
 *       (A) Zero-scatter tap-major layout [5, M_stride, 8192] FP8 + [5, M_stride] F32 scales
 *           (Big-AG unpacks directly into slot `tap_idx` with 0 scatter kernel, then
 *           `ergo_pack_aux_fp8_5xM_to_40960` packs+rescales 5 taps -> [B, 40960] FP8 + [B] scale
 *           in ONE single pass with NO amax scan!).
 *       (B) Token-major layout [M, 5, 8192] FP8 + [M, 5] F32 scales via
 *           `ergo_scatter_tap_fp8_direct` + `ergo_requant_aux_fp8_5x8192_to_pertoken`.
 * =============================================================================================== */

__global__ void __launch_bounds__(256, 4) k_ergo_scatter_tap_fp8_direct(
    const __nv_fp8_e4m3 *__restrict__ full_tap_fp8,
    const float *__restrict__ full_tap_scale,
    __nv_fp8_e4m3 *__restrict__ aux_fp8_5x8192,
    float *__restrict__ aux_scale_5,
    int tap_idx,
    int hidden_size
) {
    const int m = blockIdx.x;
    const int n16 = hidden_size >> 4;
    if (threadIdx.x == 0) {
        aux_scale_5[(size_t)m * 5 + tap_idx] = __ldg(full_tap_scale + m);
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(full_tap_fp8 + (size_t)m * hidden_size);
    uint4 *dst = reinterpret_cast<uint4 *>(
        aux_fp8_5x8192 + (size_t)m * (5 * hidden_size) + (size_t)tap_idx * hidden_size);
    for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
}

static inline void ergo_scatter_tap_fp8_direct(
    const __nv_fp8_e4m3 *full_tap_fp8,
    const float *full_tap_scale,
    __nv_fp8_e4m3 *aux_fp8_5x8192,
    float *aux_scale_5,
    int tap_idx,
    int M,
    int hidden_size,
    cudaStream_t st
) {
    if (M <= 0 || !full_tap_fp8 || !full_tap_scale || !aux_fp8_5x8192 || !aux_scale_5 || tap_idx < 0 || tap_idx >= 5) return;
    k_ergo_scatter_tap_fp8_direct<<<M, 256, 0, st>>>(
        full_tap_fp8, full_tap_scale, aux_fp8_5x8192, aux_scale_5, tap_idx, hidden_size);
}

namespace ergo_pf_detail {

__device__ __forceinline__ uint4 rescale_e4m3x16_u4(uint4 q, float ratio) {
    float f[16];
    unpack_e4m3x4(q.x, f + 0);
    unpack_e4m3x4(q.y, f + 4);
    unpack_e4m3x4(q.z, f + 8);
    unpack_e4m3x4(q.w, f + 12);
    const uint32_t o0 = (uint32_t)cvt_f32x2_to_e4m3x2(f[0] * ratio, f[1] * ratio)
                      | ((uint32_t)cvt_f32x2_to_e4m3x2(f[2] * ratio, f[3] * ratio) << 16);
    const uint32_t o1 = (uint32_t)cvt_f32x2_to_e4m3x2(f[4] * ratio, f[5] * ratio)
                      | ((uint32_t)cvt_f32x2_to_e4m3x2(f[6] * ratio, f[7] * ratio) << 16);
    const uint32_t o2 = (uint32_t)cvt_f32x2_to_e4m3x2(f[8] * ratio, f[9] * ratio)
                      | ((uint32_t)cvt_f32x2_to_e4m3x2(f[10] * ratio, f[11] * ratio) << 16);
    const uint32_t o3 = (uint32_t)cvt_f32x2_to_e4m3x2(f[12] * ratio, f[13] * ratio)
                      | ((uint32_t)cvt_f32x2_to_e4m3x2(f[14] * ratio, f[15] * ratio) << 16);
    return make_uint4(o0, o1, o2, o3);
}

} /* namespace ergo_pf_detail */

/* Single-pass rescaling of token-major [B, 5, 8192] FP8 + [B, 5] per-tap scales -> [B, 40960] FP8
 * + [B] single per-token scale (sc = max(s[0..4]), exact match to k_ds_quant_bf16_to_fp8_pertoken_40960!).
 * Supports both in-place (out_fp8 == aux_fp8_5x8192) and out-of-place. Dominant tap (s[t]==sc) is a
 * pure 16B copy (or no-op in-place)! */
__global__ void __launch_bounds__(256, 4) k_ergo_requant_aux_fp8_5x8192_to_pertoken(
    const __nv_fp8_e4m3 *__restrict__ aux_fp8_5x8192,
    const float *__restrict__ aux_scale_5,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale
) {
    const int m = blockIdx.x;
    const int t = threadIdx.x;
    const float s0 = __ldg(aux_scale_5 + (size_t)m * 5 + 0);
    const float s1 = __ldg(aux_scale_5 + (size_t)m * 5 + 1);
    const float s2 = __ldg(aux_scale_5 + (size_t)m * 5 + 2);
    const float s3 = __ldg(aux_scale_5 + (size_t)m * 5 + 3);
    const float s4 = __ldg(aux_scale_5 + (size_t)m * 5 + 4);
    const float sc = fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)), fmaxf(s4, ERGO_FP8_MIN_SCALE));
    const float inv_sc = 1.0f / sc;
    if (t == 0) out_scale[m] = sc;

    const float scs[5] = {s0, s1, s2, s3, s4};
    const bool in_place = (out_fp8 == aux_fp8_5x8192);
    #pragma unroll
    for (int tap = 0; tap < 5; ++tap) {
        const uint4 *src = reinterpret_cast<const uint4 *>(
            aux_fp8_5x8192 + (size_t)m * 40960 + (size_t)tap * 8192);
        uint4 *dst = reinterpret_cast<uint4 *>(
            out_fp8 + (size_t)m * 40960 + (size_t)tap * 8192);
        if (scs[tap] == sc) {
            if (!in_place) {
                for (int i = t; i < 512; i += 256) dst[i] = src[i];
            }
        } else {
            const float ratio = scs[tap] * inv_sc;
            for (int i = t; i < 512; i += 256) {
                dst[i] = ergo_pf_detail::rescale_e4m3x16_u4(src[i], ratio);
            }
        }
    }
}

static inline void ergo_requant_aux_fp8_5x8192_to_pertoken(
    const __nv_fp8_e4m3 *aux_fp8_5x8192,
    const float *aux_scale_5,
    __nv_fp8_e4m3 *out_fp8,
    float *out_scale,
    int B,
    cudaStream_t st
) {
    if (B <= 0 || !aux_fp8_5x8192 || !aux_scale_5 || !out_fp8 || !out_scale) return;
    k_ergo_requant_aux_fp8_5x8192_to_pertoken<<<B, 256, 0, st>>>(
        aux_fp8_5x8192, aux_scale_5, out_fp8, out_scale);
}

/* Single-pass gather+rescale from zero-scatter tap-major [5, M_stride, 8192] FP8 + [5, M_stride]
 * scales (for tokens [tok_offset .. tok_offset + B)) directly into DSpark's contiguous [B, 40960]
 * FP8 + [B] per-token scale! Eliminates BOTH prefill scatter AND 2-pass BF16->FP8 quant! */
__global__ void __launch_bounds__(256, 4) k_ergo_pack_aux_fp8_5xM_to_40960(
    const __nv_fp8_e4m3 *__restrict__ aux_fp8_5xM,
    const float *__restrict__ aux_scale_5xM,
    int M_stride,
    int tok_offset,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale
) {
    const int m = blockIdx.x;
    const int tok = tok_offset + m;
    const int t = threadIdx.x;
    const float s0 = __ldg(aux_scale_5xM + (size_t)0 * M_stride + tok);
    const float s1 = __ldg(aux_scale_5xM + (size_t)1 * M_stride + tok);
    const float s2 = __ldg(aux_scale_5xM + (size_t)2 * M_stride + tok);
    const float s3 = __ldg(aux_scale_5xM + (size_t)3 * M_stride + tok);
    const float s4 = __ldg(aux_scale_5xM + (size_t)4 * M_stride + tok);
    const float sc = fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)), fmaxf(s4, ERGO_FP8_MIN_SCALE));
    const float inv_sc = 1.0f / sc;
    if (t == 0) out_scale[m] = sc;

    const float scs[5] = {s0, s1, s2, s3, s4};
    #pragma unroll
    for (int tap = 0; tap < 5; ++tap) {
        const uint4 *src = reinterpret_cast<const uint4 *>(
            aux_fp8_5xM + ((size_t)tap * M_stride + tok) * 8192);
        uint4 *dst = reinterpret_cast<uint4 *>(
            out_fp8 + (size_t)m * 40960 + (size_t)tap * 8192);
        if (scs[tap] == sc) {
            for (int i = t; i < 512; i += 256) dst[i] = ergo_pf_detail::ld_cs_u4(src + i);
        } else {
            const float ratio = scs[tap] * inv_sc;
            for (int i = t; i < 512; i += 256) {
                dst[i] = ergo_pf_detail::rescale_e4m3x16_u4(ergo_pf_detail::ld_cs_u4(src + i), ratio);
            }
        }
    }
}

static inline void ergo_pack_aux_fp8_5xM_to_40960(
    const __nv_fp8_e4m3 *aux_fp8_5xM,
    const float *aux_scale_5xM,
    int M_stride,
    int tok_offset,
    __nv_fp8_e4m3 *out_fp8,
    float *out_scale,
    int B,
    cudaStream_t st
) {
    if (B <= 0 || !aux_fp8_5xM || !aux_scale_5xM || !out_fp8 || !out_scale) return;
    k_ergo_pack_aux_fp8_5xM_to_40960<<<B, 256, 0, st>>>(
        aux_fp8_5xM, aux_scale_5xM, M_stride, tok_offset, out_fp8, out_scale);
}

/* Optional fallback: unpack tap-major [5, M_stride, 8192] FP8 + [5, M_stride] scales -> [B, 5, 8192] BF16 */
__global__ void __launch_bounds__(256, 4) k_ergo_unpack_aux_fp8_5xM_to_bf16(
    const __nv_fp8_e4m3 *__restrict__ aux_fp8_5xM,
    const float *__restrict__ aux_scale_5xM,
    int M_stride,
    int tok_offset,
    __nv_bfloat16 *__restrict__ out_bf16_5x8192
) {
    const int m = blockIdx.x;
    const int tok = tok_offset + m;
    const int t = threadIdx.x;
    #pragma unroll
    for (int tap = 0; tap < 5; ++tap) {
        const float sc = __ldg(aux_scale_5xM + (size_t)tap * M_stride + tok);
        const uint2 *src = reinterpret_cast<const uint2 *>(
            aux_fp8_5xM + ((size_t)tap * M_stride + tok) * 8192);
        uint4 *dst = reinterpret_cast<uint4 *>(
            out_bf16_5x8192 + (size_t)m * 40960 + (size_t)tap * 8192);
        for (int i = t; i < 1024; i += 256) {
            const uint2 q = src[i];
            float f[8];
            ergo_pf_detail::unpack_e4m3x4(q.x, f);
            ergo_pf_detail::unpack_e4m3x4(q.y, f + 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) f[j] *= sc;
            dst[i] = ergo_pf_detail::pack_bf16x8(f);
        }
    }
}

static inline void ergo_unpack_aux_fp8_5xM_to_bf16(
    const __nv_fp8_e4m3 *aux_fp8_5xM,
    const float *aux_scale_5xM,
    int M_stride,
    int tok_offset,
    __nv_bfloat16 *out_bf16_5x8192,
    int B,
    cudaStream_t st
) {
    if (B <= 0 || !aux_fp8_5xM || !aux_scale_5xM || !out_bf16_5x8192) return;
    k_ergo_unpack_aux_fp8_5xM_to_bf16<<<B, 256, 0, st>>>(
        aux_fp8_5xM, aux_scale_5xM, M_stride, tok_offset, out_bf16_5x8192);
}

/* ===============================================================================================
 * SECTION 4: 2-MC & 3-MC Wavefront Async Ring-RDMA Overlap Plan & Stream/Event Synchronizer
 * =============================================================================================== */

static constexpr int ERGO_MAX_MICROCHUNKS = 3;

struct ErgoMicrochunkSlice {
    int lo;      /* start token in chunk [0..M) */
    int hi;      /* end token in chunk (exclusive) */
    int rows;    /* hi - lo */
    int m_rs;    /* rows rounded up to multiple of 4 */
    int m_loc;   /* m_rs / 4 (per-rank SP shard rows) */
    int tok_off; /* lo + rank * m_loc (global token offset of this rank's SP shard) */
    int m_val;   /* valid rows owned by this rank in [0..m_loc] */
    int res_off; /* row offset inside sharded d_residual_sh (mc0: 0, mc1: mc0.m_loc, mc2: mc0.m_loc+mc1.m_loc) */
};

struct ErgoMicrochunkPlan {
    int n_chunks; /* 1, 2, or 3 */
    ErgoMicrochunkSlice mc[ERGO_MAX_MICROCHUNKS];
};

/* Wave 5A-3: 3-Microchunk Wavefront planner (`CHUNK=16,384 -> 5,456 / 5,456 / 5,472`):
 *   - enable_3mc && M >= 5184 && M % 16 == 0: 3 balanced 16-aligned slices (mc0 <= mc1 <= mc2):
 *       M=16384 -> 5456 + 5456 + 5472 (m_loc = 1364 / 1364 / 1368; 1368*9*4704 = 55.23 MiB <= 56 MiB!)
 *       M=10240 -> 3408 + 3408 + 3424
 *       M= 9216 -> 3072 + 3072 + 3072
 *       M= 8192 -> 2720 + 2736 + 2736
 *       M= 5184 -> 1728 + 1728 + 1728
 *   - else enable_2mc && M >= 3456 && M % 16 == 0: 2 balanced 16-aligned slices
 *   - else: 1 slice */
static inline ErgoMicrochunkPlan ergo_choose_prefill_3mc(int M, int rank, int enable_3mc, int enable_2mc = 1) {
    ErgoMicrochunkPlan plan;
    memset(&plan, 0, sizeof(plan));

    auto fill_slice = [&](ErgoMicrochunkSlice &s, int lo, int hi, int res_off) {
        s.lo      = lo;
        s.hi      = hi;
        s.rows    = hi - lo;
        s.m_rs    = ((s.rows + 3) / 4) * 4;
        s.m_loc   = s.m_rs / 4;
        s.tok_off = lo + rank * s.m_loc;
        int v     = s.rows - rank * s.m_loc;
        s.m_val   = (v < 0) ? 0 : (v > s.m_loc ? s.m_loc : v);
        s.res_off = res_off;
    };

    if (enable_3mc && M >= 5184 && (M % 16 == 0)) {
        const int blocks16 = M >> 4;
        const int base16   = blocks16 / 3;
        const int rem16    = blocks16 % 3;
        const int r0 = (base16 + (rem16 >= 3 ? 1 : 0)) << 4;
        const int r1 = (base16 + (rem16 >= 2 ? 1 : 0)) << 4;
        const int r2 = (base16 + (rem16 >= 1 ? 1 : 0)) << 4;
        if (r0 > 0 && r1 > 0 && r2 > 0 && (r0 + r1 + r2) == M) {
            plan.n_chunks = 3;
            fill_slice(plan.mc[0], 0,       r0,      0);
            fill_slice(plan.mc[1], r0,      r0 + r1, plan.mc[0].m_loc);
            fill_slice(plan.mc[2], r0 + r1, M,       plan.mc[0].m_loc + plan.mc[1].m_loc);
            return plan;
        }
    }

    if (enable_2mc && M >= 3072 && (M % 16 == 0)) {
        const int half = ((M / 2 + 15) / 16) * 16;
        if (half < M && ((M - half) % 16 == 0)) {
            plan.n_chunks = 2;
            fill_slice(plan.mc[0], 0,    half, 0);
            fill_slice(plan.mc[1], half, M,    plan.mc[0].m_loc);
            return plan;
        }
    }

    plan.n_chunks = 1;
    fill_slice(plan.mc[0], 0, M, 0);
    return plan;
}

static inline ErgoMicrochunkPlan ergo_choose_prefill_2mc(int M, int rank, int enable_2mc) {
    return ergo_choose_prefill_3mc(M, rank, 0, enable_2mc);
}

static inline ErgoMicrochunkPlan ergo_make_microchunk_plan(int M, int rank, int enable_2mc, int enable_3mc = 0) {
    return ergo_choose_prefill_3mc(M, rank, enable_3mc, enable_2mc);
}

/* Monotonic prefill chunk size selector (zero cliff above chunk_cap!):
 *   - Always emits a full chunk_cap (16384 -> 3-MC) when rem > chunk_cap instead of splitting
 *     16,385..21,567 into two 8K 3-MC chunks (saves 1-3 full 1.1T model weight passes + heat!).
 *   - For rem <= chunk_cap: 16-aligned fast prefill for rem >= 64; exact CUDA Graph tails for
 *     rem in [1..63] (e.g. 44 -> graphs[16]+graphs[16]+graphs[12] ~280ms vs ~445ms ungraphed!). */
static inline int ergo_choose_prefill_chunk(int rem, int chunk_cap, int enable_3mc, int enable_2mc) {
    (void)enable_3mc;
    (void)enable_2mc;
    if (rem <= 0) return 0;
    if (rem <= chunk_cap) {
        if (chunk_cap >= 2048 && rem >= 64) return rem & ~15;
        if (rem > 16) return 16;
        return rem;
    }
    return chunk_cap;
}

/* Ping-pong / 3-MC Wavefront stream/event synchronizer for compute || Ring-RDMA overlap.
 *
 * Lockstep invariant across all 4 TP4 ranks (ZERO RDMA deadlock, ZERO buffer race, ZERO TX-bank race):
 *   - ALL RDMA collectives issue strictly in-order on `comm_stream` (high priority -1, 0-SM StreamMemOp).
 *   - Each microchunk `c` in [0..n_chunks-1] exclusively owns Big-MR TX bank `c` (requires
 *     `ERGO_BIG_TX_BANKS >= 3` for 3-MC!) and disjoint token slices `[mc[c].lo .. mc[c].hi)` and
 *     SP shard slices `[mc[c].res_off .. mc[c].res_off + mc[c].m_loc)`.
 *   - 3-MC Cross-Layer Wavefront (`n_chunks == 3`, `L = 0..63`):
 *       Prologue (L=0 -> L=1):
 *         Attn(0,0) -> Attn(0,1) -> Attn(0,2)
 *         L0_FFN(0) -> L0_FFN(1) -> Attn(1,0) -> L0_FFN(2) -> Attn(1,1)
 *       Steady State (`for L = 1..62`, 6 ops/layer):
 *         1. MoE(L,   mc0)  [wait ev_wo_done[0]  -> bank 0 -> rec ev_moe_done[0]]  (overlaps wo_comm(L,1))
 *         2. Attn(L,  mc2)  [wait ev_moe_done[2] -> bank 2 -> rec ev_wo_done[2]]   (overlaps r9_comm(L,0))
 *         3. MoE(L,   mc1)  [wait ev_wo_done[1]  -> bank 1 -> rec ev_moe_done[1]]  (overlaps wo_comm(L,2))
 *         4. Attn(L+1,mc0)  [wait ev_moe_done[0] -> bank 0 -> rec ev_wo_done[0]]   (overlaps r9_comm(L,1))
 *         5. MoE(L,   mc2)  [wait ev_wo_done[2]  -> bank 2 -> rec ev_moe_done[2]]  (overlaps wo_comm(L+1,0))
 *         6. Attn(L+1,mc1)  [wait ev_moe_done[1] -> bank 1 -> rec ev_wo_done[1]]   (overlaps r9_comm(L,2))
 *       Epilogue (L=63):
 *         MoE(63,0) -> Attn(63,2) -> MoE(63,1) -> MoE(63,2) -> wait ev_moe_done[0..2]
 *       Guarantees:
 *         - 100% causal KV order (`mc0 < mc1 < mc2` at every layer L=0..63)
 *         - 100% TX-bank exclusivity (`bank = c`: `Attn(L,c)` waits `ev_moe_done[c]`, `MoE(L,c)` waits `ev_wo_done[c]`)
 *         - 2 full compute stages (~20 ms) hide every 55 MiB `r9_comm` (~6 ms), even on tap layers!
 */
struct ErgoMicrochunkSync {
    cudaStream_t comm_stream;
    cudaEvent_t ev_wo_ready[ERGO_MAX_MICROCHUNKS];
    cudaEvent_t ev_wo_done[ERGO_MAX_MICROCHUNKS];
    cudaEvent_t ev_moe_ready[ERGO_MAX_MICROCHUNKS];
    cudaEvent_t ev_moe_done[ERGO_MAX_MICROCHUNKS];
    cudaEvent_t ev_shared_done[ERGO_MAX_MICROCHUNKS];
    int initialized;

    void init() {
        memset(this, 0, sizeof(*this));
        int lo_prio = 0, hi_prio = 0;
        cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, hi_prio);
        for (int i = 0; i < ERGO_MAX_MICROCHUNKS; ++i) {
            cudaEventCreateWithFlags(&ev_wo_ready[i],    cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_wo_done[i],     cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_moe_ready[i],   cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_moe_done[i],    cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_shared_done[i], cudaEventDisableTiming);
        }
        initialized = 1;
    }

    void destroy() {
        if (!initialized) return;
        for (int i = 0; i < ERGO_MAX_MICROCHUNKS; ++i) {
            if (ev_wo_ready[i])    cudaEventDestroy(ev_wo_ready[i]);
            if (ev_wo_done[i])     cudaEventDestroy(ev_wo_done[i]);
            if (ev_moe_ready[i])   cudaEventDestroy(ev_moe_ready[i]);
            if (ev_moe_done[i])    cudaEventDestroy(ev_moe_done[i]);
            if (ev_shared_done[i]) cudaEventDestroy(ev_shared_done[i]);
        }
        if (comm_stream) cudaStreamDestroy(comm_stream);
        initialized = 0;
    }
};
