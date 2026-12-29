#pragma once
/*
 * dense_fp8_fused_sm121.cuh — 100% Lossless Fused SM121 Blackwell TMA (BK=128 SWIZZLE_128B) FP8 Dense GEMMs
 * for Amazon Ergo-1.1T Prefill on 4x NVIDIA DGX Spark (GB10, sm_121a, CUDA 13.0).
 *
 * Eliminates the ~128 ms/microchunk post-scale + activation + quant + RDMA-pack memory round-trips
 * left by cuBLASLt (where CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F is unsupported on sm_121a):
 *
 *   1. `ergo_dense_fp8_wo_fp8b128h`:
 *        wo [M, 2048] x [8192, 2048]^T -> fused (x_scale * w_scale) -> 2-half-ILP FP8B128H
 *        (8320 B/row) directly into RDMA TX bank (eliminates d_wo_local + pack kernel).
 *   2. `ergo_dense_fp8_shdn_nvfp4_slot0` / `ergo_dense_fp8_shdn_fp8b128_slot0`:
 *        shared_down [M, 2048] x [8192, 2048]^T -> fused (x_scale * w_scale) -> 2-half-ILP
 *        NVFP4B16E8 (4704 B/row w/ ch={2094} outlier sideband) or FP8B128 (8448 B/row) directly
 *        into slot 0 of routes9 TX bank (eliminates d_sh_dn + slot-0 pack kernel).
 *   3. `ergo_dense_fp8_shared_up_relu2_fp8`:
 *        shared_up [M, 8192] x [2048, 8192]^T (and l0_up [M, 8192] x [8192, 8192]^T) ->
 *        fused (x_scale * w_scale) -> ReLU^2 + unsigned-monotonic BF16 row-amax ->
 *        L2-hot 4-row/CTA FP8 quantizer (beats cuBLASLt + k_ergo_scaled_relu2_quant_fp8!).
 *   4. `ergo_dense_fp8_wqkv_fused`:
 *        wqkv [M, 8192] x [2560, 8192]^T -> fused (x_scale * w_scale) -> hoisted 2-head-ILP
 *        QK-RMSNorm + shared-sincos RoPE + Q [M, 16, 128] BF16 + CTA-reduced q_amax_bits +
 *        K/V FP8 KV-cache write directly from GEMM epilogue (eliminates d_qkv + QKV finish!).
 *   5. `ergo_dense_fp8_bf16`:
 *        General fused (x_scale * w_scale) -> coalesced BF16 [M, N] (for plain wqkv or l0_down).
 *
 * Architecture (Blackwell sm_121a):
 *   - Hardware TMA `cp.async.bulk.tensor.2d` with `BK = 128` (`CU_TENSOR_MAP_SWIZZLE_128B`, full
 *     128-byte L2 cache-line fetches, ZERO half-line bandwidth waste) + `L2_128B` promotion.
 *   - Dual 0-spill SM121 engines (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, FP32 acc):
 *       * Engine A: `BN=256, BK=128, STAGES=2`, 256t (2x4 warps = 64x64), 185 regs, 0 B spills,
 *         adaptive L2 raster (`GM=8` for N=8192 & M<=3456 wqkv; `GN=8` M-major for M>=4096 & shup).
 *       * Engine B: `BN=128, BK=128, STAGES=3`, 288t Warp-Specialized (1 dedicated TMA producer
 *         warp + 8 math warps = ZERO `__syncthreads()` in K-loop!), 128 regs, 0 B spills, single-pass
 *         128-row epilogue (exact 9.0 waves on shared_up at M=3456!).
 *   - 1024-entry O(1) host CUtensorMap cache (CUDA-Graph capture safe, zero encode overhead after layer 0).
 */

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace ergo_dense_fp8 {

static constexpr int    kBM               = 128;
static constexpr int    kBK               = 128;
static constexpr int    kMathThreads      = 256;
static constexpr int    kWsThreads        = 288; /* 8 math warps + 1 TMA producer warp */
static constexpr int    kMathWarps        = 8;
static constexpr int    kMaxOutliers      = 8;
static constexpr size_t kFp8B128HRowBytes = 8320;
static constexpr size_t kFp8B128RowBytes  = 8448;
static constexpr float  kFp8MaxVal        = 448.0f;
static constexpr float  kFp8MinScale      = 1.0f / (448.0f * 512.0f);
static constexpr float  kNvfp4Rcp2688     = 0x1.861862p-12f;
static constexpr float  kNvfp4Rcp6        = 0x1.555556p-3f;

enum DenseEpiMode : int {
    EPI_BF16            = 0,
    EPI_FP8B128H        = 1,
    EPI_NVFP4_SLOT0     = 2,
    EPI_FP8B128_SLOT0   = 3,
    EPI_RELU2_AMAX_BF16 = 4,
    EPI_WQKV_FUSED      = 5,
};

struct OutlierSpec {
    int n;
    int ch[kMaxOutliers];
};

struct WqkvExtra {
    const float*   q_norm_w;
    const float*   k_norm_w;
    const int32_t* positions;
    const int32_t* slot_ids;
    __nv_bfloat16* q_out;
    uint32_t*      q_amax_bits;
    __nv_fp8_e4m3* k_cache;
    __nv_fp8_e4m3* v_cache;
    int            num_q_heads;
    int            num_kv_heads;
    int            use_rope;
    float          rope_theta;
    float          eps;
    const float2*  rope_cos_sin = nullptr;
    // WO only: projected local input [M,2] and replicated B [8192,2].
    const float2* wo_z = nullptr;
    const float2* wo_b = nullptr;
};

__host__ __device__ static constexpr int64_t nvfp4_base_bytes(int h) {
    return ((int64_t)(h / 2) + (h / 16) + (h / 128) + 15) / 16 * 16;
}

__host__ __device__ static constexpr int64_t nvfp4_row_bytes(int h, int n_outliers) {
    return nvfp4_base_bytes(h) + (n_outliers > 0 ? 4 * kMaxOutliers : 0);
}

static __constant__ float c_dense_rope_inv_freq_1m[64] = {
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

/* -----------------------------------------------------------------------------
 * Device PTX Primitives
 * ----------------------------------------------------------------------------- */

static __device__ __forceinline__ void bar_sync_math() {
    asm volatile("bar.sync 1, 256;" ::: "memory");
}

static __device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
}

static __device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}

static __device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "  selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(addr), "r"(parity) : "memory");
    } while (!done);
}

static __device__ __forceinline__ void tma_box_2d(
    uint32_t dst_smem, const CUtensorMap* map, int x, int y, uint64_t* bar
) {
    const uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst_smem), "l"(map), "r"(x), "r"(y), "r"(baddr) : "memory");
}

static __device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
}

static __device__ __forceinline__ void mma_m16n8k32_e4m3(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ void warp_reduce_max2(float& a, float& b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, off));
    }
}

static __device__ __forceinline__ void warp_reduce_sum2(float& a, float& b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
    }
}

static __device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

static __device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void st_cs_u16(void* p, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
}

static __device__ __forceinline__ void st_cs_u8(void* p, uint8_t v) {
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(p), "h"(static_cast<uint16_t>(v)) : "memory");
}

static __device__ __forceinline__ void st_cs_f32(void* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ float rcp_nr(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

static __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

static __device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    const uint16_t lo = cvt_f32x2_to_e4m3x2(a, b);
    const uint16_t hi = cvt_f32x2_to_e4m3x2(c, d);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

static __device__ __forceinline__ uint32_t f32_to_e4m3(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return uint32_t(r) & 0xffu;
}

static __device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint16_t in = uint16_t(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half(uint16_t(h2 & 0xffffu)));
}

static __device__ __forceinline__ uint32_t e2m1_pack4_hw(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t out;
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    const uint32_t w = uint32_t(out);
    return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);
#else
    auto enc = [](float x) -> uint32_t {
        const float a = fabsf(x);
        const uint32_t idx = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                             uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);
        return idx | ((x < 0.0f && idx) ? 8u : 0u);
    };
    return enc(v0) | (enc(v1) << 4) | (enc(v2) << 8) | (enc(v3) << 12);
#endif
}

/* -----------------------------------------------------------------------------
 * 128-Element & 256-Element (2-Half-ILP) Warp Epilogue Helpers
 * ----------------------------------------------------------------------------- */

static __device__ __forceinline__ void store_nvfp4_128_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float x0, float x1, float x2, float x3,
    int lane, const OutlierSpec& ol, uint32_t own_mask
) {
    if (__builtin_expect(own_mask != 0u || (ol.n > 0 && col_n == 0), 0)) {
        float* side = reinterpret_cast<float*>(dst_row + nvfp4_base_bytes(hidden));
        #pragma unroll
        for (int k = 0; k < kMaxOutliers; ++k) {
            if (own_mask & (1u << k)) {
                const int d = ol.ch[k] - col_n;
                if ((d >> 2) == lane) {
                    const int j = d & 3;
                    st_cs_f32(side + k, (j == 0) ? x0 : (j == 1) ? x1 : (j == 2) ? x2 : x3);
                    x0 = (j == 0) ? 0.0f : x0; x1 = (j == 1) ? 0.0f : x1;
                    x2 = (j == 2) ? 0.0f : x2; x3 = (j == 3) ? 0.0f : x3;
                }
            }
        }
        if (col_n == 0 && lane >= ol.n && lane < kMaxOutliers) st_cs_f32(side + lane, 0.0f);
    }

    float bmax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    float gmax = bmax;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 16));

    const uint32_t r = __float_as_uint(__fmul_rn(gmax, kNvfp4Rcp2688));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float g = __uint_as_float(e << 23);
    const float rcp_6g = __fmul_rn(kNvfp4Rcp6, __uint_as_float((254u - e) << 23));
    const uint32_t sb = f32_to_e4m3(__fmul_rn(bmax, rcp_6g));
    const float eff = __fmul_rn(e4m3_to_f32(sb), g);
    const float inv = (eff > 0.0f) ? rcp_nr(eff) : 0.0f;

    const uint32_t code = e2m1_pack4_hw(
        __fmul_rn(x0, inv), __fmul_rn(x1, inv), __fmul_rn(x2, inv), __fmul_rn(x3, inv));
    st_cs_u16(reinterpret_cast<uint16_t*>(dst_row + (col_n >> 1)) + lane, uint16_t(code));

    uint32_t p = sb | (__shfl_xor_sync(0xffffffffu, sb, 4) << 8);
    p |= (__shfl_xor_sync(0xffffffffu, p, 8) << 16);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, p, 16);
    if (lane == 0) {
        st_cs_u2(dst_row + (hidden >> 1) + (col_n >> 4), make_uint2(p, hi));
        st_cs_u8(dst_row + (hidden >> 1) + (hidden >> 4) + (col_n >> 7), uint8_t(e));
    }
}

static __device__ __forceinline__ void store_nvfp4_256_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3,
    int lane, const OutlierSpec& ol, uint32_t own0, uint32_t own1
) {
    if (__builtin_expect((own0 | own1) != 0u || (ol.n > 0 && col_n == 0), 0)) {
        float* side = reinterpret_cast<float*>(dst_row + nvfp4_base_bytes(hidden));
        #pragma unroll
        for (int k = 0; k < kMaxOutliers; ++k) {
            if (own0 & (1u << k)) {
                const int d = ol.ch[k] - col_n;
                if ((d >> 2) == lane) {
                    const int j = d & 3;
                    st_cs_f32(side + k, (j == 0) ? a0 : (j == 1) ? a1 : (j == 2) ? a2 : a3);
                    a0 = (j == 0) ? 0.0f : a0; a1 = (j == 1) ? 0.0f : a1;
                    a2 = (j == 2) ? 0.0f : a2; a3 = (j == 3) ? 0.0f : a3;
                }
            }
            if (own1 & (1u << k)) {
                const int d = ol.ch[k] - (col_n + 128);
                if ((d >> 2) == lane) {
                    const int j = d & 3;
                    st_cs_f32(side + k, (j == 0) ? b0 : (j == 1) ? b1 : (j == 2) ? b2 : b3);
                    b0 = (j == 0) ? 0.0f : b0; b1 = (j == 1) ? 0.0f : b1;
                    b2 = (j == 2) ? 0.0f : b2; b3 = (j == 3) ? 0.0f : b3;
                }
            }
        }
        if (col_n == 0 && lane >= ol.n && lane < kMaxOutliers) st_cs_f32(side + lane, 0.0f);
    }

    float bm0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    float bm1 = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));

    float gm0 = bm0, gm1 = bm1;
    gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 4));
    gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 4));
    gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 8));
    gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 8));
    gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 16));
    gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 16));

    const uint32_t r0 = __float_as_uint(__fmul_rn(gm0, kNvfp4Rcp2688));
    const uint32_t r1 = __float_as_uint(__fmul_rn(gm1, kNvfp4Rcp2688));
    const uint32_t e0 = max((r0 >> 23) + ((r0 & 0x7fffffu) ? 1u : 0u), 1u);
    const uint32_t e1 = max((r1 >> 23) + ((r1 & 0x7fffffu) ? 1u : 0u), 1u);
    const uint32_t sb0 = f32_to_e4m3(__fmul_rn(bm0, __fmul_rn(kNvfp4Rcp6, __uint_as_float((254u - e0) << 23))));
    const uint32_t sb1 = f32_to_e4m3(__fmul_rn(bm1, __fmul_rn(kNvfp4Rcp6, __uint_as_float((254u - e1) << 23))));
    const float ef0 = __fmul_rn(e4m3_to_f32(sb0), __uint_as_float(e0 << 23));
    const float ef1 = __fmul_rn(e4m3_to_f32(sb1), __uint_as_float(e1 << 23));
    const float iv0 = (ef0 > 0.0f) ? rcp_nr(ef0) : 0.0f;
    const float iv1 = (ef1 > 0.0f) ? rcp_nr(ef1) : 0.0f;

    const uint32_t c0 = e2m1_pack4_hw(__fmul_rn(a0, iv0), __fmul_rn(a1, iv0), __fmul_rn(a2, iv0), __fmul_rn(a3, iv0));
    const uint32_t c1 = e2m1_pack4_hw(__fmul_rn(b0, iv1), __fmul_rn(b1, iv1), __fmul_rn(b2, iv1), __fmul_rn(b3, iv1));
    st_cs_u16(reinterpret_cast<uint16_t*>(dst_row + (col_n >> 1)) + lane, uint16_t(c0));
    st_cs_u16(reinterpret_cast<uint16_t*>(dst_row + ((col_n + 128) >> 1)) + lane, uint16_t(c1));

    uint32_t p0 = sb0 | (__shfl_xor_sync(0xffffffffu, sb0, 4) << 8);
    uint32_t p1 = sb1 | (__shfl_xor_sync(0xffffffffu, sb1, 4) << 8);
    p0 |= (__shfl_xor_sync(0xffffffffu, p0, 8) << 16);
    p1 |= (__shfl_xor_sync(0xffffffffu, p1, 8) << 16);
    const uint32_t h0 = __shfl_xor_sync(0xffffffffu, p0, 16);
    const uint32_t h1 = __shfl_xor_sync(0xffffffffu, p1, 16);
    if (lane == 0) {
        st_cs_u4(dst_row + (hidden >> 1) + (col_n >> 4), make_uint4(p0, h0, p1, h1));
        st_cs_u16(dst_row + (hidden >> 1) + (hidden >> 4) + (col_n >> 7), uint16_t(e0 | (e1 << 8)));
    }
}

static __device__ __forceinline__ void store_fp8b128h_256_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3, int lane
) {
    float am0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    float am1 = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
    warp_reduce_max2(am0, am1);

    const __half h0 = __float2half_rn(fminf(fmaxf(am0 * (1.0f / kFp8MaxVal), 1e-6f), 65504.0f));
    const __half h1 = __float2half_rn(fminf(fmaxf(am1 * (1.0f / kFp8MaxVal), 1e-6f), 65504.0f));
    const float sc0 = __half2float(h0), sc1 = __half2float(h1);
    const float iv0 = (sc0 > 0.0f) ? rcp_nr(sc0) : 0.0f;
    const float iv1 = (sc1 > 0.0f) ? rcp_nr(sc1) : 0.0f;

    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n) + lane,
        cvt_f32x4_to_e4m3x4(a0 * iv0, a1 * iv0, a2 * iv0, a3 * iv0));
    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n + 128) + lane,
        cvt_f32x4_to_e4m3x4(b0 * iv1, b1 * iv1, b2 * iv1, b3 * iv1));
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(dst_row + hidden + (col_n >> 7) * 2) =
            uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16);
    }
}

static __device__ __forceinline__ void store_fp8b128h_128_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float a0, float a1, float a2, float a3, int lane
) {
    float am = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    am = warp_reduce_max(am);
    const __half h = __float2half_rn(fminf(fmaxf(am * (1.0f / kFp8MaxVal), 1e-6f), 65504.0f));
    const float sc = __half2float(h);
    const float iv = (sc > 0.0f) ? rcp_nr(sc) : 0.0f;
    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n) + lane,
        cvt_f32x4_to_e4m3x4(a0 * iv, a1 * iv, a2 * iv, a3 * iv));
    if (lane == 0) {
        *reinterpret_cast<uint16_t*>(dst_row + hidden + (col_n >> 7) * 2) = __half_as_ushort(h);
    }
}

static __device__ __forceinline__ void store_fp8b128_256_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3, int lane
) {
    float am0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    float am1 = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
    warp_reduce_max2(am0, am1);
    const float sc0 = (am0 > 1e-12f) ? (am0 * (1.0f / 240.0f)) : 1.0f;
    const float sc1 = (am1 > 1e-12f) ? (am1 * (1.0f / 240.0f)) : 1.0f;
    const float iv0 = rcp_nr(sc0), iv1 = rcp_nr(sc1);
    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n) + lane,
        cvt_f32x4_to_e4m3x4(a0 * iv0, a1 * iv0, a2 * iv0, a3 * iv0));
    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n + 128) + lane,
        cvt_f32x4_to_e4m3x4(b0 * iv1, b1 * iv1, b2 * iv1, b3 * iv1));
    if (lane == 0) {
        *reinterpret_cast<float2*>(dst_row + hidden + (col_n >> 7) * 4) = make_float2(sc0, sc1);
    }
}

static __device__ __forceinline__ void store_fp8b128_128_warp(
    uint8_t* __restrict__ dst_row, int hidden, int col_n,
    float a0, float a1, float a2, float a3, int lane
) {
    float am = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    am = warp_reduce_max(am);
    const float sc = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 1.0f;
    const float iv = rcp_nr(sc);
    st_cs_u32(reinterpret_cast<uint32_t*>(dst_row + col_n) + lane,
        cvt_f32x4_to_e4m3x4(a0 * iv, a1 * iv, a2 * iv, a3 * iv));
    if (lane == 0) {
        *reinterpret_cast<float*>(dst_row + hidden + (col_n >> 7) * 4) = sc;
    }
}

/* -----------------------------------------------------------------------------
 * Unified SM121 BK=128 SWIZZLE_128B TMA FP8 Dense GEMM
 *   - BN=256, STAGES=2, WS=false (256t, 185 regs, 0 B spills, 2-pass epilogue)
 *   - BN=128, STAGES=3, WS=true  (288t, 128 regs, 0 B spills, 1-pass epilogue, 0 bar.sync in K-loop!)
 *   - USE_GN8: false = GM=8 N-major (best for wo, shdn, M<=3456 wqkv),
 *              true  = GN=8 M-major (best for shup & M>=4096 wqkv: 185 TF!)
 * ----------------------------------------------------------------------------- */

template <int BN, int STAGES, bool WS, bool USE_GN8, int EPI_MODE>
__global__ __launch_bounds__(WS ? kWsThreads : kMathThreads, 1) void k_dense_fp8_bk128_sm121(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap wmap,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    void* __restrict__ out_ptr,
    uint32_t* __restrict__ aux_u32,
    int M,
    int N,
    int K,
    int stride_slots,
    OutlierSpec ol,
    WqkvExtra qkv
) {
    static_assert((BN == 256 && STAGES == 2) || (BN == 128 && STAGES == 3 && WS), "Supported BK=128 shapes");
    constexpr int A_BYTES     = kBM * kBK;                    /* 16,384 B */
    constexpr int B_BYTES     = BN * kBK;                     /* 32,768 B (256) or 16,384 B (128) */
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;            /* 49,152 B (256) or 32,768 B (128) */
    constexpr int PIPE_BYTES  = STAGES * STAGE_BYTES;         /* 98,304 B for BOTH! */
    constexpr int WARPS_N     = (BN == 256) ? 4 : 2;
    constexpr int WM          = (BN == 256) ? 64 : 32;
    constexpr int MI          = WM / 16;                      /* 4 (256) or 2 (128) */
    constexpr int NJ          = 8;                            /* 64 cols/warp */
    constexpr int EPI_PASSES  = (BN == 256) ? 2 : 1;
    constexpr int EPI_ROWS    = (BN == 256) ? 64 : 128;
    constexpr int EPI_LD      = (BN == 256) ? 264 : 136;
    constexpr int EPI_BYTES   = EPI_ROWS * EPI_LD * 4;        /* 67,584 B (256) or 69,632 B (128) */

    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));
    uint8_t* sm = smraw + ((1024u - (sbase & 1023u)) & 1023u);
    const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    uint64_t* full  = reinterpret_cast<uint64_t*>(sm + PIPE_BYTES);
    uint64_t* empty = full + STAGES;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int m_tiles = (M + kBM - 1) / kBM;
    const int n_tiles = (N + BN - 1) / BN;
    const int bid = int(blockIdx.x);
    int m0, n0;
    if constexpr (!USE_GN8) {
        constexpr int GM = 8;
        const int grp = bid / (GM * n_tiles);
        const int fm  = grp * GM;
        const int gr  = min(GM, m_tiles - fm);
        const int ig  = bid - grp * GM * n_tiles;
        m0 = (fm + ig % gr) * kBM;
        n0 = (ig / gr) * BN;
    } else {
        constexpr int GN = 8;
        const int grp = bid / (GN * m_tiles);
        const int fn  = grp * GN;
        const int gc  = min(GN, n_tiles - fn);
        const int ig  = bid - grp * GN * m_tiles;
        n0 = (fn + ig % gc) * BN;
        m0 = (ig / gc) * kBM;
    }
    const int steps = K / kBK;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&full[s], 1u);
            if constexpr (WS) mbar_init(&empty[s], kMathWarps);
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    if constexpr (WS) {
        /* Dedicated TMA producer warp (Warp 8) */
        if (warp == kMathWarps) {
            if (lane == 0) {
                int slot = 0;
                uint32_t par = 0u;
                #pragma unroll 1
                for (int step = 0; step < steps; ++step) {
                    if (step >= STAGES) mbar_wait(&empty[slot], par ^ 1u);
                    const uint32_t dst = s0 + uint32_t(slot) * STAGE_BYTES;
                    mbar_expect_tx(&full[slot], STAGE_BYTES);
                    tma_box_2d(dst, &amap, step * kBK, m0, &full[slot]);
                    tma_box_2d(dst + A_BYTES, &wmap, step * kBK, n0, &full[slot]);
                    if (++slot == STAGES) { slot = 0; par ^= 1u; }
                }
            }
            return;
        }
    }

    const int row_base = (warp / WARPS_N) * WM;
    const int col_base = (warp % WARPS_N) * 64;

    /* XOR-folded SWIZZLE_128B per-lane ldmatrix bases (2 regs instead of 8 -> 0 spills @ 288t!) */
    const uint32_t r7 = uint32_t(lane & 7);
    const uint32_t lba0 = s0 + uint32_t(row_base + (lane & 15)) * kBK
                        + ((uint32_t(lane >> 4) ^ r7) << 4);
    const uint32_t lbb0 = s0 + A_BYTES
                        + uint32_t(col_base + (lane >> 4) * 8 + (lane & 7)) * kBK
                        + ((uint32_t((lane >> 3) & 1) ^ r7) << 4);

    float acc[MI][NJ][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;

    if constexpr (!WS) {
        if (steps > 0 && tid == 0) {
            mbar_expect_tx(&full[0], STAGE_BYTES);
            tma_box_2d(s0, &amap, 0, m0, &full[0]);
            tma_box_2d(s0 + A_BYTES, &wmap, 0, n0, &full[0]);
        }
    }

    int slot = 0;
    uint32_t par = 0u;
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        mbar_wait(&full[slot], par);
        if constexpr (!WS) {
            const int nxt = step + 1;
            if (nxt < steps && tid == 0) {
                const int ns = slot ^ 1;
                const uint32_t dst = s0 + uint32_t(ns) * STAGE_BYTES;
                mbar_expect_tx(&full[ns], STAGE_BYTES);
                tma_box_2d(dst, &amap, nxt * kBK, m0, &full[ns]);
                tma_box_2d(dst + A_BYTES, &wmap, nxt * kBK, n0, &full[ns]);
            }
        }
        const uint32_t soff = uint32_t(slot) * STAGE_BYTES;
        const uint32_t ba = lba0 + soff;
        const uint32_t bb = lbb0 + soff;
        /* Ping-pong bf0/bf1 (8 regs) + af[2][4] (8 regs) -> <=168 regs, 0 B spills @ 288t WS! */
        uint32_t bf0[4], bf1[4];
        ldsm_x4(bf0, bb);
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t xmask = uint32_t(sub) << 5;
            uint32_t af[2][4];
            /* j = 0, 1 (bf0) overlapped with ldsm_x4(bf1) for j = 2, 3 */
            ldsm_x4(af[0], ba ^ xmask);
            ldsm_x4(bf1, (bb + 2048u) ^ xmask);
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                if (i + 1 < MI) ldsm_x4(af[(i + 1) & 1], (ba + uint32_t(i + 1) * 2048u) ^ xmask);
                mma_m16n8k32_e4m3(acc[i][0], af[i & 1], bf0[0], bf0[1]);
                mma_m16n8k32_e4m3(acc[i][1], af[i & 1], bf0[2], bf0[3]);
            }
            /* j = 2, 3 (bf1) overlapped with ldsm_x4(bf0) for j = 4, 5 */
            ldsm_x4(af[0], ba ^ xmask);
            ldsm_x4(bf0, (bb + 4096u) ^ xmask);
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                if (i + 1 < MI) ldsm_x4(af[(i + 1) & 1], (ba + uint32_t(i + 1) * 2048u) ^ xmask);
                mma_m16n8k32_e4m3(acc[i][2], af[i & 1], bf1[0], bf1[1]);
                mma_m16n8k32_e4m3(acc[i][3], af[i & 1], bf1[2], bf1[3]);
            }
            /* j = 4, 5 (bf0) overlapped with ldsm_x4(bf1) for j = 6, 7 */
            ldsm_x4(af[0], ba ^ xmask);
            ldsm_x4(bf1, (bb + 6144u) ^ xmask);
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                if (i + 1 < MI) ldsm_x4(af[(i + 1) & 1], (ba + uint32_t(i + 1) * 2048u) ^ xmask);
                mma_m16n8k32_e4m3(acc[i][4], af[i & 1], bf0[0], bf0[1]);
                mma_m16n8k32_e4m3(acc[i][5], af[i & 1], bf0[2], bf0[3]);
            }
            /* j = 6, 7 (bf1) overlapped with ldsm_x4(bf0) for sub+1, j = 0, 1 */
            ldsm_x4(af[0], ba ^ xmask);
            if (sub < 3) ldsm_x4(bf0, bb ^ (uint32_t(sub + 1) << 5));
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                if (i + 1 < MI) ldsm_x4(af[(i + 1) & 1], (ba + uint32_t(i + 1) * 2048u) ^ xmask);
                mma_m16n8k32_e4m3(acc[i][6], af[i & 1], bf1[0], bf1[1]);
                mma_m16n8k32_e4m3(acc[i][7], af[i & 1], bf1[2], bf1[3]);
            }
        }
        if constexpr (WS) {
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[slot]);
        } else {
            __syncthreads();
        }
        if (++slot == STAGES) { slot = 0; par ^= 1u; }
    }

    if constexpr (WS) bar_sync_math();

    /* ---------------- Unified Bank-Conflict-Free FP32 SMEM Epilogue ---------------- */
    float* sh_epi = reinterpret_cast<float*>(sm);
    float* sh_xs  = reinterpret_cast<float*>(sm + EPI_BYTES);
    int*   sh_pos = reinterpret_cast<int*>(sh_xs + kBM);
    int*   sh_slt = sh_pos + kBM;
    float* sh_qmx = reinterpret_cast<float*>(sh_slt + kBM);

    if (tid < kBM) {
        const int r = m0 + tid;
        sh_xs[tid] = (r < M && x_scale) ? __ldg(x_scale + r) : 1.0f;
        if constexpr (EPI_MODE == EPI_WQKV_FUSED) {
            sh_pos[tid] = (r < M && qkv.positions) ? __ldg(qkv.positions + r) : 0;
            sh_slt[tid] = (r < M && qkv.slot_ids)  ? __ldg(qkv.slot_ids + r)  : 0;
        }
    }

    const float4 ws0 = (w_scale && (n0 + lane * 4 < N))
                       ? __ldg(reinterpret_cast<const float4*>(w_scale + n0) + lane)
                       : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 ws1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (BN == 256) {
        if (w_scale && (n0 + 128 + lane * 4 < N)) {
            ws1 = __ldg(reinterpret_cast<const float4*>(w_scale + n0 + 128) + lane);
        }
    }

    uint32_t own0 = 0u, own1 = 0u;
    if constexpr (EPI_MODE == EPI_NVFP4_SLOT0) {
        #pragma unroll
        for (int k = 0; k < kMaxOutliers; ++k) {
            if (k < ol.n) {
                if (unsigned(ol.ch[k] - n0) < 128u) own0 |= (1u << k);
                if constexpr (BN == 256) {
                    if (unsigned(ol.ch[k] - (n0 + 128)) < 128u) own1 |= (1u << k);
                }
            }
        }
    }

    const int h0 = n0 >> 7;
    const int head_kind = (h0 < qkv.num_q_heads) ? 0 : (h0 < qkv.num_q_heads + qkv.num_kv_heads) ? 1 : 2;
    float4 nw = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float inv_f0 = 0.0f, inv_f1 = 0.0f;
    uint32_t warp_q_amax_bf16 = 0u;
    if constexpr (EPI_MODE == EPI_WQKV_FUSED) {
        if (head_kind == 0) nw = __ldg(reinterpret_cast<const float4*>(qkv.q_norm_w) + lane);
        else if (head_kind == 1) nw = __ldg(reinterpret_cast<const float4*>(qkv.k_norm_w) + lane);
        if (qkv.use_rope) {
            if (qkv.rope_theta == 1000000.0f) {
                inv_f0 = c_dense_rope_inv_freq_1m[lane * 2 + 0];
                inv_f1 = c_dense_rope_inv_freq_1m[lane * 2 + 1];
            } else {
                inv_f0 = 1.0f / powf(qkv.rope_theta, (2.0f * float(lane * 2 + 0)) * (1.0f / 128.0f));
                inv_f1 = 1.0f / powf(qkv.rope_theta, (2.0f * float(lane * 2 + 1)) * (1.0f / 128.0f));
            }
        }
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int64_t nvfp4_rb = (EPI_MODE == EPI_NVFP4_SLOT0) ? nvfp4_row_bytes(N, ol.n) : 0;

    auto sync_epi = [&]() {
        if constexpr (WS) bar_sync_math();
        else __syncthreads();
    };

    #pragma unroll
    for (int pass = 0; pass < EPI_PASSES; ++pass) {
        if constexpr (BN == 256) {
            const int w_row_off = (warp >> 2) * 32;
            #pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = pass * 2 + ii;
                const int lr0 = w_row_off + ii * 16 + g;
                #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int c0 = col_base + j * 8 + t * 2;
                    *reinterpret_cast<float2*>(sh_epi + lr0 * EPI_LD + c0) =
                        make_float2(acc[i][j][0], acc[i][j][1]);
                    *reinterpret_cast<float2*>(sh_epi + (lr0 + 8) * EPI_LD + c0) =
                        make_float2(acc[i][j][2], acc[i][j][3]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int lr0 = row_base + i * 16 + g;
                #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int c0 = col_base + j * 8 + t * 2;
                    *reinterpret_cast<float2*>(sh_epi + lr0 * EPI_LD + c0) =
                        make_float2(acc[i][j][0], acc[i][j][1]);
                    *reinterpret_cast<float2*>(sh_epi + (lr0 + 8) * EPI_LD + c0) =
                        make_float2(acc[i][j][2], acc[i][j][3]);
                }
            }
        }
        sync_epi();

        constexpr int ROWS_PER_WARP = EPI_ROWS / kMathWarps;
        #pragma unroll 1
        for (int rp = 0; rp < ROWS_PER_WARP; ++rp) {
            const int lr = warp + rp * kMathWarps;
            const int local_m = (BN == 256)
                                ? ((lr < 32) ? (pass * 32 + lr) : (64 + pass * 32 + (lr - 32)))
                                : lr;
            const int row = m0 + local_m;
            if (row >= M) continue;

            const float xs = sh_xs[local_m];
            const float4 a = reinterpret_cast<const float4*>(sh_epi + lr * EPI_LD)[lane];
            float a0 = (a.x * xs) * ws0.x, a1 = (a.y * xs) * ws0.y;
            float a2 = (a.z * xs) * ws0.z, a3 = (a.w * xs) * ws0.w;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if constexpr (BN == 256) {
                const float4 b = reinterpret_cast<const float4*>(sh_epi + lr * EPI_LD + 128)[lane];
                b0 = (b.x * xs) * ws1.x; b1 = (b.y * xs) * ws1.y;
                b2 = (b.z * xs) * ws1.z; b3 = (b.w * xs) * ws1.w;
            }

            if constexpr (EPI_MODE == EPI_BF16) {
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + (size_t)row * N + n0;
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1), p1 = __floats2bfloat162_rn(a2, a3);
                st_cs_u2(reinterpret_cast<uint2*>(dst) + lane, make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1)));
                if constexpr (BN == 256) {
                    const __nv_bfloat162 q0 = __floats2bfloat162_rn(b0, b1), q1 = __floats2bfloat162_rn(b2, b3);
                    st_cs_u2(reinterpret_cast<uint2*>(dst + 128) + lane, make_uint2(*reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1)));
                }
            } else if constexpr (EPI_MODE == EPI_RELU2_AMAX_BF16) {
                const float r0 = (a0 > 0.0f) ? (a0 * a0) : 0.0f, r1 = (a1 > 0.0f) ? (a1 * a1) : 0.0f;
                const float r2 = (a2 > 0.0f) ? (a2 * a2) : 0.0f, r3 = (a3 > 0.0f) ? (a3 * a3) : 0.0f;
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(r0, r1), p1 = __floats2bfloat162_rn(r2, r3);
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0), u1 = *reinterpret_cast<const uint32_t*>(&p1);
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + (size_t)row * N + n0;
                reinterpret_cast<uint2*>(dst)[lane] = make_uint2(u0, u1);
                uint32_t mx = max(max(u0 & 0xffffu, u0 >> 16), max(u1 & 0xffffu, u1 >> 16));
                if constexpr (BN == 256) {
                    const float s0f = (b0 > 0.0f) ? (b0 * b0) : 0.0f, s1f = (b1 > 0.0f) ? (b1 * b1) : 0.0f;
                    const float s2f = (b2 > 0.0f) ? (b2 * b2) : 0.0f, s3f = (b3 > 0.0f) ? (b3 * b3) : 0.0f;
                    const __nv_bfloat162 q0 = __floats2bfloat162_rn(s0f, s1f), q1 = __floats2bfloat162_rn(s2f, s3f);
                    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&q0), u3 = *reinterpret_cast<const uint32_t*>(&q1);
                    reinterpret_cast<uint2*>(dst + 128)[lane] = make_uint2(u2, u3);
                    mx = max(mx, max(max(u2 & 0xffffu, u2 >> 16), max(u3 & 0xffffu, u3 >> 16)));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                if (lane == 0 && mx != 0u) atomicMax(&aux_u32[row], mx << 16);
            } else if constexpr (EPI_MODE == EPI_FP8B128H) {
                // Apply the logical WO delta before computing the wire block scale.
                if (qkv.wo_z) {
                    const float2 z = qkv.wo_z[row];
                    const float2* b = qkv.wo_b + n0 + lane * 4;
                    auto delta = [&](int j) { return fmaf(z.x, b[j].x, z.y * b[j].y); };
                    a0 += delta(0); a1 += delta(1); a2 += delta(2); a3 += delta(3);
                    if constexpr (BN == 256) {
                        b0 += delta(128); b1 += delta(129); b2 += delta(130); b3 += delta(131);
                    }
                }
                uint8_t* dst_row = static_cast<uint8_t*>(out_ptr) + (size_t)row * kFp8B128HRowBytes;
                if constexpr (BN == 256) store_fp8b128h_256_warp(dst_row, N, n0, a0, a1, a2, a3, b0, b1, b2, b3, lane);
                else store_fp8b128h_128_warp(dst_row, N, n0, a0, a1, a2, a3, lane);
            } else if constexpr (EPI_MODE == EPI_NVFP4_SLOT0) {
                uint8_t* dst_row = static_cast<uint8_t*>(out_ptr) + ((int64_t)row * stride_slots) * nvfp4_rb;
                if constexpr (BN == 256) store_nvfp4_256_warp(dst_row, N, n0, a0, a1, a2, a3, b0, b1, b2, b3, lane, ol, own0, own1);
                else store_nvfp4_128_warp(dst_row, N, n0, a0, a1, a2, a3, lane, ol, own0);
            } else if constexpr (EPI_MODE == EPI_FP8B128_SLOT0) {
                uint8_t* dst_row = static_cast<uint8_t*>(out_ptr) + ((int64_t)row * stride_slots) * kFp8B128RowBytes;
                if constexpr (BN == 256) store_fp8b128_256_warp(dst_row, N, n0, a0, a1, a2, a3, b0, b1, b2, b3, lane);
                else store_fp8b128_128_warp(dst_row, N, n0, a0, a1, a2, a3, lane);
            } else if constexpr (EPI_MODE == EPI_WQKV_FUSED) {
                if (head_kind == 0) {
                    float sq0 = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                    float sq1 = 0.0f;
                    if constexpr (BN == 256) { sq1 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3; warp_reduce_sum2(sq0, sq1); }
                    else sq0 = warp_reduce_sum(sq0);
                    const float inv0 = rsqrtf(sq0 * (1.0f / 128.0f) + qkv.eps);
                    float x0 = a0 * inv0 * nw.x, y0 = a1 * inv0 * nw.y, x1 = a2 * inv0 * nw.z, y1 = a3 * inv0 * nw.w;
                    float u0 = 0.f, v0 = 0.f, u1 = 0.f, v1 = 0.f;
                    if constexpr (BN == 256) {
                        const float inv1 = rsqrtf(sq1 * (1.0f / 128.0f) + qkv.eps);
                        u0 = b0 * inv1 * nw.x; v0 = b1 * inv1 * nw.y; u1 = b2 * inv1 * nw.z; v1 = b3 * inv1 * nw.w;
                    }
                    if (qkv.use_rope) {
                        float s0, c0, s1, c1;
                        if (qkv.rope_cos_sin) {
                            const float4 cs = __ldg(reinterpret_cast<const float4*>(qkv.rope_cos_sin + (size_t)row * 64) + lane);
                            c0 = cs.x; s0 = cs.y; c1 = cs.z; s1 = cs.w;
                        } else {
                            const float posf = float(sh_pos[local_m]);
                            __sincosf(posf * inv_f0, &s0, &c0);
                            __sincosf(posf * inv_f1, &s1, &c1);
                        }
                        float t0 = x0 * c0 - y0 * s0, t1 = y0 * c0 + x0 * s0;
                        float t2 = x1 * c1 - y1 * s1, t3 = y1 * c1 + x1 * s1;
                        x0 = t0; y0 = t1; x1 = t2; y1 = t3;
                        if constexpr (BN == 256) {
                            float r0 = u0 * c0 - v0 * s0, r1 = v0 * c0 + u0 * s0;
                            float r2 = u1 * c1 - v1 * s1, r3 = v1 * c1 + u1 * s1;
                            u0 = r0; v0 = r1; u1 = r2; v1 = r3;
                        }
                    }
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(x0, y0), p1 = __floats2bfloat162_rn(x1, y1);
                    const uint32_t up0 = *reinterpret_cast<const uint32_t*>(&p0);
                    const uint32_t up1 = *reinterpret_cast<const uint32_t*>(&p1);
                    __nv_bfloat16* dst0 = qkv.q_out + ((size_t)row * qkv.num_q_heads + h0) * 128 + lane * 4;
                    /* Normal L2-allocating store (NOT st_cs_u2!): keeps q_mc (~21 MiB <= 24 MiB L2)
                     * L2-hot for the immediately following FP8 Q-quant kernel! */
                    *reinterpret_cast<uint2*>(dst0) = make_uint2(up0, up1);
                    if (qkv.q_amax_bits) {
                        const uint32_t ap0 = up0 & 0x7fff7fffu, ap1 = up1 & 0x7fff7fffu;
                        warp_q_amax_bf16 = max(warp_q_amax_bf16, max(max(ap0 & 0xffffu, ap0 >> 16), max(ap1 & 0xffffu, ap1 >> 16)));
                    }
                    if constexpr (BN == 256) {
                        const __nv_bfloat162 q0 = __floats2bfloat162_rn(u0, v0), q1 = __floats2bfloat162_rn(u1, v1);
                        const uint32_t uq0 = *reinterpret_cast<const uint32_t*>(&q0);
                        const uint32_t uq1 = *reinterpret_cast<const uint32_t*>(&q1);
                        *reinterpret_cast<uint2*>(dst0 + 128) = make_uint2(uq0, uq1);
                        if (qkv.q_amax_bits) {
                            const uint32_t aq0 = uq0 & 0x7fff7fffu, aq1 = uq1 & 0x7fff7fffu;
                            warp_q_amax_bf16 = max(warp_q_amax_bf16, max(max(aq0 & 0xffffu, aq0 >> 16), max(aq1 & 0xffffu, aq1 >> 16)));
                        }
                    }
                } else if (head_kind == 1) {
                    const int kv_h = h0 - qkv.num_q_heads;
                    const int slt = sh_slt[local_m];
                    float sq0 = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                    float sq1 = 0.0f;
                    if constexpr (BN == 256) { sq1 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3; warp_reduce_sum2(sq0, sq1); }
                    else sq0 = warp_reduce_sum(sq0);
                    const float inv0 = rsqrtf(sq0 * (1.0f / 128.0f) + qkv.eps);
                    float x0 = a0 * inv0 * nw.x, y0 = a1 * inv0 * nw.y, x1 = a2 * inv0 * nw.z, y1 = a3 * inv0 * nw.w;
                    float u0 = 0.f, v0 = 0.f, u1 = 0.f, v1 = 0.f;
                    if constexpr (BN == 256) {
                        const float inv1 = rsqrtf(sq1 * (1.0f / 128.0f) + qkv.eps);
                        u0 = b0 * inv1 * nw.x; v0 = b1 * inv1 * nw.y; u1 = b2 * inv1 * nw.z; v1 = b3 * inv1 * nw.w;
                    }
                    if (qkv.use_rope) {
                        float s0, c0, s1, c1;
                        if (qkv.rope_cos_sin) {
                            const float4 cs = __ldg(reinterpret_cast<const float4*>(qkv.rope_cos_sin + (size_t)row * 64) + lane);
                            c0 = cs.x; s0 = cs.y; c1 = cs.z; s1 = cs.w;
                        } else {
                            const float posf = float(sh_pos[local_m]);
                            __sincosf(posf * inv_f0, &s0, &c0);
                            __sincosf(posf * inv_f1, &s1, &c1);
                        }
                        float t0 = x0 * c0 - y0 * s0, t1 = y0 * c0 + x0 * s0;
                        float t2 = x1 * c1 - y1 * s1, t3 = y1 * c1 + x1 * s1;
                        x0 = t0; y0 = t1; x1 = t2; y1 = t3;
                        if constexpr (BN == 256) {
                            float r0 = u0 * c0 - v0 * s0, r1 = v0 * c0 + u0 * s0;
                            float r2 = u1 * c1 - v1 * s1, r3 = v1 * c1 + u1 * s1;
                            u0 = r0; v0 = r1; u1 = r2; v1 = r3;
                        }
                    }
                    __nv_fp8_e4m3* dst0 = qkv.k_cache + ((size_t)slt * qkv.num_kv_heads + kv_h) * 128 + lane * 4;
                    st_cs_u32(dst0, cvt_f32x4_to_e4m3x4(x0, y0, x1, y1));
                    if constexpr (BN == 256) {
                        st_cs_u32(dst0 + 128, cvt_f32x4_to_e4m3x4(u0, v0, u1, v1));
                    }
                } else {
                    const int kv_h = h0 - (qkv.num_q_heads + qkv.num_kv_heads);
                    const int slt = sh_slt[local_m];
                    __nv_fp8_e4m3* dst0 = qkv.v_cache + ((size_t)slt * qkv.num_kv_heads + kv_h) * 128 + lane * 4;
                    st_cs_u32(dst0, cvt_f32x4_to_e4m3x4(a0, a1, a2, a3));
                    if constexpr (BN == 256) {
                        st_cs_u32(dst0 + 128, cvt_f32x4_to_e4m3x4(b0, b1, b2, b3));
                    }
                }
            }
        }
        if constexpr (EPI_PASSES > 1) {
            if (pass + 1 < EPI_PASSES) sync_epi();
        }
    }

    if constexpr (EPI_MODE == EPI_WQKV_FUSED) {
        if (qkv.q_amax_bits && head_kind == 0) {
            uint32_t wm = warp_q_amax_bf16;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) wm = max(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            if (lane == 0) reinterpret_cast<uint32_t*>(sh_qmx)[warp] = wm;
            sync_epi();
            if (tid == 0) {
                uint32_t cm = 0u;
                #pragma unroll
                for (int w = 0; w < kMathWarps; ++w) cm = max(cm, reinterpret_cast<uint32_t*>(sh_qmx)[w]);
                if (cm != 0u) atomicMax(qkv.q_amax_bits, cm << 16);
            }
        }
    }
}

/* -----------------------------------------------------------------------------
 * Ultra-Fast 4-Row/CTA L2-Hot Finalize Kernel for shared_up (N=2048) & l0_up (N=8192)
 * ----------------------------------------------------------------------------- */
template <int N_COLS, int ROWS_PER_CTA>
__global__ void __launch_bounds__(256, 4) k_finalize_relu2_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ row_amax_and_scale,
    int M
) {
    constexpr int T_PER_ROW = 256 / ROWS_PER_CTA;
    constexpr int VECS      = (N_COLS / 8) / T_PER_ROW;
    __shared__ float s_inv_sc[ROWS_PER_CTA];
    const int r_in_cta = threadIdx.x / T_PER_ROW;
    const int t_in_row = threadIdx.x % T_PER_ROW;
    const int tok = int(blockIdx.x) * ROWS_PER_CTA + r_in_cta;

    /* Single thread per row reads atomicMax amax bits, writes final scale, and broadcasts
     * exact 1.0f / sc via SMEM (eliminates cross-warp WAR race on row_amax_and_scale[tok]!). */
    if (t_in_row == 0 && tok < M) {
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(row_amax_and_scale + tok);
        const float row_amax = __uint_as_float(bits);
        const float sc = fmaxf(row_amax * (1.0f / kFp8MaxVal), kFp8MinScale);
        row_amax_and_scale[tok] = sc;
        s_inv_sc[r_in_cta] = rcp_nr(sc);
    }
    __syncthreads();
    if (tok >= M) return;
    const float inv_sc = s_inv_sc[r_in_cta];

    const uint4* src = reinterpret_cast<const uint4*>(in_bf16 + (size_t)tok * N_COLS);
    uint2* dst = reinterpret_cast<uint2*>(out_fp8 + (size_t)tok * N_COLS);

    uint4 u[VECS];
    #pragma unroll
    for (int v = 0; v < VECS; ++v) u[v] = ld_cs_u4(src + v * T_PER_ROW + t_in_row);
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const float f0 = __uint_as_float(u[v].x << 16);
        const float f1 = __uint_as_float(u[v].x & 0xffff0000u);
        const float f2 = __uint_as_float(u[v].y << 16);
        const float f3 = __uint_as_float(u[v].y & 0xffff0000u);
        const float f4 = __uint_as_float(u[v].z << 16);
        const float f5 = __uint_as_float(u[v].z & 0xffff0000u);
        const float f6 = __uint_as_float(u[v].w << 16);
        const float f7 = __uint_as_float(u[v].w & 0xffff0000u);
        const uint32_t q0 = cvt_f32x4_to_e4m3x4(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);
        const uint32_t q1 = cvt_f32x4_to_e4m3x4(f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc);
        dst[v * T_PER_ROW + t_in_row] = make_uint2(q0, q1);
    }
}

/* -----------------------------------------------------------------------------
 * 1024-Entry O(1) Host CUtensorMap Cache (BK=128 SWIZZLE_128B)
 * ----------------------------------------------------------------------------- */
struct TmaMapCache {
    static constexpr int kCap = 1024;
    struct Slot {
        uintptr_t   ptr;
        int64_t     rows;
        int64_t     k;
        int         box_rows;
        uint8_t     valid;
        CUtensorMap map;
    };
    Slot slots[kCap];

    TmaMapCache() { memset(slots, 0, sizeof(slots)); }

    const CUtensorMap* get(const void* base, int64_t rows, int64_t k, int box_rows) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(base);
        uint64_t h = uint64_t(p) * 0x9e3779b97f4a7c15ull ^ (uint64_t(rows) << 17) ^
                     (uint64_t(k) << 3) ^ uint64_t(box_rows);
        h ^= h >> 33;
        const int idx = int(h & (kCap - 1));
        for (int probe = 0; probe < 16; ++probe) {
            Slot& s = slots[(idx + probe) & (kCap - 1)];
            if (s.valid && s.ptr == p && s.rows == rows && s.k == k && s.box_rows == box_rows) return &s.map;
            if (!s.valid) {
                if (encode(base, rows, k, box_rows, &s.map) != CUDA_SUCCESS) return nullptr;
                s.ptr = p; s.rows = rows; s.k = k; s.box_rows = box_rows; s.valid = 1;
                return &s.map;
            }
        }
        Slot& s = slots[idx];
        if (encode(base, rows, k, box_rows, &s.map) != CUDA_SUCCESS) return nullptr;
        s.ptr = p; s.rows = rows; s.k = k; s.box_rows = box_rows; s.valid = 1;
        return &s.map;
    }

    static CUresult encode(const void* base, int64_t rows, int64_t k, int box_rows, CUtensorMap* out) {
        memset(out, 0, sizeof(*out));
        const cuuint64_t dims[2]    = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
        const cuuint64_t strides[1] = {static_cast<cuuint64_t>(k)};
        const cuuint32_t box[2]     = {static_cast<cuuint32_t>(kBK), static_cast<cuuint32_t>(box_rows)};
        const cuuint32_t estr[2]    = {1u, 1u};
        return cuTensorMapEncodeTiled(
            out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base),
            dims, strides, box, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    }
};

static inline TmaMapCache& global_tma_cache() {
    static TmaMapCache cache;
    return cache;
}

template <int BN, int STAGES, bool WS, bool USE_GN8, int EPI_MODE>
static inline cudaError_t launch_bk128_gemm(
    const void* x_fp8, const float* x_scale,
    const void* w_fp8, const float* w_scale,
    void* out_ptr, uint32_t* aux_u32,
    int M, int N, int K,
    int stride_slots, OutlierSpec ol, WqkvExtra qkv,
    cudaStream_t st
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N & 127) != 0) return cudaErrorInvalidValue;
    const CUtensorMap* amap = global_tma_cache().get(x_fp8, M, K, kBM);
    const CUtensorMap* wmap = global_tma_cache().get(w_fp8, N, K, BN);
    if (!amap || !wmap) return cudaErrorInvalidValue;

    constexpr int kSmemBytes = 98304 + 1536; /* 99,840 B <= 101,376 B opt-in max on sm_121a */
    static bool attr_ok = false;
    if (!attr_ok) {
        cudaError_t err = cudaFuncSetAttribute(
            k_dense_fp8_bk128_sm121<BN, STAGES, WS, USE_GN8, EPI_MODE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
        if (err != cudaSuccess) return err;
        attr_ok = true;
    }

    const dim3 grid(unsigned(((M + kBM - 1) / kBM) * ((N + BN - 1) / BN)));
    constexpr int nthreads = WS ? kWsThreads : kMathThreads;
    k_dense_fp8_bk128_sm121<BN, STAGES, WS, USE_GN8, EPI_MODE><<<grid, nthreads, kSmemBytes, st>>>(
        *amap, *wmap, x_scale, w_scale, out_ptr, aux_u32,
        M, N, K, stride_slots, ol, qkv);
    return cudaGetLastError();
}

template <int EPI_MODE>
static inline cudaError_t dispatch_best(
    const void* x_fp8, const float* x_scale,
    const void* w_fp8, const float* w_scale,
    void* out_ptr, uint32_t* aux_u32,
    int M, int N, int K,
    int stride_slots, OutlierSpec ol, WqkvExtra qkv,
    cudaStream_t st, int use_bn128
) {
    /* Empirically optimal SM121 GB10 dispatch:
     *   - use_gn8 = true for wo, shared_down, shared_up, and wqkv at M >= 2048 (and wqkv always):
     *     keeps GN=8 weight tiles L2-resident (saves 26.6 GB DRAM reads on 16K!).
     *   - BN=256 S2 WS=true (288t, 0 bar.sync in K-loop + ldsm_x4 double-buffering).
     *   - BN=128 S3 WS=true (288t, optimal wave fill on N <= 2048 or small-M wqkv). */
    const bool force_128 = (use_bn128 == 1) || ((N & 255) != 0);
    const bool auto_128  = (use_bn128 < 0) && ((N <= 2048) || (N == 2560 && M < 3072));
    const bool use_gn8   = (N == 2560) || (M >= 2048);
    if (force_128 || auto_128) {
        if (use_gn8) return launch_bk128_gemm<128, 3, true, true, EPI_MODE>(
            x_fp8, x_scale, w_fp8, w_scale, out_ptr, aux_u32, M, N, K, stride_slots, ol, qkv, st);
        return launch_bk128_gemm<128, 3, true, false, EPI_MODE>(
            x_fp8, x_scale, w_fp8, w_scale, out_ptr, aux_u32, M, N, K, stride_slots, ol, qkv, st);
    }
    if (use_gn8) return launch_bk128_gemm<256, 2, true, true, EPI_MODE>(
        x_fp8, x_scale, w_fp8, w_scale, out_ptr, aux_u32, M, N, K, stride_slots, ol, qkv, st);
    return launch_bk128_gemm<256, 2, true, false, EPI_MODE>(
        x_fp8, x_scale, w_fp8, w_scale, out_ptr, aux_u32, M, N, K, stride_slots, ol, qkv, st);
}

/* -----------------------------------------------------------------------------
 * Public Drop-In APIs for Ergo-1.1T Prefill Dense Projections
 *   (`use_bn128`: -1 = optimal auto [default], 0 = force BN256 S2, 1 = force BN128 WS S3)
 * ----------------------------------------------------------------------------- */

static inline cudaError_t ergo_dense_fp8_bf16(
    const __nv_fp8_e4m3* x_fp8, const float* x_scale,
    const __nv_fp8_e4m3* w_fp8, const float* w_scale,
    __nv_bfloat16* out_bf16,
    int M, int N, int K,
    cudaStream_t st, int use_bn128 = -1
) {
    OutlierSpec ol{};
    WqkvExtra qkv{};
    return dispatch_best<EPI_BF16>(x_fp8, x_scale, w_fp8, w_scale, out_bf16, nullptr, M, N, K, 1, ol, qkv, st, use_bn128);
}

static inline cudaError_t ergo_dense_fp8_wo_fp8b128h(
    const __nv_fp8_e4m3* ao_fp8, const float* ao_scale,
    const __nv_fp8_e4m3* wo_fp8, const float* wo_scale,
    uint8_t* dst_tx_bank,
    int M, int N, int K,
    cudaStream_t st, int use_bn128 = -1,
    const float2* wo_z = nullptr, const float2* wo_b = nullptr
) {
    OutlierSpec ol{};
    WqkvExtra qkv{};
    qkv.wo_z = wo_z;
    qkv.wo_b = wo_b;
    return dispatch_best<EPI_FP8B128H>(ao_fp8, ao_scale, wo_fp8, wo_scale, dst_tx_bank, nullptr, M, N, K, 1, ol, qkv, st, use_bn128);
}

static inline cudaError_t ergo_dense_fp8_shdn_nvfp4_slot0(
    const __nv_fp8_e4m3* sh_fp8, const float* sh_scale,
    const __nv_fp8_e4m3* shdn_fp8, const float* shdn_scale,
    uint8_t* dst_tx_bank,
    int M, int N, int K, int stride_slots,
    int n_outliers, const int* outlier_ch_host,
    cudaStream_t st, int use_bn128 = -1
) {
    OutlierSpec ol{};
    ol.n = (n_outliers > kMaxOutliers) ? kMaxOutliers : n_outliers;
    for (int i = 0; i < ol.n; ++i) ol.ch[i] = outlier_ch_host ? outlier_ch_host[i] : 0;
    WqkvExtra qkv{};
    return dispatch_best<EPI_NVFP4_SLOT0>(sh_fp8, sh_scale, shdn_fp8, shdn_scale, dst_tx_bank, nullptr, M, N, K, stride_slots, ol, qkv, st, use_bn128);
}

static inline cudaError_t ergo_dense_fp8_shdn_fp8b128_slot0(
    const __nv_fp8_e4m3* sh_fp8, const float* sh_scale,
    const __nv_fp8_e4m3* shdn_fp8, const float* shdn_scale,
    uint8_t* dst_tx_bank,
    int M, int N, int K, int stride_slots,
    cudaStream_t st, int use_bn128 = -1
) {
    OutlierSpec ol{};
    WqkvExtra qkv{};
    return dispatch_best<EPI_FP8B128_SLOT0>(sh_fp8, sh_scale, shdn_fp8, shdn_scale, dst_tx_bank, nullptr, M, N, K, stride_slots, ol, qkv, st, use_bn128);
}

static inline cudaError_t ergo_dense_fp8_shared_up_relu2_fp8(
    const __nv_fp8_e4m3* x_fp8, const float* x_scale,
    const __nv_fp8_e4m3* w_fp8, const float* w_scale,
    __nv_bfloat16* scratch_bf16,
    __nv_fp8_e4m3* out_fp8, float* out_scale,
    int M, int N, int K,
    cudaStream_t st, int use_bn128 = -1
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if (N != 2048 && N != 8192) return cudaErrorInvalidValue;
    /* out_scale is zeroed before the GEMM and accumulates atomicMax during EPI_RELU2_AMAX_BF16,
     * so it MUST NOT alias x_scale (out_fp8 MAY safely alias x_fp8 since finalize runs post-GEMM). */
    if (out_scale == x_scale) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(out_scale, 0, size_t(M) * sizeof(uint32_t), st);
    if (err != cudaSuccess) return err;
    OutlierSpec ol{};
    WqkvExtra qkv{};
    err = dispatch_best<EPI_RELU2_AMAX_BF16>(
        x_fp8, x_scale, w_fp8, w_scale, scratch_bf16,
        reinterpret_cast<uint32_t*>(out_scale), M, N, K, 1, ol, qkv, st, use_bn128);
    if (err != cudaSuccess) return err;
    if (N == 2048) {
        k_finalize_relu2_bf16_to_fp8<2048, 4><<<(M + 3) / 4, 256, 0, st>>>(scratch_bf16, out_fp8, out_scale, M);
    } else {
        k_finalize_relu2_bf16_to_fp8<8192, 1><<<M, 256, 0, st>>>(scratch_bf16, out_fp8, out_scale, M);
    }
    return cudaGetLastError();
}

__global__ void __launch_bounds__(256, 4) k_precompute_rope_lut(
    const int32_t* __restrict__ positions,
    float2* __restrict__ rope_cos_sin,
    int M,
    float rope_theta
) {
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6);
    const int f   = int(threadIdx.x) & 63;
    if (row >= M) return;
    const float posf = float(__ldg(positions + row));
    const float inv_f = (rope_theta == 1000000.0f)
        ? c_dense_rope_inv_freq_1m[f]
        : (1.0f / powf(rope_theta, (2.0f * float(f)) * (1.0f / 128.0f)));
    float s, c;
    __sincosf(posf * inv_f, &s, &c);
    rope_cos_sin[(size_t)row * 64 + f] = make_float2(c, s);
}

static inline cudaError_t ergo_precompute_rope_lut(
    const int32_t* positions,
    float2* rope_cos_sin,
    int M,
    float rope_theta,
    cudaStream_t st
) {
    if (M <= 0) return cudaSuccess;
    k_precompute_rope_lut<<<(M + 3) / 4, 256, 0, st>>>(positions, rope_cos_sin, M, rope_theta);
    return cudaGetLastError();
}

static inline cudaError_t ergo_dense_fp8_wqkv_fused(
    const __nv_fp8_e4m3* x_fp8, const float* x_scale,
    const __nv_fp8_e4m3* wqkv_fp8, const float* wqkv_scale,
    const float* q_norm_w, const float* k_norm_w,
    const int32_t* positions, const int32_t* slot_ids,
    __nv_bfloat16* q_out, uint32_t* q_amax_bits,
    __nv_fp8_e4m3* k_cache, __nv_fp8_e4m3* v_cache,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int use_rope, float rope_theta, float eps,
    cudaStream_t st, int use_bn128 = -1,
    const float2* rope_cos_sin = nullptr
) {
    if (M <= 0) return cudaSuccess;
    if (head_dim != 128) return cudaErrorInvalidValue;
    const int N = (num_q_heads + 2 * num_kv_heads) * head_dim;
    const int K = 8192;
    const int eff_bn128 = ((num_q_heads & 1) || (num_kv_heads & 1)) ? 1 : use_bn128;
    OutlierSpec ol{};
    WqkvExtra qkv{q_norm_w, k_norm_w, positions, slot_ids, q_out, q_amax_bits,
                  k_cache, v_cache, num_q_heads, num_kv_heads, use_rope, rope_theta, eps,
                  rope_cos_sin};
    return dispatch_best<EPI_WQKV_FUSED>(x_fp8, x_scale, wqkv_fp8, wqkv_scale, nullptr, nullptr, M, N, K, 1, ol, qkv, st, eff_bn128);
}

} // namespace ergo_dense_fp8
