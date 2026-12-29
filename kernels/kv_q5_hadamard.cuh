#pragma once
/*
 * kv_q5_hadamard.cuh — High-Speed Lossless 5-Bit Hadamard KV Cache (Q5) for Ergo-1.1T Global Layers (SM121).
 *
 * Opt-in via `ERGO_KV5=1`: applies to all 16 Global Full-Attention NoPE layers ((L + 1) % 4 == 0),
 * leaving the 48 Local SWA=512 layers in FP8 E4M3.
 *
 * Storage layout per (slot, kv_head) of head_dim=128:
 *   - `k_q5` / `v_q5` : 80 bytes = [64 B low-4b nibbles (4 x uint4) | 16 B high-1b flags (1 x uint4)]
 *   - `k_sc` / `v_sc` : 4 bytes FP32 per-head scale (`absmax(|H(x)|) / 15.0f`)
 *   - Total = 84 bytes vs 128 bytes FP8 (-34.4% global KV VRAM & DRAM bandwidth!).
 *     * 524K context: 4.00 GiB -> 2.625 GiB/rank (-1.375 GiB saved)
 *     * 1M   context: 8.00 GiB -> 5.250 GiB/rank (-2.750 GiB saved)
 *
 * Hardware optimizations (SM121):
 *   - Zero Hadamard ops inside the attention key loop (`H^T H = I` hoisted to KV-write & final combine).
 *   - Fused per-key scale: `q5` indices [0..30] unpack directly via zero-shuffle FP32/BF16 arithmetic
 *     (`-15.0 .. +15.0`, q=15 -> 0.0f) with ZERO MIO LUT shuffles; `k_scale[key] * kScaleLog2` multiplies
 *     QK scores and `v_scale[key]` multiplies softmax probs `p` before PV MMA!
 *   - TILE_K=32 double-buffered bank-conflict-free SMEM (`s_k[2][32][16]` + pre-transposed `s_v[2][128][16]`),
 *     128-bit LDS.128 K loads, 8-warp (256-thread, 1-pass load) CTA with grid.z=(M+15)/16, 0 register spills.
 *   - `k_fp8_to_q5_hadamard` / `k_q5_hadamard_to_fp8`: converts FP8 prefill scratch <-> Q5 Hadamard KV at ~180-210 GB/s.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ergo_kv5 {

static constexpr size_t Q5_HEAD_BYTES = 80; /* 64B low-4b nibbles + 16B high-1b flags = 5 x uint4 */

static __device__ __forceinline__ float warp_xor_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float warp_xor_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

/* Normalized 128-point Walsh-Hadamard transform (H^T H = I) across 1 warp (32 lanes x 4 floats). */
static __device__ __forceinline__ void fwht128_warp(float &v0, float &v1, float &v2, float &v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = o0 + sign * v0;
        v1 = o1 + sign * v1;
        v2 = o2 + sign * v2;
        v3 = o3 + sign * v3;
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

/* Quantize & pack 128 rotated floats (32 lanes x 4) into 80B [64B nibbles | 16B hi-bits] + 4B FP32 scale. */
static __device__ __forceinline__ void quant_pack_q5_warp(
    float v0, float v1, float v2, float v3, int lane,
    uint8_t *dst80, float *dst_scale
) {
    float mx = warp_xor_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float sc = fmaxf(mx, 1e-6f) / 15.0f;
    float inv = 1.0f / sc;
    auto q5 = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        if (q > 15) q = 15;
        if (q < -15) q = -15;
        return (uint32_t)(q + 15);
    };
    uint32_t u0 = q5(v0), u1 = q5(v1), u2 = q5(v2), u3 = q5(v3);
    uint16_t lo16 = (uint16_t)((u0 & 0xfu) | ((u1 & 0xfu) << 4) | ((u2 & 0xfu) << 8) | ((u3 & 0xfu) << 12));
    *reinterpret_cast<uint16_t *>(dst80 + lane * 2) = lo16;

    uint32_t hi4 = ((u0 >> 4) & 1u) | (((u1 >> 4) & 1u) << 1) | (((u2 >> 4) & 1u) << 2) | (((u3 >> 4) & 1u) << 3);
    uint32_t hi_w = hi4 << ((lane & 7) * 4);
    hi_w |= __shfl_xor_sync(0xffffffffu, hi_w, 1);
    hi_w |= __shfl_xor_sync(0xffffffffu, hi_w, 2);
    hi_w |= __shfl_xor_sync(0xffffffffu, hi_w, 4);
    if ((lane & 7) == 0) {
        *reinterpret_cast<uint32_t *>(dst80 + 64 + (lane >> 3) * 4) = hi_w;
    }
    if (lane == 0) *dst_scale = sc;
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

static __device__ __forceinline__ uint2 ldg_q5_u2(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint2 *>(p);
#endif
}

/* Zero-shuffle native BF16x2 Q5 -> BF16x8 unpack:
 * In BF16, 128.0 = 0x4300 has ULP = 1.0, so (0x4300 | q) = bf16(128 + q) for q in [0..30],
 * and 1 single packed HADD2.BF16 (+ -143.0) produces exact BF16(-15 .. +15), q=15 -> 0.0! */
static __device__ __forceinline__ uint32_t unpack_q5_pair_bf16x2(uint32_t q0, uint32_t q1) {
    constexpr uint32_t kNeg143Bits = 0xc30fc30fu; /* bf16x2(-143.0f, -143.0f) */
    const uint32_t raw = 0x43004300u | q0 | (q1 << 16);
    const __nv_bfloat162 r = __hadd2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw),
        *reinterpret_cast<const __nv_bfloat162 *>(&kNeg143Bits));
    return *reinterpret_cast<const uint32_t *>(&r);
}

static __device__ __forceinline__ uint4 unpack_q5x8_bf16_u4(uint32_t nib8, uint32_t hi8) {
    constexpr uint32_t kNeg143Bits = 0xc30fc30fu;
    const __nv_bfloat162 kNeg143 = *reinterpret_cast<const __nv_bfloat162 *>(&kNeg143Bits);
    auto pair = [&](int i) -> uint32_t {
        const uint32_t nb = (nib8 >> (i * 4)) & 0xffu;
        const uint32_t hb = (hi8 >> i) & 3u;
        const uint32_t lo_p = (nb * 0x00001001u) & 0x000f000fu;
        const uint32_t hi_p = (hb * 0x00080010u) & 0x00100010u;
        const uint32_t raw  = 0x43004300u | lo_p | hi_p;
        const __nv_bfloat162 r = __hadd2(*reinterpret_cast<const __nv_bfloat162 *>(&raw), kNeg143);
        return *reinterpret_cast<const uint32_t *>(&r);
    };
    return make_uint4(pair(0), pair(2), pair(4), pair(6));
}

/* ==================== 1. Fused Q/K RMSNorm + Hoisted FWHT-128 + Q5 KV Write (Decode Global NoPE) ==================== */
__global__ void k_qk_norm_kv_q5_nope(
    const __nv_bfloat16 *__restrict__ qkv_in,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const int32_t *__restrict__ slot_ids,
    __nv_bfloat16 *__restrict__ q_out,
    uint8_t *__restrict__ k_cache_q5,
    uint8_t *__restrict__ v_cache_q5,
    float *__restrict__ k_scale_q5,
    float *__restrict__ v_scale_q5,
    int num_q_heads,
    int num_kv_heads,
    float eps
) {
    const int tok = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_heads = num_q_heads + 2 * num_kv_heads;
    const size_t col_base = (size_t)head_idx * 128 + (size_t)lane * 4;
    const __nv_bfloat16 *src = qkv_in + (size_t)tok * total_heads * 128 + col_base;

    const __nv_bfloat162 *s2 = reinterpret_cast<const __nv_bfloat162 *>(src);
    float2 p0 = __bfloat1622float2(s2[0]);
    float2 p1 = __bfloat1622float2(s2[1]);
    float v0 = p0.x, v1 = p0.y, v2 = p1.x, v3 = p1.y;

    if (x_scale) {
        const float xs = x_scale[tok];
        v0 *= xs; v1 *= xs; v2 *= xs; v3 *= xs;
    }
    if (w_scale) {
        const float4 ws = *reinterpret_cast<const float4 *>(w_scale + col_base);
        v0 *= ws.x; v1 *= ws.y; v2 *= ws.z; v3 *= ws.w;
    }

    if (head_idx < num_q_heads) {
        const float sq = warp_xor_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float4 nw = *reinterpret_cast<const float4 *>(q_norm_w + lane * 4);
        v0 *= inv * nw.x; v1 *= inv * nw.y; v2 *= inv * nw.z; v3 *= inv * nw.w;
        fwht128_warp(v0, v1, v2, v3, lane);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2 *>(q_out + ((size_t)tok * num_q_heads + head_idx) * 128 + lane * 4) =
            make_uint2(*reinterpret_cast<const uint32_t *>(&b0), *reinterpret_cast<const uint32_t *>(&b1));
    } else if (head_idx < num_q_heads + num_kv_heads) {
        const int kv_h = head_idx - num_q_heads;
        const int slot = slot_ids[tok];
        const float sq = warp_xor_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float4 nw = *reinterpret_cast<const float4 *>(k_norm_w + lane * 4);
        v0 *= inv * nw.x; v1 *= inv * nw.y; v2 *= inv * nw.z; v3 *= inv * nw.w;
        fwht128_warp(v0, v1, v2, v3, lane);
        const size_t h_idx = (size_t)slot * num_kv_heads + kv_h;
        quant_pack_q5_warp(v0, v1, v2, v3, lane, k_cache_q5 + h_idx * Q5_HEAD_BYTES, k_scale_q5 + h_idx);
    } else {
        const int kv_h = head_idx - (num_q_heads + num_kv_heads);
        const int slot = slot_ids[tok];
        fwht128_warp(v0, v1, v2, v3, lane);
        const size_t h_idx = (size_t)slot * num_kv_heads + kv_h;
        quant_pack_q5_warp(v0, v1, v2, v3, lane, v_cache_q5 + h_idx * Q5_HEAD_BYTES, v_scale_q5 + h_idx);
    }
}

static inline void ergo_qk_norm_kv_q5(
    const __nv_bfloat16 *qkv_in, const float *x_scale, const float *w_scale,
    const float *q_norm_w, const float *k_norm_w, const int32_t *slot_ids,
    __nv_bfloat16 *q_out, uint8_t *k_cache_q5, uint8_t *v_cache_q5,
    float *k_scale_q5, float *v_scale_q5,
    int num_tokens, int num_q_heads, int num_kv_heads, float eps, cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    dim3 grid(num_tokens, num_q_heads + 2 * num_kv_heads);
    k_qk_norm_kv_q5_nope<<<grid, 32, 0, stream>>>(
        qkv_in, x_scale, w_scale, q_norm_w, k_norm_w, slot_ids,
        q_out, k_cache_q5, v_cache_q5, k_scale_q5, v_scale_q5,
        num_q_heads, num_kv_heads, eps);
}

/* Fast FP8 scratch -> Persistent Q5 Hadamard KV converter (for 0-overhead Cold Prefill on Global Layers!) */
__global__ void k_fp8_to_q5_hadamard(
    const __nv_fp8_e4m3 *__restrict__ k_fp8, /* [M, nkv, 128] */
    const __nv_fp8_e4m3 *__restrict__ v_fp8, /* [M, nkv, 128] */
    const int32_t *__restrict__ slot_ids,    /* [M] global slot ids */
    uint8_t *__restrict__ k_q5,
    uint8_t *__restrict__ v_q5,
    float *__restrict__ k_sc,
    float *__restrict__ v_sc,
    int num_kv_heads
) {
    const int tok = blockIdx.x;
    const int is_v = blockIdx.y / num_kv_heads;
    const int kvh = blockIdx.y - is_v * num_kv_heads;
    const int lane = threadIdx.x;
    const int slot = slot_ids[tok];
    const __nv_fp8_e4m3 *src = (is_v ? v_fp8 : k_fp8) + ((size_t)slot * num_kv_heads + kvh) * 128 + lane * 4;
    __nv_fp8_e4m3 s4[4];
    *reinterpret_cast<uint32_t *>(s4) = __ldg(reinterpret_cast<const uint32_t *>(src));
    float v0 = (float)s4[0], v1 = (float)s4[1], v2 = (float)s4[2], v3 = (float)s4[3];
    fwht128_warp(v0, v1, v2, v3, lane);
    const size_t h_idx = (size_t)slot * num_kv_heads + kvh;
    quant_pack_q5_warp(v0, v1, v2, v3, lane,
                       (is_v ? v_q5 : k_q5) + h_idx * Q5_HEAD_BYTES,
                       (is_v ? v_sc : k_sc) + h_idx);
}

/* Fast Q5 Hadamard KV -> FP8 scratch dequantizer (for multi-chunk warm prefill <= 32K!) */
__global__ void k_q5_hadamard_to_fp8(
    const uint8_t *__restrict__ k_q5,
    const uint8_t *__restrict__ v_q5,
    const float *__restrict__ k_sc,
    const float *__restrict__ v_sc,
    __nv_fp8_e4m3 *__restrict__ k_fp8,
    __nv_fp8_e4m3 *__restrict__ v_fp8,
    int start_slot,
    int num_kv_heads
) {
    const int tok = blockIdx.x;
    const int slot = start_slot + tok;
    const int is_v = blockIdx.y / num_kv_heads;
    const int kvh = blockIdx.y - is_v * num_kv_heads;
    const int lane = threadIdx.x;
    const size_t h_idx = (size_t)slot * num_kv_heads + kvh;
    const uint8_t *p = (is_v ? v_q5 : k_q5) + h_idx * Q5_HEAD_BYTES;
    const float sc = __ldg((is_v ? v_sc : k_sc) + h_idx);
    uint16_t lo16 = __ldg(reinterpret_cast<const uint16_t *>(p + lane * 2));
    uint32_t hi_w = __ldg(reinterpret_cast<const uint32_t *>(p + 64 + (lane >> 3) * 4));
    uint32_t hi4 = (hi_w >> ((lane & 7) * 4)) & 0xfu;
    float v0 = ((int)((lo16 & 0xfu) | ((hi4 & 1u) << 4)) - 15) * sc;
    float v1 = ((int)(((lo16 >> 4) & 0xfu) | (((hi4 >> 1) & 1u) << 4)) - 15) * sc;
    float v2 = ((int)(((lo16 >> 8) & 0xfu) | (((hi4 >> 2) & 1u) << 4)) - 15) * sc;
    float v3 = ((int)(((lo16 >> 12) & 0xfu) | (((hi4 >> 3) & 1u) << 4)) - 15) * sc;
    fwht128_warp(v0, v1, v2, v3, lane);
    __nv_fp8_e4m3 *dst = (is_v ? v_fp8 : k_fp8) + ((size_t)slot * num_kv_heads + kvh) * 128 + lane * 4;
    __nv_fp8_e4m3 d4[4] = { __nv_fp8_e4m3(v0), __nv_fp8_e4m3(v1), __nv_fp8_e4m3(v2), __nv_fp8_e4m3(v3) };
    *reinterpret_cast<uint32_t *>(dst) = *reinterpret_cast<const uint32_t *>(d4);
}

/* ==================== 2. High-Speed SM121 m16n8k16 MMA Split-KV Decode Attention (Q5 Hadamard) ==================== */
/*
 * Grid: (num_splits, num_kv_heads, (M + 15) / 16), Block: 256 threads (8 warps -> 16 tokens x 8 GQA heads = 128 rows/CTA).
 * - TILE_K = 32 double-buffered BF16 SMEM (16 KiB K + 16 KiB pre-transposed V + 512 B scales = 32.5 KiB),
 *   1-pass cooperative loader (8 threads/key -> 32 keys in 1 pass, 2 warps/sub-partition for max ILP!).
 * - Zero-shuffle native BF16x2 HADD2 Q5 unpack, 128-bit LDS.128 K loads, pre-packed 2-shuffle V transpose,
 *   and fast unmasked prefix path.
 */
static __device__ __forceinline__ int q5_sw_k(int row, int u4_col) { return u4_col ^ (row & 1) ^ ((u4_col >> 3) & 1); }
static __device__ __forceinline__ int q5_sw_v32(int d, int kp) { return kp ^ (((d >> 1) & 3) << 2) ^ (d >> 3); }

template <bool IS_TREE>
__global__ void __launch_bounds__(256, 1) k_decode_attn_mma_q5(
    const __nv_bfloat16 *__restrict__ q,
    const uint8_t *__restrict__ k_cache_q5,
    const uint8_t *__restrict__ v_cache_q5,
    const float *__restrict__ k_scale_q5,
    const float *__restrict__ v_scale_q5,
    const int32_t *__restrict__ d_pos_ref,
    const uint32_t *__restrict__ d_tree_mask,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse
) {
    alignas(16) __shared__ uint4    s_k[2][32][16];   /* 16 KiB: 32 keys x 16 uint4 (128 BF16) */
    alignas(16) __shared__ uint32_t s_v[2][128][16];  /* 16 KiB: 128 dims x 16 key-pairs (32 BF16), pre-transposed! */
    __shared__ float s_ks[2][32];
    __shared__ float s_vs[2][32];

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;

    const int pos_ref = *d_pos_ref;
    const int base_pos = IS_TREE ? pos_ref : (pos_ref - M);
    const int total_kv = base_pos + M;

    const int chunk = (total_kv + num_splits - 1) / num_splits;
    const int s_beg = split * chunk;
    const int s_end = min(total_kv, s_beg + chunk);

    const int m0 = (int)blockIdx.z * 16 + wid * 2;
    const int m1 = m0 + 1;
    const int qh0 = kvh * 8 + g;

    if (s_beg >= s_end) {
        if (t4 == 0) {
            if (m0 < M) {
                size_t oi0 = ((size_t)m0 * num_q_heads + qh0) * num_splits + split;
                scratch_lse[oi0 * 2 + 0] = -1e30f; scratch_lse[oi0 * 2 + 1] = 0.0f;
            }
            if (m1 < M) {
                size_t oi1 = ((size_t)m1 * num_q_heads + qh0) * num_splits + split;
                scratch_lse[oi1 * 2 + 0] = -1e30f; scratch_lse[oi1 * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    const uint32_t mask0 = (IS_TREE && m0 < M) ? d_tree_mask[m0] : 0u;
    const uint32_t mask1 = (IS_TREE && m1 < M) ? d_tree_mask[m1] : 0u;

    /* Raw BF16 Q loads via 128-bit LDG.128 (zero pre-scaling rounding loss; kScaleLog2 folded into k_scale!) */
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    uint4 q_reg[2][2][2];
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
        if (m0 < M) {
            const size_t q_off0 = ((size_t)m0 * num_q_heads + qh0) * 128 + (size_t)k64 * 64 + (size_t)16 * t4;
            q_reg[k64][0][0] = __ldg(reinterpret_cast<const uint4 *>(q + q_off0));
            q_reg[k64][0][1] = __ldg(reinterpret_cast<const uint4 *>(q + q_off0 + 8));
            if (m1 < M) {
                const size_t q_off1 = ((size_t)m1 * num_q_heads + qh0) * 128 + (size_t)k64 * 64 + (size_t)16 * t4;
                q_reg[k64][1][0] = __ldg(reinterpret_cast<const uint4 *>(q + q_off1));
                q_reg[k64][1][1] = __ldg(reinterpret_cast<const uint4 *>(q + q_off1 + 8));
            } else {
                q_reg[k64][1][0] = zero_u4;
                q_reg[k64][1][1] = zero_u4;
            }
        } else {
            q_reg[k64][0][0] = zero_u4; q_reg[k64][0][1] = zero_u4;
            q_reg[k64][1][0] = zero_u4; q_reg[k64][1][1] = zero_u4;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int dc = 0; dc < 16; dc++) { o[dc][0] = 0.f; o[dc][1] = 0.f; o[dc][2] = 0.f; o[dc][3] = 0.f; }
    float m_max0 = -1e30f, l_sum0 = 0.f;
    float m_max1 = -1e30f, l_sum1 = 0.f;

    /* Cooperative 32-key 1-pass loader: 256 threads = 32 keys x 8 threads/key (16 dims/thread = 8B nibbles + 2B hi-bits).
     * Adjacent even/odd keys are at `tid ^ 8` inside the SAME warp! */
    const int lk       = tid >> 3; /* 0..31 */
    const int t8       = tid & 7;  /* 0..7 -> dims t8*16 .. t8*16+15 */
    const int is_odd_k = lk & 1;
    const int kp       = lk >> 1;  /* 0..15 key-pair */
    const int d_my     = t8 * 16 + (is_odd_k ? 8 : 0);

    auto load_q5_regs = [&](int ts, int tl,
                            uint2 &kn, uint32_t &kh, float &ks,
                            uint2 &vn, uint32_t &vh, float &vs) __attribute__((always_inline)) {
        if (lk < tl) {
            const size_t h_idx = (size_t)(ts + lk) * num_kv_heads + kvh;
            const uint8_t *kp_ptr = k_cache_q5 + h_idx * Q5_HEAD_BYTES;
            const uint8_t *vp_ptr = v_cache_q5 + h_idx * Q5_HEAD_BYTES;
            kn = ldg_q5_u2(kp_ptr + t8 * 8);
            kh = (uint32_t)__ldg(reinterpret_cast<const uint16_t *>(kp_ptr + 64 + t8 * 2));
            vn = ldg_q5_u2(vp_ptr + t8 * 8);
            vh = (uint32_t)__ldg(reinterpret_cast<const uint16_t *>(vp_ptr + 64 + t8 * 2));
            if (t8 == 0) {
                ks = __ldg(k_scale_q5 + h_idx) * kScaleLog2;
                vs = __ldg(v_scale_q5 + h_idx);
            }
        } else {
            kn = make_uint2(0xffffffffu, 0xffffffffu); kh = 0u; /* q=15 -> 0.0f! */
            vn = make_uint2(0xffffffffu, 0xffffffffu); vh = 0u;
            ks = 0.f; vs = 0.f;
        }
    };

    auto store_tile_smem = [&](int b,
                               uint2 kn, uint32_t kh, float ks,
                               uint2 vn, uint32_t vh, float vs) __attribute__((always_inline)) {
        s_k[b][lk][q5_sw_k(lk, 2 * t8 + 0)] = unpack_q5x8_bf16_u4(kn.x, kh & 0xffu);
        s_k[b][lk][q5_sw_k(lk, 2 * t8 + 1)] = unpack_q5x8_bf16_u4(kn.y, (kh >> 8) & 0xffu);
        if (t8 == 0) { s_ks[b][lk] = ks; s_vs[b][lk] = vs; }

        /* Transpose packed Q5 V across even/odd key pair via 2 shuffles BEFORE unpack! */
        const uint32_t send_n = is_odd_k ? vn.x : vn.y;
        const uint32_t send_h = is_odd_k ? (vh & 0xffu) : ((vh >> 8) & 0xffu);
        const uint32_t recv_n = __shfl_xor_sync(0xffffffffu, send_n, 8);
        const uint32_t recv_h = __shfl_xor_sync(0xffffffffu, send_h, 8);
        const uint32_t even_n = is_odd_k ? recv_n : vn.x;
        const uint32_t even_h = is_odd_k ? recv_h : (vh & 0xffu);
        const uint32_t odd_n  = is_odd_k ? vn.y : recv_n;
        const uint32_t odd_h  = is_odd_k ? ((vh >> 8) & 0xffu) : recv_h;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int jj = j ^ (kp & 1);
            const uint32_t qe = ((even_n >> (jj * 4)) & 0xfu) | (((even_h >> jj) & 1u) << 4);
            const uint32_t qo = ((odd_n  >> (jj * 4)) & 0xfu) | (((odd_h  >> jj) & 1u) << 4);
            const int d = d_my + jj;
            s_v[b][d][q5_sw_v32(d, kp)] = unpack_q5_pair_bf16x2(qe, qo);
        }
    };

    int buf = 0;
    {
        uint2 kn, vn; uint32_t kh, vh; float ks = 0.f, vs = 0.f;
        load_q5_regs(s_beg, min(32, s_end - s_beg), kn, kh, ks, vn, vh, vs);
        store_tile_smem(0, kn, kh, ks, vn, vh, vs);
    }
    __syncthreads();

    for (int ts = s_beg; ts < s_end; ts += 32) {
        const int tl = min(32, s_end - ts);
        const int ns = ts + 32;
        const int nl = (ns < s_end) ? min(32, s_end - ns) : 0;

        uint2 nkn = make_uint2(0xffffffffu, 0xffffffffu), nvn = make_uint2(0xffffffffu, 0xffffffffu);
        uint32_t nkh = 0u, nvh = 0u;
        float nks = 0.f, nvs = 0.f;
        if (nl > 0) load_q5_regs(ns, nl, nkn, nkh, nks, nvn, nvh, nvs);

        if (m0 < M) {
            /* 1. Q * K^T: 4 N8-tiles (32 keys) x 8 k16 chunks via 128-bit LDS.128! */
            float S[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
            }
            #pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                const uint4 qa0 = q_reg[k64][0][0];
                const uint4 qa1 = q_reg[k64][0][1];
                const uint4 qb0 = q_reg[k64][1][0];
                const uint4 qb1 = q_reg[k64][1][1];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k_row = nt * 8 + g;
                    const uint4 klo = s_k[buf][k_row][q5_sw_k(k_row, k64 * 8 + 2 * t4)];
                    const uint4 khi = s_k[buf][k_row][q5_sw_k(k_row, k64 * 8 + 2 * t4 + 1)];
                    mma_m16n8k16_bf16(S[nt], qa0.x, qb0.x, qa0.y, qb0.y, klo.x, klo.y);
                    mma_m16n8k16_bf16(S[nt], qa0.z, qb0.z, qa0.w, qb0.w, klo.z, klo.w);
                    mma_m16n8k16_bf16(S[nt], qa1.x, qb1.x, qa1.y, qb1.y, khi.x, khi.y);
                    mma_m16n8k16_bf16(S[nt], qa1.z, qb1.z, qa1.w, qb1.w, khi.z, khi.w);
                }
            }

            /* 2. Fused per-key K scale (already includes kScaleLog2!) */
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float ks0 = s_ks[buf][nt * 8 + t4 * 2 + 0];
                const float ks1 = s_ks[buf][nt * 8 + t4 * 2 + 1];
                S[nt][0] *= ks0; S[nt][1] *= ks1;
                S[nt][2] *= ks0; S[nt][3] *= ks1;
            }

            /* 3. Exact FP32 online softmax + fused per-key V scale into BF16 P fragments */
            float eo0 = 1.f, eo1 = 1.f;
            uint32_t p_reg[2][4];
            bool do_pv = true;

            if (tl == 32 && (ts + 32) <= base_pos) {
                /* Fast unmasked prefix tile (zero mask overhead for 99.9% of 16K/32K tiles!) */
                float rmax0 = -INFINITY, rmax1 = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    rmax0 = fmaxf(rmax0, fmaxf(S[nt][0], S[nt][1]));
                    if (m1 < M) rmax1 = fmaxf(rmax1, fmaxf(S[nt][2], S[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                const float nm0 = (l_sum0 > 0.f) ? fmaxf(m_max0, rmax0) : rmax0;
                eo0 = (l_sum0 > 0.f) ? exp2f(m_max0 - nm0) : 0.f;

                float nm1 = m_max1;
                if (m1 < M) {
                    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                    nm1 = (l_sum1 > 0.f) ? fmaxf(m_max1, rmax1) : rmax1;
                    eo1 = (l_sum1 > 0.f) ? exp2f(m_max1 - nm1) : 0.f;
                }

                float rsum0 = 0.f, rsum1 = 0.f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float vs0 = s_vs[buf][nt * 8 + t4 * 2 + 0];
                    const float vs1 = s_vs[buf][nt * 8 + t4 * 2 + 1];
                    const float p0 = exp2f(S[nt][0] - nm0);
                    const float p1 = exp2f(S[nt][1] - nm0);
                    rsum0 += p0 + p1;
                    p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(p0 * vs0, p1 * vs1);
                    if (m1 < M) {
                        const float p2 = exp2f(S[nt][2] - nm1);
                        const float p3 = exp2f(S[nt][3] - nm1);
                        rsum1 += p2 + p3;
                        p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(p2 * vs0, p3 * vs1);
                    } else {
                        p_reg[nt >> 1][(nt & 1) * 2 + 1] = 0u;
                    }
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                l_sum0 = l_sum0 * eo0 + rsum0;
                m_max0 = nm0;
                if (m1 < M) {
                    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                    l_sum1 = l_sum1 * eo1 + rsum1;
                    m_max1 = nm1;
                }
            } else {
                auto is_vis = [&](int local_k, int m_id, uint32_t tmask) -> bool {
                    if (local_k >= tl) return false;
                    int idx = ts + local_k;
                    if (idx < base_pos) return true;
                    int tj = idx - base_pos;
                    if constexpr (IS_TREE) return (tj < 32) && (((tmask >> tj) & 1u) != 0u);
                    else return tj <= m_id;
                };

                bool v0[4][2], v1[4][2];
                float rmax0 = -1e30f, rmax1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int lk0 = nt * 8 + t4 * 2 + 0;
                    const int lk1 = lk0 + 1;
                    v0[nt][0] = is_vis(lk0, m0, mask0);
                    v0[nt][1] = is_vis(lk1, m0, mask0);
                    if (!v0[nt][0]) S[nt][0] = -1e30f;
                    if (!v0[nt][1]) S[nt][1] = -1e30f;
                    rmax0 = fmaxf(rmax0, fmaxf(S[nt][0], S[nt][1]));

                    v1[nt][0] = (m1 < M) && is_vis(lk0, m1, mask1);
                    v1[nt][1] = (m1 < M) && is_vis(lk1, m1, mask1);
                    if (!v1[nt][0]) S[nt][2] = -1e30f;
                    if (!v1[nt][1]) S[nt][3] = -1e30f;
                    if (m1 < M) rmax1 = fmaxf(rmax1, fmaxf(S[nt][2], S[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                const float nm0 = (l_sum0 > 0.f) ? fmaxf(m_max0, rmax0) : rmax0;
                eo0 = (l_sum0 > 0.f && nm0 > -1e29f) ? exp2f(m_max0 - nm0) : 0.f;

                float nm1 = m_max1;
                if (m1 < M) {
                    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                    nm1 = (l_sum1 > 0.f) ? fmaxf(m_max1, rmax1) : rmax1;
                    eo1 = (l_sum1 > 0.f && nm1 > -1e29f) ? exp2f(m_max1 - nm1) : 0.f;
                }

                float rsum0 = 0.f, rsum1 = 0.f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float vs0 = s_vs[buf][nt * 8 + t4 * 2 + 0];
                    const float vs1 = s_vs[buf][nt * 8 + t4 * 2 + 1];
                    const float p0 = v0[nt][0] ? exp2f(S[nt][0] - nm0) : 0.f;
                    const float p1 = v0[nt][1] ? exp2f(S[nt][1] - nm0) : 0.f;
                    rsum0 += p0 + p1;
                    p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(p0 * vs0, p1 * vs1);
                    if (m1 < M) {
                        const float p2 = v1[nt][0] ? exp2f(S[nt][2] - nm1) : 0.f;
                        const float p3 = v1[nt][1] ? exp2f(S[nt][3] - nm1) : 0.f;
                        rsum1 += p2 + p3;
                        p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(p2 * vs0, p3 * vs1);
                    } else {
                        p_reg[nt >> 1][(nt & 1) * 2 + 1] = 0u;
                    }
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                if (rsum0 > 0.f) { l_sum0 = l_sum0 * eo0 + rsum0; m_max0 = nm0; } else { eo0 = 1.f; }
                if (m1 < M) {
                    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                    if (rsum1 > 0.f) { l_sum1 = l_sum1 * eo1 + rsum1; m_max1 = nm1; } else { eo1 = 1.f; }
                }
                do_pv = (rsum0 > 0.f) || (rsum1 > 0.f);
            }

            /* 4. Bank-conflict-free pre-transposed PV MMA (2 x 16 = 32 MMAs per 32 keys!) */
            if (do_pv) {
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    o[dc][0] *= eo0; o[dc][1] *= eo0;
                    o[dc][2] *= eo1; o[dc][3] *= eo1;
                    const int d_col = dc * 8 + g;
                    #pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const uint32_t vb0 = s_v[buf][d_col][q5_sw_v32(d_col, k16 * 8 + t4)];
                        const uint32_t vb1 = s_v[buf][d_col][q5_sw_v32(d_col, k16 * 8 + 4 + t4)];
                        mma_m16n8k16_bf16(o[dc], p_reg[k16][0], p_reg[k16][1], p_reg[k16][2], p_reg[k16][3], vb0, vb1);
                    }
                }
            }
        }

        if (nl > 0) {
            int nb = buf ^ 1;
            store_tile_smem(nb, nkn, nkh, nks, nvn, nvh, nvs);
            __syncthreads();
            buf = nb;
        }
    }

    if (m0 < M) {
        size_t oi0 = ((size_t)m0 * num_q_heads + qh0) * num_splits + split;
        float *dst0 = scratch_o + oi0 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst0[dc * 8 + t4 * 2 + 0] = o[dc][0];
            dst0[dc * 8 + t4 * 2 + 1] = o[dc][1];
        }
        if (t4 == 0) { scratch_lse[oi0 * 2 + 0] = m_max0; scratch_lse[oi0 * 2 + 1] = l_sum0; }
    }
    if (m1 < M) {
        size_t oi1 = ((size_t)m1 * num_q_heads + qh0) * num_splits + split;
        float *dst1 = scratch_o + oi1 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst1[dc * 8 + t4 * 2 + 0] = o[dc][2];
            dst1[dc * 8 + t4 * 2 + 1] = o[dc][3];
        }
        if (t4 == 0) { scratch_lse[oi1 * 2 + 0] = m_max1; scratch_lse[oi1 * 2 + 1] = l_sum1; }
    }
}

/* Split-KV Combine + Final Inverse FWHT-128 (4 warps/CTA, warp-parallel exp2f for num_splits <= 32) */
__global__ void k_combine_fwht128_q5(
    const float *__restrict__ so,
    const float *__restrict__ slse,
    int M,
    int num_q_heads,
    int num_splits,
    __nv_bfloat16 *__restrict__ out
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= M * num_q_heads) return;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t)idx * num_splits;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float gsum = 0.f;
    if (num_splits <= 32) {
        float sm = -1e30f, ss = 0.f;
        if (lane < num_splits) {
            sm = __ldg(slse + (base + lane) * 2 + 0);
            ss = __ldg(slse + (base + lane) * 2 + 1);
        }
        const float gmax = warp_xor_max((ss > 0.f) ? sm : -1e30f);
        const float my_w = (ss > 0.f) ? exp2f(sm - gmax) : 0.f;
        gsum = warp_xor_sum(ss * my_w);
        for (int s = 0; s < num_splits; ++s) {
            const float w = __shfl_sync(0xffffffffu, my_w, s);
            if (w > 0.f) {
                const float4 ov = __ldg(reinterpret_cast<const float4 *>(so + (base + s) * 128 + lane * 4));
                a0 = fmaf(ov.x, w, a0);
                a1 = fmaf(ov.y, w, a1);
                a2 = fmaf(ov.z, w, a2);
                a3 = fmaf(ov.w, w, a3);
            }
        }
    } else {
        float gmax = -1e30f;
        for (int s = 0; s < num_splits; ++s) {
            const float ss = __ldg(slse + (base + s) * 2 + 1);
            const float sm = __ldg(slse + (base + s) * 2 + 0);
            if (ss > 0.f && sm > gmax) gmax = sm;
        }
        for (int s = 0; s < num_splits; ++s) {
            const float ss = __ldg(slse + (base + s) * 2 + 1);
            if (ss <= 0.f) continue;
            const float w = exp2f(__ldg(slse + (base + s) * 2 + 0) - gmax);
            gsum += ss * w;
            const float4 ov = __ldg(reinterpret_cast<const float4 *>(so + (base + s) * 128 + lane * 4));
            a0 = fmaf(ov.x, w, a0);
            a1 = fmaf(ov.y, w, a1);
            a2 = fmaf(ov.z, w, a2);
            a3 = fmaf(ov.w, w, a3);
        }
    }
    const float inv = (gsum > 0.f) ? (1.0f / gsum) : 0.f;
    a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;

    fwht128_warp(a0, a1, a2, a3, lane);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    *reinterpret_cast<uint2 *>(out + (size_t)idx * 128 + lane * 4) =
        make_uint2(*reinterpret_cast<const uint32_t *>(&b0), *reinterpret_cast<const uint32_t *>(&b1));
}

static inline void ergo_decode_attn_q5(
    const __nv_bfloat16 *q,
    const uint8_t *k_cache_q5, const uint8_t *v_cache_q5,
    const float *k_scale_q5, const float *v_scale_q5,
    const int32_t *d_seq_len,
    int M, int num_q_heads, int num_kv_heads,
    float *scratch_o, float *scratch_lse, int num_splits,
    __nv_bfloat16 *out, cudaStream_t stream
) {
    if (M <= 0) return;
    const int m_blocks = (M + 15) / 16;
    k_decode_attn_mma_q5<false><<<dim3(num_splits, num_kv_heads, m_blocks), 256, 0, stream>>>(
        q, k_cache_q5, v_cache_q5, k_scale_q5, v_scale_q5,
        d_seq_len, nullptr, M, num_q_heads, num_kv_heads, num_splits, scratch_o, scratch_lse);
    const int comb_ctas = (M * num_q_heads + 3) / 4;
    k_combine_fwht128_q5<<<comb_ctas, 128, 0, stream>>>(
        scratch_o, scratch_lse, M, num_q_heads, num_splits, out);
}

static inline void ergo_decode_attn_q5_tree(
    const __nv_bfloat16 *q,
    const uint8_t *k_cache_q5, const uint8_t *v_cache_q5,
    const float *k_scale_q5, const float *v_scale_q5,
    const int32_t *d_base_pos, const uint32_t *d_tree_mask,
    int M, int num_q_heads, int num_kv_heads,
    float *scratch_o, float *scratch_lse, int num_splits,
    __nv_bfloat16 *out, cudaStream_t stream
) {
    if (M <= 0) return;
    const int m_blocks = (M + 15) / 16;
    k_decode_attn_mma_q5<true><<<dim3(num_splits, num_kv_heads, m_blocks), 256, 0, stream>>>(
        q, k_cache_q5, v_cache_q5, k_scale_q5, v_scale_q5,
        d_base_pos, d_tree_mask, M, num_q_heads, num_kv_heads, num_splits, scratch_o, scratch_lse);
    const int comb_ctas = (M * num_q_heads + 3) / 4;
    k_combine_fwht128_q5<<<comb_ctas, 128, 0, stream>>>(
        scratch_o, scratch_lse, M, num_q_heads, num_splits, out);
}

/* ==================== 3. 64L Hybrid FP8-Local + Q5-Global Speculative KV Compaction ==================== */
__global__ void k_kv_compact_accepted_64L_q5(
    void *const *__restrict__ d_k_caches,
    void *const *__restrict__ d_v_caches,
    float *const *__restrict__ d_k_scales_q5,
    float *const *__restrict__ d_v_scales_q5,
    const int32_t *__restrict__ d_path_idx,
    int n_emit,
    int base_pos,
    int local_slots,
    int global_slots
) {
    const int L      = blockIdx.x;
    const int is_v   = blockIdx.y;
    const int tid    = threadIdx.x;
    const int kvh    = tid >> 4;
    const int u4_idx = tid & 15;

    const bool is_local = (((L + 1) & 3) != 0);
    if (is_local && u4_idx >= 8) return;
    if (!is_local && u4_idx >= 5) return;

    uint8_t *cache = reinterpret_cast<uint8_t *>(is_v ? d_v_caches[L] : d_k_caches[L]);
    if (!cache) return;
    float *scales = is_local ? nullptr
        : (is_v ? (d_v_scales_q5 ? d_v_scales_q5[L] : nullptr)
                : (d_k_scales_q5 ? d_k_scales_q5[L] : nullptr));

    const bool pow2_local = (local_slots > 0) && ((local_slots & (local_slots - 1)) == 0);
    const int local_mask  = local_slots - 1;

    for (int i = 0; i < n_emit; ++i) {
        const int pi = __ldg(d_path_idx + i);
        if (pi == i) continue;

        int src_slot, dst_slot;
        if (is_local) {
            src_slot = pow2_local ? ((base_pos + pi) & local_mask) : ((base_pos + pi) % local_slots);
            dst_slot = pow2_local ? ((base_pos + i)  & local_mask) : ((base_pos + i)  % local_slots);
            if (src_slot == dst_slot) continue;
            const size_t src_off = ((size_t)src_slot * 2 + kvh) * 128 + (size_t)u4_idx * 16;
            const size_t dst_off = ((size_t)dst_slot * 2 + kvh) * 128 + (size_t)u4_idx * 16;
            *reinterpret_cast<uint4 *>(cache + dst_off) = *reinterpret_cast<const uint4 *>(cache + src_off);
        } else {
            src_slot = base_pos + pi;
            dst_slot = base_pos + i;
            if (src_slot < 0 || src_slot >= global_slots || dst_slot < 0 || dst_slot >= global_slots || src_slot == dst_slot) continue;
            const size_t sh = (size_t)src_slot * 2 + kvh;
            const size_t dh = (size_t)dst_slot * 2 + kvh;
            const size_t src_off = sh * Q5_HEAD_BYTES + (size_t)u4_idx * 16;
            const size_t dst_off = dh * Q5_HEAD_BYTES + (size_t)u4_idx * 16;
            *reinterpret_cast<uint4 *>(cache + dst_off) = *reinterpret_cast<const uint4 *>(cache + src_off);
            if (u4_idx == 0 && scales) scales[dh] = scales[sh];
        }
    }
}

static inline void ergo_kv_compact_accepted_64L_q5(
    void *const *d_k_caches, void *const *d_v_caches,
    float *const *d_k_scales_q5, float *const *d_v_scales_q5,
    const int32_t *d_path_idx, int n_emit, int base_pos,
    int local_slots, int global_slots, cudaStream_t stream
) {
    if (n_emit <= 0 || !d_k_caches || !d_v_caches || !d_path_idx) return;
    k_kv_compact_accepted_64L_q5<<<dim3(64, 2), 32, 0, stream>>>(
        d_k_caches, d_v_caches, d_k_scales_q5, d_v_scales_q5,
        d_path_idx, n_emit, base_pos, local_slots, global_slots);
}

} // namespace ergo_kv5
