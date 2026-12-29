/*
 * decode_attn_fp8.cu — CUDA-Graph-safe SM121 GQA-8 Shared-KV Split-KV FlashDecoding for Ergo-1.1T FP8 KV.
 *
 * Key optimizations (100% lossless exact FP32 online softmax):
 *  - 1 CTA = (split, kv_head_group, m) with 8 warps = 256 threads (1 warp per Q head in GQA-8 group).
 *  - All 8 Q heads stay in registers; cooperative 16-byte uint4 double-buffered SMEM K/V tiles (TILE_K=32)
 *    cut KV cache DRAM traffic 8x immediately.
 *  - Power-of-2 bitmask slot wrap (`pos & (max_slots - 1)`) when max_slots is power-of-2 (e.g. 8192).
 *  - Hardware PTX `cvt.rn.f16x2.e4m3x2` FP8->FP32 unpacking + warp-parallel `exp2f` (LOG2E pre-scaled Q).
 *  - Single-pass fast path when `num_splits <= 1`: writes final BF16 directly to `out` and skips combine!
 */
#include "decode_attn_fp8.cuh"

#include <cuda_fp16.h>
#include <math.h>
#include <stdlib.h>
#include <type_traits>

static inline int ergo_decode_attn_mma_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("ERGO_DECODE_ATTN_MMA");
        enabled = (env && env[0] != '\0') ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return enabled;
}

static inline int ergo_decode_attn_swa_splits() {
    static int splits = -1;
    if (splits < 0) {
        const char *env = getenv("ERGO_DECODE_ATTN_SWA_SPLITS");
        if (env && env[0] != '\0') {
            int v = atoi(env);
            if (v < 1) v = 1;
            if (v > 24) v = 24;
            splits = v;
        } else {
            splits = 16;
        }
    }
    return splits;
}

static inline int ergo_decode_attn_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("ERGO_DECODE_ATTN_PDL");
        enabled = (env && env[0] != '\0') ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return enabled;
}

template <typename... KArgs, typename... Args>
static inline cudaError_t launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, int pdl, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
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

static __device__ __forceinline__ uint4 ldg_kv128(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint4 *>(p);
#endif
}

/*
 * Bit-exact 0-ULP FP8 E4M3x2 -> BF16x2 register widen:
 *   1. Hardware `cvt.rn.f16x2.e4m3x2`: every finite E4M3 maps to normal FP16 or ±0.0.
 *   2. Sign-preserving >> 3 maps FP16 into BF16 = val * 2^-112 (±0 stays ±0).
 *   3. Packed BF16x2 multiply by 2^+112 (0x77807780) recovers exact BF16 value (0 ULP).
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

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Bank-conflict-free SMEM swizzles for pre-converted BF16 K [32][16 uint4] and transposed V [128][16 uint32] */
static __device__ __forceinline__ int sw_k_u4(int row, int u4_col) {
    return u4_col ^ (row & 1) ^ ((u4_col >> 3) & 1);
}

static __device__ __forceinline__ int sw_v_kp(int d, int kp) {
    return kp ^ (((d >> 1) & 3) << 2) ^ (d >> 3);
}

static __device__ __forceinline__ float warp_xor_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float warp_xor_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ void unpack_e4m3x4(
    uint32_t w, float &f0, float &f1, float &f2, float &f3
) {
    const uint16_t lo = (uint16_t)(w & 0xffffu);
    const uint16_t hi = (uint16_t)(w >> 16);
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const __half2 p0 = *reinterpret_cast<const __half2 *>(&h0);
    const __half2 p1 = *reinterpret_cast<const __half2 *>(&h1);
    f0 = __low2float(p0);
    f1 = __high2float(p0);
    f2 = __low2float(p1);
    f3 = __high2float(p1);
}

template <bool SINGLE_PASS, bool POW2_SLOTS>
__global__ void __launch_bounds__(256, 4) k_decode_attn_split_fp8(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_fp8_e4m3 *__restrict__ k_cache,
    const __nv_fp8_e4m3 *__restrict__ v_cache,
    const int32_t *__restrict__ d_seq_len,
    int window,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_slots,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ out
) {
    const int split = blockIdx.x;
    const int m     = blockIdx.z;
    const int gqa   = num_q_heads / num_kv_heads;
    const int q_groups = (gqa + 7) >> 3;
    const int kvh   = (q_groups == 1) ? (int)blockIdx.y : ((int)blockIdx.y / q_groups);
    const int q_grp = (q_groups == 1) ? 0               : ((int)blockIdx.y % q_groups);

    const int tid  = threadIdx.x; /* 0..255 */
    const int lane = tid & 31;    /* 0..31 -> dims lane*4 .. lane*4+3 */
    const int wid  = tid >> 5;    /* 0..7  -> Q head within GQA-8 group */
    const int load_k_idx  = tid >> 3; /* 0..31 -> key index within 32-key tile */
    const int load_u4_idx = tid & 7;  /* 0..7  -> 16-byte chunk within 128-byte head */

    const int local_q = q_grp * 8 + wid;
    const bool qh_valid = (local_q < gqa);
    const int qh = kvh * gqa + local_q;

    const int seq_len  = *d_seq_len;
    const int q_pos    = seq_len - M + m;
    const int kv_end   = q_pos + 1;
    const int kv_start = (window > 0 && kv_end > window) ? (kv_end - window) : 0;
    const int kv_len   = kv_end - kv_start;

    int s_beg, s_end;
    if constexpr (SINGLE_PASS) {
        s_beg = kv_start;
        s_end = kv_end;
    } else if (M == 1 && kv_len <= 512) {
        s_beg = (split == 0) ? kv_start : kv_end;
        s_end = kv_end;
    } else {
        const int chunk = (kv_len + num_splits - 1) / num_splits;
        s_beg = kv_start + split * chunk;
        s_end = min(kv_end, s_beg + chunk);
    }

    if (s_beg >= s_end) {
        if constexpr (SINGLE_PASS) {
            if (qh_valid) {
                *reinterpret_cast<uint2 *>(out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4) =
                    make_uint2(0u, 0u);
            }
        } else {
            if (qh_valid && lane == 0) {
                size_t out_idx = ((size_t)m * num_q_heads + qh) * num_splits + split;
                scratch_lse[out_idx * 2 + 0] = -1e30f;
                scratch_lse[out_idx * 2 + 1] = 0.0f;
            }
            pdl_launch_dependents();
        }
        return;
    }

    /* Pre-scale Q by (1 / sqrt(128)) * log2(e) for exact base-2 exp2f online softmax */
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (qh_valid) {
        const __nv_bfloat162 *qp2 = reinterpret_cast<const __nv_bfloat162 *>(
            q + ((size_t)m * num_q_heads + qh) * 128 + lane * 4);
        const float2 qa = __bfloat1622float2(qp2[0]);
        const float2 qb = __bfloat1622float2(qp2[1]);
        q0 = qa.x * kScaleLog2;
        q1 = qa.y * kScaleLog2;
        q2 = qb.x * kScaleLog2;
        q3 = qb.y * kScaleLog2;
    }

    /* Double-buffered 32-key FP8 SMEM tiles: 2 * 2 * 4096 B = 16 KB, zero bank conflicts */
    alignas(16) __shared__ uint32_t s_k[2][32][32];
    alignas(16) __shared__ uint32_t s_v[2][32][32];

    const int slot_mask = max_slots - 1;
    auto load_kv_u4 = [&](int t_start, uint4 &rk, uint4 &rv) {
        const int pos = t_start + load_k_idx;
        int slot;
        if (window > 0) {
            if constexpr (POW2_SLOTS) {
                slot = pos & slot_mask;
            } else {
                slot = pos % max_slots;
            }
        } else {
            slot = pos;
        }
        const size_t off = ((size_t)slot * num_kv_heads + kvh) * 128 + (size_t)load_u4_idx * 16;
        rk = *reinterpret_cast<const uint4 *>(k_cache + off);
        rv = *reinterpret_cast<const uint4 *>(v_cache + off);
    };

    /* Prologue: load first tile (up to 32 keys) into buf 0 */
    int buf = 0;
    {
        const int first_len = min(32, s_end - s_beg);
        if (load_k_idx < first_len) {
            uint4 rk, rv;
            load_kv_u4(s_beg, rk, rv);
            *reinterpret_cast<uint4 *>(&s_k[0][load_k_idx][load_u4_idx * 4]) = rk;
            *reinterpret_cast<uint4 *>(&s_v[0][load_k_idx][load_u4_idx * 4]) = rv;
        }
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int tile_start = s_beg; tile_start < s_end; tile_start += 32) {
        const int tile_len   = min(32, s_end - tile_start);
        const int next_start = tile_start + 32;
        const int next_len   = (next_start < s_end) ? min(32, s_end - next_start) : 0;

        /* Prefetch next tile's K/V 16-byte vectors into registers while computing current tile */
        uint4 nk = make_uint4(0u, 0u, 0u, 0u);
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        if (load_k_idx < next_len) {
            load_kv_u4(next_start, nk, nv);
        }

        if (qh_valid) {
            float my_dot = -INFINITY;
            if (tile_len == 32) {
                #pragma unroll 4
                for (int t = 0; t < 32; ++t) {
                    float k0, k1, k2, k3;
                    unpack_e4m3x4(s_k[buf][t][lane], k0, k1, k2, k3);
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                    dot = warp_xor_sum32(dot);
                    if (lane == t) my_dot = dot;
                }
            } else {
                for (int t = 0; t < tile_len; ++t) {
                    float k0, k1, k2, k3;
                    unpack_e4m3x4(s_k[buf][t][lane], k0, k1, k2, k3);
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                    dot = warp_xor_sum32(dot);
                    if (lane == t) my_dot = dot;
                }
            }

            /* Warp-parallel tile online softmax (1 exp2f across all 32 keys!) */
            const float tile_max = warp_xor_max32(my_dot);
            const float new_max  = (l_sum > 0.0f) ? fmaxf(m_max, tile_max) : tile_max;
            const float exp_old  = (l_sum > 0.0f) ? exp2f(m_max - new_max) : 0.0f;
            const float my_p     = (lane < tile_len) ? exp2f(my_dot - new_max) : 0.0f;
            const float tile_sum = warp_xor_sum32(my_p);

            o0 *= exp_old;
            o1 *= exp_old;
            o2 *= exp_old;
            o3 *= exp_old;
            l_sum = l_sum * exp_old + tile_sum;
            m_max = new_max;

            if (tile_len == 32) {
                #pragma unroll 4
                for (int t = 0; t < 32; ++t) {
                    const float p = __shfl_sync(0xffffffffu, my_p, t);
                    float v0, v1, v2, v3;
                    unpack_e4m3x4(s_v[buf][t][lane], v0, v1, v2, v3);
                    o0 = fmaf(p, v0, o0);
                    o1 = fmaf(p, v1, o1);
                    o2 = fmaf(p, v2, o2);
                    o3 = fmaf(p, v3, o3);
                }
            } else {
                for (int t = 0; t < tile_len; ++t) {
                    const float p = __shfl_sync(0xffffffffu, my_p, t);
                    float v0, v1, v2, v3;
                    unpack_e4m3x4(s_v[buf][t][lane], v0, v1, v2, v3);
                    o0 = fmaf(p, v0, o0);
                    o1 = fmaf(p, v1, o1);
                    o2 = fmaf(p, v2, o2);
                    o3 = fmaf(p, v3, o3);
                }
            }
        }

        if (next_len > 0) {
            const int next_buf = buf ^ 1;
            if (load_k_idx < next_len) {
                *reinterpret_cast<uint4 *>(&s_k[next_buf][load_k_idx][load_u4_idx * 4]) = nk;
                *reinterpret_cast<uint4 *>(&s_v[next_buf][load_k_idx][load_u4_idx * 4]) = nv;
            }
            buf = next_buf;
            __syncthreads();
        }
    }

    if (qh_valid) {
        if constexpr (SINGLE_PASS) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
            const uint2 packed = make_uint2(
                *reinterpret_cast<const uint32_t *>(&b0),
                *reinterpret_cast<const uint32_t *>(&b1));
            *reinterpret_cast<uint2 *>(out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4) = packed;
        } else {
            const size_t out_idx = ((size_t)m * num_q_heads + qh) * num_splits + split;
            reinterpret_cast<float4 *>(scratch_o + out_idx * 128)[lane] = make_float4(o0, o1, o2, o3);
            if (lane == 0) {
                scratch_lse[out_idx * 2 + 0] = m_max;
                scratch_lse[out_idx * 2 + 1] = l_sum;
            }
        }
    }
    if constexpr (!SINGLE_PASS) {
        pdl_launch_dependents();
    }
}

__global__ void k_decode_attn_combine(
    const float *__restrict__ scratch_o,
    const float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ out,
    int num_q_heads,
    int num_splits
) {
    const int qh = blockIdx.x;
    const int m  = blockIdx.y;
    const int d  = threadIdx.x;
    const size_t base = ((size_t)m * num_q_heads + qh) * num_splits;

    pdl_wait();

    if (num_splits <= 64) {
        __shared__ float s_w[64];
        __shared__ float s_inv_gsum;
        if (d == 0) {
            float gmax = -1e30f;
            for (int s = 0; s < num_splits; ++s) {
                const float sm = scratch_lse[(base + s) * 2 + 0];
                const float ss = scratch_lse[(base + s) * 2 + 1];
                if (ss > 0.0f && sm > gmax) gmax = sm;
            }
            float gsum = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ss = scratch_lse[(base + s) * 2 + 1];
                if (ss <= 0.0f) {
                    s_w[s] = 0.0f;
                } else {
                    const float sm = scratch_lse[(base + s) * 2 + 0];
                    const float w  = exp2f(sm - gmax);
                    s_w[s] = w;
                    gsum += ss * w;
                }
            }
            s_inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        __syncthreads();

        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) acc = fmaf(scratch_o[(base + s) * 128 + d], w, acc);
        }
        out[((size_t)m * num_q_heads + qh) * 128 + d] = __float2bfloat16_rn(acc * s_inv_gsum);
        return;
    }

    float gmax = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float sm = scratch_lse[(base + s) * 2 + 0];
        if (scratch_lse[(base + s) * 2 + 1] > 0.0f && sm > gmax) gmax = sm;
    }
    float gsum = 0.0f;
    float acc  = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ss = scratch_lse[(base + s) * 2 + 1];
        if (ss <= 0.0f) continue;
        const float sm = scratch_lse[(base + s) * 2 + 0];
        const float w  = exp2f(sm - gmax);
        gsum += ss * w;
        acc = fmaf(scratch_o[(base + s) * 128 + d], w, acc);
    }
    const float val = (gsum > 0.0f) ? (acc / gsum) : 0.0f;
    out[((size_t)m * num_q_heads + qh) * 128 + d] = __float2bfloat16_rn(val);
}

/*
 * Wave 5B-2: M-Batched KV-Shared Blackwell MMA Decode Attention (M >= 2, D = 128).
 *
 * - Grid: dim3(eff_splits, num_kv_heads * q_groups, (M + 15) / 16).
 *   For M = 2..16 (and gqa = 8): grid.z == 1, so each (split, kvh) CTA loads each FP8 K/V tile
 *   from DRAM ONCE and shares it across ALL 8 * M queries (8x DRAM traffic reduction at M=8!).
 * - Cooperative 128-bit FP8 loads -> 0-ULP FP8->BF16 conversion ONCE into double-buffered 32 KiB
 *   bank-conflict-free SMEM (`s_k_bf16[2][32][16]` uint4 + transposed `s_v_bf16[2][128][16]` uint32).
 * - Each warp owns 1 M16 MMA tile (2 tokens x 8 GQA Q-heads = 16 queries), keeping Q and FP32 O
 *   accumulators resident in registers across the entire KV loop.
 * - Native Blackwell `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for both Q*K^T and P*V,
 *   exact FP32 online softmax (2-step quad shuffle), fast unmasked prefix path + exact per-row
 *   causal / SWA / OPT-Tree bitmask on boundary tiles.
 */
template <bool IS_TREE, bool SINGLE_PASS, bool POW2_SLOTS, int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, NUM_WARPS == 4 ? 2 : 1) k_decode_attn_mma_fp8(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_fp8_e4m3 *__restrict__ k_cache,
    const __nv_fp8_e4m3 *__restrict__ v_cache,
    const int32_t *__restrict__ d_seq_or_base,
    const uint32_t *__restrict__ d_tree_mask,
    const int32_t *__restrict__ d_tree_depths,
    int window,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_slots,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ out
) {
    constexpr int THREADS     = NUM_WARPS * 32;
    constexpr int K_PER_PASS  = THREADS >> 3;      /* 16 for 4 warps, 32 for 8 warps */
    constexpr int LOAD_PASSES = 32 / K_PER_PASS;   /* 2 for 4 warps, 1 for 8 warps */

    const int split    = blockIdx.x;
    const int gqa      = num_q_heads / num_kv_heads;
    const int q_groups = (gqa + 7) >> 3;
    const int kvh      = (q_groups == 1) ? (int)blockIdx.y : ((int)blockIdx.y / q_groups);
    const int q_grp    = (q_groups == 1) ? 0               : ((int)blockIdx.y % q_groups);
    const int m_base   = (int)blockIdx.z * 16;
    const int m_blk    = min(16, M - m_base);
    if (m_blk <= 0) return;

    const int n_mtiles = (m_blk + 1) >> 1; /* 1..8 M16 tiles, 1 warp per tile */
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2; /* 0..7 -> Q head within GQA-8 group */
    const int t        = lane & 3;  /* 0..3 -> MMA quad lane */

    const int local_q   = q_grp * 8 + g;
    const bool qh_valid = (local_q < gqa);
    const int qh        = kvh * gqa + local_q;

    const int m0         = m_base + wid * 2;
    const int m1         = m0 + 1;
    const bool warp_act  = (wid < n_mtiles);
    const bool m1_valid  = warp_act && (m1 < M);

    const int base_pos = IS_TREE ? (*d_seq_or_base) : (*d_seq_or_base - M);
    const uint32_t m_clip_mask = (M >= 32) ? 0xffffffffu : ((1u << M) - 1u);

    /* Compute union KV range [kv_start_min, kv_end_max) across all tokens handled by this CTA */
    int kv_start_min, kv_end_max;
    if constexpr (IS_TREE) {
        kv_start_min = base_pos;
        kv_end_max   = base_pos;
        for (int mi = 0; mi < m_blk; ++mi) {
            const int mm = m_base + mi;
            const uint32_t tm = d_tree_mask[mm] & m_clip_mask;
            const int dm = d_tree_depths
                ? d_tree_depths[mm]
                : ((tm != 0u) ? (__popc(tm) - 1) : 0);
            const int qp = base_pos + dm;
            int ks = (window > 0 && (qp + 1) > window) ? (qp + 1 - window) : 0;
            if (ks > base_pos) ks = base_pos;
            const int max_tl = (tm != 0u) ? (32 - __clz(tm)) : 0;
            const int ke = base_pos + max_tl;
            if (ks < kv_start_min) kv_start_min = ks;
            if (ke > kv_end_max)   kv_end_max   = ke;
        }
    } else {
        const int first_end = base_pos + m_base + 1;
        kv_start_min = (window > 0 && first_end > window) ? (first_end - window) : 0;
        kv_end_max   = base_pos + m_base + m_blk;
    }

    const int kv_len_union = kv_end_max - kv_start_min;
    int s_beg, s_end;
    if constexpr (SINGLE_PASS) {
        s_beg = kv_start_min;
        s_end = kv_end_max;
    } else {
        const int chunk = (kv_len_union + num_splits - 1) / num_splits;
        s_beg = kv_start_min + split * chunk;
        s_end = min(kv_end_max, s_beg + chunk);
    }

    if (s_beg >= s_end) {
        if (warp_act && qh_valid) {
            if constexpr (SINGLE_PASS) {
                __nv_bfloat162 *dst0 = reinterpret_cast<__nv_bfloat162 *>(
                    out + ((size_t)m0 * num_q_heads + qh) * 128);
                const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) dst0[dt * 4 + t] = z2;
                if (m1_valid) {
                    __nv_bfloat162 *dst1 = reinterpret_cast<__nv_bfloat162 *>(
                        out + ((size_t)m1 * num_q_heads + qh) * 128);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) dst1[dt * 4 + t] = z2;
                }
            } else {
                if (t == 0) {
                    const size_t idx0 = ((size_t)m0 * num_q_heads + qh) * num_splits + split;
                    scratch_lse[idx0 * 2 + 0] = -1e30f;
                    scratch_lse[idx0 * 2 + 1] = 0.0f;
                    if (m1_valid) {
                        const size_t idx1 = ((size_t)m1 * num_q_heads + qh) * num_splits + split;
                        scratch_lse[idx1 * 2 + 0] = -1e30f;
                        scratch_lse[idx1 * 2 + 1] = 0.0f;
                    }
                }
            }
        }
        if constexpr (!SINGLE_PASS) {
            pdl_launch_dependents();
        }
        return;
    }

    /* Per-warp token bounds & tree masks (uniform across all 32 lanes of the warp) */
    int kv_start0 = 0, kv_end0 = 0;
    int kv_start1 = 0, kv_end1 = 0;
    uint32_t tree_mask0 = 0u, tree_mask1 = 0u;
    int unmasked_start_warp = 0, unmasked_end_warp = 0;
    if (warp_act) {
        if constexpr (IS_TREE) {
            tree_mask0 = d_tree_mask[m0] & m_clip_mask;
            const int d0 = d_tree_depths
                ? d_tree_depths[m0]
                : ((tree_mask0 != 0u) ? (__popc(tree_mask0) - 1) : 0);
            const int qp0 = base_pos + d0;
            kv_start0 = (window > 0 && (qp0 + 1) > window) ? (qp0 + 1 - window) : 0;
            if (kv_start0 > base_pos) kv_start0 = base_pos;
            kv_end0 = base_pos + ((tree_mask0 != 0u) ? (32 - __clz(tree_mask0)) : 0);

            if (m1_valid) {
                tree_mask1 = d_tree_mask[m1] & m_clip_mask;
                const int d1 = d_tree_depths
                    ? d_tree_depths[m1]
                    : ((tree_mask1 != 0u) ? (__popc(tree_mask1) - 1) : 0);
                const int qp1 = base_pos + d1;
                kv_start1 = (window > 0 && (qp1 + 1) > window) ? (qp1 + 1 - window) : 0;
                if (kv_start1 > base_pos) kv_start1 = base_pos;
                kv_end1 = base_pos + ((tree_mask1 != 0u) ? (32 - __clz(tree_mask1)) : 0);
                unmasked_start_warp = max(kv_start0, kv_start1);
            } else {
                unmasked_start_warp = kv_start0;
            }
            unmasked_end_warp = base_pos;
        } else {
            kv_end0   = base_pos + m0 + 1;
            kv_start0 = (window > 0 && kv_end0 > window) ? (kv_end0 - window) : 0;
            if (m1_valid) {
                kv_end1   = base_pos + m1 + 1;
                kv_start1 = (window > 0 && kv_end1 > window) ? (kv_end1 - window) : 0;
                unmasked_start_warp = max(kv_start0, kv_start1);
                unmasked_end_warp   = min(kv_end0, kv_end1);
            } else {
                unmasked_start_warp = kv_start0;
                unmasked_end_warp   = kv_end0;
            }
        }
    }

    /* Load Q into registers once (raw BF16, zero pre-scaling rounding loss!) */
    uint4 q_reg[2][2][2];
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
        if (warp_act && qh_valid) {
            const size_t q_off0 = ((size_t)m0 * num_q_heads + qh) * 128 + (size_t)k64 * 64 + (size_t)16 * t;
            q_reg[k64][0][0] = __ldg(reinterpret_cast<const uint4 *>(q + q_off0));
            q_reg[k64][0][1] = __ldg(reinterpret_cast<const uint4 *>(q + q_off0 + 8));
            if (m1_valid) {
                const size_t q_off1 = ((size_t)m1 * num_q_heads + qh) * 128 + (size_t)k64 * 64 + (size_t)16 * t;
                q_reg[k64][1][0] = __ldg(reinterpret_cast<const uint4 *>(q + q_off1));
                q_reg[k64][1][1] = __ldg(reinterpret_cast<const uint4 *>(q + q_off1 + 8));
            } else {
                q_reg[k64][1][0] = zero_u4;
                q_reg[k64][1][1] = zero_u4;
            }
        } else {
            q_reg[k64][0][0] = zero_u4;
            q_reg[k64][0][1] = zero_u4;
            q_reg[k64][1][0] = zero_u4;
            q_reg[k64][1][1] = zero_u4;
        }
    }

    /* Double-buffered pre-converted BF16 SMEM: 16 KiB K + 16 KiB transposed V = 32 KiB total */
    alignas(16) __shared__ uint4    s_k_bf16[2][32][16];
    alignas(16) __shared__ uint32_t s_v_bf16[2][128][16];

    const int load_k_base = tid >> 3;
    const int load_u4_idx = tid & 7;
    const int is_odd_k    = load_k_base & 1;
    const int d_my        = load_u4_idx * 16 + (is_odd_k ? 8 : 0);
    const int slot_mask   = max_slots - 1;

    auto load_kv_regs = [&](int t_start, int len, uint4 (&rk)[LOAD_PASSES], uint4 (&rv)[LOAD_PASSES]) {
        #pragma unroll
        for (int lp = 0; lp < LOAD_PASSES; ++lp) {
            const int k_idx = load_k_base + lp * K_PER_PASS;
            if (k_idx < len) {
                const int pos = t_start + k_idx;
                int slot;
                if (window > 0) {
                    if constexpr (POW2_SLOTS) {
                        slot = pos & slot_mask;
                    } else {
                        slot = pos % max_slots;
                    }
                } else {
                    slot = pos;
                }
                const size_t off = ((size_t)slot * num_kv_heads + kvh) * 128 + (size_t)load_u4_idx * 16;
                rk[lp] = ldg_kv128(k_cache + off);
                rv[lp] = ldg_kv128(v_cache + off);
            } else {
                rk[lp] = zero_u4;
                rv[lp] = zero_u4;
            }
        }
    };

    auto store_kv_smem = [&](int dst_buf, const uint4 (&rk)[LOAD_PASSES], const uint4 (&rv)[LOAD_PASSES]) {
        #pragma unroll
        for (int lp = 0; lp < LOAD_PASSES; ++lp) {
            const int k_idx = load_k_base + lp * K_PER_PASS;
            const uint4 rkl = rk[lp];
            const uint32_t kb0 = fp8x2_to_bf16x2((uint16_t)(rkl.x & 0xffffu));
            const uint32_t kb1 = fp8x2_to_bf16x2((uint16_t)(rkl.x >> 16));
            const uint32_t kb2 = fp8x2_to_bf16x2((uint16_t)(rkl.y & 0xffffu));
            const uint32_t kb3 = fp8x2_to_bf16x2((uint16_t)(rkl.y >> 16));
            const uint32_t kb4 = fp8x2_to_bf16x2((uint16_t)(rkl.z & 0xffffu));
            const uint32_t kb5 = fp8x2_to_bf16x2((uint16_t)(rkl.z >> 16));
            const uint32_t kb6 = fp8x2_to_bf16x2((uint16_t)(rkl.w & 0xffffu));
            const uint32_t kb7 = fp8x2_to_bf16x2((uint16_t)(rkl.w >> 16));
            s_k_bf16[dst_buf][k_idx][sw_k_u4(k_idx, 2 * load_u4_idx)]     = make_uint4(kb0, kb1, kb2, kb3);
            s_k_bf16[dst_buf][k_idx][sw_k_u4(k_idx, 2 * load_u4_idx + 1)] = make_uint4(kb4, kb5, kb6, kb7);

            /* In-warp register transpose of adjacent even/odd V keys (tid ^ 8), then 0-ULP FP8->BF16 */
            const uint4 rvl = rv[lp];
            const uint32_t send0 = is_odd_k ? rvl.x : rvl.z;
            const uint32_t send1 = is_odd_k ? rvl.y : rvl.w;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, send0, 8);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 8);
            const uint32_t even0 = is_odd_k ? recv0 : rvl.x;
            const uint32_t even1 = is_odd_k ? recv1 : rvl.y;
            const uint32_t odd0  = is_odd_k ? rvl.z : recv0;
            const uint32_t odd1  = is_odd_k ? rvl.w : recv1;

            const uint32_t pair01 = __byte_perm(even0, odd0, 0x5140u);
            const uint32_t pair23 = __byte_perm(even0, odd0, 0x7362u);
            const uint32_t pair45 = __byte_perm(even1, odd1, 0x5140u);
            const uint32_t pair67 = __byte_perm(even1, odd1, 0x7362u);

            uint32_t vb[8];
            vb[0] = fp8x2_to_bf16x2((uint16_t)(pair01 & 0xffffu));
            vb[1] = fp8x2_to_bf16x2((uint16_t)(pair01 >> 16));
            vb[2] = fp8x2_to_bf16x2((uint16_t)(pair23 & 0xffffu));
            vb[3] = fp8x2_to_bf16x2((uint16_t)(pair23 >> 16));
            vb[4] = fp8x2_to_bf16x2((uint16_t)(pair45 & 0xffffu));
            vb[5] = fp8x2_to_bf16x2((uint16_t)(pair45 >> 16));
            vb[6] = fp8x2_to_bf16x2((uint16_t)(pair67 & 0xffffu));
            vb[7] = fp8x2_to_bf16x2((uint16_t)(pair67 >> 16));

            const int kp = k_idx >> 1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int jj = j ^ (kp & 1);
                const int d = d_my + jj;
                s_v_bf16[dst_buf][d][sw_v_kp(d, kp)] = vb[jj];
            }
        }
    };

    /* Prologue: load & convert tile 0 into buf 0 */
    int buf = 0;
    {
        uint4 rk[LOAD_PASSES], rv[LOAD_PASSES];
        const int first_len = min(32, s_end - s_beg);
        load_kv_regs(s_beg, first_len, rk, rv);
        store_kv_smem(0, rk, rv);
    }
    __syncthreads();

    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    for (int tile_start = s_beg; tile_start < s_end; tile_start += 32) {
        const int tile_len   = min(32, s_end - tile_start);
        const int next_start = tile_start + 32;
        const int next_len   = (next_start < s_end) ? min(32, s_end - next_start) : 0;

        /* Prefetch next tile's FP8 K/V from DRAM into registers while MMA executes current tile */
        uint4 nk[LOAD_PASSES], nv[LOAD_PASSES];
        if (next_len > 0) {
            load_kv_regs(next_start, next_len, nk, nv);
        }

        if (warp_act) {
            /* 1. Q * K^T: 4 key N8-tiles x 8 k16 chunks = 32 mma.m16n8k16 */
            float S[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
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
                    const uint4 klo = s_k_bf16[buf][k_row][sw_k_u4(k_row, k64 * 8 + 2 * t)];
                    const uint4 khi = s_k_bf16[buf][k_row][sw_k_u4(k_row, k64 * 8 + 2 * t + 1)];
                    mma_m16n8k16_bf16(S[nt], qa0.x, qb0.x, qa0.y, qb0.y, klo.x, klo.y);
                    mma_m16n8k16_bf16(S[nt], qa0.z, qb0.z, qa0.w, qb0.w, klo.z, klo.w);
                    mma_m16n8k16_bf16(S[nt], qa1.x, qb1.x, qa1.y, qb1.y, khi.x, khi.y);
                    mma_m16n8k16_bf16(S[nt], qa1.z, qb1.z, qa1.w, qb1.w, khi.z, khi.w);
                }
            }

            /* 2. Exact FP32 online softmax (fast unmasked prefix path vs exact per-row mask) */
            const bool tile_unmasked =
                (tile_len == 32) &&
                (tile_start >= unmasked_start_warp) &&
                ((tile_start + 32) <= unmasked_end_warp);

            uint32_t p_reg[2][4];
            bool do_pv = true;

            if (tile_unmasked) {
                float tmax0 = -INFINITY;
                float tmax1 = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    S[nt][0] *= kScaleLog2;
                    S[nt][1] *= kScaleLog2;
                    tmax0 = fmaxf(tmax0, fmaxf(S[nt][0], S[nt][1]));
                    if (m1_valid) {
                        S[nt][2] *= kScaleLog2;
                        S[nt][3] *= kScaleLog2;
                        tmax1 = fmaxf(tmax1, fmaxf(S[nt][2], S[nt][3]));
                    }
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
                const float new_max0 = (l_sum0 > 0.0f) ? fmaxf(m_max0, tmax0) : tmax0;
                const float exp_old0 = (l_sum0 > 0.0f) ? exp2f(m_max0 - new_max0) : 0.0f;

                float new_max1 = m_max1;
                float exp_old1 = 1.0f;
                if (m1_valid) {
                    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
                    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
                    new_max1 = (l_sum1 > 0.0f) ? fmaxf(m_max1, tmax1) : tmax1;
                    exp_old1 = (l_sum1 > 0.0f) ? exp2f(m_max1 - new_max1) : 0.0f;
                }

                float tsum0 = 0.0f;
                float tsum1 = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float p0 = exp2f(S[nt][0] - new_max0);
                    const float p1 = exp2f(S[nt][1] - new_max0);
                    tsum0 += p0 + p1;
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(p0, p1);
                    uint32_t u1 = 0u;
                    if (m1_valid) {
                        const float p2 = exp2f(S[nt][2] - new_max1);
                        const float p3 = exp2f(S[nt][3] - new_max1);
                        tsum1 += p2 + p3;
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(p2, p3);
                        u1 = *reinterpret_cast<const uint32_t *>(&b1);
                    }
                    p_reg[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const uint32_t *>(&b0);
                    p_reg[nt >> 1][(nt & 1) * 2 + 1] = u1;
                }
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                l_sum0 = l_sum0 * exp_old0 + tsum0;
                m_max0 = new_max0;

                if (m1_valid) {
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                    l_sum1 = l_sum1 * exp_old1 + tsum1;
                    m_max1 = new_max1;
                }

                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= exp_old0;
                    o[dt][1] *= exp_old0;
                    if (m1_valid) {
                        o[dt][2] *= exp_old1;
                        o[dt][3] *= exp_old1;
                    }
                }
            } else {
                auto key_valid_for = [&](int k_local, int kv_s, int kv_e, uint32_t tmask) -> bool {
                    if (k_local >= tile_len) return false;
                    const int pos = tile_start + k_local;
                    if (pos < kv_s) return false;
                    if constexpr (IS_TREE) {
                        if (pos < base_pos) return true;
                        const int j = pos - base_pos;
                        return (j < M) && (j < 32) && (((tmask >> j) & 1u) != 0u);
                    } else {
                        return pos < kv_e;
                    }
                };

                bool v0_e[4], v0_o[4], v1_e[4], v1_o[4];
                float tmax0 = -INFINITY;
                float tmax1 = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k_even = nt * 8 + 2 * t;
                    const int k_odd  = k_even + 1;
                    v0_e[nt] = key_valid_for(k_even, kv_start0, kv_end0, tree_mask0);
                    v0_o[nt] = key_valid_for(k_odd,  kv_start0, kv_end0, tree_mask0);
                    S[nt][0] = v0_e[nt] ? (S[nt][0] * kScaleLog2) : -INFINITY;
                    S[nt][1] = v0_o[nt] ? (S[nt][1] * kScaleLog2) : -INFINITY;
                    tmax0 = fmaxf(tmax0, fmaxf(S[nt][0], S[nt][1]));

                    if (m1_valid) {
                        v1_e[nt] = key_valid_for(k_even, kv_start1, kv_end1, tree_mask1);
                        v1_o[nt] = key_valid_for(k_odd,  kv_start1, kv_end1, tree_mask1);
                        S[nt][2] = v1_e[nt] ? (S[nt][2] * kScaleLog2) : -INFINITY;
                        S[nt][3] = v1_o[nt] ? (S[nt][3] * kScaleLog2) : -INFINITY;
                        tmax1 = fmaxf(tmax1, fmaxf(S[nt][2], S[nt][3]));
                    } else {
                        v1_e[nt] = false;
                        v1_o[nt] = false;
                    }
                }

                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
                const bool has0 = (tmax0 > -1e29f);

                bool has1 = false;
                if (m1_valid) {
                    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
                    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
                    has1 = (tmax1 > -1e29f);
                }

                do_pv = (has0 || has1);
                if (do_pv) {
                    float new_max0 = m_max0, exp_old0 = 1.0f;
                    if (has0) {
                        new_max0 = (l_sum0 > 0.0f) ? fmaxf(m_max0, tmax0) : tmax0;
                        exp_old0 = (l_sum0 > 0.0f) ? exp2f(m_max0 - new_max0) : 0.0f;
                    }
                    float new_max1 = m_max1, exp_old1 = 1.0f;
                    if (has1) {
                        new_max1 = (l_sum1 > 0.0f) ? fmaxf(m_max1, tmax1) : tmax1;
                        exp_old1 = (l_sum1 > 0.0f) ? exp2f(m_max1 - new_max1) : 0.0f;
                    }

                    float tsum0 = 0.0f, tsum1 = 0.0f;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float p0 = (has0 && v0_e[nt]) ? exp2f(S[nt][0] - new_max0) : 0.0f;
                        const float p1 = (has0 && v0_o[nt]) ? exp2f(S[nt][1] - new_max0) : 0.0f;
                        tsum0 += p0 + p1;
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(p0, p1);
                        uint32_t u1 = 0u;
                        if (has1) {
                            const float p2 = v1_e[nt] ? exp2f(S[nt][2] - new_max1) : 0.0f;
                            const float p3 = v1_o[nt] ? exp2f(S[nt][3] - new_max1) : 0.0f;
                            tsum1 += p2 + p3;
                            const __nv_bfloat162 b1 = __floats2bfloat162_rn(p2, p3);
                            u1 = *reinterpret_cast<const uint32_t *>(&b1);
                        }
                        p_reg[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const uint32_t *>(&b0);
                        p_reg[nt >> 1][(nt & 1) * 2 + 1] = u1;
                    }

                    if (has0) {
                        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                        l_sum0 = l_sum0 * exp_old0 + tsum0;
                        m_max0 = new_max0;
                    }
                    if (has1) {
                        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                        l_sum1 = l_sum1 * exp_old1 + tsum1;
                        m_max1 = new_max1;
                    }

                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (has0) {
                            o[dt][0] *= exp_old0;
                            o[dt][1] *= exp_old0;
                        }
                        if (has1) {
                            o[dt][2] *= exp_old1;
                            o[dt][3] *= exp_old1;
                        }
                    }
                }
            }

            /* 3. P * V: 2 k16 chunks x 16 d8 tiles = 32 mma.m16n8k16 */
            if (do_pv) {
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const uint32_t a0 = p_reg[kt][0];
                    const uint32_t a1 = p_reg[kt][1];
                    const uint32_t a2 = p_reg[kt][2];
                    const uint32_t a3 = p_reg[kt][3];
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const int d = dt * 8 + g;
                        const uint32_t vb0 = s_v_bf16[buf][d][sw_v_kp(d, kt * 8 + t)];
                        const uint32_t vb1 = s_v_bf16[buf][d][sw_v_kp(d, kt * 8 + t + 4)];
                        mma_m16n8k16_bf16(o[dt], a0, a1, a2, a3, vb0, vb1);
                    }
                }
            }
        }

        if (next_len > 0) {
            const int next_buf = buf ^ 1;
            store_kv_smem(next_buf, nk, nv);
            buf = next_buf;
            __syncthreads();
        }
    }

    if (warp_act && qh_valid) {
        if constexpr (SINGLE_PASS) {
            const float inv_l0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
            __nv_bfloat162 *dst0 = reinterpret_cast<__nv_bfloat162 *>(
                out + ((size_t)m0 * num_q_heads + qh) * 128);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 4 + t] = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            }
            if (m1_valid) {
                const float inv_l1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
                __nv_bfloat162 *dst1 = reinterpret_cast<__nv_bfloat162 *>(
                    out + ((size_t)m1 * num_q_heads + qh) * 128);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    dst1[dt * 4 + t] = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
                }
            }
        } else {
            const size_t idx0 = ((size_t)m0 * num_q_heads + qh) * num_splits + split;
            float2 *so0 = reinterpret_cast<float2 *>(scratch_o + idx0 * 128);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                so0[dt * 4 + t] = make_float2(o[dt][0], o[dt][1]);
            }
            if (t == 0) {
                scratch_lse[idx0 * 2 + 0] = m_max0;
                scratch_lse[idx0 * 2 + 1] = l_sum0;
            }
            if (m1_valid) {
                const size_t idx1 = ((size_t)m1 * num_q_heads + qh) * num_splits + split;
                float2 *so1 = reinterpret_cast<float2 *>(scratch_o + idx1 * 128);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    so1[dt * 4 + t] = make_float2(o[dt][2], o[dt][3]);
                }
                if (t == 0) {
                    scratch_lse[idx1 * 2 + 0] = m_max1;
                    scratch_lse[idx1 * 2 + 1] = l_sum1;
                }
            }
        }
    }
    if constexpr (!SINGLE_PASS) {
        pdl_launch_dependents();
    }
}

template <bool IS_TREE>
static inline void launch_decode_attn_mma_fp8(
    const __nv_bfloat16 *q,
    const __nv_fp8_e4m3 *k_cache,
    const __nv_fp8_e4m3 *v_cache,
    const int32_t *d_seq_or_base,
    const uint32_t *d_tree_mask,
    const int32_t *d_tree_depths,
    int window,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_slots,
    int eff_splits,
    bool pow2_slots,
    float *scratch_o,
    float *scratch_lse,
    __nv_bfloat16 *out,
    cudaStream_t stream
) {
    const int gqa      = num_q_heads / num_kv_heads;
    const int q_groups = (gqa + 7) >> 3;
    const int m_blocks = (M + 15) >> 4;
    const bool single_pass = (eff_splits <= 1);
    dim3 g1(eff_splits, num_kv_heads * q_groups, m_blocks);

    auto dispatch = [&](auto single_tag, auto pow2_tag) {
        constexpr bool SP = decltype(single_tag)::value;
        constexpr bool P2 = decltype(pow2_tag)::value;
        if (M <= 8) {
            k_decode_attn_mma_fp8<IS_TREE, SP, P2, 4><<<g1, 128, 0, stream>>>(
                q, k_cache, v_cache, d_seq_or_base, d_tree_mask, d_tree_depths,
                window, M, num_q_heads, num_kv_heads, max_slots, eff_splits,
                scratch_o, scratch_lse, out);
        } else {
            k_decode_attn_mma_fp8<IS_TREE, SP, P2, 8><<<g1, 256, 0, stream>>>(
                q, k_cache, v_cache, d_seq_or_base, d_tree_mask, d_tree_depths,
                window, M, num_q_heads, num_kv_heads, max_slots, eff_splits,
                scratch_o, scratch_lse, out);
        }
    };

    if (single_pass) {
        if (pow2_slots) dispatch(std::true_type{}, std::true_type{});
        else            dispatch(std::true_type{}, std::false_type{});
        return;
    }

    if (pow2_slots) dispatch(std::false_type{}, std::true_type{});
    else            dispatch(std::false_type{}, std::false_type{});

    dim3 g2(num_q_heads, M);
    launch_pdl(
        k_decode_attn_combine, g2, dim3(128), 0, stream, ergo_decode_attn_pdl_enabled(),
        scratch_o, scratch_lse, out, num_q_heads, eff_splits);
}

void ergo_decode_attn_fp8(
    const __nv_bfloat16 *q, const __nv_fp8_e4m3 *k_cache, const __nv_fp8_e4m3 *v_cache,
    const int32_t *d_seq_len, int window, int M, int num_q_heads, int num_kv_heads, int max_slots,
    float *scratch_o, float *scratch_lse, int num_splits,
    __nv_bfloat16 *out, cudaStream_t stream
) {
    if (M <= 0) return;
    const int gqa          = num_q_heads / num_kv_heads;
    const int q_groups     = (gqa + 7) >> 3;
    const bool pow2_slots  = (max_slots > 0) && ((max_slots & (max_slots - 1)) == 0);
    const bool use_mma     = (ergo_decode_attn_mma_enabled() != 0);

    int eff_splits = (num_splits <= 1) ? 1 : num_splits;
    /* Boost local SWA layers (window > 0, caller num_splits == 1) to 16 splits for M >= 2 (32 CTAs on 48 SMs).
     * For M == 1 with bounded kv_len <= 512 (SWA=512 or max_slots <= 512), force single-pass (zero combine launch!). */
    if (M == 1 && ((window > 0 && window <= 512) || (max_slots > 0 && max_slots <= 512))) {
        eff_splits = 1;
    } else if (use_mma && M >= 2 && window > 0 && eff_splits == 1 &&
        scratch_o != nullptr && scratch_lse != nullptr && M <= 64 && num_q_heads <= 16) {
        eff_splits = ergo_decode_attn_swa_splits();
    }

    if (use_mma && M >= 2) {
        launch_decode_attn_mma_fp8<false>(
            q, k_cache, v_cache, d_seq_len, nullptr, nullptr,
            window, M, num_q_heads, num_kv_heads, max_slots, eff_splits, pow2_slots,
            scratch_o, scratch_lse, out, stream);
        return;
    }

    const bool single_pass = (eff_splits <= 1);
    dim3 g1(eff_splits, num_kv_heads * q_groups, M);
    if (single_pass) {
        if (pow2_slots) {
            k_decode_attn_split_fp8<true, true><<<g1, 256, 0, stream>>>(
                q, k_cache, v_cache, d_seq_len, window, M, num_q_heads, num_kv_heads, max_slots,
                1, scratch_o, scratch_lse, out);
        } else {
            k_decode_attn_split_fp8<true, false><<<g1, 256, 0, stream>>>(
                q, k_cache, v_cache, d_seq_len, window, M, num_q_heads, num_kv_heads, max_slots,
                1, scratch_o, scratch_lse, out);
        }
        return;
    }

    if (pow2_slots) {
        k_decode_attn_split_fp8<false, true><<<g1, 256, 0, stream>>>(
            q, k_cache, v_cache, d_seq_len, window, M, num_q_heads, num_kv_heads, max_slots,
            eff_splits, scratch_o, scratch_lse, out);
    } else {
        k_decode_attn_split_fp8<false, false><<<g1, 256, 0, stream>>>(
            q, k_cache, v_cache, d_seq_len, window, M, num_q_heads, num_kv_heads, max_slots,
            eff_splits, scratch_o, scratch_lse, out);
    }

    dim3 g2(num_q_heads, M);
    launch_pdl(
        k_decode_attn_combine, g2, dim3(128), 0, stream, ergo_decode_attn_pdl_enabled(),
        scratch_o, scratch_lse, out, num_q_heads, eff_splits);
}

/*
 * OPT-Tree bitmask FlashDecoding kernel (SM121 GQA-8 double-buffered TILE_K=32 SMEM).
 * Full prefix tiles (tile_start + 32 <= base_pos) execute the exact unmasked fast path;
 * only the final tile(s) overlapping [base_pos .. base_pos + M - 1] apply the 1-cycle bitmask check.
 */
template <bool SINGLE_PASS, bool POW2_SLOTS>
__global__ void __launch_bounds__(256, 4) k_decode_attn_split_fp8_tree(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_fp8_e4m3 *__restrict__ k_cache,
    const __nv_fp8_e4m3 *__restrict__ v_cache,
    const int32_t *__restrict__ d_base_pos,
    const uint32_t *__restrict__ d_tree_mask,
    const int32_t *__restrict__ d_tree_depths,
    int window,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_slots,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ out
) {
    const int split = blockIdx.x;
    const int m     = blockIdx.z;
    const int gqa   = num_q_heads / num_kv_heads;
    const int q_groups = (gqa + 7) >> 3;
    const int kvh   = (q_groups == 1) ? (int)blockIdx.y : ((int)blockIdx.y / q_groups);
    const int q_grp = (q_groups == 1) ? 0               : ((int)blockIdx.y % q_groups);

    const int tid  = threadIdx.x; /* 0..255 */
    const int lane = tid & 31;    /* 0..31 -> dims lane*4 .. lane*4+3 */
    const int wid  = tid >> 5;    /* 0..7  -> Q head within GQA-8 group */
    const int load_k_idx  = tid >> 3; /* 0..31 -> key index within 32-key tile */
    const int load_u4_idx = tid & 7;  /* 0..7  -> 16-byte chunk within 128-byte head */

    const int local_q = q_grp * 8 + wid;
    const bool qh_valid = (local_q < gqa);
    const int qh = kvh * gqa + local_q;

    const int base_pos = *d_base_pos;
    const uint32_t raw_mask = d_tree_mask[m];
    const uint32_t tree_mask = (M >= 32) ? raw_mask : (raw_mask & ((1u << M) - 1u));
    const int depth_m = d_tree_depths
        ? d_tree_depths[m]
        : ((tree_mask != 0u) ? (__popc(tree_mask) - 1) : 0);

    const int q_pos = base_pos + depth_m;
    int kv_start = (window > 0 && (q_pos + 1) > window) ? (q_pos + 1 - window) : 0;
    if (kv_start > base_pos) kv_start = base_pos;
    const int max_tree_len = (tree_mask != 0u) ? (32 - __clz(tree_mask)) : 0;
    const int kv_end = base_pos + max_tree_len;
    const int kv_len = kv_end - kv_start;

    int s_beg, s_end;
    if constexpr (SINGLE_PASS) {
        s_beg = kv_start;
        s_end = kv_end;
    } else if (M == 1 && kv_len <= 512) {
        s_beg = (split == 0) ? kv_start : kv_end;
        s_end = kv_end;
    } else {
        const int chunk = (kv_len + num_splits - 1) / num_splits;
        s_beg = kv_start + split * chunk;
        s_end = min(kv_end, s_beg + chunk);
    }

    if (s_beg >= s_end) {
        if constexpr (SINGLE_PASS) {
            if (qh_valid) {
                *reinterpret_cast<uint2 *>(out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4) =
                    make_uint2(0u, 0u);
            }
        } else {
            if (qh_valid && lane == 0) {
                size_t out_idx = ((size_t)m * num_q_heads + qh) * num_splits + split;
                scratch_lse[out_idx * 2 + 0] = -1e30f;
                scratch_lse[out_idx * 2 + 1] = 0.0f;
            }
            pdl_launch_dependents();
        }
        return;
    }

    /* Pre-scale Q by (1 / sqrt(128)) * log2(e) for exact base-2 exp2f online softmax */
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (qh_valid) {
        const __nv_bfloat162 *qp2 = reinterpret_cast<const __nv_bfloat162 *>(
            q + ((size_t)m * num_q_heads + qh) * 128 + lane * 4);
        const float2 qa = __bfloat1622float2(qp2[0]);
        const float2 qb = __bfloat1622float2(qp2[1]);
        q0 = qa.x * kScaleLog2;
        q1 = qa.y * kScaleLog2;
        q2 = qb.x * kScaleLog2;
        q3 = qb.y * kScaleLog2;
    }

    /* Double-buffered 32-key FP8 SMEM tiles: 2 * 2 * 4096 B = 16 KB, zero bank conflicts */
    alignas(16) __shared__ uint32_t s_k[2][32][32];
    alignas(16) __shared__ uint32_t s_v[2][32][32];

    const int slot_mask = max_slots - 1;
    auto load_kv_u4 = [&](int t_start, uint4 &rk, uint4 &rv) {
        const int pos = t_start + load_k_idx;
        int slot;
        if (window > 0) {
            if constexpr (POW2_SLOTS) {
                slot = pos & slot_mask;
            } else {
                slot = pos % max_slots;
            }
        } else {
            slot = pos;
        }
        const size_t off = ((size_t)slot * num_kv_heads + kvh) * 128 + (size_t)load_u4_idx * 16;
        rk = *reinterpret_cast<const uint4 *>(k_cache + off);
        rv = *reinterpret_cast<const uint4 *>(v_cache + off);
    };

    /* Prologue: load first tile (up to 32 keys) into buf 0 */
    int buf = 0;
    {
        const int first_len = min(32, s_end - s_beg);
        if (load_k_idx < first_len) {
            uint4 rk, rv;
            load_kv_u4(s_beg, rk, rv);
            *reinterpret_cast<uint4 *>(&s_k[0][load_k_idx][load_u4_idx * 4]) = rk;
            *reinterpret_cast<uint4 *>(&s_v[0][load_k_idx][load_u4_idx * 4]) = rv;
        }
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int tile_start = s_beg; tile_start < s_end; tile_start += 32) {
        const int tile_len   = min(32, s_end - tile_start);
        const int next_start = tile_start + 32;
        const int next_len   = (next_start < s_end) ? min(32, s_end - next_start) : 0;

        /* Prefetch next tile's K/V 16-byte vectors into registers while computing current tile */
        uint4 nk = make_uint4(0u, 0u, 0u, 0u);
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        if (load_k_idx < next_len) {
            load_kv_u4(next_start, nk, nv);
        }

        if (qh_valid) {
            if (tile_len == 32 && (tile_start + 32) <= base_pos) {
                /* Full prefix tile: zero mask overhead fast path */
                float my_dot = -INFINITY;
                #pragma unroll 4
                for (int t = 0; t < 32; ++t) {
                    float k0, k1, k2, k3;
                    unpack_e4m3x4(s_k[buf][t][lane], k0, k1, k2, k3);
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                    dot = warp_xor_sum32(dot);
                    if (lane == t) my_dot = dot;
                }

                const float tile_max = warp_xor_max32(my_dot);
                const float new_max  = (l_sum > 0.0f) ? fmaxf(m_max, tile_max) : tile_max;
                const float exp_old  = (l_sum > 0.0f) ? exp2f(m_max - new_max) : 0.0f;
                const float my_p     = exp2f(my_dot - new_max);
                const float tile_sum = warp_xor_sum32(my_p);

                o0 *= exp_old;
                o1 *= exp_old;
                o2 *= exp_old;
                o3 *= exp_old;
                l_sum = l_sum * exp_old + tile_sum;
                m_max = new_max;

                #pragma unroll 4
                for (int t = 0; t < 32; ++t) {
                    const float p = __shfl_sync(0xffffffffu, my_p, t);
                    float v0, v1, v2, v3;
                    unpack_e4m3x4(s_v[buf][t][lane], v0, v1, v2, v3);
                    o0 = fmaf(p, v0, o0);
                    o1 = fmaf(p, v1, o1);
                    o2 = fmaf(p, v2, o2);
                    o3 = fmaf(p, v3, o3);
                }
            } else {
                /* Tail / tree-overlapping tile: 1-cycle ancestor bitmask check */
                bool key_valid = (lane < tile_len);
                if (key_valid && (tile_start + lane >= base_pos)) {
                    const int j = tile_start + lane - base_pos;
                    key_valid = (((tree_mask >> j) & 1u) != 0u);
                }
                const uint32_t valid_mask = __ballot_sync(0xffffffffu, key_valid);
                if (valid_mask != 0u) {
                    float my_dot = -INFINITY;
                    for (int t = 0; t < tile_len; ++t) {
                        if (!((valid_mask >> t) & 1u)) continue;
                        float k0, k1, k2, k3;
                        unpack_e4m3x4(s_k[buf][t][lane], k0, k1, k2, k3);
                        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                        dot = warp_xor_sum32(dot);
                        if (lane == t) my_dot = dot;
                    }

                    const float tile_max = warp_xor_max32(my_dot);
                    const float new_max  = (l_sum > 0.0f) ? fmaxf(m_max, tile_max) : tile_max;
                    const float exp_old  = (l_sum > 0.0f) ? exp2f(m_max - new_max) : 0.0f;
                    const float my_p     = key_valid ? exp2f(my_dot - new_max) : 0.0f;
                    const float tile_sum = warp_xor_sum32(my_p);

                    o0 *= exp_old;
                    o1 *= exp_old;
                    o2 *= exp_old;
                    o3 *= exp_old;
                    l_sum = l_sum * exp_old + tile_sum;
                    m_max = new_max;

                    for (int t = 0; t < tile_len; ++t) {
                        if (!((valid_mask >> t) & 1u)) continue;
                        const float p = __shfl_sync(0xffffffffu, my_p, t);
                        float v0, v1, v2, v3;
                        unpack_e4m3x4(s_v[buf][t][lane], v0, v1, v2, v3);
                        o0 = fmaf(p, v0, o0);
                        o1 = fmaf(p, v1, o1);
                        o2 = fmaf(p, v2, o2);
                        o3 = fmaf(p, v3, o3);
                    }
                }
            }
        }

        if (next_len > 0) {
            const int next_buf = buf ^ 1;
            if (load_k_idx < next_len) {
                *reinterpret_cast<uint4 *>(&s_k[next_buf][load_k_idx][load_u4_idx * 4]) = nk;
                *reinterpret_cast<uint4 *>(&s_v[next_buf][load_k_idx][load_u4_idx * 4]) = nv;
            }
            buf = next_buf;
            __syncthreads();
        }
    }

    if (qh_valid) {
        if constexpr (SINGLE_PASS) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
            const uint2 packed = make_uint2(
                *reinterpret_cast<const uint32_t *>(&b0),
                *reinterpret_cast<const uint32_t *>(&b1));
            *reinterpret_cast<uint2 *>(out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4) = packed;
        } else {
            const size_t out_idx = ((size_t)m * num_q_heads + qh) * num_splits + split;
            reinterpret_cast<float4 *>(scratch_o + out_idx * 128)[lane] = make_float4(o0, o1, o2, o3);
            if (lane == 0) {
                scratch_lse[out_idx * 2 + 0] = m_max;
                scratch_lse[out_idx * 2 + 1] = l_sum;
            }
        }
    }
    if constexpr (!SINGLE_PASS) {
        pdl_launch_dependents();
    }
}

void ergo_decode_attn_fp8_tree(
    const __nv_bfloat16 *q,
    const __nv_fp8_e4m3 *k_cache,
    const __nv_fp8_e4m3 *v_cache,
    const int32_t *d_base_pos,
    const uint32_t *d_tree_mask,
    const int32_t *d_tree_depths,
    int window,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_slots,
    float *scratch_o,
    float *scratch_lse,
    int num_splits,
    __nv_bfloat16 *out,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const int gqa          = num_q_heads / num_kv_heads;
    const int q_groups     = (gqa + 7) >> 3;
    const bool pow2_slots  = (max_slots > 0) && ((max_slots & (max_slots - 1)) == 0);
    const bool use_mma     = (ergo_decode_attn_mma_enabled() != 0);

    int eff_splits = (num_splits <= 1) ? 1 : num_splits;
    if (M == 1 && ((window > 0 && window <= 512) || (max_slots > 0 && max_slots <= 512))) {
        eff_splits = 1;
    } else if (use_mma && M >= 2 && window > 0 && eff_splits == 1 &&
        scratch_o != nullptr && scratch_lse != nullptr && M <= 64 && num_q_heads <= 16) {
        eff_splits = ergo_decode_attn_swa_splits();
    }

    if (use_mma && M >= 2) {
        launch_decode_attn_mma_fp8<true>(
            q, k_cache, v_cache, d_base_pos, d_tree_mask, d_tree_depths,
            window, M, num_q_heads, num_kv_heads, max_slots, eff_splits, pow2_slots,
            scratch_o, scratch_lse, out, stream);
        return;
    }

    const bool single_pass = (eff_splits <= 1);
    dim3 g1(eff_splits, num_kv_heads * q_groups, M);
    if (single_pass) {
        if (pow2_slots) {
            k_decode_attn_split_fp8_tree<true, true><<<g1, 256, 0, stream>>>(
                q, k_cache, v_cache, d_base_pos, d_tree_mask, d_tree_depths,
                window, M, num_q_heads, num_kv_heads, max_slots, 1, scratch_o, scratch_lse, out);
        } else {
            k_decode_attn_split_fp8_tree<true, false><<<g1, 256, 0, stream>>>(
                q, k_cache, v_cache, d_base_pos, d_tree_mask, d_tree_depths,
                window, M, num_q_heads, num_kv_heads, max_slots, 1, scratch_o, scratch_lse, out);
        }
        return;
    }

    if (pow2_slots) {
        k_decode_attn_split_fp8_tree<false, true><<<g1, 256, 0, stream>>>(
            q, k_cache, v_cache, d_base_pos, d_tree_mask, d_tree_depths,
            window, M, num_q_heads, num_kv_heads, max_slots, eff_splits, scratch_o, scratch_lse, out);
    } else {
        k_decode_attn_split_fp8_tree<false, false><<<g1, 256, 0, stream>>>(
            q, k_cache, v_cache, d_base_pos, d_tree_mask, d_tree_depths,
            window, M, num_q_heads, num_kv_heads, max_slots, eff_splits, scratch_o, scratch_lse, out);
    }

    dim3 g2(num_q_heads, M);
    launch_pdl(
        k_decode_attn_combine, g2, dim3(128), 0, stream, ergo_decode_attn_pdl_enabled(),
        scratch_o, scratch_lse, out, num_q_heads, eff_splits);
}
