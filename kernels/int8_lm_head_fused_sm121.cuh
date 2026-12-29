#pragma once
/*
 * int8_lm_head_fused_sm121.cuh — Fused SM121 W8A16 INT8 LM Head + 48-SM In-Register
 * Argmax / Gumbel-Max + Zero-Cost Raw Top-4 Token Recycling for Ergo-1.1T (GB10, sm_121a).
 *
 * Computes exact FP32 logits:
 *   y[m, v] = (sum_{k=0..K-1} int8_w[v, k] * bf16_x[m, k]) * w_scale[v]
 * for K = 8192 (or any K % 512 == 0), V_loc = 65536, M = 1..16:
 *   - M = 1..4:  192-CTA (48 SMs x 4 CTAs/SM) persistent 2-row/CTA 512B-coalesced streaming
 *                `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` INT8 GEMV with exact 0-ULP
 *                packed FP16x2 bias-trick INT8->FP32 conversion (~250 GB/s).
 *   - M = 5..16: 96-CTA (48 SMs x 2 CTAs/SM) persistent 8-row/CTA 512B-coalesced SMEM
 *                double-buffered Blackwell MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
 *                using exact 0-ULP packed INT8->BF16x2 register widening (every int8 in [-128, 127]
 *                is represented with 0 ULP error in BF16!).
 *   - Fast path (`d_logits_out == nullptr`): writes 0 bytes to `d_logits`! Each persistent CTA
 *     maintains per-row best sampled `(sampled_val, sampled_id)` (100% bit-exact match to
 *     `engine/ergo_engine.cu`'s `k_local_argmax_batch` greedy + SplitMix64 Gumbel-Max RNG!)
 *     AND raw (unperturbed) Top-4 `(top4_val[4], top4_id[4])` in registers, emitting only
 *     `num_ctas * M * 48 B` partials followed by a 1-CTA warp-shuffle merge kernel
 *     (`k_int8_lm_merge_top4`) writing `TargetTop4Shard[M]` (48 B/row, 16B aligned for RDMA AG)
 *     and optional `ArgmaxShard[M]` (16 B/row).
 *   - Tap/debug path (`d_logits_out != nullptr`): also writes full FP32 `d_logits_out[M, V_loc]`
 *     while still computing fused `TargetTop4Shard[M]` in the same pass!
 *   - 100% CUDA-Graph capture/replay safe (zero host sync, zero dynamic malloc, strict stream order
 *     between persistent GEMV and 1-CTA merge).
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include "gumbel.cuh"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* 48-byte, 16-byte-aligned per-token shard output (first 16B layout matches ArgmaxShard bit-for-bit).
 * Suitable for direct 1-hop `ergo_rdma_allgather_bytes` across 4 TP ranks for ANY M >= 1. */
struct alignas(16) TargetTop4Shard {
    float   sampled_val; /*  0: greedy logit (T=0) or Gumbel-Max score (T>0) */
    int32_t sampled_id;  /*  4: global vocab id [vocab_start .. vocab_start + V_loc - 1] */
    int32_t pad0;        /*  8: 0 (ArgmaxShard compatibility padding) */
    int32_t pad1;        /* 12: 0 (ArgmaxShard compatibility padding) */
    float   top4_val[4]; /* 16..31: raw (unperturbed) top-4 logits descending */
    int32_t top4_id[4];  /* 32..47: corresponding global vocab ids */
};
static_assert(sizeof(TargetTop4Shard) == 48, "TargetTop4Shard must be 48 bytes (16B aligned)");

namespace ergo_int8_lm {

static constexpr int kMaxM        = 16;
static constexpr int kMaxPartials = 192; /* 48 SMs x 4 CTAs/SM */

/* Exact ABI match with engine/ergo_engine.cu SampleCfg & ArgmaxShard */
struct alignas(16) SampleCfg {
    float    inv_temp; /* 0.0f = exact greedy argmax; >0 = exact Gumbel-Max temperature draw */
    int32_t  base_pos; /* starting token position for deterministic RNG */
    uint64_t seed;
};
static_assert(sizeof(SampleCfg) == 16, "SampleCfg ABI mismatch");

struct alignas(16) ArgmaxShard16 {
    float   val;
    int32_t id;
    int32_t pad0;
    int32_t pad1;
};
static_assert(sizeof(ArgmaxShard16) == 16, "ArgmaxShard16 ABI mismatch");

/* Per-TU device partials buffer (192 * 16 * 48 B = 144 KiB; M<=4 touches <=36 KiB, M<=8 touches <=36 KiB).
 * Zero malloc, 100% CUDA-Graph capture/replay safe. */
static __device__ TargetTop4Shard g_lm_partials[kMaxPartials * kMaxM];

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

static __device__ __forceinline__ uint4 ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

/* Exact bit-for-bit match with engine/ergo_engine.cu gumbel_noise() */
static __device__ __forceinline__ float gumbel_noise(uint64_t seed, int32_t pos, int32_t vid) {
    uint64_t x = seed ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL)
                      ^ ((uint64_t)(uint32_t)vid * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return ergo_gumbel_from_hash(x);
}

/* Deterministic tie-breaking: larger value wins; on exact tie, lower global token ID wins
 * (matches k_local_argmax_batch scanning in increasing index order with strict `>`). */
static __host__ __device__ __forceinline__ bool logit_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __host__ __device__ __forceinline__ void top4_insert(
    float (&tv)[4], int32_t (&ti)[4], float v, int32_t id
) {
    if (id == INT32_MAX || !logit_better(v, id, tv[3], ti[3])) return;
    if (logit_better(v, id, tv[0], ti[0])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = tv[0]; ti[1] = ti[0];
        tv[0] = v;     ti[0] = id;
    } else if (logit_better(v, id, tv[1], ti[1])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = v;     ti[1] = id;
    } else if (logit_better(v, id, tv[2], ti[2])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = v;     ti[2] = id;
    } else {
        tv[3] = v;     ti[3] = id;
    }
}

/*
 * Exact 0-ULP INT8x4 -> FP32x4 conversion via packed FP16x2 bias trick:
 *   For signed b in [-128, 127], u = (uint8_t)b ^ 0x80 = b + 128 in [0, 255].
 *   FP16(0x6400 | u) = 1024 + u = 1152 + b (exact: ULP=1.0 in [1024, 2048)).
 *   Subtracting FP16(0x6480) = 1152.0 produces exact FP16 b for all 256 int8 values.
 */
static __device__ __forceinline__ void cvt_i8x4_f32x4(
    uint32_t packed, float &f0, float &f1, float &f2, float &f3
) {
    const uint32_t u = packed ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x5150u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x5352u);
    const uint32_t kBias1152 = 0x64806480u;
    const __half2 bias = *reinterpret_cast<const __half2 *>(&kBias1152);
    const float2 p0 = __half22float2(__hsub2(*reinterpret_cast<const __half2 *>(&h0), bias));
    const float2 p1 = __half22float2(__hsub2(*reinterpret_cast<const __half2 *>(&h1), bias));
    f0 = p0.x;
    f1 = p0.y;
    f2 = p1.x;
    f3 = p1.y;
}

/*
 * Exact 0-ULP INT8x4 -> BF16x2x2 conversion for Blackwell MMA:
 *   Every int8 in [-128, 127] has <= 6 mantissa bits, so its FP16 representation has zero in
 *   bits [2:0] and exponent in [15, 22] (or 0). Shifting right by 3 moves the FP16 exponent+mantissa
 *   losslessly into BF16 with exponent bias -112; multiplying by BF16(2^112) = 0x7780 restores the
 *   exact BF16 value with 0 ULP error across all 256 possible int8 values!
 */
static __device__ __forceinline__ void cvt_i8x4_bf16x2x2(
    uint32_t packed, uint32_t &bf0, uint32_t &bf1
) {
    const uint32_t u = packed ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x5150u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x5352u);
    const uint32_t kBias1152 = 0x64806480u;
    const __half2 bias = *reinterpret_cast<const __half2 *>(&kBias1152);
    const __half2 d0 = __hsub2(*reinterpret_cast<const __half2 *>(&h0), bias);
    const __half2 d1 = __hsub2(*reinterpret_cast<const __half2 *>(&h1), bias);
    const uint32_t d0u = *reinterpret_cast<const uint32_t *>(&d0);
    const uint32_t d1u = *reinterpret_cast<const uint32_t *>(&d1);
    const uint32_t b0 = (d0u & 0x80008000u) | ((d0u >> 3) & 0x0fff0fffu);
    const uint32_t b1 = (d1u & 0x80008000u) | ((d1u >> 3) & 0x0fff0fffu);
    const uint32_t kScale2p112 = 0x77807780u;
    const __nv_bfloat162 sc = *reinterpret_cast<const __nv_bfloat162 *>(&kScale2p112);
    const __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&b0), sc);
    const __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&b1), sc);
    bf0 = *reinterpret_cast<const uint32_t *>(&r0);
    bf1 = *reinterpret_cast<const uint32_t *>(&r1);
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int M_VAL>
static __device__ __forceinline__ void mac16_2row_i8(
    uint4 b0, uint4 b1, const __nv_bfloat16 *__restrict__ x, int k_off, int K,
    float (&acc0)[M_VAL], float (&acc1)[M_VAL]
) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float d0, d1, d2, d3, d4, d5, d6, d7;
        cvt_i8x4_f32x4(half == 0 ? b0.x : b0.z, a0, a1, a2, a3);
        cvt_i8x4_f32x4(half == 0 ? b0.y : b0.w, a4, a5, a6, a7);
        cvt_i8x4_f32x4(half == 0 ? b1.x : b1.z, d0, d1, d2, d3);
        cvt_i8x4_f32x4(half == 0 ? b1.y : b1.w, d4, d5, d6, d7);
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

/* ==================== 1. Persistent 192-CTA Streaming INT8 GEMV + Fused Top-4/Sample (M = 1..4) ==================== */
template <int M_VAL, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 2)
k_int8_lm_2r_wk8(
    const __nv_bfloat16 *__restrict__ x,
    const int8_t *__restrict__ w_int8,
    const float *__restrict__ w_scale,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *__restrict__ scfg,
    const int32_t *__restrict__ positions,
    float *__restrict__ d_logits_out
) {
    __shared__ float smem[2][8][2][M_VAL];
    const int tid  = static_cast<int>(threadIdx.x);
    const int wi_k = tid >> 5;
    const int lane = tid & 31;
    const int n_chunks = K >> 9;

    /* Threads 0..M_VAL-1 own per-CTA running sampled best & raw Top-4 in registers */
    float   best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    float inv_t = 0.0f;
    int32_t my_pos = 0;
    uint64_t seed = 0ULL;
    if (tid < M_VAL) {
        inv_t  = scfg ? scfg->inv_temp : 0.0f;
        my_pos = positions ? positions[tid] : (scfg ? (scfg->base_pos + tid) : tid);
        seed   = scfg ? scfg->seed : 0ULL;
    }

    int buf = 0;
    bool first_iter = true;
    const int row_step = static_cast<int>(gridDim.x) * 2;
    for (int row0 = static_cast<int>(blockIdx.x) * 2; row0 < V_loc; row0 += row_step) {
        const int row1 = (row0 + 1 < V_loc) ? (row0 + 1) : row0;
        const uint4 *wp0 = reinterpret_cast<const uint4 *>(w_int8 + static_cast<size_t>(row0) * K);
        const uint4 *wp1 = reinterpret_cast<const uint4 *>(w_int8 + static_cast<size_t>(row1) * K);

        float acc0[M_VAL], acc1[M_VAL];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (K == 8192) {
            const int c0 = wi_k * 2;
            const uint4 b0_0 = ldg_stream128(wp0 + c0 * 32 + lane);
            const uint4 b1_0 = ldg_stream128(wp1 + c0 * 32 + lane);
            const uint4 b0_1 = ldg_stream128(wp0 + (c0 + 1) * 32 + lane);
            const uint4 b1_1 = ldg_stream128(wp1 + (c0 + 1) * 32 + lane);
            if (first_iter) {
                pdl_wait();
                first_iter = false;
            }
            mac16_2row_i8<M_VAL>(b0_0, b1_0, x, c0 * 512 + lane * 16, K, acc0, acc1);
            mac16_2row_i8<M_VAL>(b0_1, b1_1, x, (c0 + 1) * 512 + lane * 16, K, acc0, acc1);
        } else {
            if (first_iter) {
                pdl_wait();
                first_iter = false;
            }
            for (int c = wi_k; c < n_chunks; c += 8) {
                const uint4 b0 = ldg_stream128(wp0 + c * 32 + lane);
                const uint4 b1 = ldg_stream128(wp1 + c * 32 + lane);
                mac16_2row_i8<M_VAL>(b0, b1, x, c * 512 + lane * 16, K, acc0, acc1);
            }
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
                smem[buf][wi_k][0][m] = v0;
                smem[buf][wi_k][1][m] = v1;
            }
        }
        __syncthreads();

        if (tid < M_VAL) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            #pragma unroll
            for (int kw = 0; kw < 8; ++kw) {
                s0 += smem[buf][kw][0][tid];
                s1 += smem[buf][kw][1][tid];
            }
            const float y0 = s0 * __ldg(w_scale + row0);
            const int32_t gid0 = vocab_start + row0;
            if constexpr (WRITE_LOGITS) {
                d_logits_out[static_cast<size_t>(tid) * V_loc + row0] = y0;
            }
            top4_insert(t4_v, t4_id, y0, gid0);
            if (inv_t > 0.0f) {
                const float sv0 = y0 * inv_t + gumbel_noise(seed, my_pos, gid0);
                if (logit_better(sv0, gid0, best_v, best_id)) {
                    best_v = sv0;
                    best_id = gid0;
                }
            }

            if (row0 + 1 < V_loc) {
                const float y1 = s1 * __ldg(w_scale + row1);
                const int32_t gid1 = vocab_start + row1;
                if constexpr (WRITE_LOGITS) {
                    d_logits_out[static_cast<size_t>(tid) * V_loc + row1] = y1;
                }
                top4_insert(t4_v, t4_id, y1, gid1);
                if (inv_t > 0.0f) {
                    const float sv1 = y1 * inv_t + gumbel_noise(seed, my_pos, gid1);
                    if (logit_better(sv1, gid1, best_v, best_id)) {
                        best_v = sv1;
                        best_id = gid1;
                    }
                }
            }
        }
        buf ^= 1;
    }

    if (tid < M_VAL) {
        TargetTop4Shard sh;
        if (inv_t <= 0.0f) {
            sh.sampled_val = t4_v[0];
            sh.sampled_id  = t4_id[0];
        } else {
            sh.sampled_val = best_v;
            sh.sampled_id  = best_id;
        }
        sh.pad0 = 0;
        sh.pad1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh.top4_val[k] = t4_v[k];
            sh.top4_id[k]  = t4_id[k];
        }
        g_lm_partials[static_cast<size_t>(blockIdx.x) * M_VAL + tid] = sh;
    }
}

/* ==================== 2. Persistent 96-CTA Coalesced SMEM-DB Blackwell MMA + Fused Top-4/Sample (M = 5..16) ==================== */
template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 2)
k_int8_lm_mma_512(
    const __nv_bfloat16 *__restrict__ x,
    const int8_t *__restrict__ w_int8,
    const float *__restrict__ w_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *__restrict__ scfg,
    const int32_t *__restrict__ positions,
    float *__restrict__ d_logits_out
) {
    __shared__ uint4 s_w[2][8][33];
    __shared__ float s_red[8][16][8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_stages = K >> 9;

    const bool live0 = (g < M);
    const bool live1 = ((g + 8) < M);
    const __nv_bfloat16 *xrow0 = x + static_cast<size_t>(live0 ? g : 0) * K;
    const __nv_bfloat16 *xrow1 = x + static_cast<size_t>(live1 ? (g + 8) : 0) * K;

    /* Warps 0..3 (tid < 128): 8 lanes per token lm = tid >> 3, r = tid & 7.
     * Lane r == 0 of each 8-lane sub-warp owns running best_sampled & raw Top-4 in registers. */
    const int epi_lm = tid >> 3;
    const int epi_r  = tid & 7;
    const int base_lane = lane & ~7;

    float   best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    /* Load inv_t and seed uniformly across warps 0..3 so __shfl_down_sync(0xffffffffu) is always warp-uniform! */
    const float inv_t   = scfg ? scfg->inv_temp : 0.0f;
    const uint64_t seed = scfg ? scfg->seed : 0ULL;
    int32_t my_pos = 0;
    if (tid < 128 && epi_lm < M) {
        my_pos = positions ? positions[epi_lm] : (scfg ? (scfg->base_pos + epi_lm) : epi_lm);
    }

    bool first_tile = true;
    const int tile_step = static_cast<int>(gridDim.x) * 8;
    for (int n0 = static_cast<int>(blockIdx.x) * 8; n0 < V_loc; n0 += tile_step) {
        const int safe_row = (n0 + wid < V_loc) ? (n0 + wid) : 0;
        const uint4 *w_row = reinterpret_cast<const uint4 *>(w_int8 + static_cast<size_t>(safe_row) * K);

        uint4 w_reg = ldg_stream128(w_row + lane);
        if (first_tile) {
            pdl_wait();
            first_tile = false;
        } else {
            __syncthreads();
        }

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
            cvt_i8x4_bf16x2x2(bv.x, wv[0], wv[1]);
            cvt_i8x4_bf16x2x2(bv.y, wv[2], wv[3]);
            cvt_i8x4_bf16x2x2(bv.z, wv[4], wv[5]);
            cvt_i8x4_bf16x2x2(bv.w, wv[6], wv[7]);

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

        if (tid < 128) {
            const int rg = n0 + epi_r;
            const bool active = (epi_lm < M) && (rg < V_loc);
            float y = -INFINITY;
            if (active) {
                float sum = 0.0f;
                #pragma unroll
                for (int kw = 0; kw < 8; ++kw) sum += s_red[kw][epi_lm][epi_r];
                y = sum * __ldg(w_scale + rg);
                if constexpr (WRITE_LOGITS) {
                    d_logits_out[static_cast<size_t>(epi_lm) * V_loc + rg] = y;
                }
            }

            /* Fast 8-lane sub-warp max filter: skips Top-4 insertion on ~95% of tiles */
            float tmax = y;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            }
            const int need_top4 = (epi_r == 0 && epi_lm < M &&
                (tmax > t4_v[3] || (tmax == t4_v[3] && (vocab_start + n0) < t4_id[3]))) ? 1 : 0;
            if (__any_sync(0xffffffffu, need_top4)) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float vj = __shfl_sync(0xffffffffu, y, base_lane + j);
                    if (need_top4 && (n0 + j < V_loc)) {
                        top4_insert(t4_v, t4_id, vj, vocab_start + n0 + j);
                    }
                }
            }

            /* Parallel 8-lane Gumbel-Max evaluation when T > 0 */
            if (inv_t > 0.0f) {
                const int32_t gid = vocab_start + rg;
                float bv = active ? (y * inv_t + gumbel_noise(seed, my_pos, gid)) : -INFINITY;
                int32_t bi = active ? gid : INT32_MAX;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    if (logit_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (epi_r == 0 && epi_lm < M) {
                    if (logit_better(bv, bi, best_v, best_id)) {
                        best_v = bv;
                        best_id = bi;
                    }
                }
            }
        }
    }

    if (tid < 128 && epi_r == 0 && epi_lm < M) {
        TargetTop4Shard sh;
        if (inv_t <= 0.0f) {
            sh.sampled_val = t4_v[0];
            sh.sampled_id  = t4_id[0];
        } else {
            sh.sampled_val = best_v;
            sh.sampled_id  = best_id;
        }
        sh.pad0 = 0;
        sh.pad1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh.top4_val[k] = t4_v[k];
            sh.top4_id[k]  = t4_id[k];
        }
        g_lm_partials[static_cast<size_t>(blockIdx.x) * M + epi_lm] = sh;
    }
}

/* ==================== 3. Generic Fallback (unaligned K not a multiple of 512) ==================== */
template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(256)
k_int8_lm_fallback(
    const __nv_bfloat16 *__restrict__ x,
    const int8_t *__restrict__ w_int8,
    const float *__restrict__ w_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *__restrict__ scfg,
    const int32_t *__restrict__ positions,
    float *__restrict__ d_logits_out
) {
    __shared__ float s_logits[8][kMaxM];
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    float inv_t = 0.0f;
    int32_t my_pos = 0;
    uint64_t seed = 0ULL;
    if (tid < M) {
        inv_t  = scfg ? scfg->inv_temp : 0.0f;
        my_pos = positions ? positions[tid] : (scfg ? (scfg->base_pos + tid) : tid);
        seed   = scfg ? scfg->seed : 0ULL;
    }

    const int tile_step = static_cast<int>(gridDim.x) * 8;
    for (int n0 = static_cast<int>(blockIdx.x) * 8; n0 < V_loc; n0 += tile_step) {
        const int row = n0 + wid;
        if (row < V_loc) {
            const int8_t *wr = w_int8 + static_cast<size_t>(row) * K;
            const float sc = __ldg(w_scale + row);
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16 *xm = x + static_cast<size_t>(m) * K;
                float acc = 0.0f;
                for (int k = lane; k < K; k += 32) {
                    acc = fmaf(static_cast<float>(wr[k]), __bfloat162float(xm[k]), acc);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                }
                if (lane == 0) s_logits[wid][m] = acc * sc;
            }
        }
        __syncthreads();

        if (tid < M) {
            for (int r = 0; r < 8; ++r) {
                const int rg = n0 + r;
                if (rg >= V_loc) break;
                const float y = s_logits[r][tid];
                const int32_t gid = vocab_start + rg;
                if constexpr (WRITE_LOGITS) {
                    d_logits_out[static_cast<size_t>(tid) * V_loc + rg] = y;
                }
                top4_insert(t4_v, t4_id, y, gid);
                if (inv_t > 0.0f) {
                    const float sv = y * inv_t + gumbel_noise(seed, my_pos, gid);
                    if (logit_better(sv, gid, best_v, best_id)) {
                        best_v = sv;
                        best_id = gid;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid < M) {
        TargetTop4Shard sh;
        sh.sampled_val = (inv_t <= 0.0f) ? t4_v[0] : best_v;
        sh.sampled_id  = (inv_t <= 0.0f) ? t4_id[0] : best_id;
        sh.pad0 = 0;
        sh.pad1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh.top4_val[k] = t4_v[k];
            sh.top4_id[k]  = t4_id[k];
        }
        g_lm_partials[static_cast<size_t>(blockIdx.x) * M + tid] = sh;
    }
}

/* ==================== 4. Single-CTA Warp-Shuffle Merge Kernel (1 warp per token m) ==================== */
/*
 * Grid: (1), Block: (32, M) -> reduces [num_ctas, M] partials into TargetTop4Shard[M]
 * (and optional ArgmaxShard[M]) in ~1 us using zero shared memory and exact warp shuffles.
 * Must be launched without PDL overlap so all partials from the GEMV kernel are visible.
 */
__global__ void __launch_bounds__(512)
k_int8_lm_merge_top4(
    int num_ctas,
    int M,
    TargetTop4Shard *__restrict__ out_top4_loc,
    ArgmaxShard16 *__restrict__ out_argmax_loc
) {
    const int lane = static_cast<int>(threadIdx.x); /* 0..31 */
    const int m    = static_cast<int>(threadIdx.y); /* 0..M-1 */
    if (m >= M) return;

    float   best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    for (int c = lane; c < num_ctas; c += 32) {
        const TargetTop4Shard p = g_lm_partials[static_cast<size_t>(c) * M + m];
        if (p.sampled_id != INT32_MAX && logit_better(p.sampled_val, p.sampled_id, best_v, best_id)) {
            best_v = p.sampled_val;
            best_id = p.sampled_id;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            top4_insert(t4_v, t4_id, p.top4_val[k], p.top4_id[k]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (oi != INT32_MAX && logit_better(ov, oi, best_v, best_id)) {
            best_v = ov;
            best_id = oi;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float kv = __shfl_down_sync(0xffffffffu, t4_v[k], off);
            const int32_t ki = __shfl_down_sync(0xffffffffu, t4_id[k], off);
            top4_insert(t4_v, t4_id, kv, ki);
        }
    }

    if (lane == 0) {
        if (out_top4_loc) {
            TargetTop4Shard res;
            res.sampled_val = best_v;
            res.sampled_id  = best_id;
            res.pad0 = 0;
            res.pad1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                res.top4_val[k] = t4_v[k];
                res.top4_id[k]  = t4_id[k];
            }
            out_top4_loc[m] = res;
        }
        if (out_argmax_loc) {
            out_argmax_loc[m].val  = best_v;
            out_argmax_loc[m].id   = best_id;
            out_argmax_loc[m].pad0 = 0;
            out_argmax_loc[m].pad1 = 0;
        }
    }
}

/* ==================== 5. Optional 1-CTA Post-RDMA TP4 Global Top-4 + Sampled Reducer ==================== */
/*
 * Reduces post-AllGather `all_shards[world_size, M]` directly on GPU (zero host sync!) into:
 *   - out_sampled_ids[M] (optional int32 global sampled token IDs)
 *   - out_top4_ids[M, 4] (optional int32 global raw top-4 token IDs descending)
 *   - out_top4_vals[M, 4] (optional float global raw top-4 logits descending)
 */
__global__ void __launch_bounds__(32)
k_int8_lm_reduce_tp4_top4(
    const TargetTop4Shard *__restrict__ all_shards,
    int M,
    int world_size,
    int32_t *__restrict__ out_sampled_ids,
    int32_t *__restrict__ out_top4_ids,
    float *__restrict__ out_top4_vals
) {
    const int m = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    float   best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    for (int r = 0; r < world_size; ++r) {
        const TargetTop4Shard s = all_shards[static_cast<size_t>(r) * M + m];
        if (s.sampled_id != INT32_MAX && logit_better(s.sampled_val, s.sampled_id, best_v, best_id)) {
            best_v = s.sampled_val;
            best_id = s.sampled_id;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            top4_insert(t4_v, t4_id, s.top4_val[k], s.top4_id[k]);
        }
    }

    if (out_sampled_ids) out_sampled_ids[m] = best_id;
    if (out_top4_ids) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) out_top4_ids[static_cast<size_t>(m) * 4 + k] = t4_id[k];
    }
    if (out_top4_vals) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) out_top4_vals[static_cast<size_t>(m) * 4 + k] = t4_v[k];
    }
}

/* ==================== 6. Dispatcher ==================== */
template <bool WRITE_LOGITS>
static inline void dispatch_fused(
    const __nv_bfloat16 *x,
    const int8_t *w_int8,
    const float *w_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *d_sample_cfg,
    const int32_t *d_positions,
    float *d_logits_out,
    TargetTop4Shard *d_top4_loc,
    ArgmaxShard16 *d_argmax_loc,
    cudaStream_t stream,
    int pdl
) {
    if (M <= 0 || M > kMaxM || V_loc <= 0 || K <= 0) return;

    int num_ctas = 0;
    const int eff_pdl = (pdl < 0) ? default_pdl_enabled() : (pdl ? 1 : 0);

    if ((K & 511) != 0) {
        const int max_tiles = (V_loc + 7) / 8;
        num_ctas = (max_tiles < 96) ? max_tiles : 96;
        k_int8_lm_fallback<WRITE_LOGITS><<<dim3(static_cast<unsigned int>(num_ctas)), dim3(256u), 0, stream>>>(
            x, w_int8, w_scale, M, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
    } else if (M <= 4) {
        const int max_pairs = (V_loc + 1) / 2;
        num_ctas = (max_pairs < kMaxPartials) ? max_pairs : kMaxPartials;
        const dim3 grid(static_cast<unsigned int>(num_ctas));
        switch (M) {
            case 1:
                launch_pdl(k_int8_lm_2r_wk8<1, WRITE_LOGITS>, grid, dim3(256u), 0, stream, eff_pdl,
                           x, w_int8, w_scale, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
                break;
            case 2:
                launch_pdl(k_int8_lm_2r_wk8<2, WRITE_LOGITS>, grid, dim3(256u), 0, stream, eff_pdl,
                           x, w_int8, w_scale, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
                break;
            case 3:
                launch_pdl(k_int8_lm_2r_wk8<3, WRITE_LOGITS>, grid, dim3(256u), 0, stream, eff_pdl,
                           x, w_int8, w_scale, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
                break;
            default:
                launch_pdl(k_int8_lm_2r_wk8<4, WRITE_LOGITS>, grid, dim3(256u), 0, stream, eff_pdl,
                           x, w_int8, w_scale, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
                break;
        }
    } else {
        const int max_tiles = (V_loc + 7) / 8;
        num_ctas = (max_tiles < 96) ? max_tiles : 96;
        launch_pdl(
            k_int8_lm_mma_512<WRITE_LOGITS>,
            dim3(static_cast<unsigned int>(num_ctas)), dim3(256u), 0, stream, eff_pdl,
            x, w_int8, w_scale, M, V_loc, K, vocab_start, d_sample_cfg, d_positions, d_logits_out);
    }

    /* Strict stream launch (no PDL) so all CTA partials are complete before merge reads them */
    k_int8_lm_merge_top4<<<dim3(1u), dim3(32u, static_cast<unsigned int>(M)), 0, stream>>>(
        num_ctas, M, d_top4_loc, d_argmax_loc);
}

} /* namespace ergo_int8_lm */

/*
 * Primary entry point: Fused SM121 INT8 LM Head + In-Register Argmax/Gumbel-Max + Raw Top-4 Extraction.
 *   - `d_logits_out`: pass NULL for the zero-DRAM-write fast path; pass `[M, V_loc]` FP32 only when
 *     full logits are explicitly required (e.g. ETAP tap dump).
 *   - `d_top4_loc`:   optional `[M]` TargetTop4Shard output (48 B/row, 16B aligned for RDMA AG).
 *   - `d_argmax_loc`: optional `[M]` ArgmaxShard output (16 B/row, matches engine `d_argmax_loc`).
 *   - `d_sample_cfg`: optional device pointer to `SampleCfg` (`{float inv_temp; int32_t base_pos; uint64_t seed;}`).
 *   - `d_positions`:  optional `[M]` int32 per-row token positions (NULL -> `base_pos + m`).
 */
static inline void ergo_int8_lm_head_fused_sm121(
    const __nv_bfloat16 *x,
    const int8_t *w_int8,
    const float *w_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const void *d_sample_cfg,
    const int32_t *d_positions,
    float *d_logits_out,
    TargetTop4Shard *d_top4_loc,
    void *d_argmax_loc,
    cudaStream_t stream,
    int pdl = -1
) {
    const auto *scfg = static_cast<const ergo_int8_lm::SampleCfg *>(d_sample_cfg);
    auto *amx = static_cast<ergo_int8_lm::ArgmaxShard16 *>(d_argmax_loc);
    if (d_logits_out != nullptr) {
        ergo_int8_lm::dispatch_fused<true>(
            x, w_int8, w_scale, M, V_loc, K, vocab_start, scfg, d_positions,
            d_logits_out, d_top4_loc, amx, stream, pdl);
    } else {
        ergo_int8_lm::dispatch_fused<false>(
            x, w_int8, w_scale, M, V_loc, K, vocab_start, scfg, d_positions,
            nullptr, d_top4_loc, amx, stream, pdl);
    }
}

/* Optional 1-CTA GPU reducer for post-AllGather `d_top4_all[world_size, M]` (M <= 16) */
static inline void ergo_int8_lm_reduce_tp4_top4_gpu(
    const TargetTop4Shard *d_top4_all,
    int M,
    int world_size,
    int32_t *d_out_sampled_ids,
    int32_t *d_out_top4_ids,
    float *d_out_top4_vals,
    cudaStream_t stream
) {
    if (M <= 0 || M > ergo_int8_lm::kMaxM || world_size <= 0) return;
    ergo_int8_lm::k_int8_lm_reduce_tp4_top4<<<dim3(1u), dim3(32u), 0, stream>>>(
        d_top4_all, M, world_size, d_out_sampled_ids, d_out_top4_ids, d_out_top4_vals);
}

/* Host helper to merge post-AllGather `h_top4_all[world_size, M]` into sampled IDs & raw Top-4 */
static inline void ergo_int8_lm_reduce_tp4_top4_host(
    const TargetTop4Shard *h_top4_all,
    int M,
    int world_size,
    int32_t *out_sampled_ids,
    int32_t *out_top4_ids,
    float *out_top4_vals
) {
    for (int m = 0; m < M; ++m) {
        float   best_v = -INFINITY;
        int32_t best_id = INT32_MAX;
        float   t4_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
        for (int r = 0; r < world_size; ++r) {
            const TargetTop4Shard &s = h_top4_all[static_cast<size_t>(r) * M + m];
            if (s.sampled_id != INT32_MAX &&
                ergo_int8_lm::logit_better(s.sampled_val, s.sampled_id, best_v, best_id)) {
                best_v = s.sampled_val;
                best_id = s.sampled_id;
            }
            for (int k = 0; k < 4; ++k) {
                ergo_int8_lm::top4_insert(t4_v, t4_id, s.top4_val[k], s.top4_id[k]);
            }
        }
        if (out_sampled_ids) out_sampled_ids[m] = best_id;
        if (out_top4_ids) {
            for (int k = 0; k < 4; ++k) out_top4_ids[static_cast<size_t>(m) * 4 + k] = t4_id[k];
        }
        if (out_top4_vals) {
            for (int k = 0; k < 4; ++k) out_top4_vals[static_cast<size_t>(m) * 4 + k] = t4_v[k];
        }
    }
}
