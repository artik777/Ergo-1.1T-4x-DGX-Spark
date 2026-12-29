#pragma once
/*
 * exl3_v2_dense_sm121.cuh — Native SM121 (Blackwell GB10) EXL3-v2 (`mul1`, `0x83DCD12D`)
 * Dense 5.0 bpw GEMV, 6.0 bpw Fused LM-Head (Top-4 + Greedy / SplitMix64 Gumbel-Max),
 * and Tensor-Core-Factorized 5.0 bpw -> Row-wise FP8 E4M3 Prefill Dequantizer for
 * Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw.
 *
 * Targets NVIDIA DGX Spark (GB10, sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5x UMA):
 *   1. 5.0 bpw EXL3 `mul1` Dense GEMV (`M = 1..16`, full `mma.m16n8k16` FP16 in 1 weight pass):
 *      - TP4 shapes: wqkv [2560, 8192] (12.5 MiB), wo [8192, 2048] (10 MiB),
 *        shared_up [2048, 8192] (10 MiB, optional fused ReLU^2),
 *        shared_down [8192, 2048] (10 MiB, optional out_row_stride),
 *        L0 up/down [8192, 8192] (40 MiB).
 *      - Overflow-free FP32 `Had128(x * suh)` + dynamic per-row scaling into `[-16, +16]` with
 *        early `griddepcontrol.launch_dependents` so Stage-2 prefetches DRAM weights in parallel.
 *      - Packed 2-K-tile streaming loads (`WN=2, WK=4, KU=2`: 80 uint4s = 1,280 B packed into
 *        just 3 `ldg_stream128` ops/stage, 4x `x_packed` reuse), 3-funnel-shift 5-bit `mul1`
 *        `dp4a.u32.u32` + `__hfma2` decoder, zero `__syncthreads()` in K-loop.
 *      - 100% CUDA-Graph capture/replay safe, zero host sync, zero malloc, STACK:0 LOCAL:0.
 *   2. 6.0 bpw EXL3 `mul1` Fused LM-Head (`N = 65536, K = 8192, M = 1..16`, 384 MiB/rank):
 *      - Persistent 96-CTA (48 SMs x 2 CTAs/SM) dynamic work-stealing loop (`WN=2, WK=4`):
 *        96 uint4s = 1,536 B (2 K-tiles) loaded in 3 100%-full-warp `ldg_stream128` ops/stage
 *        (zero idle lanes, -8 regs vs unpacked KU=2, fits both M<=8 and M=9..16 with 0 spills!).
 *      - Fused in-register/SMEM greedy / SplitMix64 Gumbel-Max + raw Top-4 into
 *        `TargetTop4Shard[M]` (48 B/row, 16B aligned) + optional `ArgmaxShard16[M]` (16 B/row),
 *        writing 0 bytes to `d_logits` on the fast path (optional tap path writes `d_logits_out`).
 *      - 100% CUDA-Graph capture/replay safe, STACK:0 LOCAL:0.
 *   3. Fast 5.0 bpw EXL3 -> Row-wise FP8 E4M3 + F32 scale Dequantizer (`ergo_exl3_5bit_to_fp8_rowwise`)
 *      for Prefill (`M > 16`):
 *      - Reconstructs `W_eff[n, k] = (svh[n] * out_scale) * (Had128 @ W_5bit @ Had128)[k, n] * suh[k]`
 *        using exact Sylvester factorization `H_128 = H_8 (x) H_16`:
 *          * `H_16 @ W_16x16 @ H_16` via 4 native `mma.m16n8k16.f16` Tensor Core instructions/tile
 *          * `H_8` along N and `H_8` along K via packed `__hadd2`/`__hsub2` in registers (ZERO SHFL!)
 *          * Packed FP16x2 Pass-1 `amax` + warp-packed 32-bit SMEM FP8 staging (0 byte-bank conflicts!)
 *          * Vectorized 128-bit cache-streaming `st.global.cs.v4.u32` FP8 stores (preserves L2 trellis!),
 *            STACK:0 LOCAL:0.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include "gumbel.cuh"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define ERGO_EXL3_ACT_NONE  0
#define ERGO_EXL3_ACT_RELU2 1

namespace ergo_exl3_v2 {

static constexpr int   kMaxM          = 16;
static constexpr int   kHadBlock      = 128;
static constexpr int   kMaxLmPartials = 512;
static constexpr float kHad128Scale   = 0.08838834764831845f; /* 1 / sqrt(128) */

enum ActMode : int {
    ACT_NONE  = ERGO_EXL3_ACT_NONE,
    ACT_RELU2 = ERGO_EXL3_ACT_RELU2,
};

/* Exact ABI match with int8_lm_head_fused_sm121.cuh / engine/ergo_engine.cu */
struct alignas(16) TargetTop4Shard {
    float   sampled_val; /*  0: greedy logit (T=0) or Gumbel-Max score (T>0) */
    int32_t sampled_id;  /*  4: global vocab id [vocab_start .. vocab_start + V_loc - 1] */
    int32_t pad0;        /*  8: 0 (ArgmaxShard compatibility padding) */
    int32_t pad1;        /* 12: 0 (ArgmaxShard compatibility padding) */
    float   top4_val[4]; /* 16..31: raw (unperturbed) top-4 logits descending */
    int32_t top4_id[4];  /* 32..47: corresponding global vocab ids */
};
static_assert(sizeof(TargetTop4Shard) == 48, "TargetTop4Shard must be 48 bytes (16B aligned)");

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

/* Per-TU device partials, dynamic work-queue counter for 6-bit LM-Head, and self-resetting
 * split-K tile counters for fused 5-bit GEMV (all .bss zero-init, 100% CUDA-Graph safe). */
static __device__ TargetTop4Shard g_exl3_lm_partials[kMaxLmPartials * kMaxM];
static __device__ uint32_t        g_exl3_lm_next_blk;
static __device__ uint32_t        g_exl3_fused_tile_done[32][128];

static inline int get_fused_tile_done_slot(const void *d_scratch) {
    static const void *s_ptrs[32] = {};
    for (int i = 0; i < 32; ++i) {
        const void *cur = __atomic_load_n(&s_ptrs[i], __ATOMIC_ACQUIRE);
        if (cur == d_scratch) return i;
        if (cur == nullptr) {
            const void *expected = nullptr;
            if (__atomic_compare_exchange_n(
                    &s_ptrs[i], &expected, d_scratch, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                return i;
            }
            if (expected == d_scratch) return i;
        }
    }
    return (int)((((uintptr_t)d_scratch >> 8) * 2654435761u) & 31u);
}

static inline size_t align256(size_t x) {
    return (x + 255u) & ~size_t(255u);
}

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

static __device__ __forceinline__ uint4 ldg_l2_128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ void stg_cs_u4(void *p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

/* ==================== Hadamard-128 & mul1 Decoders ==================== */

static __device__ __forceinline__ float4 had4_f32(float4 v) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    return make_float4(s0 + s1, d0 + d1, s0 - s1, d0 - d1);
}

static __device__ __forceinline__ float4 had128_warp_f32(float4 v, int lane) {
    v = had4_f32(v);
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float px = __shfl_xor_sync(0xffffffffu, v.x, i);
        const float py = __shfl_xor_sync(0xffffffffu, v.y, i);
        const float pz = __shfl_xor_sync(0xffffffffu, v.z, i);
        const float pw = __shfl_xor_sync(0xffffffffu, v.w, i);
        const uint32_t sgn = (lane & i) ? 0x80000000u : 0u;
        v.x = __uint_as_float(__float_as_uint(v.x) ^ sgn) + px;
        v.y = __uint_as_float(__float_as_uint(v.y) ^ sgn) + py;
        v.z = __uint_as_float(__float_as_uint(v.z) ^ sgn) + pz;
        v.w = __uint_as_float(__float_as_uint(v.w) ^ sgn) + pw;
    }
    return make_float4(
        v.x * kHad128Scale,
        v.y * kHad128Scale,
        v.z * kHad128Scale,
        v.w * kHad128Scale);
}

/* Bit-exact exllamav3 mul1 (cb = 2, 0x83DCD12D) 2-weight decoder using SM121 dp4a.u32.u32 + hfma2. */
static __device__ __forceinline__ uint32_t decode_mul1_pair_u32(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * 0x83DCD12Du;
    const uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t sum0, sum1;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum0) : "r"(x0));
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum1) : "r"(x1));
    const __half2 h    = __halves2half2(__ushort_as_half((uint16_t)sum0), __ushort_as_half((uint16_t)sum1));
    const __half2 kinv = __half2half2(__ushort_as_half(0x1eeeu)); /*  1 / 147.7  */
    const __half2 kbia = __half2half2(__ushort_as_half(0xc931u)); /* -10.39      */
    const __half2 res  = __hfma2(h, kinv, kbia);
    return *reinterpret_cast<const uint32_t *>(&res);
}

static __device__ __forceinline__ void dq8_5bit_mul1(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t off, uint2 &b0, uint2 &b1
) {
    const uint32_t a = __funnelshift_l(t1, t0, off);
    const uint32_t b = __funnelshift_l(t2, t1, off);
    const uint32_t s = __funnelshift_l(b, a, 20u);
    uint32_t w1, w2, w3, w5, w6, w7;
    const uint32_t w0 = a >> 16;
    asm("bfe.u32 %0, %1, 11, 16;" : "=r"(w1) : "r"(a));
    asm("bfe.u32 %0, %1,  6, 16;" : "=r"(w2) : "r"(a));
    asm("bfe.u32 %0, %1,  1, 16;" : "=r"(w3) : "r"(a));
    const uint32_t w4 = s >> 16;
    asm("bfe.u32 %0, %1, 11, 16;" : "=r"(w5) : "r"(s));
    asm("bfe.u32 %0, %1,  6, 16;" : "=r"(w6) : "r"(s));
    asm("bfe.u32 %0, %1,  1, 16;" : "=r"(w7) : "r"(s));
    b0.x = decode_mul1_pair_u32(w0, w1);
    b0.y = decode_mul1_pair_u32(w2, w3);
    b1.x = decode_mul1_pair_u32(w4, w5);
    b1.y = decode_mul1_pair_u32(w6, w7);
}

static __device__ __forceinline__ void dq8_6bit_mul1(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t off, uint2 &b0, uint2 &b1
) {
    const uint32_t a = __funnelshift_l(t1, t0, off);
    const uint32_t b = __funnelshift_l(t2, t1, off);
    const uint32_t s = __funnelshift_l(b, a, 18u);
    uint32_t w1, w2, w4, w5, w6, w7;
    const uint32_t w0 = a >> 16;
    asm("bfe.u32 %0, %1, 10, 16;" : "=r"(w1) : "r"(a));
    asm("bfe.u32 %0, %1,  4, 16;" : "=r"(w2) : "r"(a));
    const uint32_t w3 = s >> 16;
    asm("bfe.u32 %0, %1, 10, 16;" : "=r"(w4) : "r"(s));
    asm("bfe.u32 %0, %1,  4, 16;" : "=r"(w5) : "r"(s));
    asm("bfe.u32 %0, %1, 12, 16;" : "=r"(w6) : "r"(b));
    asm("bfe.u32 %0, %1,  6, 16;" : "=r"(w7) : "r"(b));
    b0.x = decode_mul1_pair_u32(w0, w1);
    b0.y = decode_mul1_pair_u32(w2, w3);
    b1.x = decode_mul1_pair_u32(w4, w5);
    b1.y = decode_mul1_pair_u32(w6, w7);
}

/* ==================== Blackwell SM121 FP16 MMA ==================== */

static __device__ __forceinline__ void mma_m16n8k16_f16_top8(
    float &c0, float &c1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1
) {
    asm("{ .reg .f32 d2, d3;\n"
        "  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, d2, d3}, {%2, 0, %3, 0}, {%4, %5}, {%0, %1, 0.0, 0.0}; }\n"
        : "+f"(c0), "+f"(c1)
        : "r"(a0), "r"(a2), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m16n8k16_f16_full16(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m16n8k16_f16_acc16_zero(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const uint32_t z = 0u;
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %8};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

/* ==================== Exact Sampling & Top-4 Helpers ==================== */

static __device__ __forceinline__ float gumbel_noise(uint64_t seed, int32_t pos, int32_t vid) {
    uint64_t x = seed ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL)
                      ^ ((uint64_t)(uint32_t)vid * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return ergo_gumbel_from_hash(x);
}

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

/* ==================== Scratch Layout & Split-K Policy ==================== */

static inline int select_split_k_5bit(int N, int K, int M) {
    (void)M;
    const int n_blocks = N / kHadBlock; /* 16 (2048), 20 (2560), 64 (8192) */
    const int k_tiles  = K / 16;        /* 128 (2048), 512 (8192) */
    int sk = 1;
    if (n_blocks <= 16) {
        sk = 6; /* shared_up [2048, 8192]: 96 CTAs = 2.000 CTAs/SM (0% wave tail) for ALL M=1..16 */
    } else if (n_blocks <= 24) {
        sk = 4; /* wqkv [2560, 8192]: 80 CTAs (1 wave, beats sk=5/7 across ALL M=1..16) */
    } else if (n_blocks <= 40) {
        sk = 3; /* 32 * 3 = 96 CTAs */
    } else if (K >= 8192) {
        sk = 3; /* L0_up/L0_down [8192, 8192]: 192 CTAs = 4.000 CTAs/SM (0% wave tail) */
    } else {
        sk = 3; /* wo/shared_down [8192, 2048]: 192 CTAs (4-warp WK=2) = 4.000 CTAs/SM (0% wave tail) */
    }
    while (sk > 1 && (k_tiles / sk) < 16) {
        --sk;
    }
    return sk;
}

struct ScratchLayout {
    size_t off_x_lo;      /* [K/16, 32] uint2  = 16 * K bytes (rows 0..7) */
    size_t off_x_hi;      /* [K/16, 32] uint2  = 16 * K bytes (rows 8..15, used when M > 8) */
    size_t off_row_scale; /* [16] float        = 64 bytes */
    size_t off_tile_done; /* [N/128] uint32_t  */
    size_t off_partial;   /* [split_k * M * N] float (only used when split_k > 1) */
    size_t total_bytes;
};

static inline ScratchLayout compute_scratch_layout(int M, int N, int K, int split_k) {
    ScratchLayout l{};
    size_t off = 0;
    const size_t x_plane = align256((size_t)(K / 16) * 32u * sizeof(uint2));
    l.off_x_lo = off;
    off += x_plane;
    l.off_x_hi = off;
    if (M > 8) {
        off += x_plane;
    }
    l.off_row_scale = off;
    off += align256((size_t)kMaxM * sizeof(float));
    l.off_tile_done = off;
    off += align256((size_t)(N / kHadBlock) * sizeof(uint32_t));
    l.off_partial = off;
    if (split_k > 1) {
        off += align256((size_t)split_k * (size_t)M * (size_t)N * sizeof(float));
    }
    l.total_bytes = off;
    return l;
}

/* ==================== Stage 1: Input Rotation + m16n8k16 Lane Packing (M = 1..16) ==================== */
__global__ void __launch_bounds__(512) k_exl3_v2_rot_pack_input(
    const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ suh,
    uint2 *__restrict__ x_lo,
    uint2 *__restrict__ x_hi,
    float *__restrict__ row_scale,
    uint32_t *__restrict__ tile_done,
    int M,
    int K,
    int num_n_blocks,
    int reset_lm_queue
) {
    pdl_launch_dependents();

    const int m    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (m == 0) {
        if (tile_done) {
            for (int i = tid; i < num_n_blocks; i += 512) {
                tile_done[i] = 0u;
            }
        }
        if (reset_lm_queue && tid == 0) {
            g_exl3_lm_next_blk = 0u;
        }
    }

    uint2 *const dst_plane = (m < 8) ? x_lo : x_hi;
    const int m_loc        = m & 7;
    const int n_kt         = K >> 4;

    if (m >= M) {
        const int total_slots = n_kt * 4;
        for (int idx = tid; idx < total_slots; idx += 512) {
            const int kt = idx >> 2;
            const int t  = idx & 3;
            dst_plane[kt * 32 + m_loc * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scale[m] = 0.0f;
        return;
    }

    const int n_had = K >> 7;
    const __nv_bfloat16 *x_row = x + (size_t)m * (size_t)K;

    __shared__ float smem_max[16];
    float local_amax = 0.0f;

    if (n_had <= 64) {
        float4 reg_h[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int ht = wid + it * 16;
            if (ht < n_had) {
                const int col = ht * 128 + lane * 4;
                const uint2 xr = __ldg(reinterpret_cast<const uint2 *>(x_row + col));
                const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(suh + col));
                const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xr);
                const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
                const float2 xf0 = __bfloat1622float2(xb[0]);
                const float2 xf1 = __bfloat1622float2(xb[1]);
                const float2 sf0 = __half22float2(sh[0]);
                const float2 sf1 = __half22float2(sh[1]);
                float4 v = make_float4(xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y);
                v = had128_warp_f32(v, lane);
                reg_h[it] = v;
                const float m01 = fmaxf(fabsf(v.x), fabsf(v.y));
                const float m23 = fmaxf(fabsf(v.z), fabsf(v.w));
                local_amax = fmaxf(local_amax, fmaxf(m01, m23));
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
        }
        if (lane == 0) smem_max[wid] = local_amax;
        __syncthreads();

        float row_amax = smem_max[lane & 15];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
        }
        const float r_scale   = (row_amax > 0.0f) ? (row_amax * (1.0f / 16.0f)) : 1.0f;
        const float inv_scale = (row_amax > 0.0f) ? (16.0f / row_amax) : 0.0f;
        if (tid == 0) row_scale[m] = r_scale;

        const int sub = lane & 3;
        const int t   = ((sub & 1) << 1) | (sub >> 1);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int ht = wid + it * 16;
            if (ht < n_had) {
                const float4 v = reg_h[it];
                const __half2 hp0 = __floats2half2_rn(v.x * inv_scale, v.y * inv_scale);
                const __half2 hp1 = __floats2half2_rn(v.z * inv_scale, v.w * inv_scale);
                const uint32_t h01 = *reinterpret_cast<const uint32_t *>(&hp0);
                const uint32_t h23 = *reinterpret_cast<const uint32_t *>(&hp1);
                const uint32_t p01 = __shfl_xor_sync(0xffffffffu, h01, 2);
                const uint32_t p23 = __shfl_xor_sync(0xffffffffu, h23, 2);
                const uint32_t a0  = (sub < 2) ? h01 : p23;
                const uint32_t a2  = (sub < 2) ? p01 : h23;
                const int kt = ht * 8 + (lane >> 2);
                dst_plane[kt * 32 + m_loc * 4 + t] = make_uint2(a0, a2);
            }
        }
    } else {
        for (int ht = wid; ht < n_had; ht += 16) {
            const int col = ht * 128 + lane * 4;
            const uint2 xr = __ldg(reinterpret_cast<const uint2 *>(x_row + col));
            const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(suh + col));
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xr);
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 xf0 = __bfloat1622float2(xb[0]);
            const float2 xf1 = __bfloat1622float2(xb[1]);
            const float2 sf0 = __half22float2(sh[0]);
            const float2 sf1 = __half22float2(sh[1]);
            float4 v = make_float4(xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y);
            v = had128_warp_f32(v, lane);
            const float m01 = fmaxf(fabsf(v.x), fabsf(v.y));
            const float m23 = fmaxf(fabsf(v.z), fabsf(v.w));
            local_amax = fmaxf(local_amax, fmaxf(m01, m23));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
        }
        if (lane == 0) smem_max[wid] = local_amax;
        __syncthreads();

        float row_amax = smem_max[lane & 15];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
        }
        const float r_scale   = (row_amax > 0.0f) ? (row_amax * (1.0f / 16.0f)) : 1.0f;
        const float inv_scale = (row_amax > 0.0f) ? (16.0f / row_amax) : 0.0f;
        if (tid == 0) row_scale[m] = r_scale;

        const int sub = lane & 3;
        const int t   = ((sub & 1) << 1) | (sub >> 1);
        for (int ht = wid; ht < n_had; ht += 16) {
            const int col = ht * 128 + lane * 4;
            const uint2 xr = __ldg(reinterpret_cast<const uint2 *>(x_row + col));
            const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(suh + col));
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xr);
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 xf0 = __bfloat1622float2(xb[0]);
            const float2 xf1 = __bfloat1622float2(xb[1]);
            const float2 sf0 = __half22float2(sh[0]);
            const float2 sf1 = __half22float2(sh[1]);
            float4 v = make_float4(xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y);
            v = had128_warp_f32(v, lane);
            const __half2 hp0 = __floats2half2_rn(v.x * inv_scale, v.y * inv_scale);
            const __half2 hp1 = __floats2half2_rn(v.z * inv_scale, v.w * inv_scale);
            const uint32_t h01 = *reinterpret_cast<const uint32_t *>(&hp0);
            const uint32_t h23 = *reinterpret_cast<const uint32_t *>(&hp1);
            const uint32_t p01 = __shfl_xor_sync(0xffffffffu, h01, 2);
            const uint32_t p23 = __shfl_xor_sync(0xffffffffu, h23, 2);
            const uint32_t a0  = (sub < 2) ? h01 : p23;
            const uint32_t a2  = (sub < 2) ? p01 : h23;
            const int kt = ht * 8 + (lane >> 2);
            dst_plane[kt * 32 + m_loc * 4 + t] = make_uint2(a0, a2);
        }
    }
}

/* ==================== Deliverable 1: 5.0 bpw EXL3 `mul1` Dense GEMV (M = 1..16) ==================== */

template <int ACT_MODE>
static __device__ __forceinline__ float apply_act(float v) {
    if constexpr (ACT_MODE == ACT_RELU2) {
        return (v > 0.0f) ? (v * v) : 0.0f;
    } else {
        return v;
    }
}

/* Packed 2-K-tile buffer for 5-bit (2 * 40 = 80 uint4s in 3 streaming loads, 24 regs vs 32). */
struct TileBuf5x2 {
    uint4 a0;   /* lanes 0..31 -> kt+0 u4[0..31] (512 B = 4 cache lines) */
    uint4 a1;   /* lanes 0..31 -> kt+1 u4[0..31] (512 B = 4 cache lines) */
    uint4 tail; /* lanes 0..7  -> kt+0 u4[32..39], lanes 8..15 -> kt+1 u4[32..39] */
};

static __device__ __forceinline__ void bar_sync_64_const(int wi_k) {
    if (wi_k == 0)      asm volatile("bar.sync 1, 64;" ::: "memory");
    else if (wi_k == 1) asm volatile("bar.sync 2, 64;" ::: "memory");
    else if (wi_k == 2) asm volatile("bar.sync 3, 64;" ::: "memory");
    else                asm volatile("bar.sync 4, 64;" ::: "memory");
}

static __device__ __forceinline__ uint32_t load_next_uma_tx_seq(const uint32_t *d_gpu_sync) {
    uint32_t cur;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
    return cur + 1u;
}

static __device__ __forceinline__ void ring_uma_doorbell_last_cta(
    volatile uint32_t *ctrl_u32,
    uint32_t *d_gpu_sync,
    uint32_t next_seq,
    uint32_t slot,
    uint32_t ring_op,
    uint32_t ring_nbytes,
    uint32_t total_output_ctas
) {
    __threadfence_system();
    const uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
    if (prev + 1u == total_output_ctas) {
        atomicExch(&d_gpu_sync[2], 0u);
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq) : "memory");
        ctrl_u32[1] = ring_op;     /* ControlBlock::op_kind */
        ctrl_u32[2] = ring_nbytes; /* ControlBlock::nbytes  */
        ctrl_u32[3] = slot;        /* ControlBlock::slot    */
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ctrl_u32 + 0), "r"(next_seq) : "memory");
    }
}

template <bool FULL16, bool SPLIT_K, int ACT_MODE>
__global__ void __launch_bounds__(256, 2) k_exl3_5bit_mul1_gemv(
    const uint2 *__restrict__ x_lo,
    const uint2 *__restrict__ x_hi,
    const float *__restrict__ row_scale,
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ svh,
    float out_scale,
    float *__restrict__ partial,
    uint32_t *__restrict__ tile_done,
    __nv_bfloat16 *__restrict__ out,
    int out_row_stride,
    int M,
    int N,
    int K,
    int split_k,
    uint8_t *__restrict__ tx_base,
    uint32_t *__restrict__ d_gpu_sync,
    size_t tx_slot_stride,
    size_t tx_slot_offset,
    volatile uint32_t *ctrl_u32,
    uint32_t ring_op,
    uint32_t ring_nbytes
) {
    constexpr int WK      = 4;
    constexpr int WARPS   = 8;
    constexpr int MAX_R   = FULL16 ? 16 : 8;
    constexpr int ACC_LEN = FULL16 ? 4 : 2;

    union SmemUnion {
        uint4 b_stage[WARPS][40];         /* 8 * 640 B = 5,120 B */
        float red[WK][MAX_R][128];        /* 16,384 B (TOP8) or 32,768 B (FULL16) */
    };
    __shared__ SmemUnion smem;
    __shared__ int s_is_last;
    __shared__ uint32_t s_next_seq;
    __shared__ uint32_t s_tx_slot;

    const int wid   = (int)threadIdx.x >> 5;
    const int lane  = (int)threadIdx.x & 31;
    const int wi_n  = wid & 1;   /* 0..1 */
    const int wi_k  = wid >> 1;  /* 0..3 */
    const int blk_n = (int)blockIdx.x;
    const int sk    = (int)blockIdx.y;

    /* Pair-aligned K-tile partitioning (K % 128 == 0 -> ktp_total % 4 == 0 -> kt1 - kt0 always even). */
    const int ktp_total   = K >> 5;
    const int ktp_cta_beg = SPLIT_K ? (ktp_total * sk) / split_k : 0;
    const int ktp_cta_end = SPLIT_K ? (ktp_total * (sk + 1)) / split_k : ktp_total;
    const int ktp_cta_len = ktp_cta_end - ktp_cta_beg;
    const int kt0         = (ktp_cta_beg + (ktp_cta_len * wi_k) / WK) << 1;
    const int kt1         = (ktp_cta_beg + (ktp_cta_len * (wi_k + 1)) / WK) << 1;

    const uint32_t s0_5  = (40u * (uint32_t)lane + 1269u) % 1280u;
    const uint32_t i0_5  = s0_5 >> 5;
    const uint32_t i1_5  = (i0_5 + 1u == 40u) ? 0u : (i0_5 + 1u);
    const uint32_t i2_5  = (i1_5 + 1u == 40u) ? 0u : (i1_5 + 1u);
    const uint32_t off_5 = s0_5 & 31u;

    const uint32_t k_stride_u4  = (uint32_t)(N >> 4) * 10u;
    const uint4 *const w_base   = trellis_u4 + (size_t)(blk_n * 80 + wi_n * 40);
    uint4 *const my_smem_u4     = smem.b_stage[wid];
    uint32_t *const my_smem_u32 = reinterpret_cast<uint32_t *>(my_smem_u4);

    /* Packed 3rd load offset: lanes 0..7 -> kt+0[32..39], lanes 8..15 -> kt+1[32..39]. */
    const uint32_t tail_off_u4 = (lane < 8)
        ? (uint32_t)(32 + lane)
        : (k_stride_u4 + (uint32_t)(32 + (lane - 8)));

    float acc[4][2][ACC_LEN];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < ACC_LEN; ++r) acc[nt][h][r] = 0.0f;
        }
    }

    auto issue_pair = [&](TileBuf5x2 &buf, int kt_base) {
        const uint4 *p0 = w_base + (size_t)kt_base * k_stride_u4;
        buf.a0 = ldg_stream128(p0 + lane);
        if (lane < 16) {
            buf.tail = ldg_stream128(p0 + tail_off_u4);
        }
        buf.a1 = ldg_stream128(p0 + k_stride_u4 + lane);
    };

    auto compute_one = [&](int kt) {
        const uint2 a_lo = __ldg(x_lo + kt * 32 + lane);
        uint2 a_hi = make_uint2(0u, 0u);
        if constexpr (FULL16) {
            a_hi = __ldg(x_hi + kt * 32 + lane);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t *tile = my_smem_u32 + nt * 40;
            uint2 b0, b1;
            dq8_5bit_mul1(tile[i0_5], tile[i1_5], tile[i2_5], off_5, b0, b1);
            if constexpr (!FULL16) {
                mma_m16n8k16_f16_top8(acc[nt][0][0], acc[nt][0][1], a_lo.x, a_lo.y, b0.x, b0.y);
                mma_m16n8k16_f16_top8(acc[nt][1][0], acc[nt][1][1], a_lo.x, a_lo.y, b1.x, b1.y);
            } else {
                mma_m16n8k16_f16_full16(
                    acc[nt][0][0], acc[nt][0][1], acc[nt][0][2], acc[nt][0][3],
                    a_lo.x, a_hi.x, a_lo.y, a_hi.y, b0.x, b0.y);
                mma_m16n8k16_f16_full16(
                    acc[nt][1][0], acc[nt][1][1], acc[nt][1][2], acc[nt][1][3],
                    a_lo.x, a_hi.x, a_lo.y, a_hi.y, b1.x, b1.y);
            }
        }
    };

    auto compute_pair = [&](const TileBuf5x2 &buf, int kt_base) {
        __syncwarp();
        my_smem_u4[lane] = buf.a0;
        if (lane < 8) my_smem_u4[32 + lane] = buf.tail;
        __syncwarp();
        compute_one(kt_base);
        __syncwarp();
        my_smem_u4[lane] = buf.a1;
        if (lane >= 8 && lane < 16) my_smem_u4[32 + (lane - 8)] = buf.tail;
        __syncwarp();
        compute_one(kt_base + 1);
    };

    if (kt0 < kt1) {
        TileBuf5x2 buf_a, buf_b;
        issue_pair(buf_a, kt0);
        pdl_wait();
        int kt = kt0;
        for (; kt + 4 < kt1; kt += 4) {
            issue_pair(buf_b, kt + 2);
            compute_pair(buf_a, kt);
            issue_pair(buf_a, kt + 4);
            compute_pair(buf_b, kt + 2);
        }
        if (kt + 2 < kt1) {
            issue_pair(buf_b, kt + 2);
            compute_pair(buf_a, kt);
            compute_pair(buf_b, kt + 2);
        } else {
            compute_pair(buf_a, kt);
        }
    } else {
        pdl_wait();
    }

    __syncthreads();

    const int row = lane >> 2;
    const int t   = lane & 3;
    const int row_swz = (row & 3) * 8;
    if (row < M) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                *reinterpret_cast<float2 *>(&smem.red[wi_k][row][col ^ row_swz]) =
                    make_float2(acc[nt][h][0], acc[nt][h][1]);
            }
        }
    }
    if constexpr (FULL16) {
        if (row + 8 < M) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                    *reinterpret_cast<float2 *>(&smem.red[wi_k][row + 8][col ^ row_swz]) =
                        make_float2(acc[nt][h][2], acc[nt][h][3]);
                }
            }
        }
    }
    if constexpr (!SPLIT_K) {
        if (threadIdx.x == 0 && tx_base && d_gpu_sync) {
            const uint32_t nseq = load_next_uma_tx_seq(d_gpu_sync);
            s_next_seq = nseq;
            s_tx_slot  = nseq & 1u;
        }
    }
    __syncthreads();

    const int n0 = blk_n * 128;
    if constexpr (!SPLIT_K) {
        if (!ctrl_u32) pdl_launch_dependents();
        __nv_bfloat16 *const dst_out = (tx_base && d_gpu_sync)
            ? reinterpret_cast<__nv_bfloat16 *>(tx_base + (size_t)s_tx_slot * tx_slot_stride + tx_slot_offset)
            : out;
        const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
        const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
        const float2 s01 = __half22float2(sh[0]);
        const float2 s23 = __half22float2(sh[1]);
        #pragma unroll
        for (int pass = 0; pass < (FULL16 ? 2 : 1); ++pass) {
            const int m = wid + pass * 8;
            if (m < M) {
                const int swz_col = (lane * 4) ^ ((m & 3) * 8);
                float4 sum = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
                #pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const float4 v = *reinterpret_cast<const float4 *>(&smem.red[k][m][swz_col]);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 h = had128_warp_f32(sum, lane);
                const float sc = row_scale[m] * out_scale;
                const float y0 = apply_act<ACT_MODE>(h.x * s01.x * sc);
                const float y1 = apply_act<ACT_MODE>(h.y * s01.y * sc);
                const float y2 = apply_act<ACT_MODE>(h.z * s23.x * sc);
                const float y3 = apply_act<ACT_MODE>(h.w * s23.y * sc);
                const __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1);
                const __nv_bfloat162 o23 = __floats2bfloat162_rn(y2, y3);
                uint2 packed_out;
                packed_out.x = *reinterpret_cast<const uint32_t *>(&o01);
                packed_out.y = *reinterpret_cast<const uint32_t *>(&o23);
                *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)out_row_stride + n0 + lane * 4) = packed_out;
            }
        }
        if (ctrl_u32 && tx_base && d_gpu_sync) {
            __syncthreads();
            if (threadIdx.x == 0) {
                ring_uma_doorbell_last_cta(ctrl_u32, d_gpu_sync, s_next_seq, s_tx_slot, ring_op, ring_nbytes, gridDim.x);
            }
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < (FULL16 ? 2 : 1); ++pass) {
            const int m = wid + pass * 8;
            if (m < M) {
                const int swz_col = (lane * 4) ^ ((m & 3) * 8);
                float4 sum = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
                #pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const float4 v = *reinterpret_cast<const float4 *>(&smem.red[k][m][swz_col]);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const size_t p_off = ((size_t)sk * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
                *reinterpret_cast<float4 *>(partial + p_off) = sum;
            }
        }
        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            const uint32_t prev = atomicAdd(&tile_done[blk_n], 1u);
            const int is_last = (prev == (uint32_t)(split_k - 1)) ? 1 : 0;
            s_is_last = is_last;
            if (is_last && tx_base && d_gpu_sync) {
                const uint32_t nseq = load_next_uma_tx_seq(d_gpu_sync);
                s_next_seq = nseq;
                s_tx_slot  = nseq & 1u;
            }
        }
        __syncthreads();

        if (s_is_last) {
            if (!ctrl_u32) pdl_launch_dependents();
            __nv_bfloat16 *const dst_out = (tx_base && d_gpu_sync)
                ? reinterpret_cast<__nv_bfloat16 *>(tx_base + (size_t)s_tx_slot * tx_slot_stride + tx_slot_offset)
                : out;
            const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 s01 = __half22float2(sh[0]);
            const float2 s23 = __half22float2(sh[1]);
            #pragma unroll
            for (int pass = 0; pass < (FULL16 ? 2 : 1); ++pass) {
                const int m = wid + pass * 8;
                if (m < M) {
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < split_k; ++s) {
                        const size_t p_off = ((size_t)s * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
                        const float4 v = *reinterpret_cast<const float4 *>(partial + p_off);
                        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                    }
                    const float4 h = had128_warp_f32(sum, lane);
                    const float sc = row_scale[m] * out_scale;
                    const float y0 = apply_act<ACT_MODE>(h.x * s01.x * sc);
                    const float y1 = apply_act<ACT_MODE>(h.y * s01.y * sc);
                    const float y2 = apply_act<ACT_MODE>(h.z * s23.x * sc);
                    const float y3 = apply_act<ACT_MODE>(h.w * s23.y * sc);
                    const __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1);
                    const __nv_bfloat162 o23 = __floats2bfloat162_rn(y2, y3);
                    uint2 packed_out;
                    packed_out.x = *reinterpret_cast<const uint32_t *>(&o01);
                    packed_out.y = *reinterpret_cast<const uint32_t *>(&o23);
                    *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)out_row_stride + n0 + lane * 4) = packed_out;
                }
            }
            if (ctrl_u32 && tx_base && d_gpu_sync) {
                __syncthreads();
                if (threadIdx.x == 0) {
                    ring_uma_doorbell_last_cta(ctrl_u32, d_gpu_sync, s_next_seq, s_tx_slot, ring_op, ring_nbytes, gridDim.x);
                }
            }
        }
    }
}

/*
 * Single-launch 5.0 bpw EXL3 `mul1` Dense GEMV with fused streaming per-Had128-block
 * `Had128(x * suh)` + dynamic per-row FP16 scaling + `TileBuf5x2` 3-load pipeline.
 * Eliminates `k_exl3_v2_rot_pack_input` launches and `pdl_wait` stalls while keeping
 * SMEM <= 16/32 KiB (2 CTAs/SM), 5 hardware barriers, and STACK:0 LOCAL:0.
 */
template <bool FULL16, bool SPLIT_K, int ACT_MODE, int WK = 4>
__global__ void __launch_bounds__(2 * WK * 32, 8 / WK) k_exl3_5bit_mul1_gemv_fused(
    const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ suh,
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ svh,
    float out_scale,
    float *__restrict__ partial,
    int tile_done_slot,
    __nv_bfloat16 *__restrict__ out,
    int out_row_stride,
    int M,
    int N,
    int K,
    int split_k,
    uint8_t *__restrict__ tx_base,
    uint32_t *__restrict__ d_gpu_sync,
    size_t tx_slot_stride,
    size_t tx_slot_offset,
    volatile uint32_t *ctrl_u32,
    uint32_t ring_op,
    uint32_t ring_nbytes
) {
    constexpr int WARPS           = 2 * WK;
    constexpr int MAX_R           = FULL16 ? 16 : 8;
    constexpr int ACC_LEN         = FULL16 ? 4 : 2;
    constexpr int EPILOGUE_PASSES = (MAX_R + WARPS - 1) / WARPS;

    union SmemUnion {
        struct {
            uint4 b_stage[WARPS][40];                            /* 2,560 B (WK=2) or 5,120 B (WK=4) */
            uint2 x_lo[WK][8 * 32];                              /* 4,096 B (WK=2) or 8,192 B (WK=4) */
            uint2 x_hi[FULL16 ? WK : 1][FULL16 ? (8 * 32) : 1];  /*     8 B or 4,096 / 8,192 B */
            float sc_cur[WK][MAX_R];                             /*    64..256 B */
            float inv_cur[WK][MAX_R];                            /*    64..256 B */
            float sc_prev[WK][MAX_R];                            /*    64..256 B */
            int   need_res[WK][2];                               /*    16..32 B */
        } kloop;
        float red[WK][MAX_R][128];                               /* 8,192 / 16,384 B (WK=2) or 16,384 / 32,768 B (WK=4) */
    };
    __shared__ SmemUnion smem;
    __shared__ int s_is_last;
    __shared__ uint32_t s_next_seq;
    __shared__ uint32_t s_tx_slot;

    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int wi_n  = wid & 1;   /* 0..1 */
    const int wi_k  = wid >> 1;  /* 0..3 */
    const int blk_n = (int)blockIdx.x;
    const int sk    = (int)blockIdx.y;

    const int ht_total   = K >> 7;
    const int ht_cta_beg = SPLIT_K ? (ht_total * sk) / split_k : 0;
    const int ht_cta_end = SPLIT_K ? (ht_total * (sk + 1)) / split_k : ht_total;
    const int ht_cta_len = ht_cta_end - ht_cta_beg;
    const int ht0        = ht_cta_beg + (ht_cta_len * wi_k) / WK;
    const int ht1        = ht_cta_beg + (ht_cta_len * (wi_k + 1)) / WK;

    const uint32_t s0_5  = (40u * (uint32_t)lane + 1269u) % 1280u;
    const uint32_t i0_5  = s0_5 >> 5;
    const uint32_t i1_5  = (i0_5 + 1u == 40u) ? 0u : (i0_5 + 1u);
    const uint32_t i2_5  = (i1_5 + 1u == 40u) ? 0u : (i1_5 + 1u);
    const uint32_t off_5 = s0_5 & 31u;

    const uint32_t k_stride_u4  = (uint32_t)(N >> 4) * 10u;
    const uint4 *const w_base   = trellis_u4 + (size_t)(blk_n * 80 + wi_n * 40);
    uint4 *const my_smem_u4     = smem.kloop.b_stage[wid];
    uint32_t *const my_smem_u32 = reinterpret_cast<uint32_t *>(my_smem_u4);
    uint2 *const my_x_lo        = smem.kloop.x_lo[wi_k];
    uint2 *const my_x_hi        = FULL16 ? smem.kloop.x_hi[wi_k] : nullptr;

    const uint32_t tail_off_u4 = (lane < 8)
        ? (uint32_t)(32 + lane)
        : (k_stride_u4 + (uint32_t)(32 + (lane - 8)));

    float acc[4][2][ACC_LEN];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < ACC_LEN; ++r) acc[nt][h][r] = 0.0f;
        }
    }

    auto issue_pair = [&](TileBuf5x2 &buf, int kt_base) {
        const uint4 *p0 = w_base + (size_t)kt_base * k_stride_u4;
        buf.a0 = ldg_stream128(p0 + lane);
        if (lane < 16) {
            buf.tail = ldg_stream128(p0 + tail_off_u4);
        }
        buf.a1 = ldg_stream128(p0 + k_stride_u4 + lane);
    };

    auto compute_one = [&](int kt_loc) {
        const uint2 a_lo = my_x_lo[kt_loc * 32 + lane];
        uint2 a_hi = make_uint2(0u, 0u);
        if constexpr (FULL16) {
            a_hi = my_x_hi[kt_loc * 32 + lane];
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t *tile = my_smem_u32 + nt * 40;
            uint2 b0, b1;
            dq8_5bit_mul1(tile[i0_5], tile[i1_5], tile[i2_5], off_5, b0, b1);
            if constexpr (!FULL16) {
                mma_m16n8k16_f16_top8(acc[nt][0][0], acc[nt][0][1], a_lo.x, a_lo.y, b0.x, b0.y);
                mma_m16n8k16_f16_top8(acc[nt][1][0], acc[nt][1][1], a_lo.x, a_lo.y, b1.x, b1.y);
            } else {
                mma_m16n8k16_f16_full16(
                    acc[nt][0][0], acc[nt][0][1], acc[nt][0][2], acc[nt][0][3],
                    a_lo.x, a_hi.x, a_lo.y, a_hi.y, b0.x, b0.y);
                mma_m16n8k16_f16_full16(
                    acc[nt][1][0], acc[nt][1][1], acc[nt][1][2], acc[nt][1][3],
                    a_lo.x, a_hi.x, a_lo.y, a_hi.y, b1.x, b1.y);
            }
        }
    };

    auto compute_pair = [&](const TileBuf5x2 &buf, int kt_loc_base) {
        __syncwarp();
        my_smem_u4[lane] = buf.a0;
        if (lane < 8) my_smem_u4[32 + lane] = buf.tail;
        __syncwarp();
        compute_one(kt_loc_base);
        __syncwarp();
        my_smem_u4[lane] = buf.a1;
        if (lane >= 8 && lane < 16) my_smem_u4[32 + (lane - 8)] = buf.tail;
        __syncwarp();
        compute_one(kt_loc_base + 1);
    };

    const int sub      = lane & 3;
    const int t_pack   = ((sub & 1) << 1) | (sub >> 1);
    const int kt_in_ht = lane >> 2;

    TileBuf5x2 buf_a, buf_b;
    if (ht0 < ht1) {
        issue_pair(buf_a, ht0 << 3);
    }
    pdl_wait();

    for (int ht = ht0; ht < ht1; ++ht) {
        const int kt_b = ht << 3;
        const int col  = ht * 128 + lane * 4;
        const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(suh + col));
        const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
        const float2 sf0 = __half22float2(sh[0]);
        const float2 sf1 = __half22float2(sh[1]);

        if (ht > ht0 && lane == 0) {
            smem.kloop.need_res[wi_k][wi_n] = 0;
        }

        for (int m = wi_n; m < M; m += 2) {
            const uint2 xr = __ldg(reinterpret_cast<const uint2 *>(x + (size_t)m * (size_t)K + col));
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xr);
            const float2 xf0 = __bfloat1622float2(xb[0]);
            const float2 xf1 = __bfloat1622float2(xb[1]);
            float4 v = make_float4(xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y);
            v = had128_warp_f32(v, lane);

            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }

            float inv_scale;
            if (ht == ht0) {
                const float r_scale = (amax > 0.0f) ? (amax * (1.0f / 16.0f)) : 0.0f;
                inv_scale = (amax > 0.0f) ? (16.0f / amax) : 0.0f;
                if (lane == 0) {
                    smem.kloop.sc_cur[wi_k][m]  = r_scale;
                    smem.kloop.inv_cur[wi_k][m] = inv_scale;
                }
            } else {
                const float old_sc = smem.kloop.sc_cur[wi_k][m];
                if (old_sc > 0.0f && amax <= 64.0f * old_sc && (amax == 0.0f || amax >= 0.0625f * old_sc)) {
                    inv_scale = smem.kloop.inv_cur[wi_k][m];
                    if (lane == 0) smem.kloop.sc_prev[wi_k][m] = old_sc;
                } else {
                    const float r_scale = (amax > 0.0f) ? (amax * (1.0f / 16.0f)) : 0.0f;
                    inv_scale = (amax > 0.0f) ? (16.0f / amax) : 0.0f;
                    if (lane == 0) {
                        smem.kloop.sc_prev[wi_k][m] = old_sc;
                        if (r_scale > 0.0f) {
                            smem.kloop.sc_cur[wi_k][m]       = r_scale;
                            smem.kloop.inv_cur[wi_k][m]      = inv_scale;
                            smem.kloop.need_res[wi_k][wi_n]  = 1;
                        }
                    }
                }
            }

            const __half2 hp0 = __floats2half2_rn(v.x * inv_scale, v.y * inv_scale);
            const __half2 hp1 = __floats2half2_rn(v.z * inv_scale, v.w * inv_scale);
            const uint32_t h01 = *reinterpret_cast<const uint32_t *>(&hp0);
            const uint32_t h23 = *reinterpret_cast<const uint32_t *>(&hp1);
            const uint32_t p01 = __shfl_xor_sync(0xffffffffu, h01, 2);
            const uint32_t p23 = __shfl_xor_sync(0xffffffffu, h23, 2);
            const uint32_t a0  = (sub < 2) ? h01 : p23;
            const uint32_t a2  = (sub < 2) ? p01 : h23;
            uint2 *const dst_plane = (FULL16 && m >= 8) ? my_x_hi : my_x_lo;
            dst_plane[kt_in_ht * 32 + (m & 7) * 4 + t_pack] = make_uint2(a0, a2);
        }

        bar_sync_64_const(wi_k);

        if (ht > ht0 && (smem.kloop.need_res[wi_k][0] | smem.kloop.need_res[wi_k][1])) {
            const int r0 = lane >> 2;
            const float sc0_new = (r0 < M) ? smem.kloop.sc_cur[wi_k][r0] : 0.0f;
            const float sc0_old = (r0 < M) ? smem.kloop.sc_prev[wi_k][r0] : 0.0f;
            const float ratio0  = (sc0_old == sc0_new || sc0_new <= 0.0f) ? 1.0f : __fdividef(sc0_old, sc0_new);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    acc[nt][h][0] *= ratio0;
                    acc[nt][h][1] *= ratio0;
                }
            }
            if constexpr (FULL16) {
                const int r1 = r0 + 8;
                const float sc1_new = (r1 < M) ? smem.kloop.sc_cur[wi_k][r1] : 0.0f;
                const float sc1_old = (r1 < M) ? smem.kloop.sc_prev[wi_k][r1] : 0.0f;
                const float ratio1  = (sc1_old == sc1_new || sc1_new <= 0.0f) ? 1.0f : __fdividef(sc1_old, sc1_new);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        acc[nt][h][2] *= ratio1;
                        acc[nt][h][3] *= ratio1;
                    }
                }
            }
        }

        issue_pair(buf_b, kt_b + 2);
        compute_pair(buf_a, 0);
        issue_pair(buf_a, kt_b + 4);
        compute_pair(buf_b, 2);
        issue_pair(buf_b, kt_b + 6);
        compute_pair(buf_a, 4);
        if (ht + 1 < ht1) {
            issue_pair(buf_a, kt_b + 8);
        }
        compute_pair(buf_b, 6);
        if (ht + 1 < ht1) {
            bar_sync_64_const(wi_k);
        }
    }

    const int row = lane >> 2;
    const float sc0 = (ht0 < ht1 && row < M) ? smem.kloop.sc_cur[wi_k][row] : 0.0f;
    float sc1 = 0.0f;
    if constexpr (FULL16) {
        sc1 = (ht0 < ht1 && row + 8 < M) ? smem.kloop.sc_cur[wi_k][row + 8] : 0.0f;
    }

    __syncthreads();

    const int t       = lane & 3;
    const int row_swz = (row & 3) * 8;
    if (row < M) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                *reinterpret_cast<float2 *>(&smem.red[wi_k][row][col ^ row_swz]) =
                    make_float2(acc[nt][h][0] * sc0, acc[nt][h][1] * sc0);
            }
        }
    }
    if constexpr (FULL16) {
        if (row + 8 < M) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                    *reinterpret_cast<float2 *>(&smem.red[wi_k][row + 8][col ^ row_swz]) =
                        make_float2(acc[nt][h][2] * sc1, acc[nt][h][3] * sc1);
                }
            }
        }
    }
    if constexpr (!SPLIT_K) {
        if (tid == 0 && tx_base && d_gpu_sync) {
            const uint32_t nseq = load_next_uma_tx_seq(d_gpu_sync);
            s_next_seq = nseq;
            s_tx_slot  = nseq & 1u;
        }
    }
    __syncthreads();

    const int n0 = blk_n * 128;
    if constexpr (!SPLIT_K) {
        if (!ctrl_u32) pdl_launch_dependents();
        __nv_bfloat16 *const dst_out = (tx_base && d_gpu_sync)
            ? reinterpret_cast<__nv_bfloat16 *>(tx_base + (size_t)s_tx_slot * tx_slot_stride + tx_slot_offset)
            : out;
        const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
        const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
        const float2 s01 = __half22float2(sh[0]);
        const float2 s23 = __half22float2(sh[1]);
        #pragma unroll
        for (int pass = 0; pass < EPILOGUE_PASSES; ++pass) {
            const int m = wid + pass * WARPS;
            if (m < M) {
                const int swz_col = (lane * 4) ^ ((m & 3) * 8);
                float4 sum = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
                #pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const float4 v = *reinterpret_cast<const float4 *>(&smem.red[k][m][swz_col]);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 h = had128_warp_f32(sum, lane);
                const float y0 = apply_act<ACT_MODE>(h.x * s01.x * out_scale);
                const float y1 = apply_act<ACT_MODE>(h.y * s01.y * out_scale);
                const float y2 = apply_act<ACT_MODE>(h.z * s23.x * out_scale);
                const float y3 = apply_act<ACT_MODE>(h.w * s23.y * out_scale);
                const __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1);
                const __nv_bfloat162 o23 = __floats2bfloat162_rn(y2, y3);
                uint2 packed_out;
                packed_out.x = *reinterpret_cast<const uint32_t *>(&o01);
                packed_out.y = *reinterpret_cast<const uint32_t *>(&o23);
                *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)out_row_stride + n0 + lane * 4) = packed_out;
            }
        }
        if (ctrl_u32 && tx_base && d_gpu_sync) {
            __syncthreads();
            if (tid == 0) {
                ring_uma_doorbell_last_cta(ctrl_u32, d_gpu_sync, s_next_seq, s_tx_slot, ring_op, ring_nbytes, gridDim.x);
            }
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < EPILOGUE_PASSES; ++pass) {
            const int m = wid + pass * WARPS;
            if (m < M) {
                const int swz_col = (lane * 4) ^ ((m & 3) * 8);
                float4 sum = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
                #pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const float4 v = *reinterpret_cast<const float4 *>(&smem.red[k][m][swz_col]);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const size_t p_off = ((size_t)sk * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
                *reinterpret_cast<float4 *>(partial + p_off) = sum;
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            uint32_t *const td = g_exl3_fused_tile_done[tile_done_slot];
            const uint32_t prev = atomicAdd(&td[blk_n], 1u);
            const int is_last = (prev == (uint32_t)(split_k - 1)) ? 1 : 0;
            s_is_last = is_last;
            if (is_last) {
                td[blk_n] = 0u;
                if (tx_base && d_gpu_sync) {
                    const uint32_t nseq = load_next_uma_tx_seq(d_gpu_sync);
                    s_next_seq = nseq;
                    s_tx_slot  = nseq & 1u;
                }
            }
        }
        __syncthreads();

        if (s_is_last) {
            if (!ctrl_u32) pdl_launch_dependents();
            __nv_bfloat16 *const dst_out = (tx_base && d_gpu_sync)
                ? reinterpret_cast<__nv_bfloat16 *>(tx_base + (size_t)s_tx_slot * tx_slot_stride + tx_slot_offset)
                : out;
            const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 s01 = __half22float2(sh[0]);
            const float2 s23 = __half22float2(sh[1]);
            #pragma unroll
            for (int pass = 0; pass < EPILOGUE_PASSES; ++pass) {
                const int m = wid + pass * WARPS;
                if (m < M) {
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < split_k; ++s) {
                        const size_t p_off = ((size_t)s * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
                        const float4 v = *reinterpret_cast<const float4 *>(partial + p_off);
                        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                    }
                    const float4 h = had128_warp_f32(sum, lane);
                    const float y0 = apply_act<ACT_MODE>(h.x * s01.x * out_scale);
                    const float y1 = apply_act<ACT_MODE>(h.y * s01.y * out_scale);
                    const float y2 = apply_act<ACT_MODE>(h.z * s23.x * out_scale);
                    const float y3 = apply_act<ACT_MODE>(h.w * s23.y * out_scale);
                    const __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1);
                    const __nv_bfloat162 o23 = __floats2bfloat162_rn(y2, y3);
                    uint2 packed_out;
                    packed_out.x = *reinterpret_cast<const uint32_t *>(&o01);
                    packed_out.y = *reinterpret_cast<const uint32_t *>(&o23);
                    *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)out_row_stride + n0 + lane * 4) = packed_out;
                }
            }
            if (ctrl_u32 && tx_base && d_gpu_sync) {
                __syncthreads();
                if (tid == 0) {
                    ring_uma_doorbell_last_cta(ctrl_u32, d_gpu_sync, s_next_seq, s_tx_slot, ring_op, ring_nbytes, gridDim.x);
                }
            }
        }
    }
}

/* ==================== Deliverable 2: 6.0 bpw EXL3 `mul1` Fused LM-Head (M = 1..16) ==================== */

/* Packed 2-K-tile buffer for 6-bit (2 * 48 = 96 uint4s = EXACTLY 3 100%-full-warp uint4 loads!). */
struct TileBuf6x2 {
    uint4 a0;   /* lanes 0..31 -> kt+0 u4[0..31] */
    uint4 a1;   /* lanes 0..31 -> kt+1 u4[0..31] */
    uint4 tail; /* lanes 0..15 -> kt+0 u4[32..47], lanes 16..31 -> kt+1 u4[32..47] (100% lanes active!) */
};

template <bool FULL16, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 2) k_exl3_6bit_lm_head(
    const uint2 *__restrict__ x_lo,
    const uint2 *__restrict__ x_hi,
    const float *__restrict__ row_scale,
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ svh,
    float out_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *__restrict__ scfg,
    const int32_t *__restrict__ positions,
    float *__restrict__ d_logits_out
) {
    constexpr int WN      = 2;
    constexpr int WK      = 4;
    constexpr int WARPS   = WN * WK; /* 8 */
    constexpr int MAX_R   = FULL16 ? 16 : 8;
    constexpr int ACC_LEN = FULL16 ? 4 : 2;

    union SmemUnion {
        uint4 b_stage[WARPS][48];         /* 8 * 768 B = 6,144 B */
        float red[WK][MAX_R][128];        /* 16,384 B (TOP8) or 32,768 B (FULL16) */
    };
    __shared__ SmemUnion smem;
    __shared__ TargetTop4Shard s_state[MAX_R];
    __shared__ int s_blk_n;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wi_n = wid & 1;   /* 0..1 */
    const int wi_k = wid >> 1;  /* 0..3 */

    if (tid < MAX_R) {
        s_state[tid].sampled_val = -INFINITY;
        s_state[tid].sampled_id  = INT32_MAX;
        s_state[tid].pad0        = 0;
        s_state[tid].pad1        = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_state[tid].top4_val[k] = -INFINITY;
            s_state[tid].top4_id[k]  = INT32_MAX;
        }
    }

    const int num_n_blocks = V_loc >> 7;
    const int kt_total     = K >> 4;
    const int kt0          = (kt_total * wi_k) / WK;
    const int kt1          = (kt_total * (wi_k + 1)) / WK;

    const uint32_t s0_6  = (48u * (uint32_t)lane + 1526u) % 1536u;
    const uint32_t i0_6  = s0_6 >> 5;
    const uint32_t i1_6  = (i0_6 + 1u == 48u) ? 0u : (i0_6 + 1u);
    const uint32_t i2_6  = (i1_6 + 1u == 48u) ? 0u : (i1_6 + 1u);

    const uint32_t k_stride_u4  = (uint32_t)(V_loc >> 4) * 12u;
    uint4 *const my_smem_u4     = smem.b_stage[wid];
    uint32_t *const my_smem_u32 = reinterpret_cast<uint32_t *>(my_smem_u4);

    /* Precomputed 32-bit tail offset for full-warp 3rd load: lanes 0..15 -> kt+0[32..47], lanes 16..31 -> kt+1[32..47] */
    const uint32_t tail_off_u4 = (lane < 16) ? (uint32_t)(32 + lane) : (k_stride_u4 + (uint32_t)(32 + (lane - 16)));

    int blk_n = (int)blockIdx.x;
    bool first_blk = true;

    const int row     = lane >> 2;
    const int t       = lane & 3;
    const int row_swz = (row & 3) * 8;

    while (blk_n < num_n_blocks) {
        const uint4 *const w_base = trellis_u4 + (size_t)(blk_n * 96 + wi_n * 48);

        float acc[4][2][ACC_LEN];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int r = 0; r < ACC_LEN; ++r) acc[nt][h][r] = 0.0f;
            }
        }

        /* Note: K % 128 == 0 -> kt_total % 8 == 0 -> (kt1 - kt0) is ALWAYS even (>= 2)! */
        auto issue_pair = [&](TileBuf6x2 &buf, int kt_base) {
            const uint4 *p0 = w_base + (size_t)kt_base * k_stride_u4;
            buf.a0   = ldg_stream128(p0 + lane);
            buf.a1   = ldg_stream128(p0 + k_stride_u4 + lane);
            buf.tail = ldg_stream128(p0 + tail_off_u4);
        };

        auto compute_one = [&](int kt) {
            const uint2 a_lo = __ldg(x_lo + kt * 32 + lane);
            uint2 a_hi = make_uint2(0u, 0u);
            if constexpr (FULL16) {
                a_hi = __ldg(x_hi + kt * 32 + lane);
            }
            const uint32_t off_6 = (lane & 1) ? 6u : 22u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t *tile = my_smem_u32 + nt * 48;
                uint2 b0, b1;
                dq8_6bit_mul1(tile[i0_6], tile[i1_6], tile[i2_6], off_6, b0, b1);
                if constexpr (!FULL16) {
                    mma_m16n8k16_f16_top8(acc[nt][0][0], acc[nt][0][1], a_lo.x, a_lo.y, b0.x, b0.y);
                    mma_m16n8k16_f16_top8(acc[nt][1][0], acc[nt][1][1], a_lo.x, a_lo.y, b1.x, b1.y);
                } else {
                    mma_m16n8k16_f16_full16(
                        acc[nt][0][0], acc[nt][0][1], acc[nt][0][2], acc[nt][0][3],
                        a_lo.x, a_hi.x, a_lo.y, a_hi.y, b0.x, b0.y);
                    mma_m16n8k16_f16_full16(
                        acc[nt][1][0], acc[nt][1][1], acc[nt][1][2], acc[nt][1][3],
                        a_lo.x, a_hi.x, a_lo.y, a_hi.y, b1.x, b1.y);
                }
            }
        };

        auto compute_pair = [&](const TileBuf6x2 &buf, int kt_base) {
            __syncwarp();
            my_smem_u4[lane] = buf.a0;
            if (lane < 16) my_smem_u4[32 + lane] = buf.tail;
            __syncwarp();
            compute_one(kt_base);
            __syncwarp();
            my_smem_u4[lane] = buf.a1;
            if (lane >= 16) my_smem_u4[32 + (lane - 16)] = buf.tail;
            __syncwarp();
            compute_one(kt_base + 1);
        };

        if (kt0 < kt1) {
            TileBuf6x2 buf_a, buf_b;
            issue_pair(buf_a, kt0);
            if (first_blk) {
                pdl_wait();
                __syncthreads();
                first_blk = false;
            } else {
                __syncthreads();
            }
            int kt = kt0;
            for (; kt + 4 < kt1; kt += 4) {
                issue_pair(buf_b, kt + 2);
                compute_pair(buf_a, kt);
                issue_pair(buf_a, kt + 4);
                compute_pair(buf_b, kt + 2);
            }
            if (kt + 2 < kt1) {
                issue_pair(buf_b, kt + 2);
                compute_pair(buf_a, kt);
                compute_pair(buf_b, kt + 2);
            } else {
                compute_pair(buf_a, kt);
            }
        } else if (first_blk) {
            pdl_wait();
            __syncthreads();
            first_blk = false;
        }

        __syncthreads();

        if (row < M) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                    *reinterpret_cast<float2 *>(&smem.red[wi_k][row][col ^ row_swz]) =
                        make_float2(acc[nt][h][0], acc[nt][h][1]);
                }
            }
        }
        if constexpr (FULL16) {
            if (row + 8 < M) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = wi_n * 64 + nt * 16 + h * 8 + t * 2;
                        *reinterpret_cast<float2 *>(&smem.red[wi_k][row + 8][col ^ row_swz]) =
                            make_float2(acc[nt][h][2], acc[nt][h][3]);
                    }
                }
            }
        }
        if (tid == 0) {
            s_blk_n = (int)gridDim.x + (int)atomicAdd(&g_exl3_lm_next_blk, 1u);
        }
        __syncthreads();

        const int n0 = blk_n * 128;
        const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
        const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
        const float2 s01 = __half22float2(sh[0]);
        const float2 s23 = __half22float2(sh[1]);
        const int32_t gbase = vocab_start + n0 + lane * 4;
        const float inv_t = scfg ? __ldg(&scfg->inv_temp) : 0.0f;

        #pragma unroll
        for (int pass = 0; pass < (FULL16 ? 2 : 1); ++pass) {
            const int m = wid + pass * 8;
            if (m < M) {
                const int swz_col = (lane * 4) ^ ((m & 3) * 8);
                float4 sum = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
                #pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const float4 v = *reinterpret_cast<const float4 *>(&smem.red[k][m][swz_col]);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 h = had128_warp_f32(sum, lane);
                const float sc = row_scale[m] * out_scale;
                const float y0 = h.x * s01.x * sc;
                const float y1 = h.y * s01.y * sc;
                const float y2 = h.z * s23.x * sc;
                const float y3 = h.w * s23.y * sc;

                if constexpr (WRITE_LOGITS) {
                    *reinterpret_cast<float4 *>(d_logits_out + (size_t)m * (size_t)V_loc + n0 + lane * 4) =
                        make_float4(y0, y1, y2, y3);
                }

                const float lmax = fmaxf(fmaxf(y0, y1), fmaxf(y2, y3));
                const float thresh = s_state[m].top4_val[3];
                const int32_t thresh_id = s_state[m].top4_id[3];
                const bool cand = (lmax > thresh) || (lmax == thresh && gbase < thresh_id);
                uint32_t mask = __ballot_sync(0xffffffffu, cand);
                if (mask != 0u) {
                    while (mask != 0u) {
                        const int src = __ffs((int)mask) - 1;
                        mask &= mask - 1u;
                        const float v0s = __shfl_sync(0xffffffffu, y0, src);
                        const float v1s = __shfl_sync(0xffffffffu, y1, src);
                        const float v2s = __shfl_sync(0xffffffffu, y2, src);
                        const float v3s = __shfl_sync(0xffffffffu, y3, src);
                        if (lane == 0) {
                            const int32_t id0 = vocab_start + n0 + src * 4;
                            top4_insert(s_state[m].top4_val, s_state[m].top4_id, v0s, id0 + 0);
                            top4_insert(s_state[m].top4_val, s_state[m].top4_id, v1s, id0 + 1);
                            top4_insert(s_state[m].top4_val, s_state[m].top4_id, v2s, id0 + 2);
                            top4_insert(s_state[m].top4_val, s_state[m].top4_id, v3s, id0 + 3);
                        }
                    }
                }

                if (inv_t > 0.0f) {
                    const uint64_t seed  = __ldg(&scfg->seed);
                    const int32_t my_pos = positions ? __ldg(positions + m) : (__ldg(&scfg->base_pos) + m);
                    float   bv = y0 * inv_t + gumbel_noise(seed, my_pos, gbase + 0);
                    int32_t bi = gbase + 0;
                    const float s1 = y1 * inv_t + gumbel_noise(seed, my_pos, gbase + 1);
                    if (logit_better(s1, gbase + 1, bv, bi)) { bv = s1; bi = gbase + 1; }
                    const float s2 = y2 * inv_t + gumbel_noise(seed, my_pos, gbase + 2);
                    if (logit_better(s2, gbase + 2, bv, bi)) { bv = s2; bi = gbase + 2; }
                    const float s3 = y3 * inv_t + gumbel_noise(seed, my_pos, gbase + 3);
                    if (logit_better(s3, gbase + 3, bv, bi)) { bv = s3; bi = gbase + 3; }

                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                        if (logit_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) {
                        if (logit_better(bv, bi, s_state[m].sampled_val, s_state[m].sampled_id)) {
                            s_state[m].sampled_val = bv;
                            s_state[m].sampled_id  = bi;
                        }
                    }
                }
            }
        }
        blk_n = s_blk_n;
    }

    __syncthreads();

    if (tid < M) {
        const float inv_t = scfg ? __ldg(&scfg->inv_temp) : 0.0f;
        TargetTop4Shard sh = s_state[tid];
        if (inv_t <= 0.0f) {
            sh.sampled_val = sh.top4_val[0];
            sh.sampled_id  = sh.top4_id[0];
        }
        g_exl3_lm_partials[(size_t)blockIdx.x * (size_t)M + (size_t)tid] = sh;
    }
}

__global__ void __launch_bounds__(512) k_exl3_lm_merge_top4(
    int num_ctas,
    int M,
    TargetTop4Shard *__restrict__ out_top4_loc,
    ArgmaxShard16 *__restrict__ out_argmax_loc
) {
    const int lane = (int)threadIdx.x;
    const int m    = (int)threadIdx.y;
    if (m >= M) return;

    float   best_v  = -INFINITY;
    int32_t best_id = INT32_MAX;
    float   t4_v[4]  = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t t4_id[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    for (int c = lane; c < num_ctas; c += 32) {
        const TargetTop4Shard p = g_exl3_lm_partials[(size_t)c * (size_t)M + (size_t)m];
        if (p.sampled_id != INT32_MAX && logit_better(p.sampled_val, p.sampled_id, best_v, best_id)) {
            best_v  = p.sampled_val;
            best_id = p.sampled_id;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            top4_insert(t4_v, t4_id, p.top4_val[k], p.top4_id[k]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_id, off);
        float   kv[4];
        int32_t ki[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            kv[k] = __shfl_down_sync(0xffffffffu, t4_v[k], off);
            ki[k] = __shfl_down_sync(0xffffffffu, t4_id[k], off);
        }
        if (lane + off < 32) {
            if (oi != INT32_MAX && logit_better(ov, oi, best_v, best_id)) {
                best_v  = ov;
                best_id = oi;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                top4_insert(t4_v, t4_id, kv[k], ki[k]);
            }
        }
    }

    if (lane == 0) {
        if (out_top4_loc) {
            TargetTop4Shard res;
            res.sampled_val = best_v;
            res.sampled_id  = best_id;
            res.pad0        = 0;
            res.pad1        = 0;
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

/* ==================== Deliverable 3: Tensor-Core Factorized 5.0 bpw -> Row-wise FP8 E4M3 ==================== */

static __device__ __forceinline__ void atomicMax_nonneg_f32(float *addr, float val) {
    atomicMax(reinterpret_cast<uint32_t *>(addr), __float_as_uint(val));
}

static __device__ __forceinline__ uint32_t h16_pair_u32(int r0, int c0, int r1, int c1) {
    const uint16_t h0 = (__popc(r0 & c0) & 1) ? 0xB400u : 0x3400u;
    const uint16_t h1 = (__popc(r1 & c1) & 1) ? 0xB400u : 0x3400u;
    return (uint32_t)h0 | ((uint32_t)h1 << 16);
}

static __device__ __forceinline__ void had8_h2_inplace(uint32_t (&u)[8]) {
    __half2 v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = *reinterpret_cast<const __half2 *>(&u[i]);

    __half2 a0 = __hadd2(v[0], v[1]), a1 = __hsub2(v[0], v[1]);
    __half2 a2 = __hadd2(v[2], v[3]), a3 = __hsub2(v[2], v[3]);
    __half2 a4 = __hadd2(v[4], v[5]), a5 = __hsub2(v[4], v[5]);
    __half2 a6 = __hadd2(v[6], v[7]), a7 = __hsub2(v[6], v[7]);

    __half2 b0 = __hadd2(a0, a2), b1 = __hadd2(a1, a3);
    __half2 b2 = __hsub2(a0, a2), b3 = __hsub2(a1, a3);
    __half2 b4 = __hadd2(a4, a6), b5 = __hadd2(a5, a7);
    __half2 b6 = __hsub2(a4, a6), b7 = __hsub2(a5, a7);

    v[0] = __hadd2(b0, b4); v[4] = __hsub2(b0, b4);
    v[1] = __hadd2(b1, b5); v[5] = __hsub2(b1, b5);
    v[2] = __hadd2(b2, b6); v[6] = __hsub2(b2, b6);
    v[3] = __hadd2(b3, b7); v[7] = __hsub2(b3, b7);

    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = *reinterpret_cast<const uint32_t *>(&v[i]);
}

static __device__ __forceinline__ void had8_uint4_inplace(uint4 (&r)[8]) {
    uint32_t c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = r[i].x;
    had8_h2_inplace(c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i].x = c[i];

    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = r[i].y;
    had8_h2_inplace(c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i].y = c[i];

    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = r[i].z;
    had8_h2_inplace(c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i].z = c[i];

    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = r[i].w;
    had8_h2_inplace(c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i].w = c[i];
}

/* Warp-pack 4 consecutive k-bytes from g={0..3} / {4..7} into aligned 32-bit SMEM words (0 byte bank conflicts!). */
static __device__ __forceinline__ void stage_fp8_pair_u32(
    uint32_t q_pair, /* low byte = row r0, high byte = row r1 at col kl */
    int g,
    uint8_t *row0_dst,
    uint8_t *row1_dst,
    int col_base
) {
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, q_pair, 4); /* g ^ 1 */
    const uint32_t packed = __byte_perm(q_pair, p1, 0x5140u);    /* lo16={r0(g),r0(g+1)}, hi16={r1(g),r1(g+1)} */
    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, packed, 8); /* g ^ 2 */
    if ((g & 3) == 0) {
        const uint32_t w0 = (packed & 0xffffu) | (p2 << 16);
        const uint32_t w1 = (packed >> 16)     | (p2 & 0xffff0000u);
        *reinterpret_cast<uint32_t *>(row0_dst + col_base + g) = w0;
        *reinterpret_cast<uint32_t *>(row1_dst + col_base + g) = w1;
    }
}

template <bool STREAM_LOAD>
static __device__ __forceinline__ void tc_decode_2d_had128_block(
    const uint4 *__restrict__ trellis_u4,
    int kb,
    int nb,
    int N,
    int wid,
    int lane,
    uint32_t i0_5,
    uint32_t i1_5,
    uint32_t i2_5,
    uint32_t off_5,
    uint32_t ha0,
    uint32_t ha1,
    uint32_t ha2,
    uint32_t ha3,
    uint4 (&stage_u4)[40],
    uint4 (&smem_t)[8][8][32],
    uint4 (&reg)[8]
) {
    const size_t k_stride_u4  = (size_t)(N >> 4) * 10u;
    const int kt_glob         = kb * 8 + wid;
    const uint4 *const w_row  = trellis_u4 + (size_t)kt_glob * k_stride_u4 + (size_t)(nb * 80);
    uint32_t *const stage_u32 = reinterpret_cast<uint32_t *>(stage_u4);

    auto ld128 = [](const void *p) -> uint4 {
        if constexpr (STREAM_LOAD) return ldg_stream128(p);
        else return ldg_l2_128(p);
    };

    /* Load all 80 uint4s (8 N-tiles = 1,280 B) in ONLY 3 loads (lanes 0..15 pack both tails)! */
    const uint4 c0_v0 = ld128(w_row + lane);
    const uint4 c1_v0 = ld128(w_row + 40 + lane);
    uint4 tail_v = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8) {
        tail_v = ld128(w_row + 32 + lane);
    } else if (lane < 16) {
        tail_v = ld128(w_row + 72 + (lane - 8));
    }

    auto process_chunk = [&](const uint4 &v0, int tail_lo, int base_idx) {
        __syncwarp();
        stage_u4[lane] = v0;
        if (lane >= tail_lo && lane < tail_lo + 8) stage_u4[32 + (lane - tail_lo)] = tail_v;
        __syncwarp();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t *tile = stage_u32 + s * 40;
            uint2 b0, b1;
            dq8_5bit_mul1(tile[i0_5], tile[i1_5], tile[i2_5], off_5, b0, b1);

            uint32_t ca0, ca1, ca2, ca3;
            mma_m16n8k16_f16_acc16_zero(ca0, ca1, ha0, ha1, ha2, ha3, b0.x, b0.y);
            mma_m16n8k16_f16_acc16_zero(ca2, ca3, ha0, ha1, ha2, ha3, b1.x, b1.y);

            uint32_t t0, t1, t2, t3;
            mma_m16n8k16_f16_acc16_zero(t0, t1, ca0, ca1, ca2, ca3, ha0, ha2);
            mma_m16n8k16_f16_acc16_zero(t2, t3, ca0, ca1, ca2, ca3, ha1, ha3);

            reg[base_idx + s] = make_uint4(t0, t1, t2, t3);
        }
    };

    process_chunk(c0_v0, 0, 0);
    process_chunk(c1_v0, 8, 4);

    had8_uint4_inplace(reg);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        smem_t[wid][nt][lane] = reg[nt];
    }
    __syncthreads();

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        reg[kt] = smem_t[kt][wid][lane];
    }
    had8_uint4_inplace(reg);
}

/* 1-kernel fused per-N-block Tensor-Core 5.0 bpw -> Row-wise FP8 E4M3 dequantizer (2 CTAs/SM, 0 atomics). */
__global__ void __launch_bounds__(256, 2) k_exl3_5bit_to_fp8_fused_nblock(
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ suh,
    const __half *__restrict__ svh,
    float out_scale,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_row_scale,
    int N,
    int K
) {
    union TileSmemAligned {
        uint4   t_u4[8][8][32];       /* 32,768 B */
        uint8_t fp8_out[8][16][144];  /* 18,432 B (16B aligned + 36 banks -> 0 conflicts!) */
    };
    __shared__ TileSmemAligned tsm;
    __shared__ uint4 stage_u4[8][40]; /* 5,120 B -> total 37,888 B (2 CTAs/SM = 75.8 KiB <= 100 KiB!) */

    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = (int)blockIdx.x;
    const int n_kb = K >> 7;

    const uint32_t s0_5  = (40u * (uint32_t)lane + 1269u) % 1280u;
    const uint32_t i0_5  = s0_5 >> 5;
    const uint32_t i1_5  = (i0_5 + 1u == 40u) ? 0u : (i0_5 + 1u);
    const uint32_t i2_5  = (i1_5 + 1u == 40u) ? 0u : (i1_5 + 1u);
    const uint32_t off_5 = s0_5 & 31u;

    const uint32_t ha0 = h16_pair_u32(g,     2 * t,     g,     2 * t + 1);
    const uint32_t ha1 = h16_pair_u32(g + 8, 2 * t,     g + 8, 2 * t + 1);
    const uint32_t ha2 = h16_pair_u32(g,     2 * t + 8, g,     2 * t + 9);
    const uint32_t ha3 = h16_pair_u32(g + 8, 2 * t + 8, g + 8, 2 * t + 9);

    __half2 am01 = __float2half2_rn(0.0f);
    __half2 am23 = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_kb; ++kb) {
        uint4 reg[8];
        tc_decode_2d_had128_block<false>(
            trellis_u4, kb, nb, N, wid, lane, i0_5, i1_5, i2_5, off_5,
            ha0, ha1, ha2, ha3, stage_u4[wid], tsm.t_u4, reg);
        __syncthreads();

        const int k0 = kb * 128;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const __half2 su_lo = __half2half2(__ldg(suh + k0 + kt * 16 + g));
            const __half2 su_hi = __half2half2(__ldg(suh + k0 + kt * 16 + g + 8));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].x), su_lo)));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].y), su_hi)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].z), su_lo)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].w), su_hi)));
        }
    }

    const float2 a01 = __half22float2(am01);
    const float2 a23 = __half22float2(am23);
    float am0 = a01.x, am1 = a01.y, am2 = a23.x, am3 = a23.y;

    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
        am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, off));
        am3 = fmaxf(am3, __shfl_xor_sync(0xffffffffu, am3, off));
    }

    const int n_base = nb * 128 + wid * 16;
    const int n0 = n_base + 2 * t;
    const int n1 = n0 + 1;
    const int n2 = n0 + 8;
    const int n3 = n2 + 1;

    const float sv0 = __half2float(__ldg(svh + n0)) * out_scale;
    const float sv1 = __half2float(__ldg(svh + n1)) * out_scale;
    const float sv2 = __half2float(__ldg(svh + n2)) * out_scale;
    const float sv3 = __half2float(__ldg(svh + n3)) * out_scale;

    const float kScaleF = 0.125f / 448.0f;
    const float sc0 = (am0 * fabsf(sv0) > 0.0f) ? (am0 * fabsf(sv0) * kScaleF) : 1.0f;
    const float sc1 = (am1 * fabsf(sv1) > 0.0f) ? (am1 * fabsf(sv1) * kScaleF) : 1.0f;
    const float sc2 = (am2 * fabsf(sv2) > 0.0f) ? (am2 * fabsf(sv2) * kScaleF) : 1.0f;
    const float sc3 = (am3 * fabsf(sv3) > 0.0f) ? (am3 * fabsf(sv3) * kScaleF) : 1.0f;

    if (g == 0) {
        out_row_scale[n0] = sc0;
        out_row_scale[n1] = sc1;
        out_row_scale[n2] = sc2;
        out_row_scale[n3] = sc3;
    }

    const float rm0 = (am0 * fabsf(sv0) > 0.0f) ? (0.125f * sv0 / sc0) : 0.0f;
    const float rm1 = (am1 * fabsf(sv1) > 0.0f) ? (0.125f * sv1 / sc1) : 0.0f;
    const float rm2 = (am2 * fabsf(sv2) > 0.0f) ? (0.125f * sv2 / sc2) : 0.0f;
    const float rm3 = (am3 * fabsf(sv3) > 0.0f) ? (0.125f * sv3 / sc3) : 0.0f;

    const int rg = lane >> 3;
    const int cg = lane & 7;

    for (int kb = 0; kb < n_kb; ++kb) {
        uint4 reg[8];
        tc_decode_2d_had128_block<true>(
            trellis_u4, kb, nb, N, wid, lane, i0_5, i1_5, i2_5, off_5,
            ha0, ha1, ha2, ha3, stage_u4[wid], tsm.t_u4, reg);
        __syncthreads();

        const int k0 = kb * 128;
        uint8_t *r0 = tsm.fp8_out[wid][2 * t + 0];
        uint8_t *r1 = tsm.fp8_out[wid][2 * t + 1];
        uint8_t *r2 = tsm.fp8_out[wid][2 * t + 8];
        uint8_t *r3 = tsm.fp8_out[wid][2 * t + 9];

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const float su_lo = __half2float(__ldg(suh + k0 + kt * 16 + g));
            const float su_hi = __half2float(__ldg(suh + k0 + kt * 16 + g + 8));
            const float2 x0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].x));
            const float2 y0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].y));
            const float2 z0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].z));
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].w));

            const uint32_t q01_lo = __nv_cvt_float2_to_fp8x2(
                make_float2(x0.x * su_lo * rm0, x0.y * su_lo * rm1), __NV_SATFINITE, __NV_E4M3);
            const uint32_t q01_hi = __nv_cvt_float2_to_fp8x2(
                make_float2(y0.x * su_hi * rm0, y0.y * su_hi * rm1), __NV_SATFINITE, __NV_E4M3);
            const uint32_t q23_lo = __nv_cvt_float2_to_fp8x2(
                make_float2(z0.x * su_lo * rm2, z0.y * su_lo * rm3), __NV_SATFINITE, __NV_E4M3);
            const uint32_t q23_hi = __nv_cvt_float2_to_fp8x2(
                make_float2(w0.x * su_hi * rm2, w0.y * su_hi * rm3), __NV_SATFINITE, __NV_E4M3);

            stage_fp8_pair_u32(q01_lo, g, r0, r1, kt * 16);
            stage_fp8_pair_u32(q01_hi, g, r0, r1, kt * 16 + 8);
            stage_fp8_pair_u32(q23_lo, g, r2, r3, kt * 16);
            stage_fp8_pair_u32(q23_hi, g, r2, r3, kt * 16 + 8);
        }
        __syncwarp();

        #pragma unroll
        for (int dr = 0; dr < 16; dr += 4) {
            const uint4 v = *reinterpret_cast<const uint4 *>(&tsm.fp8_out[wid][dr + rg][cg * 16]);
            stg_cs_u4(out_fp8 + (size_t)(n_base + dr + rg) * (size_t)K + k0 + cg * 16, v);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_exl3_5bit_zero_amax(float *__restrict__ d_scale, int N) {
    pdl_launch_dependents();
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < N) d_scale[idx] = 0.0f;
}

__global__ void __launch_bounds__(256, 2) k_exl3_5bit_amax_2d(
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ suh,
    const __half *__restrict__ svh,
    float out_scale,
    float *__restrict__ d_row_scale,
    int N,
    int k_blocks
) {
    __shared__ uint4 t_u4[8][8][32];
    __shared__ uint4 stage_u4[8][40];

    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = (int)blockIdx.x;
    const int kb0  = (int)blockIdx.y * 2;

    const uint32_t s0_5  = (40u * (uint32_t)lane + 1269u) % 1280u;
    const uint32_t i0_5  = s0_5 >> 5;
    const uint32_t i1_5  = (i0_5 + 1u == 40u) ? 0u : (i0_5 + 1u);
    const uint32_t i2_5  = (i1_5 + 1u == 40u) ? 0u : (i1_5 + 1u);
    const uint32_t off_5 = s0_5 & 31u;

    const uint32_t ha0 = h16_pair_u32(g,     2 * t,     g,     2 * t + 1);
    const uint32_t ha1 = h16_pair_u32(g + 8, 2 * t,     g + 8, 2 * t + 1);
    const uint32_t ha2 = h16_pair_u32(g,     2 * t + 8, g,     2 * t + 9);
    const uint32_t ha3 = h16_pair_u32(g + 8, 2 * t + 8, g + 8, 2 * t + 9);

    __half2 am01 = __float2half2_rn(0.0f);
    __half2 am23 = __float2half2_rn(0.0f);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int kb = kb0 + sub;
        if (kb >= k_blocks) break;
        if (sub > 0) __syncthreads();
        uint4 reg[8];
        tc_decode_2d_had128_block<false>(
            trellis_u4, kb, nb, N, wid, lane, i0_5, i1_5, i2_5, off_5,
            ha0, ha1, ha2, ha3, stage_u4[wid], t_u4, reg);

        const int k0 = kb * 128;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const __half2 su_lo = __half2half2(__ldg(suh + k0 + kt * 16 + g));
            const __half2 su_hi = __half2half2(__ldg(suh + k0 + kt * 16 + g + 8));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].x), su_lo)));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].y), su_hi)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].z), su_lo)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].w), su_hi)));
        }
    }

    const float2 a01 = __half22float2(am01);
    const float2 a23 = __half22float2(am23);
    float am0 = a01.x, am1 = a01.y, am2 = a23.x, am3 = a23.y;

    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
        am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, off));
        am3 = fmaxf(am3, __shfl_xor_sync(0xffffffffu, am3, off));
    }

    pdl_wait();
    if (g == 0) {
        const int n0 = nb * 128 + wid * 16 + 2 * t;
        const float kScaleF = (0.125f / 448.0f) * fabsf(out_scale);
        atomicMax_nonneg_f32(&d_row_scale[n0 + 0], am0 * fabsf(__half2float(__ldg(svh + n0 + 0))) * kScaleF);
        atomicMax_nonneg_f32(&d_row_scale[n0 + 1], am1 * fabsf(__half2float(__ldg(svh + n0 + 1))) * kScaleF);
        atomicMax_nonneg_f32(&d_row_scale[n0 + 8], am2 * fabsf(__half2float(__ldg(svh + n0 + 8))) * kScaleF);
        atomicMax_nonneg_f32(&d_row_scale[n0 + 9], am3 * fabsf(__half2float(__ldg(svh + n0 + 9))) * kScaleF);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256, 2) k_exl3_5bit_quant_fp8_2d(
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ suh,
    const __half *__restrict__ svh,
    float out_scale,
    const float *__restrict__ d_row_scale,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    int N,
    int K,
    int k_blocks
) {
    union TileSmemAligned {
        uint4   t_u4[8][8][32];
        uint8_t fp8_out[8][16][144];
    };
    __shared__ TileSmemAligned tsm;
    __shared__ uint4 stage_u4[8][40];

    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = (int)blockIdx.x;
    const int kb0  = (int)blockIdx.y * 2;

    const uint32_t s0_5  = (40u * (uint32_t)lane + 1269u) % 1280u;
    const uint32_t i0_5  = s0_5 >> 5;
    const uint32_t i1_5  = (i0_5 + 1u == 40u) ? 0u : (i0_5 + 1u);
    const uint32_t i2_5  = (i1_5 + 1u == 40u) ? 0u : (i1_5 + 1u);
    const uint32_t off_5 = s0_5 & 31u;

    const uint32_t ha0 = h16_pair_u32(g,     2 * t,     g,     2 * t + 1);
    const uint32_t ha1 = h16_pair_u32(g + 8, 2 * t,     g + 8, 2 * t + 1);
    const uint32_t ha2 = h16_pair_u32(g,     2 * t + 8, g,     2 * t + 9);
    const uint32_t ha3 = h16_pair_u32(g + 8, 2 * t + 8, g + 8, 2 * t + 9);

    const int n_base = nb * 128 + wid * 16;
    const int n0 = n_base + 2 * t;
    uint8_t *r0 = tsm.fp8_out[wid][2 * t + 0];
    uint8_t *r1 = tsm.fp8_out[wid][2 * t + 1];
    uint8_t *r2 = tsm.fp8_out[wid][2 * t + 8];
    uint8_t *r3 = tsm.fp8_out[wid][2 * t + 9];
    const int rg = lane >> 3;
    const int cg = lane & 7;

    float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
    bool fp16_safe = false;
    __half2 rm01_h2 = __float2half2_rn(0.0f);
    __half2 rm23_h2 = __float2half2_rn(0.0f);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int kb = kb0 + sub;
        if (kb >= k_blocks) break;
        if (sub > 0) __syncthreads();

        uint4 reg[8];
        tc_decode_2d_had128_block<true>(
            trellis_u4, kb, nb, N, wid, lane, i0_5, i1_5, i2_5, off_5,
            ha0, ha1, ha2, ha3, stage_u4[wid], tsm.t_u4, reg);
        __syncthreads();

        if (sub == 0) {
            pdl_wait();
            const float sc0 = __ldg(d_row_scale + n0 + 0); rm0 = (sc0 > 0.0f) ? (0.125f * __half2float(__ldg(svh + n0 + 0)) * out_scale / sc0) : 0.0f;
            const float sc1 = __ldg(d_row_scale + n0 + 1); rm1 = (sc1 > 0.0f) ? (0.125f * __half2float(__ldg(svh + n0 + 1)) * out_scale / sc1) : 0.0f;
            const float sc2 = __ldg(d_row_scale + n0 + 8); rm2 = (sc2 > 0.0f) ? (0.125f * __half2float(__ldg(svh + n0 + 8)) * out_scale / sc2) : 0.0f;
            const float sc3 = __ldg(d_row_scale + n0 + 9); rm3 = (sc3 > 0.0f) ? (0.125f * __half2float(__ldg(svh + n0 + 9)) * out_scale / sc3) : 0.0f;
            const float rm_max = fmaxf(fmaxf(fabsf(rm0), fabsf(rm1)), fmaxf(fabsf(rm2), fabsf(rm3)));
            fp16_safe = (__all_sync(0xffffffffu, rm_max < 32768.0f) != 0);
            rm01_h2 = __floats2half2_rn(rm0, rm1);
            rm23_h2 = __floats2half2_rn(rm2, rm3);
        }

        const int k0 = kb * 128;
        if (fp16_safe) {
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const __half2 su_lo = __half2half2(__ldg(suh + k0 + kt * 16 + g));
                const __half2 su_hi = __half2half2(__ldg(suh + k0 + kt * 16 + g + 8));
                const __half2 v01_lo = __hmul2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].x), su_lo), rm01_h2);
                const __half2 v01_hi = __hmul2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].y), su_hi), rm01_h2);
                const __half2 v23_lo = __hmul2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].z), su_lo), rm23_h2);
                const __half2 v23_hi = __hmul2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].w), su_hi), rm23_h2);

                const uint32_t q01_lo = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw *>(&v01_lo), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q01_hi = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw *>(&v01_hi), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q23_lo = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw *>(&v23_lo), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q23_hi = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw *>(&v23_hi), __NV_SATFINITE, __NV_E4M3);

                stage_fp8_pair_u32(q01_lo, g, r0, r1, kt * 16);
                stage_fp8_pair_u32(q01_hi, g, r0, r1, kt * 16 + 8);
                stage_fp8_pair_u32(q23_lo, g, r2, r3, kt * 16);
                stage_fp8_pair_u32(q23_hi, g, r2, r3, kt * 16 + 8);
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const float su_lo = __half2float(__ldg(suh + k0 + kt * 16 + g));
                const float su_hi = __half2float(__ldg(suh + k0 + kt * 16 + g + 8));
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].x));
                const float2 y0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].y));
                const float2 z0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].z));
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].w));

                const uint32_t q01_lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(x0.x * su_lo * rm0, x0.y * su_lo * rm1), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q01_hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(y0.x * su_hi * rm0, y0.y * su_hi * rm1), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q23_lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(z0.x * su_lo * rm2, z0.y * su_lo * rm3), __NV_SATFINITE, __NV_E4M3);
                const uint32_t q23_hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(w0.x * su_hi * rm2, w0.y * su_hi * rm3), __NV_SATFINITE, __NV_E4M3);

                stage_fp8_pair_u32(q01_lo, g, r0, r1, kt * 16);
                stage_fp8_pair_u32(q01_hi, g, r0, r1, kt * 16 + 8);
                stage_fp8_pair_u32(q23_lo, g, r2, r3, kt * 16);
                stage_fp8_pair_u32(q23_hi, g, r2, r3, kt * 16 + 8);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int dr = 0; dr < 16; dr += 4) {
            const uint4 v = *reinterpret_cast<const uint4 *>(&tsm.fp8_out[wid][dr + rg][cg * 16]);
            stg_cs_u4(out_fp8 + (size_t)(n_base + dr + rg) * (size_t)K + k0 + cg * 16, v);
        }
    }
}

/* ==================== Internal Dispatchers ==================== */

template <int ACT_MODE>
static inline cudaError_t dispatch_5bit_gemv(
    const __nv_bfloat16 *x,
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    __nv_bfloat16 *out,
    int out_row_stride,
    int M,
    int N,
    int K,
    void *d_scratch,
    cudaStream_t st,
    int pdl,
    int split_k_override,
    void *tx_base,
    const uint32_t *d_gpu_sync,
    size_t tx_slot_stride,
    size_t tx_slot_offset,
    volatile uint32_t *ctrl_u32,
    uint32_t ring_op,
    uint32_t ring_nbytes
) {
    const bool use_uma_tx = (tx_base != nullptr && d_gpu_sync != nullptr);
    if (M < 1 || M > kMaxM || N <= 0 || K <= 0 ||
        (N & 127) != 0 || (K & 127) != 0 || out_row_stride < N ||
        (!out && !use_uma_tx)) {
        return cudaErrorInvalidValue;
    }

    const int num_n_blocks = N / kHadBlock;
    int split_k            = (split_k_override > 0) ? split_k_override : select_split_k_5bit(N, K, M);
    if (!d_scratch && split_k_override <= 0) split_k = 1;
    const bool can_fuse    = (num_n_blocks <= 128) && ((K >> 7) >= split_k);
    const bool use_fused   = can_fuse;

    if (!d_scratch && (!use_fused || split_k > 1)) {
        return cudaErrorInvalidValue;
    }

    const ScratchLayout lay = compute_scratch_layout(M, N, K, split_k);
    uint8_t *base           = static_cast<uint8_t *>(d_scratch);
    float *partial          = (split_k > 1) ? reinterpret_cast<float *>(base + lay.off_partial) : nullptr;
    const uint4 *trellis_u4 = reinterpret_cast<const uint4 *>(trellis);
    const dim3 grid(num_n_blocks, split_k, 1);
    uint8_t *tx_u8          = static_cast<uint8_t *>(tx_base);
    uint32_t *gpu_sync_mut  = const_cast<uint32_t *>(d_gpu_sync);
    const int eff_pdl       = (pdl < 0) ? default_pdl_enabled() : (pdl ? 1 : 0);

    if (use_fused) {
        const int td_slot  = (split_k > 1) ? get_fused_tile_done_slot(d_scratch) : 0;
        const bool use_wk2 = (split_k > 1 && num_n_blocks * split_k >= 144 && (K >> 7) <= 24);
        if (M <= 8) {
            if (split_k == 1) {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<false, false, ACT_MODE, 4>, grid, dim3(256u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, nullptr, 0, out, out_row_stride, M, N, K, 1,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            } else if (use_wk2) {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<false, true, ACT_MODE, 2>, grid, dim3(128u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, partial, td_slot, out, out_row_stride, M, N, K, split_k,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            } else {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<false, true, ACT_MODE, 4>, grid, dim3(256u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, partial, td_slot, out, out_row_stride, M, N, K, split_k,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            }
        } else {
            if (split_k == 1) {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<true, false, ACT_MODE, 4>, grid, dim3(256u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, nullptr, 0, out, out_row_stride, M, N, K, 1,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            } else if (use_wk2) {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<true, true, ACT_MODE, 2>, grid, dim3(128u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, partial, td_slot, out, out_row_stride, M, N, K, split_k,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            } else {
                launch_pdl(k_exl3_5bit_mul1_gemv_fused<true, true, ACT_MODE, 4>, grid, dim3(256u), 0, st, eff_pdl,
                           x, suh, trellis_u4, svh, out_scale, partial, td_slot, out, out_row_stride, M, N, K, split_k,
                           tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
            }
        }
        return cudaGetLastError();
    }

    uint2 *x_lo         = reinterpret_cast<uint2 *>(base + lay.off_x_lo);
    uint2 *x_hi         = reinterpret_cast<uint2 *>(base + lay.off_x_hi);
    float *row_scale    = reinterpret_cast<float *>(base + lay.off_row_scale);
    uint32_t *tile_done = reinterpret_cast<uint32_t *>(base + lay.off_tile_done);

    const int rot_ctas = (M <= 8) ? 8 : 16;

    k_exl3_v2_rot_pack_input<<<rot_ctas, 512, 0, st>>>(
        x, suh, x_lo, (M > 8) ? x_hi : nullptr, row_scale,
        (split_k > 1) ? tile_done : nullptr, M, K, num_n_blocks, 0);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (M <= 8) {
        if (split_k == 1) {
            launch_pdl(k_exl3_5bit_mul1_gemv<false, false, ACT_MODE>, grid, dim3(256u), 0, st, eff_pdl,
                       x_lo, nullptr, row_scale, trellis_u4, svh, out_scale,
                       nullptr, nullptr, out, out_row_stride, M, N, K, 1,
                       tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
        } else {
            launch_pdl(k_exl3_5bit_mul1_gemv<false, true, ACT_MODE>, grid, dim3(256u), 0, st, eff_pdl,
                       x_lo, nullptr, row_scale, trellis_u4, svh, out_scale,
                       partial, tile_done, out, out_row_stride, M, N, K, split_k,
                       tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
        }
    } else {
        if (split_k == 1) {
            launch_pdl(k_exl3_5bit_mul1_gemv<true, false, ACT_MODE>, grid, dim3(256u), 0, st, eff_pdl,
                       x_lo, x_hi, row_scale, trellis_u4, svh, out_scale,
                       nullptr, nullptr, out, out_row_stride, M, N, K, 1,
                       tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
        } else {
            launch_pdl(k_exl3_5bit_mul1_gemv<true, true, ACT_MODE>, grid, dim3(256u), 0, st, eff_pdl,
                       x_lo, x_hi, row_scale, trellis_u4, svh, out_scale,
                       partial, tile_done, out, out_row_stride, M, N, K, split_k,
                       tx_u8, gpu_sync_mut, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
        }
    }
    return cudaGetLastError();
}

template <bool WRITE_LOGITS>
static inline cudaError_t dispatch_6bit_lm_head(
    const __nv_bfloat16 *x,
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const SampleCfg *scfg,
    const int32_t *d_positions,
    float *d_logits_out,
    TargetTop4Shard *d_top4_loc,
    ArgmaxShard16 *d_argmax_loc,
    void *d_scratch,
    cudaStream_t st,
    int pdl,
    int num_ctas_override
) {
    if (M < 1 || M > kMaxM || V_loc <= 0 || K <= 0 ||
        (V_loc & 127) != 0 || (K & 127) != 0 || !d_scratch) {
        return cudaErrorInvalidValue;
    }

    const ScratchLayout lay = compute_scratch_layout(M, 128, K, 1);
    uint8_t *base    = static_cast<uint8_t *>(d_scratch);
    uint2 *x_lo      = reinterpret_cast<uint2 *>(base + lay.off_x_lo);
    uint2 *x_hi      = reinterpret_cast<uint2 *>(base + lay.off_x_hi);
    float *row_scale = reinterpret_cast<float *>(base + lay.off_row_scale);

    const int rot_ctas = (M <= 8) ? 8 : 16;
    const int eff_pdl  = (pdl < 0) ? default_pdl_enabled() : (pdl ? 1 : 0);

    k_exl3_v2_rot_pack_input<<<rot_ctas, 512, 0, st>>>(
        x, suh, x_lo, (M > 8) ? x_hi : nullptr, row_scale, nullptr, M, K, 0, 1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const int num_n_blocks = V_loc / kHadBlock;
    int num_ctas = (num_ctas_override > 0) ? num_ctas_override : ((M <= 8) ? 144 : 96);
    if (num_ctas > num_n_blocks) num_ctas = num_n_blocks;
    if (num_ctas > kMaxLmPartials) num_ctas = kMaxLmPartials;

    const uint4 *trellis_u4 = reinterpret_cast<const uint4 *>(trellis);
    if (M <= 8) {
        launch_pdl(k_exl3_6bit_lm_head<false, WRITE_LOGITS>,
                   dim3((unsigned)num_ctas), dim3(256u), 0, st, eff_pdl,
                   x_lo, nullptr, row_scale, trellis_u4, svh, out_scale,
                   M, V_loc, K, vocab_start, scfg, d_positions, d_logits_out);
    } else {
        launch_pdl(k_exl3_6bit_lm_head<true, WRITE_LOGITS>,
                   dim3((unsigned)num_ctas), dim3(256u), 0, st, eff_pdl,
                   x_lo, x_hi, row_scale, trellis_u4, svh, out_scale,
                   M, V_loc, K, vocab_start, scfg, d_positions, d_logits_out);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    k_exl3_lm_merge_top4<<<dim3(1u), dim3(32u, (unsigned)M), 0, st>>>(
        num_ctas, M, d_top4_loc, d_argmax_loc);
    return cudaGetLastError();
}

/* 6.0-bpw mul1 2D Had128 tile decoder (for one-time startup INT8 LM-head bridge for DSpark 2-stage) */
static __device__ __forceinline__ void tc_decode_2d_had128_block_6bit(
    const uint4 *__restrict__ trellis_u4,
    int kb,
    int nb,
    int N,
    int wid,
    int lane,
    uint32_t i0_6,
    uint32_t i1_6,
    uint32_t i2_6,
    uint32_t off_6,
    uint32_t ha0,
    uint32_t ha1,
    uint32_t ha2,
    uint32_t ha3,
    uint4 (&stage_u4)[48],
    uint4 (&smem_t)[8][8][32],
    uint4 (&reg)[8]
) {
    const size_t k_stride_u4  = (size_t)(N >> 4) * 12u;
    const int kt_glob         = kb * 8 + wid;
    const uint4 *const w_row  = trellis_u4 + (size_t)kt_glob * k_stride_u4 + (size_t)(nb * 96);
    uint32_t *const stage_u32 = reinterpret_cast<uint32_t *>(stage_u4);

    /* Load all 96 uint4s (8 N-tiles = 1,536 B) in 3 clean full-warp loads! */
    const uint4 v0 = ldg_l2_128(w_row + lane);
    const uint4 v1 = ldg_l2_128(w_row + 32 + lane);
    const uint4 v2 = ldg_l2_128(w_row + 64 + lane);

    /* Chunk 0: tiles 0..3 = u4[0..47] */
    __syncwarp();
    stage_u4[lane] = v0;
    if (lane < 16) stage_u4[32 + lane] = v1;
    __syncwarp();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t *tile = stage_u32 + s * 48;
        uint2 b0, b1;
        dq8_6bit_mul1(tile[i0_6], tile[i1_6], tile[i2_6], off_6, b0, b1);
        uint32_t ca0, ca1, ca2, ca3;
        mma_m16n8k16_f16_acc16_zero(ca0, ca1, ha0, ha1, ha2, ha3, b0.x, b0.y);
        mma_m16n8k16_f16_acc16_zero(ca2, ca3, ha0, ha1, ha2, ha3, b1.x, b1.y);
        uint32_t t0, t1, t2, t3;
        mma_m16n8k16_f16_acc16_zero(t0, t1, ca0, ca1, ca2, ca3, ha0, ha2);
        mma_m16n8k16_f16_acc16_zero(t2, t3, ca0, ca1, ca2, ca3, ha1, ha3);
        reg[s] = make_uint4(t0, t1, t2, t3);
    }

    /* Chunk 1: tiles 4..7 = u4[48..95] */
    __syncwarp();
    if (lane >= 16) stage_u4[lane - 16] = v1;
    stage_u4[16 + lane] = v2;
    __syncwarp();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t *tile = stage_u32 + s * 48;
        uint2 b0, b1;
        dq8_6bit_mul1(tile[i0_6], tile[i1_6], tile[i2_6], off_6, b0, b1);
        uint32_t ca0, ca1, ca2, ca3;
        mma_m16n8k16_f16_acc16_zero(ca0, ca1, ha0, ha1, ha2, ha3, b0.x, b0.y);
        mma_m16n8k16_f16_acc16_zero(ca2, ca3, ha0, ha1, ha2, ha3, b1.x, b1.y);
        uint32_t t0, t1, t2, t3;
        mma_m16n8k16_f16_acc16_zero(t0, t1, ca0, ca1, ca2, ca3, ha0, ha2);
        mma_m16n8k16_f16_acc16_zero(t2, t3, ca0, ca1, ca2, ca3, ha1, ha3);
        reg[4 + s] = make_uint4(t0, t1, t2, t3);
    }

    had8_uint4_inplace(reg);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) smem_t[wid][nt][lane] = reg[nt];
    __syncthreads();
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) reg[kt] = smem_t[kt][wid][lane];
    had8_uint4_inplace(reg);
}

static __device__ __forceinline__ uint32_t pack_i8_pair_u32(float a, float b) {
    int ia = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int ib = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    return (uint32_t)(uint8_t)(int8_t)ia | ((uint32_t)(uint8_t)(int8_t)ib << 8);
}

__global__ void __launch_bounds__(256, 1) k_exl3_6bit_to_int8_fused_nblock(
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ suh,
    const __half *__restrict__ svh,
    float out_scale,
    int8_t *__restrict__ out_int8,
    float *__restrict__ out_row_scale,
    int N,
    int K
) {
    union TileSmemAligned {
        uint4   t_u4[8][8][32];       /* 32,768 B */
        uint8_t i8_out[8][16][144];   /* 18,432 B */
    };
    __shared__ TileSmemAligned tsm;
    __shared__ uint4 stage_u4[8][48]; /* 6,144 B */

    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = (int)blockIdx.x;
    const int n_kb = K >> 7;

    const uint32_t s0_6  = (48u * (uint32_t)lane + 1526u) % 1536u;
    const uint32_t i0_6  = s0_6 >> 5;
    const uint32_t i1_6  = (i0_6 + 1u == 48u) ? 0u : (i0_6 + 1u);
    const uint32_t i2_6  = (i1_6 + 1u == 48u) ? 0u : (i1_6 + 1u);
    const uint32_t off_6 = (lane & 1) ? 6u : 22u;

    const uint32_t ha0 = h16_pair_u32(g,     2 * t,     g,     2 * t + 1);
    const uint32_t ha1 = h16_pair_u32(g + 8, 2 * t,     g + 8, 2 * t + 1);
    const uint32_t ha2 = h16_pair_u32(g,     2 * t + 8, g,     2 * t + 9);
    const uint32_t ha3 = h16_pair_u32(g + 8, 2 * t + 8, g + 8, 2 * t + 9);

    __half2 am01 = __float2half2_rn(0.0f);
    __half2 am23 = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_kb; ++kb) {
        uint4 reg[8];
        tc_decode_2d_had128_block_6bit(
            trellis_u4, kb, nb, N, wid, lane, i0_6, i1_6, i2_6, off_6,
            ha0, ha1, ha2, ha3, stage_u4[wid], tsm.t_u4, reg);
        __syncthreads();

        const int k0 = kb * 128;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const __half2 su_lo = __half2half2(__ldg(suh + k0 + kt * 16 + g));
            const __half2 su_hi = __half2half2(__ldg(suh + k0 + kt * 16 + g + 8));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].x), su_lo)));
            am01 = __hmax2(am01, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].y), su_hi)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].z), su_lo)));
            am23 = __hmax2(am23, __habs2(__hmul2(*reinterpret_cast<const __half2 *>(&reg[kt].w), su_hi)));
        }
    }

    const float2 a01 = __half22float2(am01);
    const float2 a23 = __half22float2(am23);
    float am0 = a01.x, am1 = a01.y, am2 = a23.x, am3 = a23.y;
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
        am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, off));
        am3 = fmaxf(am3, __shfl_xor_sync(0xffffffffu, am3, off));
    }

    const int n_base = nb * 128 + wid * 16;
    const int n0 = n_base + 2 * t;
    const int n1 = n0 + 1;
    const int n2 = n0 + 8;
    const int n3 = n2 + 1;

    const float sv0 = __half2float(__ldg(svh + n0)) * out_scale;
    const float sv1 = __half2float(__ldg(svh + n1)) * out_scale;
    const float sv2 = __half2float(__ldg(svh + n2)) * out_scale;
    const float sv3 = __half2float(__ldg(svh + n3)) * out_scale;

    const float kScaleI8 = 0.125f / 127.0f;
    const float sc0 = (am0 * fabsf(sv0) > 0.0f) ? (am0 * fabsf(sv0) * kScaleI8) : 1.0f;
    const float sc1 = (am1 * fabsf(sv1) > 0.0f) ? (am1 * fabsf(sv1) * kScaleI8) : 1.0f;
    const float sc2 = (am2 * fabsf(sv2) > 0.0f) ? (am2 * fabsf(sv2) * kScaleI8) : 1.0f;
    const float sc3 = (am3 * fabsf(sv3) > 0.0f) ? (am3 * fabsf(sv3) * kScaleI8) : 1.0f;

    if (g == 0) {
        out_row_scale[n0] = sc0;
        out_row_scale[n1] = sc1;
        out_row_scale[n2] = sc2;
        out_row_scale[n3] = sc3;
    }

    const float rm0 = (am0 * fabsf(sv0) > 0.0f) ? (0.125f * sv0 / sc0) : 0.0f;
    const float rm1 = (am1 * fabsf(sv1) > 0.0f) ? (0.125f * sv1 / sc1) : 0.0f;
    const float rm2 = (am2 * fabsf(sv2) > 0.0f) ? (0.125f * sv2 / sc2) : 0.0f;
    const float rm3 = (am3 * fabsf(sv3) > 0.0f) ? (0.125f * sv3 / sc3) : 0.0f;

    const int rg = lane >> 3;
    const int cg = lane & 7;

    for (int kb = 0; kb < n_kb; ++kb) {
        uint4 reg[8];
        tc_decode_2d_had128_block_6bit(
            trellis_u4, kb, nb, N, wid, lane, i0_6, i1_6, i2_6, off_6,
            ha0, ha1, ha2, ha3, stage_u4[wid], tsm.t_u4, reg);
        __syncthreads();

        const int k0 = kb * 128;
        uint8_t *r0 = tsm.i8_out[wid][2 * t + 0];
        uint8_t *r1 = tsm.i8_out[wid][2 * t + 1];
        uint8_t *r2 = tsm.i8_out[wid][2 * t + 8];
        uint8_t *r3 = tsm.i8_out[wid][2 * t + 9];

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const float su_lo = __half2float(__ldg(suh + k0 + kt * 16 + g));
            const float su_hi = __half2float(__ldg(suh + k0 + kt * 16 + g + 8));
            const float2 x0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].x));
            const float2 y0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].y));
            const float2 z0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].z));
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2 *>(&reg[kt].w));

            stage_fp8_pair_u32(pack_i8_pair_u32(x0.x * su_lo * rm0, x0.y * su_lo * rm1), g, r0, r1, kt * 16);
            stage_fp8_pair_u32(pack_i8_pair_u32(y0.x * su_hi * rm0, y0.y * su_hi * rm1), g, r0, r1, kt * 16 + 8);
            stage_fp8_pair_u32(pack_i8_pair_u32(z0.x * su_lo * rm2, z0.y * su_lo * rm3), g, r2, r3, kt * 16);
            stage_fp8_pair_u32(pack_i8_pair_u32(w0.x * su_hi * rm2, w0.y * su_hi * rm3), g, r2, r3, kt * 16 + 8);
        }
        __syncwarp();

        #pragma unroll
        for (int dr = 0; dr < 16; dr += 4) {
            const uint4 v = *reinterpret_cast<const uint4 *>(&tsm.i8_out[wid][dr + rg][cg * 16]);
            stg_cs_u4(out_int8 + (size_t)(n_base + dr + rg) * (size_t)K + k0 + cg * 16, v);
        }
        __syncthreads();
    }
}

} /* namespace ergo_exl3_v2 */

/* ==================== Public C++ API ==================== */

static inline size_t ergo_exl3_v2_scratch_bytes(int max_m, int max_n, int max_k) {
    if (max_m < 1) max_m = 1;
    if (max_m > ergo_exl3_v2::kMaxM) max_m = ergo_exl3_v2::kMaxM;
    size_t worst_sk_n = 0;
    const int probe_n[5] = { 2048, 2560, 4096, 8192, max_n };
    const int probe_m[3] = { 1, 8, max_m };
    for (int ni = 0; ni < 5; ++ni) {
        const int sn = probe_n[ni];
        if (sn > 0 && sn <= max_n) {
            for (int mi = 0; mi < 3; ++mi) {
                const int sm = probe_m[mi];
                if (sm <= max_m) {
                    const size_t skn = (size_t)ergo_exl3_v2::select_split_k_5bit(sn, max_k, sm) * (size_t)sn;
                    if (skn > worst_sk_n) worst_sk_n = skn;
                }
            }
        }
    }
    if (max_n >= 2048 && worst_sk_n < 12288u) worst_sk_n = 12288u;
    if (max_n >= 2560 && worst_sk_n < 17920u) worst_sk_n = 17920u;
    if (max_n >= 8192 && worst_sk_n < 24576u) worst_sk_n = 24576u;

    const size_t x_plane = ergo_exl3_v2::align256((size_t)(max_k / 16) * 32u * sizeof(uint2));
    size_t off = 0;
    off += (max_m > 8) ? (2u * x_plane) : x_plane;
    off += ergo_exl3_v2::align256((size_t)ergo_exl3_v2::kMaxM * sizeof(float));
    off += ergo_exl3_v2::align256((size_t)(max_n / ergo_exl3_v2::kHadBlock) * sizeof(uint32_t));
    off += ergo_exl3_v2::align256((size_t)max_m * worst_sk_n * sizeof(float));
    return off;
}

static inline cudaError_t ergo_exl3_5bit_mul1_gemv(
    const __nv_bfloat16 *x,
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    __nv_bfloat16 *out,
    int M,
    int N,
    int K,
    void *d_scratch,
    cudaStream_t st,
    int act_mode = ERGO_EXL3_ACT_NONE,
    int out_row_stride = 0,
    int pdl = -1,
    int split_k_override = 0,
    void *tx_base = nullptr,
    const uint32_t *d_gpu_sync = nullptr,
    size_t tx_slot_stride = 0,
    size_t tx_slot_offset = 0,
    volatile uint32_t *ctrl_u32 = nullptr,
    uint32_t ring_op = 0,
    uint32_t ring_nbytes = 0
) {
    const int eff_stride = (out_row_stride > 0) ? out_row_stride : N;
    if (act_mode == ERGO_EXL3_ACT_RELU2) {
        return ergo_exl3_v2::dispatch_5bit_gemv<ergo_exl3_v2::ACT_RELU2>(
            x, trellis, suh, svh, out_scale, out, eff_stride, M, N, K, d_scratch, st, pdl, split_k_override,
            tx_base, d_gpu_sync, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
    }
    return ergo_exl3_v2::dispatch_5bit_gemv<ergo_exl3_v2::ACT_NONE>(
        x, trellis, suh, svh, out_scale, out, eff_stride, M, N, K, d_scratch, st, pdl, split_k_override,
        tx_base, d_gpu_sync, tx_slot_stride, tx_slot_offset, ctrl_u32, ring_op, ring_nbytes);
}

static inline cudaError_t ergo_exl3_6bit_lm_head_fused_sm121(
    const __nv_bfloat16 *x,
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    int M,
    int V_loc,
    int K,
    int vocab_start,
    const void *d_sample_cfg,
    const int32_t *d_positions,
    float *d_logits_out,
    void *d_top4_loc,
    void *d_argmax_loc,
    void *d_scratch,
    cudaStream_t st,
    int pdl = -1,
    int num_ctas_override = 0
) {
    const auto *scfg = static_cast<const ergo_exl3_v2::SampleCfg *>(d_sample_cfg);
    auto *top4       = static_cast<ergo_exl3_v2::TargetTop4Shard *>(d_top4_loc);
    auto *amx        = static_cast<ergo_exl3_v2::ArgmaxShard16 *>(d_argmax_loc);
    if (d_logits_out != nullptr) {
        return ergo_exl3_v2::dispatch_6bit_lm_head<true>(
            x, trellis, suh, svh, out_scale, M, V_loc, K, vocab_start,
            scfg, d_positions, d_logits_out, top4, amx, d_scratch, st, pdl, num_ctas_override);
    }
    return ergo_exl3_v2::dispatch_6bit_lm_head<false>(
        x, trellis, suh, svh, out_scale, M, V_loc, K, vocab_start,
        scfg, d_positions, nullptr, top4, amx, d_scratch, st, pdl, num_ctas_override);
}

static inline cudaError_t ergo_exl3_5bit_to_fp8_rowwise(
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    __nv_fp8_e4m3 *out_fp8,
    float *out_row_scale,
    int N,
    int K,
    cudaStream_t st,
    int mode_override = 0
) {
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0 ||
        !trellis || !suh || !svh || !out_fp8 || !out_row_scale) {
        return cudaErrorInvalidValue;
    }

    const int n_blocks = N / ergo_exl3_v2::kHadBlock;
    const int k_blocks = K / ergo_exl3_v2::kHadBlock;
    const uint4 *trellis_u4 = reinterpret_cast<const uint4 *>(trellis);
    const int eff_pdl = ergo_exl3_v2::default_pdl_enabled();

    const bool use_fused = (mode_override == 1);
    if (use_fused) {
        ergo_exl3_v2::k_exl3_5bit_to_fp8_fused_nblock<<<n_blocks, 256, 0, st>>>(
            trellis_u4, suh, svh, out_scale, out_fp8, out_row_scale, N, K);
        return cudaGetLastError();
    }

    const int z_ctas = (N + 255) / 256;
    const dim3 grid2d((unsigned)n_blocks, (unsigned)((k_blocks + 1) / 2), 1u);
    ergo_exl3_v2::k_exl3_5bit_zero_amax<<<z_ctas, 256, 0, st>>>(out_row_scale, N);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    ergo_exl3_v2::launch_pdl(
        ergo_exl3_v2::k_exl3_5bit_amax_2d, grid2d, dim3(256u), 0, st, eff_pdl,
        trellis_u4, suh, svh, out_scale, out_row_scale, N, k_blocks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    ergo_exl3_v2::launch_pdl(
        ergo_exl3_v2::k_exl3_5bit_quant_fp8_2d, grid2d, dim3(256u), 0, st, eff_pdl,
        trellis_u4, suh, svh, out_scale, out_row_scale, out_fp8, N, K, k_blocks);
    return cudaGetLastError();
}

static inline cudaError_t ergo_exl3_6bit_to_int8_rowwise(
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    int8_t *out_int8,
    float *out_row_scale,
    int N,
    int K,
    cudaStream_t st
) {
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0 ||
        !trellis || !suh || !svh || !out_int8 || !out_row_scale) {
        return cudaErrorInvalidValue;
    }
    const int n_blocks = N / ergo_exl3_v2::kHadBlock;
    ergo_exl3_v2::k_exl3_6bit_to_int8_fused_nblock<<<n_blocks, 256, 0, st>>>(
        reinterpret_cast<const uint4 *>(trellis), suh, svh, out_scale, out_int8, out_row_scale, N, K);
    return cudaGetLastError();
}
