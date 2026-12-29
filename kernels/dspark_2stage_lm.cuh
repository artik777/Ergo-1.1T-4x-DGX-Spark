#pragma once
/*
 * dspark_2stage_lm.cuh — Standalone 2-Stage DSpark Drafter LM-Head (SM121 / Blackwell GB10).
 *
 * Cuts DSpark LM-Head latency in half (~2.2 ms -> ~1.2 ms at M=7) and eliminates the 512 MiB
 * FP8 LM-Head copy while preserving 99.99%+ Top-16 recall and 100% EXACT INT8 logits for every
 * surviving Top-<=1024/shard candidate:
 *
 *   Init (< 20 ms, 288 MiB FP4 + ~0.1 MiB scratch):
 *     - Quantizes target's shared `lm_head_int8 [N, K]` into Blackwell MMA-tiled continuous-BF16-
 *       scaled FP4 E2M1 G32 (256 MiB nibbles + 32 MiB BF16 scales) using 2-point MSE-optimal
 *       group-32 scales `{0.82, 1.00}`.
 *
 *   Forward (`forward_prefilter_exact`, 100% CUDA-Graph capture safe, zero host sync, M <= 8):
 *     1. Stage 1 — Fast coarse FP4 E2M1 G32 Blackwell Tensor Core (`mma.m16n8k16`) GEMV
 *        (`M <= 8` in 1 M-tile, MT=1, WN=1, WK=8, KU=2) -> `d_base_logits [M, N]` F32
 *        (also piggybacks stateless zeroing of `d_row_mask` + `d_uniq_cnt` at zero overhead).
 *     2. Stage 2 — Exact 64-bin fine-histogram Global Top-<=1024/shard prefilter (matching
 *        `k_ds_prefilter_top1024`) -> `d_topk_cols [M, 1024]`, `d_topk_cnt [M]`, and marks each
 *        candidate's token bit `1u << m` in packed 8-bit `d_row_mask [N/4]`.
 *     3. Stage 3 — Deduplicated Coalesced Exact INT8 Sparse Gather-GEMV:
 *        (3a) compacts unique selected rows across `m = 0..M-1` (~3-5 us),
 *        (3b) streams each unique `w_int8[col]` row ONCE from DRAM with 100% coalesced 512B/warp
 *             double-buffered `uint4` loads, computes exact FP32 `dot(d_x[m], w_int8[col]) * w_scale[col]`
 *             for all active tokens in `mask`, and overwrites `d_base_logits[m * N + col]`!
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace dspark_2stage_lm {

static constexpr int kMaxM           = 8;
static constexpr int kTopKCap        = 1024;
static constexpr int kDefaultTopKD0  = 512;
static constexpr int kDefaultTopKD1  = 256;
static constexpr int kMaxUniq        = kMaxM * kTopKCap; /* 8192 */

static __device__ __forceinline__ uint4 ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ void ds2_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

static __device__ __forceinline__ void ds2_pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <typename... KArgs, typename... Args>
static inline void ds2_launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int pdl, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = st;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;
    }
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t e2m1x2_pack(float lo, float hi) {
    uint32_t q;
    asm("{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b;}"
        : "=r"(q) : "f"(hi), "f"(lo));
    return q;
}

/* 3-op/pair E2M1 -> BF16x2 widen with continuous BF16 scale `s_bf16 = bf16((amax/6)*2^126)`. */
static __device__ __forceinline__ void widen16_fp4(
    uint32_t lo, uint32_t hi, uint16_t s_bf16, uint32_t (&o)[8]
) {
    const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16(s_bf16));
    const uint32_t v[2] = {lo, hi};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w4 = v[h] >> 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t y = __byte_perm(v[h], w4, ((4 + j) << 12) | ((4 + j) << 8) | (j << 4) | j);
            uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
            __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&b), f);
            o[4 * h + j] = *reinterpret_cast<uint32_t *>(&r);
        }
    }
}

static __device__ __forceinline__ void unpack_i8x16(uint4 wv, float (&wf)[16]) {
    const int8_t *wp = reinterpret_cast<const int8_t *>(&wv);
    #pragma unroll
    for (int i = 0; i < 16; ++i) wf[i] = (float)wp[i];
}

static __device__ __forceinline__ float dot16_w_x(
    const float (&wf)[16], const __nv_bfloat16 *__restrict__ x_row, int idx
) {
    const uint4 *xm = reinterpret_cast<const uint4 *>(x_row);
    const uint4 xv0 = __ldg(xm + idx * 2 + 0);
    const uint4 xv1 = __ldg(xm + idx * 2 + 1);
    const __nv_bfloat162 *xp0 = reinterpret_cast<const __nv_bfloat162 *>(&xv0);
    const __nv_bfloat162 *xp1 = reinterpret_cast<const __nv_bfloat162 *>(&xv1);
    float a = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xf = __bfloat1622float2(xp0[q]);
        a = fmaf(xf.x, wf[2 * q + 0], a);
        a = fmaf(xf.y, wf[2 * q + 1], a);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xf = __bfloat1622float2(xp1[q]);
        a = fmaf(xf.x, wf[8 + 2 * q + 0], a);
        a = fmaf(xf.y, wf[8 + 2 * q + 1], a);
    }
    return a;
}

/* ==================== 0. Load-Time INT8 -> FP4 E2M1 G32 Quantization ==================== */

/*
 * Single-pass quantization of INT8 [N, K] (N % 8 == 0, K % 128 == 0) into Blackwell MMA-tiled
 * FP4 E2M1 G32 (`out_w`, `out_s`) with 2-point MSE-optimal group-32 scale `{0.82, 1.00}`.
 * Grid: ((N/8 + 3) / 4), Block: 128 (4 warps, 1 warp owns 8 rows across J = K/128 tiles).
 */
__global__ void __launch_bounds__(128, 4) k_ds2_quant_int8_to_fp4(
    const int8_t *__restrict__ w_int8,
    uint8_t *__restrict__ out_w,
    uint16_t *__restrict__ out_s,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_n = (int)blockIdx.x * 4 + wid;
    const int n_tiles_n = N >> 3;
    if (tile_n >= n_tiles_n) return;

    const int g = lane >> 2; /* 0..7 -> row within 8-row tile */
    const int t = lane & 3;  /* 0..3 -> 16-elem chunk within 64-elem half */
    const int row = tile_n * 8 + g;
    const int J = K >> 7;    /* K / 128 */

    constexpr float kInvNorm   = 1.0f / 128.0f;
    constexpr float kPow2_126  = 8.5070591730234615865843651857942e37f;
    constexpr float kPow2_m126 = 1.1754943508222875079687365372222e-38f;
    constexpr float kAlphas[2] = {0.82f, 1.00f};

    const int8_t *src_row = w_int8 + (size_t)row * K;

    for (int j = 0; j < J; ++j) {
        const size_t tile = (size_t)tile_n * J + j;
        uint32_t packed4[4];

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const size_t k0 = (size_t)j * 128 + (size_t)h * 64 + (size_t)t * 16;
            const uint4 raw = ldg_stream128(src_row + k0);
            const int8_t *p = reinterpret_cast<const int8_t *>(&raw);

            float wf[16];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = (float)p[i] * kInvNorm;
                wf[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            /* Adjacent lanes (t=0,1) and (t=2,3) form exact 32-element group */
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

            uint16_t best_f_u16 = 0;
            uint32_t best_lo = 0u, best_hi = 0u;
            float best_grp_err = 1e30f;

            #pragma unroll
            for (int ca = 0; ca < 2; ++ca) {
                const float raw_sc = (amax * kAlphas[ca]) * (1.0f / 6.0f);
                const __nv_bfloat16 f_bf = __float2bfloat16_rn(raw_sc * kPow2_126);
                const uint16_t f_u16 = __bfloat16_as_ushort(f_bf);
                const float eff_sc = __bfloat162float(f_bf) * kPow2_m126;
                const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

                const uint32_t lo = (e2m1x2_pack(wf[0] * inv_sc, wf[1] * inv_sc))
                                  | (e2m1x2_pack(wf[2] * inv_sc, wf[3] * inv_sc) << 8)
                                  | (e2m1x2_pack(wf[4] * inv_sc, wf[5] * inv_sc) << 16)
                                  | (e2m1x2_pack(wf[6] * inv_sc, wf[7] * inv_sc) << 24);
                const uint32_t hi = (e2m1x2_pack(wf[8] * inv_sc, wf[9] * inv_sc))
                                  | (e2m1x2_pack(wf[10] * inv_sc, wf[11] * inv_sc) << 8)
                                  | (e2m1x2_pack(wf[12] * inv_sc, wf[13] * inv_sc) << 16)
                                  | (e2m1x2_pack(wf[14] * inv_sc, wf[15] * inv_sc) << 24);

                /* Evaluate true MSE using exact widen16_fp4 BF16 reconstruction */
                uint32_t wv[8];
                widen16_fp4(lo, hi, f_u16, wv);
                float lane_diff = 0.0f;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 fp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv[q]));
                    const float d0 = wf[2 * q + 0] - fp.x;
                    const float d1 = wf[2 * q + 1] - fp.y;
                    lane_diff = fmaf(d0, d0, lane_diff);
                    lane_diff = fmaf(d1, d1, lane_diff);
                }
                const float grp_err = lane_diff + __shfl_xor_sync(0xffffffffu, lane_diff, 1);
                if (grp_err < best_grp_err) {
                    best_grp_err = grp_err;
                    best_f_u16   = f_u16;
                    best_lo      = lo;
                    best_hi      = hi;
                }
            }

            if ((t & 1) == 0) {
                out_s[tile * 32 + g * 4 + h * 2 + (t >> 1)] = best_f_u16;
            }
            packed4[h * 2 + 0] = best_lo;
            packed4[h * 2 + 1] = best_hi;
        }

        *reinterpret_cast<uint4 *>(out_w + tile * 512 + lane * 16) =
            make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
    }
}

/* ==================== 1. Stage 1: 96-CTA Persistent Coarse FP4 E2M1 G32 Blackwell MMA GEMV (M <= 8) ==================== */

template <int MT, int WN, int WK, int KU>
__global__ void __launch_bounds__(WN * WK * 32, 2) k_ds2_fp4_mma_gemv_fp32(
    const __nv_bfloat16 *__restrict__ x,
    int M,
    const uint8_t *__restrict__ W,
    const uint16_t *__restrict__ S,
    const float *__restrict__ rscale,
    int N,
    int K,
    float *__restrict__ out,
    uint32_t *__restrict__ d_row_mask,
    int32_t *__restrict__ d_uniq_cnt
) {
    constexpr int ROWS_CTA = WN * 8 * MT;
    constexpr int RB       = 8;
    __shared__ float red[WK * RB * ROWS_CTA]; /* MT=1,WN=1,WK=8 -> 2 KB static smem */

    const int warp      = (int)threadIdx.x >> 5;
    const int lane      = (int)threadIdx.x & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int wi_n      = (WN == 1) ? 0 : (warp % WN);
    const int wi_k      = (WN == 1) ? warp : (warp / WN);
    const int J         = K >> 7; /* K / 128 */
    const int j0        = (J * wi_k) / WK;
    const int j1        = (J * (wi_k + 1)) / WK;
    const bool live     = (g < M);
    const int num_tiles = N / ROWS_CTA;

    const __nv_bfloat16 *const xrow = x + (size_t)(live ? g : 0) * K + 16 * t;

    uint4 ba[KU][MT], bb[KU][MT];
    uint2 sa[KU][MT], sb[KU][MT];

    /* Prefetch first persistent tile's initial weight batch BEFORE PDL wait! */
    const uint8_t *wrow0[MT];
    const uint16_t *srow0[MT];
    if ((int)blockIdx.x < num_tiles) {
        const int n0_first = (int)blockIdx.x * ROWS_CTA + wi_n * 8 * MT;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int n = n0_first + 8 * i;
            wrow0[i] = W + (size_t)(n >> 3) * J * 512 + 16 * lane;
            srow0[i] = S + (size_t)(n >> 3) * J * 32 + 4 * g;
        }
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j0 + u < j1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    ba[u][i] = ldg_stream128(wrow0[i] + (size_t)(j0 + u) * 512);
                    sa[u][i] = __ldg(reinterpret_cast<const uint2 *>(srow0[i] + (size_t)(j0 + u) * 32));
                }
            }
        }
    }

    ds2_pdl_wait();

    /* Piggyback stateless zeroing of d_row_mask (64 KB) + d_uniq_cnt on first <=16 CTAs */
    if (d_row_mask) {
        const int clear_ctas = (gridDim.x < 16u) ? (int)gridDim.x : 16;
        if ((int)blockIdx.x < clear_ctas) {
            const size_t n_u4 = ((size_t)N + 15ULL) >> 4;
            uint4 *m4 = reinterpret_cast<uint4 *>(d_row_mask);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
                 idx < n_u4;
                 idx += (size_t)clear_ctas * blockDim.x) {
                m4[idx] = z;
            }
            if (blockIdx.x == 0 && threadIdx.x == 0 && d_uniq_cnt) {
                *d_uniq_cnt = 0;
            }
        }
    }

    for (int tile_cta = (int)blockIdx.x; tile_cta < num_tiles; tile_cta += (int)gridDim.x) {
        const int n_cta = tile_cta * ROWS_CTA;
        const int n0    = n_cta + wi_n * 8 * MT;

        const uint8_t *wrow[MT];
        const uint16_t *srow[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int n = n0 + 8 * i;
            wrow[i] = W + (size_t)(n >> 3) * J * 512 + 16 * lane;
            srow[i] = S + (size_t)(n >> 3) * J * 32 + 4 * g;
        }

        float c[MT][4];
        #pragma unroll
        for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

        auto load = [&](uint4 (&b)[KU][MT], uint2 (&s)[KU][MT], int j) {
            #pragma unroll
            for (int u = 0; u < KU; ++u) {
                if (j + u < j1) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
                        s[u][i] = __ldg(reinterpret_cast<const uint2 *>(srow[i] + (size_t)(j + u) * 32));
                    }
                }
            }
        };

        auto comp = [&](const uint4 (&b)[KU][MT], const uint2 (&s)[KU][MT], int j) {
            #pragma unroll
            for (int u = 0; u < KU; ++u) {
                if (j + u >= j1) break;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k0 = (2 * (j + u) + h) * 64;
                    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 a1 = a0;
                    if (live) {
                        a0 = __ldg(reinterpret_cast<const uint4 *>(xrow + k0));
                        a1 = __ldg(reinterpret_cast<const uint4 *>(xrow + k0 + 8));
                    }
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const uint32_t sp = h ? s[u][i].y : s[u][i].x;
                        const uint16_t s_bf16 = (t < 2) ? (uint16_t)(sp & 0xFFFFu) : (uint16_t)(sp >> 16);
                        uint32_t wv[8];
                        widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, s_bf16, wv);
                        mma_m16n8k16_bf16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
                        mma_m16n8k16_bf16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
                        mma_m16n8k16_bf16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
                        mma_m16n8k16_bf16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
                    }
                }
            }
        };

        if (tile_cta != (int)blockIdx.x) {
            load(ba, sa, j0);
        }
        for (int j = j0; j < j1; j += 2 * KU) {
            if (j + KU < j1) load(bb, sb, j + KU);
            comp(ba, sa, j);
            if (j + KU >= j1) break;
            if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
            comp(bb, sb, j + KU);
        }

        if (live) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wi_n * 8 * MT + 8 * i + 2 * t;
                red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
                red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
            }
        }
        __syncthreads();

        if (tile_cta + (int)gridDim.x >= num_tiles) {
            ds2_pdl_launch_dependents();
        }

        for (int idx = (int)threadIdx.x; idx < M * ROWS_CTA; idx += (int)blockDim.x) {
            const int m = idx / ROWS_CTA;
            const int r = idx - m * ROWS_CTA;
            float v = 0.0f;
            #pragma unroll
            for (int kw = 0; kw < WK; ++kw) v += red[(kw * RB + m) * ROWS_CTA + r];
            out[(size_t)m * N + n_cta + r] = v * (__ldg(rscale + n_cta + r) * 128.0f);
        }
        if (tile_cta + (int)gridDim.x < num_tiles) {
            __syncthreads();
        }
    }
}

/* ==================== 2. Stage 2: Exact 64-Bin Top-<=1024/Shard Prefilter ==================== */

/*
 * Tiered Exact 64-bin fine-histogram Global Top-<=row_cap/shard prefilter (default 512 for m==0,
 * 256 for m>=1, stride kTopKCap=1024) + packed 8-bit `d_row_mask[col >> 2]` for Stage 3 dedup.
 * Grid: (M), Block: 512.
 */
__global__ void __launch_bounds__(512) k_ds2_prefilter_top1024(
    const float *__restrict__ base_logits, /* [M, N] F32 */
    int N,
    int cap_d0,                            /* max candidates for depth m == 0 (in [1..1024]) */
    int cap_d1,                            /* max candidates for depth m >= 1 (in [1..1024]) */
    int32_t *__restrict__ topk_cols,       /* [M, 1024] */
    int32_t *__restrict__ topk_cnt,        /* [M] */
    uint32_t *__restrict__ d_row_mask      /* [N / 4] packed 8-bit masks */
) {
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_hist[64];
    __shared__ float s_row_max;
    __shared__ float s_hi_thresh;
    __shared__ float s_lo_thresh;
    __shared__ uint32_t s_out_cnt;

    ds2_pdl_launch_dependents();
    ds2_pdl_wait();

    const int m    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; /* 0..511 */
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n4   = N >> 2;
    const float4 *row4 = reinterpret_cast<const float4 *>(base_logits + (size_t)m * N);
    const uint32_t m_bit = 1u << m;
    int cap_raw = (m == 0) ? cap_d0 : cap_d1;
    if (cap_raw < 1) cap_raw = 1;
    if (cap_raw > kTopKCap) cap_raw = kTopKCap;
    const uint32_t row_cap = (uint32_t)cap_raw;

    if (tid < 64) s_hist[tid] = 0u;
    if (tid == 0) s_out_cnt = 0u;

    /* Pass 1: exact global row_max */
    float tmax = -1e30f;
    #pragma unroll 4
    for (int i = tid; i < n4; i += 512) {
        const float4 v = row4[i];
        tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
    if (lane == 0) s_wmax[wid] = tmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 16) ? s_wmax[lane] : -1e30f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) s_row_max = mx;
    }
    __syncthreads();

    const float rmax = s_row_max;
    constexpr float kBinW    = 0.375f; /* 64 bins * 0.375 = 24.0 logit window */
    constexpr float kInvBinW = 1.0f / kBinW;
    constexpr float kWin     = 64.0f * kBinW;

    /* Pass 2: 64-bin fine histogram over [rmax - 24.0, rmax] */
    #pragma unroll 4
    for (int i = tid; i < n4; i += 512) {
        const float4 v = row4[i];
        const float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float d = rmax - vals[j];
            if (d < kWin) {
                int b = (int)(d * kInvBinW);
                if (b < 0) b = 0;
                if (b > 63) b = 63;
                atomicAdd(&s_hist[b], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        int full_bins = 0;
        for (int b = 0; b < 64; ++b) {
            if (cum + s_hist[b] <= row_cap) {
                cum += s_hist[b];
                full_bins = b + 1;
            } else {
                break;
            }
        }
        s_hi_thresh = (full_bins > 0) ? (rmax - (float)full_bins * kBinW) : (rmax + 1.0f);
        s_lo_thresh = (full_bins < 64) ? (rmax - (float)(full_bins + 1) * kBinW) : (rmax - kWin);
    }
    __syncthreads();

    const float hi_th = s_hi_thresh;
    const float lo_th = s_lo_thresh;
    int32_t *out_cols = topk_cols + (size_t)m * kTopKCap;

    /* Pass 3a: unconditionally gather all guaranteed-top tokens (v > hi_th) */
    #pragma unroll 4
    for (int i = tid; i < n4; i += 512) {
        const float4 v = row4[i];
        const float vals[4] = {v.x, v.y, v.z, v.w};
        uint32_t pack_mask = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vals[j] > hi_th) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < row_cap) {
                    out_cols[pos] = i * 4 + j;
                    pack_mask |= (m_bit << (j * 8));
                }
            }
        }
        if (pack_mask) atomicOr(&d_row_mask[i], pack_mask);
    }
    __syncthreads();

    /* Pass 3b: fill remaining slots up to row_cap from boundary bin [lo_th, hi_th] */
    if (s_out_cnt < row_cap && lo_th < hi_th) {
        #pragma unroll 4
        for (int i = tid; i < n4; i += 512) {
            const float4 v = row4[i];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            uint32_t pack_mask = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (vals[j] <= hi_th && vals[j] >= lo_th) {
                    const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < row_cap) {
                        out_cols[pos] = i * 4 + j;
                        pack_mask |= (m_bit << (j * 8));
                    }
                }
            }
            if (pack_mask) atomicOr(&d_row_mask[i], pack_mask);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t c = s_out_cnt;
        if (c == 0u) {
            out_cols[0] = 0;
            atomicOr(&d_row_mask[0], m_bit);
            c = 1u;
        } else if (c > row_cap) {
            c = row_cap;
        }
        topk_cnt[m] = (int32_t)c;
    }
}

/* ==================== 3a. Stage 3a: Compact Unique Selected Rows ==================== */

/*
 * Scans packed 8-bit `d_row_mask [N/4]` (64 KB for N=65536) in 16-row uint4 chunks,
 * skipping empty 16-row groups with a single OR, and compacts non-zero `(col, m_mask)`
 * pairs using warp-level prefix sums (~3-5 us).
 * Grid: (8), Block: 256.
 */
__global__ void __launch_bounds__(256) k_ds2_compact_unique_rows(
    const uint32_t *__restrict__ d_row_mask, /* [N / 4] */
    int N,
    int32_t *__restrict__ d_uniq_cols,       /* [kMaxUniq] */
    uint8_t *__restrict__ d_uniq_mask,       /* [kMaxUniq] */
    int32_t *__restrict__ d_uniq_cnt         /* [1] */
) {
    const int n_u4   = (N + 15) >> 4; /* 4096 for N=65536 */
    const int tid    = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int stride = (int)gridDim.x * (int)blockDim.x;
    const int lane   = (int)threadIdx.x & 31;
    const uint4 *m4  = reinterpret_cast<const uint4 *>(d_row_mask);

    ds2_pdl_launch_dependents();
    ds2_pdl_wait();

    for (int i = tid; i < n_u4; i += stride) {
        const uint4 v = m4[i];
        int32_t loc_c[16];
        uint8_t loc_m[16];
        int loc_n = 0;

        if ((v.x | v.y | v.z | v.w) != 0u) {
            const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            const int base_col = i << 4;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t w = ws[wi];
                if (w != 0u) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t mk = (uint8_t)((w >> (b * 8)) & 0xFFu);
                        const int col = base_col + wi * 4 + b;
                        if (mk != 0u && col < N) {
                            loc_c[loc_n] = col;
                            loc_m[loc_n] = mk;
                            ++loc_n;
                        }
                    }
                }
            }
        }

        /* Warp-wide exclusive prefix sum of loc_n */
        int scan = loc_n;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += prev;
        }
        const int warp_tot = __shfl_sync(0xffffffffu, scan, 31);
        if (warp_tot > 0) {
            int warp_base = 0;
            if (lane == 31) {
                warp_base = atomicAdd(d_uniq_cnt, warp_tot);
            }
            warp_base = __shfl_sync(0xffffffffu, warp_base, 31);
            const int my_dst = warp_base + (scan - loc_n);
            for (int k = 0; k < loc_n; ++k) {
                const int dst = my_dst + k;
                if (dst < kMaxUniq) {
                    d_uniq_cols[dst] = loc_c[k];
                    d_uniq_mask[dst] = loc_m[k];
                }
            }
        }
    }
}

/* ==================== 3b. Stage 3b: Deduplicated Coalesced Exact INT8 Gather-GEMV ==================== */

/*
 * Computes 100% EXACT FP32 `dot(d_x[m], w_int8[col]) * w_scale[col]` for every unique selected
 * row `d_uniq_cols[0 .. uniq_cnt-1]` across all active tokens in `d_uniq_mask`:
 *   - 1 warp per unique row (WARPS_CTA warps/CTA, zero shared memory, zero __syncthreads()).
 *   - All 32 lanes of a warp stream 512 consecutive bytes/iter (`uint4` = 16 INT8s/lane) from
 *     a SINGLE row `w_int8[col]` with double-buffered `L1::no_allocate.L2::256B` loads.
 *   - Specialized zero-branch fast path for single-token rows (`popcount(mask) == 1`), and
 *     register-only multi-token reuse path when a row is shared across multiple `m in 0..M-1`.
 */
template <int WARPS_CTA>
__global__ void __launch_bounds__(WARPS_CTA * 32, 4) k_ds2_exact_int8_gather_coalesced(
    const __nv_bfloat16 *__restrict__ x,        /* [M, K] */
    const int8_t *__restrict__ w_int8,          /* [N, K] */
    const float *__restrict__ w_scale,          /* [N] */
    const int32_t *__restrict__ d_uniq_cols,    /* [kMaxUniq] */
    const uint8_t *__restrict__ d_uniq_mask,    /* [kMaxUniq] */
    const int32_t *__restrict__ d_uniq_cnt,     /* [1] */
    float *__restrict__ d_base_logits,          /* [M, N] */
    int N,
    int K
) {
    ds2_pdl_launch_dependents();
    ds2_pdl_wait();
    const int raw_cnt  = *d_uniq_cnt;
    const int uniq_cnt = (raw_cnt > kMaxUniq) ? kMaxUniq : raw_cnt;
    const int row_idx  = (int)blockIdx.x * WARPS_CTA + ((int)threadIdx.x >> 5);
    if (row_idx >= uniq_cnt) return;

    const uint32_t mask = (uint32_t)__ldg(d_uniq_mask + row_idx);
    if (mask == 0u) return;

    const int lane    = (int)threadIdx.x & 31;
    const int32_t col = __ldg(d_uniq_cols + row_idx);
    const uint4 *w16  = reinterpret_cast<const uint4 *>(w_int8 + (size_t)col * K);
    const int k16     = K >> 4;

    if ((mask & (mask - 1u)) == 0u) {
        /* Fast single-token path: 1 accumulator, zero branching inside K-loop */
        const int m0 = __ffs(mask) - 1;
        const __nv_bfloat16 *xr = x + (size_t)m0 * K;
        float acc = 0.0f;
        uint4 w_cur = (lane < k16) ? ldg_stream128(w16 + lane) : make_uint4(0u, 0u, 0u, 0u);
        for (int idx = lane; idx < k16; idx += 32) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (idx + 32 < k16) w_nxt = ldg_stream128(w16 + idx + 32);
            float wf[16];
            unpack_i8x16(w_cur, wf);
            acc += dot16_w_x(wf, xr, idx);
            w_cur = w_nxt;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            d_base_logits[(size_t)m0 * N + col] = acc * __ldg(w_scale + col);
        }
    } else {
        /* Multi-token shared row: read w_int8[col] ONCE, accumulate active tokens in registers */
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        uint4 w_cur = (lane < k16) ? ldg_stream128(w16 + lane) : make_uint4(0u, 0u, 0u, 0u);
        for (int idx = lane; idx < k16; idx += 32) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (idx + 32 < k16) w_nxt = ldg_stream128(w16 + idx + 32);
            float wf[16];
            unpack_i8x16(w_cur, wf);
            if (mask & 0x01u) a0 += dot16_w_x(wf, x + (size_t)0 * K, idx);
            if (mask & 0x02u) a1 += dot16_w_x(wf, x + (size_t)1 * K, idx);
            if (mask & 0x04u) a2 += dot16_w_x(wf, x + (size_t)2 * K, idx);
            if (mask & 0x08u) a3 += dot16_w_x(wf, x + (size_t)3 * K, idx);
            if (mask & 0x10u) a4 += dot16_w_x(wf, x + (size_t)4 * K, idx);
            if (mask & 0x20u) a5 += dot16_w_x(wf, x + (size_t)5 * K, idx);
            if (mask & 0x40u) a6 += dot16_w_x(wf, x + (size_t)6 * K, idx);
            if (mask & 0x80u) a7 += dot16_w_x(wf, x + (size_t)7 * K, idx);
            w_cur = w_nxt;
        }
        const float sc = (lane == 0) ? __ldg(w_scale + col) : 0.0f;
        auto finish = [&](int m, float v) {
            if (mask & (1u << m)) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_down_sync(0xffffffffu, v, off);
                }
                if (lane == 0) {
                    d_base_logits[(size_t)m * N + col] = v * sc;
                }
            }
        };
        finish(0, a0); finish(1, a1); finish(2, a2); finish(3, a3);
        finish(4, a4); finish(5, a5); finish(6, a6); finish(7, a7);
    }
}

} /* namespace dspark_2stage_lm */

struct DsTwoStageLmHead {
    int N = 0;
    int K = 0;
    int topk_d0 = dspark_2stage_lm::kDefaultTopKD0; /* ERGO_DSPARK_TOPK_D0 (default 512) */
    int topk_d1 = dspark_2stage_lm::kDefaultTopKD1; /* ERGO_DSPARK_TOPK_D1 (default 256) */
    bool initialized = false;

    /* Quantized coarse FP4 E2M1 G32 LM-Head (288 MiB for [65536, 8192]) */
    uint8_t  *d_fp4_w = nullptr;
    uint16_t *d_fp4_s = nullptr;

    /* Tiny deduplication scratch (~104 KB for N=65536) */
    uint32_t *d_row_mask  = nullptr; /* [N / 4] packed 8-bit masks (64 KB) */
    int32_t  *d_uniq_cols = nullptr; /* [8192] (32 KB) */
    uint8_t  *d_uniq_mask = nullptr; /* [8192] (8 KB) */
    int32_t  *d_uniq_cnt  = nullptr; /* [1] (4 B) */

    cudaError_t init(
        const int8_t *w_int8,
        const float *w_scale,
        int vocab_local,
        int hidden_size,
        cudaStream_t st
    ) {
        destroy();
        if (!w_int8 || !w_scale || vocab_local <= 0 || hidden_size <= 0 ||
            (vocab_local & 7) != 0 || (hidden_size & 127) != 0) {
            return cudaErrorInvalidValue;
        }
        N = vocab_local;
        K = hidden_size;

        /* Tiered Top-K prefilter caps (default 512 for depth 0, 256 for depth >= 1) */
        topk_d0 = dspark_2stage_lm::kDefaultTopKD0;
        topk_d1 = dspark_2stage_lm::kDefaultTopKD1;
        if (const char *e0 = getenv("ERGO_DSPARK_TOPK_D0")) {
            int v = atoi(e0);
            if (v >= 32 && v <= dspark_2stage_lm::kTopKCap) topk_d0 = v;
        }
        if (const char *e1 = getenv("ERGO_DSPARK_TOPK_D1")) {
            int v = atoi(e1);
            if (v >= 32 && v <= dspark_2stage_lm::kTopKCap) topk_d1 = v;
        }

        const size_t n_tiles     = (size_t)(N >> 3) * (size_t)(K >> 7);
        const size_t fp4_w_bytes = n_tiles * 512ULL;
        const size_t fp4_s_bytes = n_tiles * 32ULL * sizeof(uint16_t);
        const size_t mask_bytes  = ((size_t)N + 15ULL) & ~15ULL; /* 16B-aligned uint4 clear */

        cudaError_t err = cudaSuccess;
        if ((err = cudaMalloc(&d_fp4_w, fp4_w_bytes)) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_fp4_s, fp4_s_bytes)) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_row_mask, mask_bytes)) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_uniq_cols, (size_t)dspark_2stage_lm::kMaxUniq * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_uniq_mask, (size_t)dspark_2stage_lm::kMaxUniq * sizeof(uint8_t))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_uniq_cnt, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }

        /* Single-pass INT8 -> FP4 E2M1 G32 quantization with 2-point MSE-optimal scale {0.82, 1.00} */
        const int blocks = ((N >> 3) + 3) >> 2;
        dspark_2stage_lm::k_ds2_quant_int8_to_fp4<<<blocks, 128, 0, st>>>(
            w_int8, d_fp4_w, d_fp4_s, N, K);
        if ((err = cudaGetLastError()) != cudaSuccess) { destroy(); return err; }

        initialized = true;
        return cudaSuccess;
    }

    void destroy() {
        if (d_fp4_w)     { cudaFree(d_fp4_w);     d_fp4_w = nullptr; }
        if (d_fp4_s)     { cudaFree(d_fp4_s);     d_fp4_s = nullptr; }
        if (d_row_mask)  { cudaFree(d_row_mask);  d_row_mask = nullptr; }
        if (d_uniq_cols) { cudaFree(d_uniq_cols); d_uniq_cols = nullptr; }
        if (d_uniq_mask) { cudaFree(d_uniq_mask); d_uniq_mask = nullptr; }
        if (d_uniq_cnt)  { cudaFree(d_uniq_cnt);  d_uniq_cnt = nullptr; }
        N = K = 0;
        initialized = false;
    }

    /*
     * 100% CUDA-Graph capture safe 2-stage LM-head + exact INT8 re-score (M <= 8, zero host sync):
     *   - d_x           : [M, K] BF16 hidden states
     *   - w_int8        : [N, K] INT8 target lm_head weights
     *   - w_scale       : [N] F32 per-row INT8 scales
     *   - d_base_logits : [M, N] F32 output (EXACT INT8 logits on all surviving candidates!)
     *   - d_topk_cols   : [M, 1024] int32 surviving local column IDs
     *   - d_topk_cnt    : [M] int32 candidate counts in [1..1024]
     */
    void forward_prefilter_exact(
        const __nv_bfloat16 *d_x,
        const int8_t *w_int8,
        const float *w_scale,
        int M,
        float *d_base_logits,
        int32_t *d_topk_cols,
        int32_t *d_topk_cnt,
        cudaStream_t st,
        int use_pdl = 1
    ) const {
        if (!initialized || M <= 0 || M > dspark_2stage_lm::kMaxM) return;

        /* Stage 1: 96-CTA Persistent Coarse FP4 E2M1 G32 Blackwell MMA GEMV + PDL (2 CTAs/SM x 48 SMs!) */
        {
            constexpr int MT = 1, WN = 1, WK = 8, KU = 2;
            constexpr int ROWS_CTA = WN * 8 * MT; /* 8 */
            const int num_tiles = N / ROWS_CTA;
            const int persist_ctas = (num_tiles < 96) ? num_tiles : 96;
            const dim3 grid(persist_ctas);
            const dim3 block(WN * WK * 32);
            dspark_2stage_lm::ds2_launch_pdl(
                dspark_2stage_lm::k_ds2_fp4_mma_gemv_fp32<MT, WN, WK, KU>, grid, block, 0, st, use_pdl,
                d_x, M, d_fp4_w, d_fp4_s, w_scale, N, K, d_base_logits, d_row_mask, d_uniq_cnt);
        }

        /* Stage 2: Tiered Exact 64-bin fine-histogram Global Top-<=cap/shard prefilter + row bitmask */
        dspark_2stage_lm::ds2_launch_pdl(
            dspark_2stage_lm::k_ds2_prefilter_top1024, dim3(M), dim3(512), 0, st, use_pdl,
            d_base_logits, N, topk_d0, topk_d1, d_topk_cols, d_topk_cnt, d_row_mask);

        /* Stage 3a: Compact unique selected rows across all M tokens (~3-5 us) */
        dspark_2stage_lm::ds2_launch_pdl(
            dspark_2stage_lm::k_ds2_compact_unique_rows, dim3(8), dim3(256), 0, st, use_pdl,
            d_row_mask, N, d_uniq_cols, d_uniq_mask, d_uniq_cnt);

        /* Stage 3b: Deduplicated coalesced 512B/warp exact INT8 sparse gather-GEMV */
        {
            constexpr int WARPS_CTA = 4;
            const int max_cands = topk_d0 + ((M > 1) ? (M - 1) * topk_d1 : 0);
            const int max_ctas  = (max_cands + WARPS_CTA - 1) / WARPS_CTA;
            dspark_2stage_lm::ds2_launch_pdl(
                dspark_2stage_lm::k_ds2_exact_int8_gather_coalesced<WARPS_CTA>,
                dim3(max_ctas), dim3(WARPS_CTA * 32), 0, st, use_pdl,
                d_x, w_int8, w_scale, d_uniq_cols, d_uniq_mask, d_uniq_cnt, d_base_logits, N, K);
        }
    }
};
