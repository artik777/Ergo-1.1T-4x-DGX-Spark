#pragma once
/*
 * dspark_exl3_4bit_sm121.cuh — Wave 11 Native SM121 (Blackwell GB10) 4-bit EXL3 `mul1` GEMV
 * for DSpark 5-layer decode (`M = 1..16`, 100% CUDA-Graph capture safe, 0 B spills).
 *
 * Computes exact EXL3 `mul1` (`cb = 2`, `mcg = false`) linear projection:
 *   out[m, n] = bf16( out_scale * svh[n] * Had128( Had128(x[m] * suh) @ W_4bit )[n] )
 *
 * Wave 11 SM121 Blackwell Turbo Overhaul:
 *   1. Zero-Tail-Wave 192-CTA Occupancy (4 warps = 128 th/CTA, 4 CTAs/SM x 48 SMs = 192 CTAs/wave):
 *        - `o` (N=8192, K=2048):      64 * sk=3 = 192 CTAs (exact 1.00 wave, kills 33% tail-wave!)
 *        - `down` (N=8192, K=4096):   64 * sk=3 = 192 CTAs (exact 1.00 wave!)
 *        - `gate_up+SwiGLU` (N=4096): 32 * sk=6 = 192 CTAs (exact 1.00 wave!)
 *        - `qkv` (N=2560, K=8192):    20 * sk=8 = 160 CTAs (1 wave, exact 4 Had128-tiles/warp!)
 *   2. Fused On-The-Fly Per-Had128 Input Rotation + Self-Resetting Split-K:
 *        - Eliminates ALL 20 separate `k_ds_exl3_rot_pack_input` / `rot_pack_dual` launches and
 *          all global `x_packed` / `row_scale` DRAM traffic!
 *        - Each `wi_k` 2-warp pair cooperatively rotates `M` rows of `x * suh` via FP32 `Had128`
 *          with per-(row, Had128-block) dynamic scaling into `[-16, +16]` (overflow-free even on
 *          Layer 4 `down_proj` with `exl3_input_shift=13`) using named 64-thread `bar.sync`.
 *   3. Fused `gate_up + SwiGLU` Epilogue (`ds_exl3_4bit_mul1_gate_up_swiglu_gemv`):
 *        - Eliminates all 5 `k_ds_swiglu_bf16` launches AND the entire `d_gu` DRAM write+read pass!
 *   4. SM121 Programmatic Dependent Launch (PDL) + Optional `Direct-TX` (`uma_tx_dev`) Output:
 *        - Prefetches first trellis weight batch BEFORE `griddepcontrol.wait`!
 *        - `o` and `down` write directly into the next RDMA UMA TX slot `(d_gpu_sync[1] + 1) & 1`,
 *          eliminating `d_o_loc` / `d_dn_loc` copy overhead before `ergo_rdma_allreduce_bf16_ring_only`!
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace ds_exl3 {

static constexpr int   kMaxM        = 8;
static constexpr int   kMaxM16      = 16;
static constexpr int   kHadBlock    = 128;
static constexpr float kHad128Scale = 0.08838834764831845f; /* 1 / sqrt(128) */

static inline size_t align256(size_t x) {
    return (x + 255u) & ~size_t(255u);
}

/*
 * Wave 11 Split-K selection for 4-warp (128 th/CTA) 192-CTA/wave GB10 saturation:
 *   - N=2560 (20 blocks, K=8192): sk=8 -> 160 CTAs (1 wave, 8 ht/CTA = 4 ht/warp)
 *   - N=4096 (32 blocks, K=8192): sk=6 -> 192 CTAs (exact 1.00 wave!)
 *   - N=8192 (64 blocks, K=2048/4096): sk=3 -> 192 CTAs (exact 1.00 wave, kills 33% tail-wave!)
 */
static inline int select_split_k(int N, int K) {
    const int n_blocks = N / kHadBlock; /* 20 (2560), 32 (4096), 64 (8192) */
    const int ht_total = K / kHadBlock; /* 16 (2048), 32 (4096), 64 (8192) */
    int sk = 1;
    if (n_blocks <= 24) {
        sk = 8; /* 20 * 8 = 160 CTAs (1 wave) */
    } else if (n_blocks <= 40) {
        sk = 6; /* 32 * 6 = 192 CTAs (exact 1.00 wave) */
    } else {
        sk = 3; /* 64 * 3 = 192 CTAs (exact 1.00 wave) */
    }
    /* Ensure each split-K CTA has at least 2 Had128 tiles (>= 1 per K-warp). */
    while (sk > 1 && (ht_total / sk) < 2) {
        --sk;
    }
    return sk;
}

template <typename... KArgs, typename... Args>
static inline cudaError_t launch_pdl(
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
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

static __device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

static __device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

static __device__ __forceinline__ void bar_sync_64(int bar_id) {
    asm volatile("bar.sync %0, 64;" :: "r"(bar_id) : "memory");
}

static __device__ __forceinline__ uint4 ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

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

/* Bit-exact exllamav3 mul1 (cb = 2) 2-weight decoder using native SM121 dp4a.u32.u32. */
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

/* Bit-exact exllamav3 dq8_aligned_4bits<cb=2> from a = tile[(lane+31)&31], b = tile[lane]. */
static __device__ __forceinline__ void dq8_4bit_mul1(
    uint32_t a,
    uint32_t b,
    uint2 &b0,
    uint2 &b1
) {
    uint32_t s, w0, w1, w3, w4, w5, w6;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));
    const uint32_t w7 = b & 0xffffu;
    asm("bfe.u32 %0, %1, 4, 16;"  : "=r"(w6) : "r"(b));
    asm("bfe.u32 %0, %1, 8, 16;"  : "=r"(w5) : "r"(b));
    asm("bfe.u32 %0, %1, 12, 16;" : "=r"(w4) : "r"(b));
    asm("bfe.u32 %0, %1, 16, 16;" : "=r"(w3) : "r"(b));
    const uint32_t w2 = s & 0xffffu;
    asm("bfe.u32 %0, %1, 4, 16;"  : "=r"(w1) : "r"(s));
    asm("bfe.u32 %0, %1, 8, 16;"  : "=r"(w0) : "r"(s));
    b0.x = decode_mul1_pair_u32(w0, w1);
    b0.y = decode_mul1_pair_u32(w2, w3);
    b1.x = decode_mul1_pair_u32(w4, w5);
    b1.y = decode_mul1_pair_u32(w6, w7);
}

/* m16n8k16 FP16->FP32 MMA for M <= 8 (rows 8..15 of A are zero, so d2/d3 stay 0). */
static __device__ __forceinline__ void mma_m16n8k16_f16_top8(
    float &c0,
    float &c1,
    uint32_t a0,
    uint32_t a2,
    uint32_t b0,
    uint32_t b1
) {
    asm("{ .reg .f32 d2, d3;\n"
        "  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, d2, d3}, {%2, 0, %3, 0}, {%4, %5}, {%0, %1, 0.0, 0.0}; }\n"
        : "+f"(c0), "+f"(c1)
        : "r"(a0), "r"(a2), "r"(b0), "r"(b1));
}

/* Full m16n8k16 FP16->FP32 MMA for M = 9..16 (all 16 rows active!). */
static __device__ __forceinline__ void mma_m16n8k16_f16_full(
    float &c0,
    float &c1,
    float &c2,
    float &c3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/*
 * Cooperative 2-warp (wi_n = 0, 1) on-the-fly Had128 rotation + dynamic [-16,+16] FP16 MMA packing
 * for one 128-element K-block `ht` (8 K-tiles). Writes directly to SMEM `s_a_wk[8][BANKS][32]` and
 * `s_tsc_wk[RM]` with zero global DRAM traffic!
 */
template <bool M16>
static __device__ __forceinline__ void rot_pack_had128_coop(
    const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ suh,
    uint2 (*s_a_wk)[M16 ? 2 : 1][32],
    float *s_tsc_wk,
    int ht,
    int M,
    int K,
    int wi_n,
    int lane
) {
    constexpr int RM = M16 ? kMaxM16 : kMaxM;
    const int col = ht * 128 + lane * 4;
    const uint2 sr = __ldg(reinterpret_cast<const uint2 *>(suh + col));
    const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
    const float2 sf0 = __half22float2(sh[0]);
    const float2 sf1 = __half22float2(sh[1]);

    const int sub = lane & 3;
    const int t   = ((sub & 1) << 1) | (sub >> 1);
    const int ktl = lane >> 2; /* 0..7 */

    for (int m = wi_n; m < RM; m += 2) {
        const int bank = M16 ? (m >> 3) : 0;
        const int ml   = m & 7;
        if (m < M) {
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
            const float tile_sc = (amax > 0.0f) ? (amax * (1.0f / 16.0f)) : 1.0f;
            const float inv_sc  = (amax > 0.0f) ? (16.0f / amax) : 0.0f;
            if (lane == 0) s_tsc_wk[m] = tile_sc;

            const __half2 hp0 = __floats2half2_rn(v.x * inv_sc, v.y * inv_sc);
            const __half2 hp1 = __floats2half2_rn(v.z * inv_sc, v.w * inv_sc);
            const uint32_t h01 = *reinterpret_cast<const uint32_t *>(&hp0);
            const uint32_t h23 = *reinterpret_cast<const uint32_t *>(&hp1);
            const uint32_t p01 = __shfl_xor_sync(0xffffffffu, h01, 2);
            const uint32_t p23 = __shfl_xor_sync(0xffffffffu, h23, 2);
            const uint32_t a0  = (sub < 2) ? h01 : p23;
            const uint32_t a2  = (sub < 2) ? p01 : h23;
            s_a_wk[ktl][bank][ml * 4 + t] = make_uint2(a0, a2);
        } else {
            if (lane == 0) s_tsc_wk[m] = 0.0f;
            s_a_wk[ktl][bank][ml * 4 + t] = make_uint2(0u, 0u);
        }
    }
}

/*
 * Wave 11 Single-Launch Fused-Rotation 4-Warp 4-bit EXL3 `mul1` GEMV + PDL + Optional Direct-TX!
 *   - 4 warps = 128 threads/CTA (WN = 2, WK = 2) -> 4 CTAs/SM = 192 CTAs/wave on GB10!
 *   - Grid: (N / 128, split_k, 1), Block: (128, 1, 1).
 *   - Self-resetting Split-K counter (`tile_done[blk_n] = 0u` in last CTA before PDL dependents).
 *   - Optional `uma_tx_dev != nullptr`: writes BF16 output directly to next RDMA UMA TX slot!
 */
template <bool SPLIT_K, bool M16 = false>
__global__ void __launch_bounds__(128, 4) k_ds_exl3_4bit_mul1_gemv_v2(
    const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ suh,
    const uint4 *__restrict__ trellis_u4,
    const __half *__restrict__ svh,
    float out_scale,
    float *__restrict__ partial,
    uint32_t *__restrict__ tile_done,
    __nv_bfloat16 *__restrict__ out,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint32_t *__restrict__ d_gpu_sync,
    int M,
    int N,
    int K,
    int split_k
) {
    constexpr int WN    = 2;
    constexpr int WK    = 2;
    constexpr int WARPS = WN * WK; /* 4 */
    constexpr int RM    = M16 ? kMaxM16 : kMaxM;
    constexpr int BANKS = M16 ? 2 : 1;

    struct KLoopSmem {
        uint4 b_stage[WARPS][32];        /* 4 * 512 B = 2,048 B */
        uint2 s_a[WK][8][BANKS][32];     /* 4,096 B (M<=8) or 8,192 B (M16) */
        float s_tsc[WK][RM];             /* 64 B or 128 B */
    };
    union SmemUnion {
        KLoopSmem kloop;
        float red[WK][RM][128];          /* 8,192 B (M<=8) or 16,384 B (M16) */
    };
    __shared__ SmemUnion smem;
    __shared__ int s_is_last;

    const int wid   = (int)threadIdx.x >> 5; /* 0..3 */
    const int lane  = (int)threadIdx.x & 31;
    const int wi_n  = wid & 1;               /* 0..1 */
    const int wi_k  = wid >> 1;              /* 0..1 */
    const int blk_n = (int)blockIdx.x;
    const int sk    = (int)blockIdx.y;

    const int ht_total   = K >> 7; /* K / 128 */
    const int ht_cta_beg = SPLIT_K ? (ht_total * sk) / split_k : 0;
    const int ht_cta_end = SPLIT_K ? (ht_total * (sk + 1)) / split_k : ht_total;
    const int ht_cta_len = ht_cta_end - ht_cta_beg;
    const int ht0        = ht_cta_beg + (ht_cta_len * wi_k) / WK;
    const int ht1        = ht_cta_beg + (ht_cta_len * (wi_k + 1)) / WK;

    const size_t k_stride_u4    = (size_t)(N >> 1);
    const uint4 *const w_base   = trellis_u4 + (size_t)(blk_n * 64 + wi_n * 32) + lane;
    uint4 *const my_smem_u4     = smem.kloop.b_stage[wid];
    uint32_t *const my_smem_u32 = reinterpret_cast<uint32_t *>(my_smem_u4);

    /* Prefetch first weight K-tile BEFORE PDL wait (overlaps DRAM latency with prior kernel tail!) */
    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    if (ht0 < ht1) {
        w_cur = ldg_stream128(w_base + (size_t)(ht0 * 8) * k_stride_u4);
    }

    pdl_wait();

    float acc[4][2][M16 ? 4 : 2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0][0] = 0.0f; acc[nt][0][1] = 0.0f;
        acc[nt][1][0] = 0.0f; acc[nt][1][1] = 0.0f;
        if constexpr (M16) {
            acc[nt][0][2] = 0.0f; acc[nt][0][3] = 0.0f;
            acc[nt][1][2] = 0.0f; acc[nt][1][3] = 0.0f;
        }
    }

    const int row    = lane >> 2; /* 0..7 */
    const int bar_id = wi_k + 1;  /* named 64-thread barrier per wi_k */

    for (int ht = ht0; ht < ht1; ++ht) {
        rot_pack_had128_coop<M16>(
            x, suh, smem.kloop.s_a[wi_k], smem.kloop.s_tsc[wi_k], ht, M, K, wi_n, lane);
        bar_sync_64(bar_id);

        float t_acc[4][2][M16 ? 4 : 2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            t_acc[nt][0][0] = 0.0f; t_acc[nt][0][1] = 0.0f;
            t_acc[nt][1][0] = 0.0f; t_acc[nt][1][1] = 0.0f;
            if constexpr (M16) {
                t_acc[nt][0][2] = 0.0f; t_acc[nt][0][3] = 0.0f;
                t_acc[nt][1][2] = 0.0f; t_acc[nt][1][3] = 0.0f;
            }
        }

        const int kt_base = ht * 8;
        #pragma unroll
        for (int ktl = 0; ktl < 8; ++ktl) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (ktl + 1 < 8) {
                w_nxt = ldg_stream128(w_base + (size_t)(kt_base + ktl + 1) * k_stride_u4);
            } else if (ht + 1 < ht1) {
                w_nxt = ldg_stream128(w_base + (size_t)((ht + 1) * 8) * k_stride_u4);
            }

            my_smem_u4[lane] = w_cur;
            __syncwarp();
            const uint2 a_lo = smem.kloop.s_a[wi_k][ktl][0][lane];
            uint2 a_hi = make_uint2(0u, 0u);
            if constexpr (M16) {
                a_hi = smem.kloop.s_a[wi_k][ktl][1][lane];
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b_w = my_smem_u32[nt * 32 + lane];
                const uint32_t a_w = __shfl_sync(0xffffffffu, b_w, (lane + 31) & 31);
                uint2 b0, b1;
                dq8_4bit_mul1(a_w, b_w, b0, b1);
                if constexpr (M16) {
                    mma_m16n8k16_f16_full(t_acc[nt][0][0], t_acc[nt][0][1], t_acc[nt][0][2], t_acc[nt][0][3],
                                          a_lo.x, a_hi.x, a_lo.y, a_hi.y, b0.x, b0.y);
                    mma_m16n8k16_f16_full(t_acc[nt][1][0], t_acc[nt][1][1], t_acc[nt][1][2], t_acc[nt][1][3],
                                          a_lo.x, a_hi.x, a_lo.y, a_hi.y, b1.x, b1.y);
                } else {
                    mma_m16n8k16_f16_top8(t_acc[nt][0][0], t_acc[nt][0][1], a_lo.x, a_lo.y, b0.x, b0.y);
                    mma_m16n8k16_f16_top8(t_acc[nt][1][0], t_acc[nt][1][1], a_lo.x, a_lo.y, b1.x, b1.y);
                }
            }
            w_cur = w_nxt;
        }

        const float sc0 = smem.kloop.s_tsc[wi_k][row];
        const float sc1 = M16 ? smem.kloop.s_tsc[wi_k][row + 8] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0][0] = fmaf(t_acc[nt][0][0], sc0, acc[nt][0][0]);
            acc[nt][0][1] = fmaf(t_acc[nt][0][1], sc0, acc[nt][0][1]);
            acc[nt][1][0] = fmaf(t_acc[nt][1][0], sc0, acc[nt][1][0]);
            acc[nt][1][1] = fmaf(t_acc[nt][1][1], sc0, acc[nt][1][1]);
            if constexpr (M16) {
                acc[nt][0][2] = fmaf(t_acc[nt][0][2], sc1, acc[nt][0][2]);
                acc[nt][0][3] = fmaf(t_acc[nt][0][3], sc1, acc[nt][0][3]);
                acc[nt][1][2] = fmaf(t_acc[nt][1][2], sc1, acc[nt][1][2]);
                acc[nt][1][3] = fmaf(t_acc[nt][1][3], sc1, acc[nt][1][3]);
            }
        }
        bar_sync_64(bar_id);
    }

    __syncthreads();

    /* Scatter warp accumulators into XOR-swizzled SMEM reduction buffer (0 bank conflicts). */
    const int t       = lane & 3;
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
    if constexpr (M16) {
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
    __syncthreads();

    /* Resolve destination pointer (Direct-TX into next UMA TX slot when uma_tx_dev != nullptr). */
    __nv_bfloat16 *dst_out = out;
    if (uma_tx_dev) {
        uint32_t seq;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seq) : "l"(&d_gpu_sync[1]));
        dst_out = reinterpret_cast<__nv_bfloat16 *>(uma_tx_dev + (size_t)((seq + 1u) & 1u) * tx_slot_stride);
    }

    const int n0 = blk_n * 128;
    if constexpr (!SPLIT_K) {
        pdl_launch_dependents();
        for (int m = wid; m < M; m += WARPS) {
            const int swz_col = (lane * 4) ^ ((m & 3) * 8);
            const float4 v0 = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
            const float4 v1 = *reinterpret_cast<const float4 *>(&smem.red[1][m][swz_col]);
            const float4 sum = make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
            const float4 h   = had128_warp_f32(sum, lane);
            const uint2 sr   = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 s01 = __half22float2(sh[0]);
            const float2 s23 = __half22float2(sh[1]);
            const __nv_bfloat162 o01 = __floats2bfloat162_rn(h.x * s01.x * out_scale, h.y * s01.y * out_scale);
            const __nv_bfloat162 o23 = __floats2bfloat162_rn(h.z * s23.x * out_scale, h.w * s23.y * out_scale);
            *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)N + n0 + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o01),
                *reinterpret_cast<const uint32_t *>(&o23));
        }
    } else {
        for (int m = wid; m < M; m += WARPS) {
            const int swz_col = (lane * 4) ^ ((m & 3) * 8);
            const float4 v0 = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
            const float4 v1 = *reinterpret_cast<const float4 *>(&smem.red[1][m][swz_col]);
            const float4 sum = make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
            const size_t p_off = ((size_t)sk * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
            *reinterpret_cast<float4 *>(partial + p_off) = sum;
        }
        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            const uint32_t prev = atomicAdd(&tile_done[blk_n], 1u);
            if (prev == (uint32_t)(split_k - 1)) {
                tile_done[blk_n] = 0u; /* self-resetting counter: 0 extra memset launches! */
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            pdl_launch_dependents();
            const uint2 sr   = __ldg(reinterpret_cast<const uint2 *>(svh + n0 + lane * 4));
            const __half2 *sh = reinterpret_cast<const __half2 *>(&sr);
            const float2 s01 = __half22float2(sh[0]);
            const float2 s23 = __half22float2(sh[1]);
            for (int m = wid; m < M; m += WARPS) {
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < split_k; ++s) {
                    const size_t p_off = ((size_t)s * (size_t)M + (size_t)m) * (size_t)N + (size_t)n0 + (size_t)(lane * 4);
                    const float4 v = *reinterpret_cast<const float4 *>(partial + p_off);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 h = had128_warp_f32(sum, lane);
                const __nv_bfloat162 o01 = __floats2bfloat162_rn(h.x * s01.x * out_scale, h.y * s01.y * out_scale);
                const __nv_bfloat162 o23 = __floats2bfloat162_rn(h.z * s23.x * out_scale, h.w * s23.y * out_scale);
                *reinterpret_cast<uint2 *>(dst_out + (size_t)m * (size_t)N + n0 + lane * 4) = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&o01),
                    *reinterpret_cast<const uint32_t *>(&o23));
            }
        }
    }
}

/*
 * Wave 11 Single-Launch Fused `gate_up + SwiGLU` 4-Warp 192-CTA EXL3 `mul1` Kernel!
 *   - Eliminates `k_ds_exl3_rot_pack_dual`, `k_ds_swiglu_bf16`, AND the entire `d_gu` DRAM pass!
 *   - Grid: (N_each / 128, split_k, 1) = (32, 6, 1) = 192 CTAs (exact 1.00 wave on GB10 48 SMs!).
 *   - Block: (128, 1, 1) (WN = 2, WK = 2).
 *   - Computes `gate` K-slice -> `partial_gate`, then `up` K-slice -> `partial_up` reusing the
 *     exact same registers & SMEM (0 B spills!), and last CTA fuses `Had128 + svh + silu(g)*u` -> `out_act`!
 */
template <bool M16 = false>
__global__ void __launch_bounds__(128, 4) k_ds_exl3_4bit_mul1_gate_up_swiglu_gemv(
    const __nv_bfloat16 *__restrict__ x,
    const uint4 *__restrict__ trellis_gate_u4,
    const __half *__restrict__ suh_gate,
    const __half *__restrict__ svh_gate,
    float out_scale_gate,
    const uint4 *__restrict__ trellis_up_u4,
    const __half *__restrict__ suh_up,
    const __half *__restrict__ svh_up,
    float out_scale_up,
    float *__restrict__ partial_gate,
    float *__restrict__ partial_up,
    uint32_t *__restrict__ tile_done,
    __nv_bfloat16 *__restrict__ out_act,
    int M,
    int N_each,
    int K,
    int split_k
) {
    constexpr int WN    = 2;
    constexpr int WK    = 2;
    constexpr int WARPS = WN * WK; /* 4 */
    constexpr int RM    = M16 ? kMaxM16 : kMaxM;
    constexpr int BANKS = M16 ? 2 : 1;

    struct KLoopSmem {
        uint4 b_stage[WARPS][32];        /* 2,048 B */
        uint2 s_a[WK][8][BANKS][32];     /* 4,096 B (M<=8) or 8,192 B (M16) */
        float s_tsc[WK][RM];             /* 64 B or 128 B */
    };
    union SmemUnion {
        KLoopSmem kloop;
        float red[WK][RM][128];          /* 8,192 B (M<=8) or 16,384 B (M16) */
    };
    __shared__ SmemUnion smem;
    __shared__ int s_is_last;

    const int wid   = (int)threadIdx.x >> 5;
    const int lane  = (int)threadIdx.x & 31;
    const int wi_n  = wid & 1;
    const int wi_k  = wid >> 1;
    const int blk_n = (int)blockIdx.x;
    const int sk    = (int)blockIdx.y;

    const int ht_total   = K >> 7;
    const int ht_cta_beg = (ht_total * sk) / split_k;
    const int ht_cta_end = (ht_total * (sk + 1)) / split_k;
    const int ht_cta_len = ht_cta_end - ht_cta_beg;
    const int ht0        = ht_cta_beg + (ht_cta_len * wi_k) / WK;
    const int ht1        = ht_cta_beg + (ht_cta_len * (wi_k + 1)) / WK;

    const size_t k_stride_u4    = (size_t)(N_each >> 1);
    const size_t w_off          = (size_t)(blk_n * 64 + wi_n * 32) + lane;
    uint4 *const my_smem_u4     = smem.kloop.b_stage[wid];
    uint32_t *const my_smem_u32 = reinterpret_cast<uint32_t *>(my_smem_u4);

    /* Prefetch first gate weight tile BEFORE PDL wait */
    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
    if (ht0 < ht1) {
        w_pref = ldg_stream128(trellis_gate_u4 + w_off + (size_t)(ht0 * 8) * k_stride_u4);
    }

    pdl_wait();

    const int row     = lane >> 2;
    const int t       = lane & 3;
    const int row_swz = (row & 3) * 8;
    const int bar_id  = wi_k + 1;
    const int n0      = blk_n * 128;

    auto run_proj = [&](
        const uint4 *trellis_u4, const __half *suh, float *partial_dst, bool has_pref
    ) {
        float acc[4][2][M16 ? 4 : 2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0][0] = 0.0f; acc[nt][0][1] = 0.0f;
            acc[nt][1][0] = 0.0f; acc[nt][1][1] = 0.0f;
            if constexpr (M16) {
                acc[nt][0][2] = 0.0f; acc[nt][0][3] = 0.0f;
                acc[nt][1][2] = 0.0f; acc[nt][1][3] = 0.0f;
            }
        }

        const uint4 *const w_base = trellis_u4 + w_off;
        uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
        if (ht0 < ht1) {
            w_cur = has_pref ? w_pref : ldg_stream128(w_base + (size_t)(ht0 * 8) * k_stride_u4);
        }

        for (int ht = ht0; ht < ht1; ++ht) {
            rot_pack_had128_coop<M16>(
                x, suh, smem.kloop.s_a[wi_k], smem.kloop.s_tsc[wi_k], ht, M, K, wi_n, lane);
            bar_sync_64(bar_id);

            float t_acc[4][2][M16 ? 4 : 2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                t_acc[nt][0][0] = 0.0f; t_acc[nt][0][1] = 0.0f;
                t_acc[nt][1][0] = 0.0f; t_acc[nt][1][1] = 0.0f;
                if constexpr (M16) {
                    t_acc[nt][0][2] = 0.0f; t_acc[nt][0][3] = 0.0f;
                    t_acc[nt][1][2] = 0.0f; t_acc[nt][1][3] = 0.0f;
                }
            }

            const int kt_base = ht * 8;
            #pragma unroll
            for (int ktl = 0; ktl < 8; ++ktl) {
                uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (ktl + 1 < 8) {
                    w_nxt = ldg_stream128(w_base + (size_t)(kt_base + ktl + 1) * k_stride_u4);
                } else if (ht + 1 < ht1) {
                    w_nxt = ldg_stream128(w_base + (size_t)((ht + 1) * 8) * k_stride_u4);
                }

                my_smem_u4[lane] = w_cur;
                __syncwarp();
                const uint2 a_lo = smem.kloop.s_a[wi_k][ktl][0][lane];
                uint2 a_hi = make_uint2(0u, 0u);
                if constexpr (M16) {
                    a_hi = smem.kloop.s_a[wi_k][ktl][1][lane];
                }

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b_w = my_smem_u32[nt * 32 + lane];
                    const uint32_t a_w = __shfl_sync(0xffffffffu, b_w, (lane + 31) & 31);
                    uint2 b0, b1;
                    dq8_4bit_mul1(a_w, b_w, b0, b1);
                    if constexpr (M16) {
                        mma_m16n8k16_f16_full(t_acc[nt][0][0], t_acc[nt][0][1], t_acc[nt][0][2], t_acc[nt][0][3],
                                              a_lo.x, a_hi.x, a_lo.y, a_hi.y, b0.x, b0.y);
                        mma_m16n8k16_f16_full(t_acc[nt][1][0], t_acc[nt][1][1], t_acc[nt][1][2], t_acc[nt][1][3],
                                              a_lo.x, a_hi.x, a_lo.y, a_hi.y, b1.x, b1.y);
                    } else {
                        mma_m16n8k16_f16_top8(t_acc[nt][0][0], t_acc[nt][0][1], a_lo.x, a_lo.y, b0.x, b0.y);
                        mma_m16n8k16_f16_top8(t_acc[nt][1][0], t_acc[nt][1][1], a_lo.x, a_lo.y, b1.x, b1.y);
                    }
                }
                w_cur = w_nxt;
            }

            const float sc0 = smem.kloop.s_tsc[wi_k][row];
            const float sc1 = M16 ? smem.kloop.s_tsc[wi_k][row + 8] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[nt][0][0] = fmaf(t_acc[nt][0][0], sc0, acc[nt][0][0]);
                acc[nt][0][1] = fmaf(t_acc[nt][0][1], sc0, acc[nt][0][1]);
                acc[nt][1][0] = fmaf(t_acc[nt][1][0], sc0, acc[nt][1][0]);
                acc[nt][1][1] = fmaf(t_acc[nt][1][1], sc0, acc[nt][1][1]);
                if constexpr (M16) {
                    acc[nt][0][2] = fmaf(t_acc[nt][0][2], sc1, acc[nt][0][2]);
                    acc[nt][0][3] = fmaf(t_acc[nt][0][3], sc1, acc[nt][0][3]);
                    acc[nt][1][2] = fmaf(t_acc[nt][1][2], sc1, acc[nt][1][2]);
                    acc[nt][1][3] = fmaf(t_acc[nt][1][3], sc1, acc[nt][1][3]);
                }
            }
            bar_sync_64(bar_id);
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
        if constexpr (M16) {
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
        __syncthreads();

        for (int m = wid; m < M; m += WARPS) {
            const int swz_col = (lane * 4) ^ ((m & 3) * 8);
            const float4 v0 = *reinterpret_cast<const float4 *>(&smem.red[0][m][swz_col]);
            const float4 v1 = *reinterpret_cast<const float4 *>(&smem.red[1][m][swz_col]);
            const float4 sum = make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
            const size_t p_off = ((size_t)sk * (size_t)M + (size_t)m) * (size_t)N_each + (size_t)n0 + (size_t)(lane * 4);
            *reinterpret_cast<float4 *>(partial_dst + p_off) = sum;
        }
        __syncthreads();
    };

    /* Pass A: gate -> partial_gate; Pass B: up -> partial_up (reusing same regs & SMEM!) */
    run_proj(trellis_gate_u4, suh_gate, partial_gate, true);
    run_proj(trellis_up_u4,   suh_up,   partial_up,   false);

    __threadfence();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(&tile_done[blk_n], 1u);
        if (prev == (uint32_t)(split_k - 1)) {
            tile_done[blk_n] = 0u; /* self-resetting Split-K counter */
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        pdl_launch_dependents();
        const uint2 srg   = __ldg(reinterpret_cast<const uint2 *>(svh_gate + n0 + lane * 4));
        const uint2 sru   = __ldg(reinterpret_cast<const uint2 *>(svh_up   + n0 + lane * 4));
        const __half2 *shg = reinterpret_cast<const __half2 *>(&srg);
        const __half2 *shu = reinterpret_cast<const __half2 *>(&sru);
        const float2 sg01 = __half22float2(shg[0]);
        const float2 sg23 = __half22float2(shg[1]);
        const float2 su01 = __half22float2(shu[0]);
        const float2 su23 = __half22float2(shu[1]);

        for (int m = wid; m < M; m += WARPS) {
            float4 sum_g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 sum_u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < split_k; ++s) {
                const size_t p_off = ((size_t)s * (size_t)M + (size_t)m) * (size_t)N_each + (size_t)n0 + (size_t)(lane * 4);
                const float4 vg = *reinterpret_cast<const float4 *>(partial_gate + p_off);
                const float4 vu = *reinterpret_cast<const float4 *>(partial_up   + p_off);
                sum_g.x += vg.x; sum_g.y += vg.y; sum_g.z += vg.z; sum_g.w += vg.w;
                sum_u.x += vu.x; sum_u.y += vu.y; sum_u.z += vu.z; sum_u.w += vu.w;
            }
            const float4 hg = had128_warp_f32(sum_g, lane);
            const float4 hu = had128_warp_f32(sum_u, lane);

            const float g0 = hg.x * sg01.x * out_scale_gate;
            const float g1 = hg.y * sg01.y * out_scale_gate;
            const float g2 = hg.z * sg23.x * out_scale_gate;
            const float g3 = hg.w * sg23.y * out_scale_gate;

            const float u0 = hu.x * su01.x * out_scale_up;
            const float u1 = hu.y * su01.y * out_scale_up;
            const float u2 = hu.z * su23.x * out_scale_up;
            const float u3 = hu.w * su23.y * out_scale_up;

            const float a0 = (g0 / (1.0f + __expf(-g0))) * u0;
            const float a1 = (g1 / (1.0f + __expf(-g1))) * u1;
            const float a2 = (g2 / (1.0f + __expf(-g2))) * u2;
            const float a3 = (g3 / (1.0f + __expf(-g3))) * u3;

            const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
            const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
            *reinterpret_cast<uint2 *>(out_act + (size_t)m * (size_t)N_each + n0 + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o01),
                *reinterpret_cast<const uint32_t *>(&o23));
        }
    }
}

} /* namespace ds_exl3 */

/*
 * Minimum scratch buffer size (in bytes) required for `d_exl3_scratch` given max (M, N, K).
 * Covers tile_done + partial buffers for both single GEMV (max sk*N = 24576) and fused gate_up+SwiGLU
 * (2 * 6 * 4096 = 49152 floats/row -> ~3.0 MiB at M=16).
 */
static inline size_t ds_exl3_4bit_scratch_bytes(int max_m, int max_n, int max_k) {
    if (max_m < 1) max_m = 1;
    if (max_m > ds_exl3::kMaxM16) max_m = ds_exl3::kMaxM16;
    const size_t td_bytes = ds_exl3::align256((size_t)(max_n / ds_exl3::kHadBlock) * sizeof(uint32_t));
    const int sk_max_n = ds_exl3::select_split_k(max_n, max_k);
    size_t max_partial_cols = (size_t)sk_max_n * (size_t)max_n;
    /* Account for fused gate_up+SwiGLU: 2 * sk(6) * N_each(4096) = 49152 cols/row */
    if (max_partial_cols < 49152u) max_partial_cols = 49152u;
    const size_t p_bytes = ds_exl3::align256((size_t)max_m * max_partial_cols * sizeof(float));
    return td_bytes + p_bytes;
}

static inline cudaError_t ds_exl3_4bit_mul1_gemv(
    const __nv_bfloat16 *x,
    const uint16_t *trellis,
    const __half *suh,
    const __half *svh,
    float out_scale,
    __nv_bfloat16 *out,
    int M,
    int N,
    int K,
    void *d_exl3_scratch,
    cudaStream_t st,
    uint8_t *uma_tx_dev = nullptr,
    size_t tx_slot_stride = 0,
    const uint32_t *d_gpu_sync = nullptr,
    int use_pdl = 1
) {
    if (M < 1 || M > ds_exl3::kMaxM16 || N <= 0 || K <= 0 ||
        (N & 127) != 0 || (K & 127) != 0 || !d_exl3_scratch) {
        return cudaErrorInvalidValue;
    }

    const int num_n_blocks = N / ds_exl3::kHadBlock;
    const int split_k      = ds_exl3::select_split_k(N, K);
    const bool is_m16      = (M > ds_exl3::kMaxM);

    uint8_t *base       = static_cast<uint8_t *>(d_exl3_scratch);
    uint32_t *tile_done = reinterpret_cast<uint32_t *>(base);
    float *partial      = reinterpret_cast<float *>(base + ds_exl3::align256((size_t)num_n_blocks * sizeof(uint32_t)));

    const uint4 *trellis_u4 = reinterpret_cast<const uint4 *>(trellis);
    const dim3 grid(num_n_blocks, split_k, 1);
    const dim3 block(128, 1, 1);
    if (!is_m16) {
        if (split_k == 1) {
            return ds_exl3::launch_pdl(
                ds_exl3::k_ds_exl3_4bit_mul1_gemv_v2<false, false>, grid, block, 0, st, use_pdl,
                x, suh, trellis_u4, svh, out_scale, (float *)nullptr, (uint32_t *)nullptr,
                out, uma_tx_dev, tx_slot_stride, d_gpu_sync, M, N, K, 1);
        } else {
            return ds_exl3::launch_pdl(
                ds_exl3::k_ds_exl3_4bit_mul1_gemv_v2<true, false>, grid, block, 0, st, use_pdl,
                x, suh, trellis_u4, svh, out_scale, partial, tile_done,
                out, uma_tx_dev, tx_slot_stride, d_gpu_sync, M, N, K, split_k);
        }
    } else {
        if (split_k == 1) {
            return ds_exl3::launch_pdl(
                ds_exl3::k_ds_exl3_4bit_mul1_gemv_v2<false, true>, grid, block, 0, st, use_pdl,
                x, suh, trellis_u4, svh, out_scale, (float *)nullptr, (uint32_t *)nullptr,
                out, uma_tx_dev, tx_slot_stride, d_gpu_sync, M, N, K, 1);
        } else {
            return ds_exl3::launch_pdl(
                ds_exl3::k_ds_exl3_4bit_mul1_gemv_v2<true, true>, grid, block, 0, st, use_pdl,
                x, suh, trellis_u4, svh, out_scale, partial, tile_done,
                out, uma_tx_dev, tx_slot_stride, d_gpu_sync, M, N, K, split_k);
        }
    }
}

/* Wave 11: Single-launch 192-CTA fused `gate_up + SwiGLU` -> `out_act [M, N_each]` (kills 5 SwiGLU launches + d_gu!) */
static inline cudaError_t ds_exl3_4bit_mul1_gate_up_swiglu_gemv(
    const __nv_bfloat16 *x,
    const uint16_t *trellis_gate,
    const __half *suh_gate,
    const __half *svh_gate,
    float out_scale_gate,
    const uint16_t *trellis_up,
    const __half *suh_up,
    const __half *svh_up,
    float out_scale_up,
    __nv_bfloat16 *out_act,
    int M,
    int N_each,
    int K,
    void *d_exl3_scratch,
    cudaStream_t st,
    int use_pdl = 1
) {
    if (M < 1 || M > ds_exl3::kMaxM16 || N_each <= 0 || K <= 0 ||
        (N_each & 127) != 0 || (K & 127) != 0 || !d_exl3_scratch) {
        return cudaErrorInvalidValue;
    }

    const int num_n_blocks = N_each / ds_exl3::kHadBlock; /* 32 for N_each=4096 */
    const int split_k      = ds_exl3::select_split_k(N_each, K); /* 6 -> 192 CTAs */
    const bool is_m16      = (M > ds_exl3::kMaxM);

    uint8_t *base         = static_cast<uint8_t *>(d_exl3_scratch);
    const size_t td_bytes = ds_exl3::align256((size_t)num_n_blocks * sizeof(uint32_t));
    const size_t p_bytes  = ds_exl3::align256((size_t)split_k * (size_t)M * (size_t)N_each * sizeof(float));
    uint32_t *tile_done   = reinterpret_cast<uint32_t *>(base);
    float *partial_gate   = reinterpret_cast<float *>(base + td_bytes);
    float *partial_up     = reinterpret_cast<float *>(base + td_bytes + p_bytes);

    const dim3 grid(num_n_blocks, split_k, 1);
    const dim3 block(128, 1, 1);
    if (!is_m16) {
        return ds_exl3::launch_pdl(
            ds_exl3::k_ds_exl3_4bit_mul1_gate_up_swiglu_gemv<false>, grid, block, 0, st, use_pdl,
            x,
            reinterpret_cast<const uint4 *>(trellis_gate), suh_gate, svh_gate, out_scale_gate,
            reinterpret_cast<const uint4 *>(trellis_up),   suh_up,   svh_up,   out_scale_up,
            partial_gate, partial_up, tile_done, out_act, M, N_each, K, split_k);
    } else {
        return ds_exl3::launch_pdl(
            ds_exl3::k_ds_exl3_4bit_mul1_gate_up_swiglu_gemv<true>, grid, block, 0, st, use_pdl,
            x,
            reinterpret_cast<const uint4 *>(trellis_gate), suh_gate, svh_gate, out_scale_gate,
            reinterpret_cast<const uint4 *>(trellis_up),   suh_up,   svh_up,   out_scale_up,
            partial_gate, partial_up, tile_done, out_act, M, N_each, K, split_k);
    }
}
