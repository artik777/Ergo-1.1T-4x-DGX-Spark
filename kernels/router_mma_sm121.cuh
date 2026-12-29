#pragma once
/*
 * router_mma_sm121.cuh — Unified Blackwell (SM121 / GB10) BF16 MMA Fused Router + Sigmoid + Bias + TopK8
 *
 * Replaces BOTH `k_router_gemv_topk8_fused` (M <= 8) AND `k_router_gemv_batched<16> + ergo_router_sigmoid_topk8`
 * (M = 9..16) with ONE unified, 100% CUDA-Graph-safe, zero-spill Blackwell Tensor Core router for all M = 1..16.
 *
 * Exact mathematical semantics (matching `engine/ergo_engine.cu` & `kernels/ergo_ops.cu`):
 *   - Input:  x [M, 8192] BF16 (M in 1..16), gate_kernel [256, 8192] BF16 row-major, router_bias [256] FP32
 *   - Logit:  logit[m, e] = sum_{k=0}^{8191} float(x[m, k]) * float(gate_kernel[e, k])  (FP32 accumulation)
 *   - Prob:   p[m, e]     = 1.0f / (1.0f + expf(-logit[m, e]))
 *   - Score:  sc[m, e]    = p[m, e] + router_bias[e]
 *   - Top-8:  select 8 highest `sc[m, e]` in descending order; exact deterministic tie-break: smaller `e` wins.
 *   - Weight: topk_w[m, k] = p[m, id_k] * (wsum > 0 ? routing_scale / wsum : 0), where wsum = sum_{k=0..7} p[m, id_k]
 *             (uses sigmoid(logit) BEFORE adding router_bias!).
 *
 * Architecture (GB10: 48 SMs, 273 GB/s LPDDR5x UMA, 24 MiB L2):
 *   - Stage 1 (`k_router_mma_splitk3_stage1`):
 *       48 CTAs = 16 N-tiles (16 experts/CTA via MT=2) x 3 K-splits = 1.000 exact wave across all 48 SMs.
 *       8 warps/CTA (256 threads) executing `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with:
 *         * Double-buffered `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` streaming loads on `gate_kernel`
 *         * Register reuse of `x` across MT=2 N-tiles (halves L2 `x` read amplification vs MT=1!)
 *         * Compile-time `<bool M_GT_8>` specialization (zero OOB reads on `x` for any M in 1..16)
 *         * L2-direct `st.global.cg.v2.f32` partial writes into caller-provided `scratch` (<= 48 KiB)
 *   - Stage 2 (`k_router_reduce3_bitonic_topk8`), overlapped via SM121 Programmatic Dependent Launch (PDL):
 *       M CTAs x 256 threads (8 warps = 1 expert/thread): preloads `router_bias` BEFORE `griddepcontrol.wait`,
 *       reduces 3 K-splits in deterministic order `((v0 + v1) + v2)`, computes 256 parallel `expf`, and runs a
 *       branchless 256-thread Parallel Bitonic Top-8 (28 warp shuffles, 768 B SMEM, 30 regs, STACK:0 LOCAL:0).
 *
 * Workspace requirement:
 *   - Caller supplies `float *scratch` with >= `ERGO_ROUTER_MMA_SCRATCH_FLOATS` (3 * 16 * 256 = 12,288 floats = 48 KiB).
 *   - Fits directly inside `e->d_router_logits` (>= 10 MiB); requires NO atomic counter (`done_cnt`) and NO memset!
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static constexpr size_t ERGO_ROUTER_MMA_SCRATCH_FLOATS = 3ULL * 16ULL * 256ULL; /* 12,288 floats */
static constexpr size_t ERGO_ROUTER_MMA_SCRATCH_BYTES  = ERGO_ROUTER_MMA_SCRATCH_FLOATS * sizeof(float); /* 48 KiB */

namespace ergo_router_mma {

static constexpr int kNumExperts = 256;
static constexpr int kHiddenSize = 8192;
static constexpr int kMaxM       = 16;
static constexpr int kSplitK     = 3;

static inline int pdl_env_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("ERGO_TARGET_PDL");
        cached = (env && env[0] != '\0') ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return cached;
}

template <typename... KArgs, typename... Args>
static inline cudaError_t launch_with_pdl(
    void (*kernel)(KArgs...),
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    int pdl,
    Args... args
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

static __device__ __forceinline__ uint4 ldg_stream128_l2_256b(const void *ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ void stcg_f32x2(float *ptr, float v0, float v1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                 :: "l"(ptr), "f"(v0), "f"(v1));
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void stcg_u32(unsigned int *ptr, unsigned int v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

static __device__ __forceinline__ unsigned int atom_acq_rel_gpu_add_u32(unsigned int *ptr, unsigned int v) {
    unsigned int old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(v) : "memory");
    return old;
}

// Exact layout match with `Worklist` in `decode_moe_v2_25bpw_sm121.cu` (9,364 B = 2,341 ints).
struct MoeWorklist {
    static constexpr int kMaxRoutes = 64 * 8;
    static constexpr int kShortSlots = 16 * 8;
    int active;
    int item_expert[kMaxRoutes];
    uint8_t item_count[kMaxRoutes];
    uint16_t item_offset[kMaxRoutes];
    uint8_t route_tokens[kMaxRoutes];
    uint8_t route_slots[kMaxRoutes];
    uint8_t route_slot_masks[kMaxRoutes];
    unsigned int pers_next_up;
    unsigned int pers_ready_tail;
    unsigned int pers_next_down;
    unsigned int pers_invalid_count;
    unsigned int pers_up_done[kMaxRoutes];
    unsigned int pers_ready_q[kMaxRoutes];
    uint8_t pers_invalid_routes[kShortSlots];
};
static_assert(sizeof(MoeWorklist) == 9364 && sizeof(MoeWorklist) % sizeof(int) == 0);

// Self-resetting last-CTA arrival counter for M > 1 fused worklist construction (CUDA-Graph safe).
static __device__ unsigned int g_router_wl_done;

static __device__ __forceinline__ unsigned int token_slot_mask8(const int *ids, int expert) {
    unsigned int mask = 0u;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        mask |= static_cast<unsigned int>(ids[slot] == expert) << slot;
    }
    return mask;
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

/*
 * Stage 1: Split-K=3 Blackwell BF16 MMA GEMM (`[M, 8192] x [256, 8192]^T -> scratch [3, M, 256] FP32`).
 *   Default config: MT=2, WK=8, KU=2 -> Grid(16, 3) = 48 CTAs (1.000 exact wave on GB10 48 SMs), 256 threads/CTA.
 *   Also supports MT=1, WK=4/8, KU=2/4 -> Grid(32, 3) = 96 CTAs (2.000 exact waves).
 */
template <int MT, int WK, int KU, bool M_GT_8, bool USE_PDL>
__global__ void __launch_bounds__(WK * 32, (MT == 2 && WK >= 8) ? 1 : 2)
k_router_mma_splitk3_stage1(
    const __nv_bfloat16 *__restrict__ x,      /* [M, 8192] */
    const __nv_bfloat16 *__restrict__ gate,   /* [256, 8192] */
    float *__restrict__ scratch,              /* [3, M, 256] */
    int M
) {
    constexpr int RB = M_GT_8 ? 16 : 8;
    __shared__ float s_red[WK][RB][MT * 8];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2; /* 0..7 */
    const int t    = lane & 3;  /* 0..3 */

    const int n0 = blockIdx.x * (MT * 8);
    const int ks = blockIdx.y; /* 0..2 */

    /* 8192 BF16 / 32 BF16 per uint4-per-lane = 256 chunks of 64B/row; grouped by KU chunks/stage */
    constexpr int TOTAL_STAGES = (kHiddenSize / 32) / KU;
    const int s_beg = (TOTAL_STAGES * ks) / kSplitK;
    const int s_end = (TOTAL_STAGES * (ks + 1)) / kSplitK;

    const bool live0 = (g < M);
    const bool live1 = M_GT_8 && ((g + 8) < M);

    const __nv_bfloat16 *grow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        grow[i] = gate + (size_t)(n0 + i * 8 + g) * kHiddenSize + (size_t)t * 8;
    }
    const __nv_bfloat16 *xrow0 = live0 ? (x + (size_t)g * kHiddenSize + (size_t)t * 8) : nullptr;
    const __nv_bfloat16 *xrow1 = live1 ? (x + (size_t)(g + 8) * kHiddenSize + (size_t)t * 8) : nullptr;

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        c[i][0] = 0.0f;
        c[i][1] = 0.0f;
        c[i][2] = 0.0f;
        c[i][3] = 0.0f;
    }

    uint4 bg_a[KU][MT];
    uint4 bg_b[KU][MT];

    auto load_g = [&](uint4 (&buf)[KU][MT], int st) {
        const size_t k_off = (size_t)st * (KU * 32);
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                buf[u][i] = ldg_stream128_l2_256b(grow[i] + k_off + (size_t)u * 32);
            }
        }
    };

    auto comp_stage = [&](const uint4 (&buf)[KU][MT], int st) {
        const size_t k_off = (size_t)st * (KU * 32);
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
            if (live0) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k_off + (size_t)u * 32));
            }
            if constexpr (M_GT_8) {
                if (live1) {
                    a1 = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k_off + (size_t)u * 32));
                }
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint4 b = buf[u][i];
                mma_m16n8k16_bf16(c[i], a0.x, a1.x, a0.y, a1.y, b.x, b.y);
                mma_m16n8k16_bf16(c[i], a0.z, a1.z, a0.w, a1.w, b.z, b.w);
            }
        }
    };

    /* Interleaved warp stride over K stages for contiguous multi-warp L2/DRAM streaming */
    int st = s_beg + wid;
    if (st < s_end) {
        load_g(bg_a, st);
        for (; st < s_end; st += 2 * WK) {
            const int st_next = st + WK;
            if (st_next < s_end) load_g(bg_b, st_next);
            comp_stage(bg_a, st);
            if (st_next >= s_end) break;
            const int st_next2 = st + 2 * WK;
            if (st_next2 < s_end) load_g(bg_a, st_next2);
            comp_stage(bg_b, st_next);
        }
    }

    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        s_red[wid][g][i * 8 + 2 * t + 0] = c[i][0];
        s_red[wid][g][i * 8 + 2 * t + 1] = c[i][1];
        if constexpr (M_GT_8) {
            s_red[wid][g + 8][i * 8 + 2 * t + 0] = c[i][2];
            s_red[wid][g + 8][i * 8 + 2 * t + 1] = c[i][3];
        }
    }
    __syncthreads();

    if (wid < MT) {
        const int i = wid;
        if (live0) {
            float v0 = s_red[0][g][i * 8 + 2 * t + 0];
            float v1 = s_red[0][g][i * 8 + 2 * t + 1];
            #pragma unroll
            for (int w = 1; w < WK; ++w) {
                v0 += s_red[w][g][i * 8 + 2 * t + 0];
                v1 += s_red[w][g][i * 8 + 2 * t + 1];
            }
            stcg_f32x2(scratch + ((size_t)ks * M + g) * kNumExperts + n0 + i * 8 + 2 * t, v0, v1);
        }
        if constexpr (M_GT_8) {
            if (live1) {
                float v2 = s_red[0][g + 8][i * 8 + 2 * t + 0];
                float v3 = s_red[0][g + 8][i * 8 + 2 * t + 1];
                #pragma unroll
                for (int w = 1; w < WK; ++w) {
                    v2 += s_red[w][g + 8][i * 8 + 2 * t + 0];
                    v3 += s_red[w][g + 8][i * 8 + 2 * t + 1];
                }
                stcg_f32x2(scratch + ((size_t)ks * M + (g + 8)) * kNumExperts + n0 + i * 8 + 2 * t, v2, v3);
            }
        }
    }

    if constexpr (USE_PDL) {
        pdl_launch_dependents();
    }
}

/* Exact strict total order for Top-8 selection: higher score wins; on exact tie, smaller expert ID wins */
static __device__ __forceinline__ bool score_better(float scA, int idA, float scB, int idB) {
    return (scA > scB) || (scA == scB && idA < idB);
}

static __device__ __forceinline__ void warp_bitonic_cas(
    float &sc, float &pr, int &id, int xor_mask, bool best_at_lo
) {
    const float o_sc = __shfl_xor_sync(0xffffffffu, sc, xor_mask);
    const float o_pr = __shfl_xor_sync(0xffffffffu, pr, xor_mask);
    const int   o_id = __shfl_xor_sync(0xffffffffu, id, xor_mask);
    const int lane = threadIdx.x & 31;
    const bool is_lo = ((lane & xor_mask) == 0);
    const bool o_better = score_better(o_sc, o_id, sc, id);
    const bool take_other = (is_lo == best_at_lo) ? o_better : !o_better;
    if (take_other) {
        sc = o_sc;
        pr = o_pr;
        id = o_id;
    }
}

/*
 * Stage 2: 256-thread (8 warps, 1 expert/thread) Split-K=3 Reduce + Sigmoid + Bias + Parallel Bitonic Top-8,
 * with optional fused MoE Worklist + persistent counter reset when `BUILD_WL == true` (`moe_work != nullptr`).
 *   Grid: M CTAs x 256 threads. 30 regs, <= 1.3 KiB SMEM, STACK:0 LOCAL:0.
 */
template <bool USE_PDL, bool BUILD_WL>
__global__ void __launch_bounds__(256, 4)
k_router_reduce3_bitonic_topk8(
    const float *__restrict__ scratch, /* [3, M, 256] */
    const float *__restrict__ bias,    /* [256] */
    int32_t *__restrict__ topk_ids,    /* [M, 8] */
    float *__restrict__ topk_w,        /* [M, 8] */
    int M,
    float routing_scale,
    int *__restrict__ moe_work
) {
    __shared__ float s_sc[64];
    __shared__ float s_pr[64];
    __shared__ int   s_id[64];

    const int m = blockIdx.x;
    if (m >= M) {
        if constexpr (USE_PDL) pdl_launch_dependents();
        return;
    }

    const int tid  = threadIdx.x; /* 0..255 == expert id */
    const int wid  = tid >> 5;    /* 0..7 */
    const int lane = tid & 31;    /* 0..31 */

    /* Preload static router_bias BEFORE PDL wait! */
    const float b_e = __ldg(bias + tid);
    if constexpr (USE_PDL) {
        pdl_wait();
    }

    const float v0 = __ldcg(scratch + ((size_t)0 * M + m) * kNumExperts + tid);
    const float v1 = __ldcg(scratch + ((size_t)1 * M + m) * kNumExperts + tid);
    const float v2 = __ldcg(scratch + ((size_t)2 * M + m) * kNumExperts + tid);
    const float logit = (v0 + v1) + v2;
    float pr = 1.0f / (1.0f + expf(-logit));
    float sc = pr + b_e;
    int   id = tid;

    /* 1. 32-element Bitonic Sort per warp -> lanes 0..7 hold warp Top-8 sorted best-first */
    #pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool dir = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            warp_bitonic_cas(sc, pr, id, j, dir);
        }
    }
    #pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        warp_bitonic_cas(sc, pr, id, j, true);
    }

    /* 2. Gather 8 x 8 = 64 warp-Top-8 candidates into SMEM (flip odd warps -> 4 bitonic 16-seqs) */
    if (lane < 8) {
        const int dst = wid * 8 + ((wid & 1) ? (7 - lane) : lane);
        s_sc[dst] = sc;
        s_pr[dst] = pr;
        s_id[dst] = id;
    }
    __syncthreads();

    /* 3. Warps 0 & 1 merge 4 bitonic 16-seqs -> 4 sorted Top-8 lists in SMEM [0..31] */
    if (wid < 2) {
        const int idx = wid * 32 + lane;
        sc = s_sc[idx];
        pr = s_pr[idx];
        id = s_id[idx];
        #pragma unroll
        for (int j = 8; j >= 1; j >>= 1) {
            warp_bitonic_cas(sc, pr, id, j, true);
        }
        if (lane < 8) {
            const int dst = wid * 16 + lane;
            s_sc[dst] = sc;
            s_pr[dst] = pr;
            s_id[dst] = id;
        } else if (lane >= 16 && lane < 24) {
            const int dst = wid * 16 + 8 + (7 - (lane - 16));
            s_sc[dst] = sc;
            s_pr[dst] = pr;
            s_id[dst] = id;
        }
    }
    __syncthreads();

    /* 4. Warp 0 merges 2 bitonic 16-seqs -> exact global Top-8 in lanes 0..7 (descending order) */
    if (wid == 0) {
        sc = s_sc[lane];
        pr = s_pr[lane];
        id = s_id[lane];
        const bool dir16 = ((lane & 16) == 0);
        #pragma unroll
        for (int j = 8; j >= 1; j >>= 1) {
            warp_bitonic_cas(sc, pr, id, j, dir16);
        }

        /* Move right half's ascending Top-8 (lanes 24..31) -> lanes 8..15 via xor 16 */
        const float r_sc = __shfl_xor_sync(0xffffffffu, sc, 16);
        const float r_pr = __shfl_xor_sync(0xffffffffu, pr, 16);
        const int   r_id = __shfl_xor_sync(0xffffffffu, id, 16);
        if (lane >= 8 && lane < 16) {
            sc = r_sc;
            pr = r_pr;
            id = r_id;
        }

        #pragma unroll
        for (int j = 8; j >= 1; j >>= 1) {
            warp_bitonic_cas(sc, pr, id, j, true);
        }

        /* Renormalize Top-8 weights using pre-bias sigmoid probabilities `pr` */
        float wsum = (lane < 8) ? pr : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        const float inv = (wsum > 0.0f) ? (routing_scale / wsum) : 0.0f;
        if (lane < 8) {
            topk_ids[(size_t)m * 8 + lane] = id;
            topk_w[(size_t)m * 8 + lane]   = pr * inv;
        }

        if constexpr (BUILD_WL) {
            if (M == 1) {
                auto *wl = reinterpret_cast<MoeWorklist *>(moe_work);
                if (lane == 0) {
                    wl->active = 8;
                    stcg_u32(&wl->pers_next_up, 0u);
                    stcg_u32(&wl->pers_ready_tail, 0u);
                    stcg_u32(&wl->pers_next_down, 0u);
                    stcg_u32(&wl->pers_invalid_count, 0u);
                }
                if (lane < 8) {
                    wl->item_expert[lane]      = id;
                    wl->item_count[lane]       = 1;
                    wl->item_offset[lane]      = static_cast<uint16_t>(lane);
                    wl->route_tokens[lane]     = 0;
                    wl->route_slots[lane]      = static_cast<uint8_t>(lane);
                    wl->route_slot_masks[lane] = static_cast<uint8_t>(1u << lane);
                    stcg_u32(&wl->pers_up_done[lane], 0u);
                    stcg_u32(&wl->pers_ready_q[lane], 0u);
                }
            }
        }
    }

    if constexpr (BUILD_WL) {
        if (M > 1) {
            __shared__ int s_local_ids[128];
            __shared__ unsigned int s_totals_per_warp[4];
            __shared__ int s_is_last;

            __syncthreads();
            if (tid == 0) {
                const unsigned int prev = atom_acq_rel_gpu_add_u32(&g_router_wl_done, 1u);
                if (prev + 1u == static_cast<unsigned int>(M)) {
                    stcg_u32(&g_router_wl_done, 0u);
                    s_is_last = 1;
                } else {
                    s_is_last = 0;
                }
            }
            __syncthreads();

            if (s_is_last != 0) {
                auto *wl = reinterpret_cast<MoeWorklist *>(moe_work);
                const int slots = M * 8;
                if (tid == 0) {
                    stcg_u32(&wl->pers_next_up, 0u);
                    stcg_u32(&wl->pers_ready_tail, 0u);
                    stcg_u32(&wl->pers_next_down, 0u);
                    stcg_u32(&wl->pers_invalid_count, 0u);
                }
                if (tid < slots) {
                    stcg_u32(&wl->pers_up_done[tid], 0u);
                    stcg_u32(&wl->pers_ready_q[tid], 0u);
                }
                if (tid < 128) {
                    s_local_ids[tid] = (tid < slots) ? topk_ids[tid] : -1;
                }
                __syncthreads();

                bool leader = false;
                int expert = -1;
                int count = 0;
                uint64_t tokens = 0;
                unsigned int lengths = 0u;
                unsigned int end = 0u;
                constexpr unsigned int route_count_radix = 2u * MoeWorklist::kMaxRoutes;

                if (tid < 128) {
                    expert = s_local_ids[tid];
                    const unsigned int peers = __match_any_sync(0xffffffffu, expert);
                    leader = (expert >= 0) && (lane == __ffs(peers) - 1);
                    for (int i = 0; leader && i < wid * 32; ++i) {
                        leader = (s_local_ids[i] != expert);
                    }
                    if (leader) {
                        for (int tok = tid >> 3; tok < M; ++tok) {
                            const unsigned int mask = token_slot_mask8(s_local_ids + (tok << 3), expert);
                            tokens |= uint64_t(mask != 0u) << tok;
                        }
                    }
                    count = __popcll(tokens);
                    lengths = static_cast<unsigned int>(((count + 15) / 16)) * route_count_radix +
                              static_cast<unsigned int>(count);
                    end = lengths;
                    #pragma unroll
                    for (int delta = 1; delta < 32; delta *= 2) {
                        const unsigned int prior = __shfl_up_sync(0xffffffffu, end, delta);
                        if (lane >= delta) end += prior;
                    }
                    if (lane == 31) s_totals_per_warp[wid] = end;
                }
                __syncthreads();

                if (tid < 128) {
                    for (int i = 0; i < wid; ++i) end += s_totals_per_warp[i];
                    if (tid == 127) wl->active = static_cast<int>(end / route_count_radix);
                    if (leader) {
                        const unsigned int begin = end - lengths;
                        int item  = static_cast<int>(begin / route_count_radix);
                        int route = static_cast<int>(begin % route_count_radix);
                        for (int row = 0; row < count; ++row, ++route) {
                            if ((row & 15) == 0) {
                                wl->item_expert[item] = expert;
                                wl->item_count[item]  = static_cast<uint8_t>(min(16, count - row));
                                wl->item_offset[item] = static_cast<uint16_t>(route);
                                ++item;
                            }
                            const int tok = __ffsll(tokens) - 1;
                            tokens &= tokens - 1;
                            const unsigned int mask = token_slot_mask8(s_local_ids + (tok << 3), expert);
                            wl->route_tokens[route]     = static_cast<uint8_t>(tok);
                            wl->route_slots[route]      = static_cast<uint8_t>(__ffs(mask) - 1);
                            wl->route_slot_masks[route] = static_cast<uint8_t>(mask);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (USE_PDL) {
        pdl_launch_dependents();
    }
}

} /* namespace ergo_router_mma */

/*
 * Unified Blackwell BF16 MMA Fused Router + Sigmoid + Bias + TopK8 launcher for M in 1..16.
 * 100% CUDA-Graph capturable & replayable; requires caller-provided `scratch` (>= 48 KiB, e.g. e->d_router_logits).
 * Optional `moe_work` (default nullptr): when non-null, fuses MoE Worklist + persistent counter reset
 * into Stage 2's epilogue and triggers `pdl_launch_dependents()` for downstream MoE overlap.
 */
static inline cudaError_t ergo_router_mma_topk8_sm121(
    const __nv_bfloat16 *x,           /* [M, 8192] BF16 */
    const __nv_bfloat16 *gate_kernel, /* [256, 8192] BF16 row-major */
    const float *router_bias,         /* [256] FP32 */
    float *scratch,                   /* >= ERGO_ROUTER_MMA_SCRATCH_FLOATS (48 KiB) */
    int32_t *topk_ids,                /* [M, 8] INT32 */
    float *topk_w,                    /* [M, 8] FP32 */
    int M,                            /* 1..16 */
    float routing_scale,
    cudaStream_t stream,
    int pdl = -1,
    int *moe_work = nullptr
) {
    if (M == 0) return cudaSuccess;
    if (!x || !gate_kernel || !router_bias || !scratch || !topk_ids || !topk_w ||
        M < 0 || M > ergo_router_mma::kMaxM) {
        return cudaErrorInvalidValue;
    }

    const int use_pdl = (pdl >= 0) ? (pdl != 0 ? 1 : 0) : ergo_router_mma::pdl_env_enabled();
    const dim3 grid_s1(16, 3); /* 48 CTAs = 1.000 exact wave on GB10 48 SMs (MT=2 -> 16 experts/CTA) */
    const dim3 block_s1(256);  /* WK=8 warps/CTA */
    const dim3 grid_s2(M);
    const dim3 block_s2(256);

    cudaError_t err;
    if (use_pdl) {
        if (M <= 8) {
            err = ergo_router_mma::launch_with_pdl(
                ergo_router_mma::k_router_mma_splitk3_stage1<2, 8, 2, false, true>,
                grid_s1, block_s1, 0, stream, 1, x, gate_kernel, scratch, M);
        } else {
            err = ergo_router_mma::launch_with_pdl(
                ergo_router_mma::k_router_mma_splitk3_stage1<2, 8, 2, true, true>,
                grid_s1, block_s1, 0, stream, 1, x, gate_kernel, scratch, M);
        }
        if (err != cudaSuccess) return err;
        if (moe_work != nullptr) {
            return ergo_router_mma::launch_with_pdl(
                ergo_router_mma::k_router_reduce3_bitonic_topk8<true, true>,
                grid_s2, block_s2, 0, stream, 1, scratch, router_bias, topk_ids, topk_w, M, routing_scale, moe_work);
        } else {
            return ergo_router_mma::launch_with_pdl(
                ergo_router_mma::k_router_reduce3_bitonic_topk8<true, false>,
                grid_s2, block_s2, 0, stream, 1, scratch, router_bias, topk_ids, topk_w, M, routing_scale, moe_work);
        }
    } else {
        if (M <= 8) {
            ergo_router_mma::k_router_mma_splitk3_stage1<2, 8, 2, false, false><<<grid_s1, block_s1, 0, stream>>>(
                x, gate_kernel, scratch, M);
        } else {
            ergo_router_mma::k_router_mma_splitk3_stage1<2, 8, 2, true, false><<<grid_s1, block_s1, 0, stream>>>(
                x, gate_kernel, scratch, M);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (moe_work != nullptr) {
            ergo_router_mma::k_router_reduce3_bitonic_topk8<false, true><<<grid_s2, block_s2, 0, stream>>>(
                scratch, router_bias, topk_ids, topk_w, M, routing_scale, moe_work);
        } else {
            ergo_router_mma::k_router_reduce3_bitonic_topk8<false, false><<<grid_s2, block_s2, 0, stream>>>(
                scratch, router_bias, topk_ids, topk_w, M, routing_scale, moe_work);
        }
        return cudaGetLastError();
    }
}
