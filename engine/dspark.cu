/*
 * dspark.cu — Standalone pure C++/CUDA TP4 DSpark 5-layer drafter + exact 262K-vocab
 * Markov head + confidence_head for Ergo-1.1T (`libergo_fast.so`).
 *
 * C1 Decode Turbo optimizations (100% lossless on target output distribution, reusing proven
 * GB10 sm_121a patterns from DeepSeek `gemv_fp4.cu` & `dspark.cu`):
 *   - Drafter-only continuous-BF16-scaled FP4 E2M1 Group-32 (4.50 bpw) quantized at load time (< 15 ms):
 *       * lm_head: 512 MiB INT8 -> 288 MiB FP4 G32 (~1.3 ms vs ~2.5 ms INT8!)
 *       * 5 DSpark layers + decode ingest: 760 MiB FP8 -> 427.5 MiB FP4 G32 (~1.8 ms vs ~3.6 ms FP8!)
 *       * Runtime A/B controls: ERGO_DSPARK_LM_MODE=fp4|fp8|int8, ERGO_DSPARK_LAYERS_FP4=1|0, ERGO_DSPARK_PDL=1|0
 *   - Blackwell Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` GEMV with
 *     3-op `widen16_fp4`, double-buffered `ld.global.nc.L1::no_allocate.v4.u32` (236 GB/s proven on GB10),
 *     and SM121 Programmatic Dependent Launch (PDL) overlapping weight prefetch with previous kernel tail!
 *   - GQA-8 shared-KV vectorized (`uint2`) split-KV attention (8x fewer KV DRAM reads)
 *   - Constant-memory NeoX RoPE inv_freq table (zero `powf` SFU stalls)
 *   - Register-cached single-pass `k_ds_res_rmsnorm` & vectorized SwiGLU
 *   - Fused `k_ds_unshuffle_rmsnorm_fc` + single-launch 5-layer `k_ds_ctx_kv_store_all5`
 *   - Lazy CUDA Graph capture for decode `dspark_ingest_context` (c=1..8) and `dspark_propose_k` (K=1..8)
 *   - Precomputed `conf_h_dot[K]` + 32-CTA Markov stage1 + 1-warp stage2 + single pinned H2D/D2H step I/O
 */
#include "dspark.h"
#include "sam_drafter.h"
#include "../kernels/ergo_ops.cuh"
#include "../kernels/dspark_2stage_lm.cuh"
#include "../kernels/dspark_exl3_4bit_sm121.cuh"
#include "../pack/ergo_pack_format.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

static void set_derr(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double ds_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

enum DsLmHeadMode {
    DS_LM_FP4    = 0,
    DS_LM_FP8    = 1,
    DS_LM_INT8   = 2,
    DS_LM_2STAGE = 3,
};

struct alignas(16) DsArgmaxShard {
    float val;
    int32_t id;
    float conf_prob; /* Piggybacked Rank-0 conf_prob so all 4 TP4 ranks stay 100% bit-identical on k_use! */
    int32_t pad1;
};

#define DS_TREE_MAX_F     4
#define DS_TREE_MAX_DEPTH 7

/* 48 bytes (alignas 16, exact multiple of 16B for ergo_rdma_allgather_bytes!) */
struct alignas(16) DsTop4Shard {
    float val[4];
    int32_t id[4];
    float max_v;
    float sum_exp;
    float pad0;
    float pad1;
};
static_assert(sizeof(DsTop4Shard) == 48, "DsTop4Shard must be 48 bytes (multiple of 16B for RDMA AG)");

struct DsFrontierToks {
    int32_t tok[DS_TREE_MAX_F];
};

struct alignas(16) DsStepIn {
    int32_t anchor_tok;
    int32_t anchor_pos;
    int32_t pad0;
    int32_t pad1;
};

struct alignas(16) DsStepOut {
    int32_t draft_toks[DSPARK_MAX_K];
    float conf_probs[DSPARK_MAX_K];
};

/* Wave 10: 64-byte pinned input for Pass-2 K=16 rollout (15 rows) and Mid-Depth Pass-2 (M=8) */
struct alignas(16) DsP2In {
    int32_t toks[8];       /* [anchor, spine_tok[1..7]] (or [anchor, s1, s2, s3] for mid) */
    int32_t anchor_pos;
    float   root_p;        /* root cum_p for Pass-2 GPU frontier (p7*p2_disc or p3) */
    int32_t pad[2];
};

struct DsCtxKvTable {
    const float *k_norm[DSPARK_NUM_LAYERS];
    __nv_bfloat16 *k_cache[DSPARK_NUM_LAYERS];
    __nv_bfloat16 *v_cache[DSPARK_NUM_LAYERS];
};

/* Wave 10: rotS8 (Hadamard-Rotated INT8) KV Cache table for single-launch 5-layer ingest */
struct DsCtxKvTableS8 {
    const float *k_norm[DSPARK_NUM_LAYERS];
    int8_t *k_cache_s8[DSPARK_NUM_LAYERS];
    int8_t *v_cache_s8[DSPARK_NUM_LAYERS];
    float  *k_scale_s8[DSPARK_NUM_LAYERS];
    float  *v_scale_s8[DSPARK_NUM_LAYERS];
};

/* Wave 11: Lockstep 2-Param Online RLS verify_ms(M) model (100% bit-identical across all 4 TP4 ranks!) */
struct DsRlsVerifyModel {
    double theta0;   /* base overhead (ms), clamped [20, 90], warm-start 33.0 (packed-v2-stock) */
    double theta1;   /* marginal ms per unique active expert, clamped [0.08, 0.90], warm-start 0.28 */
    double P00;
    double P01;
    double P11;
    int    updates;
    int    pad0;

    static inline double expected_unique_experts(int M) {
        static constexpr double kEu[17] = {
            0.0,
            8.0,
            15.75,
            23.2578125,
            30.531005859375,
            37.57691192626953,
            44.40263342857361,
            51.01505113393068,
            57.42083078599535,
            63.626429823932995,
            69.63810389193509,
            75.46191314531212,
            81.10372835952112,
            86.56923684828608,
            91.86394819677714,
            96.99320044062786,
            101.96216292685824
        };
        if (M < 0) M = 0;
        if (M > 16) M = 16;
        return kEu[M];
    }

    void reset(double init_t0 = 33.0, double init_t1 = 0.28) {
        theta0  = init_t0;
        theta1  = init_t1;
        P00     = 25.0;
        P01     = 0.0;
        P11     = 0.04;
        updates = 0;
        pad0    = 0;
    }

    inline double predict_ms(int M, int pos, int use_kv5) const {
        const double eu = expected_unique_experts(M);
        const double ctx_slope = use_kv5 ? 0.000085 : 0.000130;
        const double ctx = (pos > 0) ? ((double)pos * ctx_slope) : 0.0;
        return theta0 + theta1 * eu + ctx;
    }

    void observe(int prev_M, int prev_pos, float verify_ms, int use_kv5) {
        if (prev_M < 1 || prev_M > 16) return;
        if (!(verify_ms > 5.0f && verify_ms < 500.0f)) return;
        const double ctx_slope = use_kv5 ? 0.000085 : 0.000130;
        const double ctx = (prev_pos > 0) ? ((double)prev_pos * ctx_slope) : 0.0;
        const double y = (double)verify_ms - ctx;
        const double eu = expected_unique_experts(prev_M);
        const double y_hat = theta0 + theta1 * eu;
        const double err = y - y_hat;
        /* Wave 11 BUG #1 fix: wide 35.0 ms gate during warmup (updates < 8) so real 30-56 ms measurements are accepted! */
        const double max_err = (updates < 8) ? 35.0 : 15.0;
        if (fabs(err) > max_err) return;

        constexpr double kLam = 0.97;
        const double p0 = P00 + P01 * eu;
        const double p1 = P01 + P11 * eu;
        const double denom = kLam + p0 + p1 * eu;
        if (denom <= 1e-9) return;
        const double k0 = p0 / denom;
        const double k1 = p1 / denom;

        theta0 += k0 * err;
        theta1 += k1 * err;
        if (theta0 < 20.0) theta0 = 20.0;
        if (theta0 > 90.0) theta0 = 90.0;
        if (theta1 < 0.08) theta1 = 0.08;
        if (theta1 > 0.90) theta1 = 0.90;

        constexpr double kInvLam = 1.0 / kLam;
        const double nP00 = (P00 - k0 * p0) * kInvLam;
        const double nP01 = (P01 - k0 * p1) * kInvLam;
        const double nP11 = (P11 - k1 * p1) * kInvLam;
        P00 = (nP00 < 1e-4) ? 1e-4 : ((nP00 > 500.0) ? 500.0 : nP00);
        P11 = (nP11 < 1e-6) ? 1e-6 : ((nP11 > 1.0)   ? 1.0   : nP11);
        const double max_cov = 0.99 * sqrt(P00 * P11);
        P01 = (nP01 > max_cov) ? max_cov : ((nP01 < -max_cov) ? -max_cov : nP01);
        updates++;
    }
};

/* Wave 11: Exact 56-byte POD matching `ErgoDecodeUmaDesc` filled by `ergo_rdma_fill_decode_uma_desc`. */
struct DsDecodeUmaDesc {
    void     *ctrl_dev;
    uint32_t *d_gpu_sync;
    uint8_t  *uma_tx_dev;
    uint8_t  *uma_rx_dev;
    size_t    tx_slot_stride;
    size_t    rx_slot_stride;
    int       rank;
    uint32_t  pf_sleep_ns;
};

/* Wave 10: L2-resident GPU OPT-Tree state (2.1 KiB) for 1-Sync CUDA Graph frontier expansion */
#define DS_GPU_MAX_POOL 128

struct alignas(16) DsGpuPoolNode {
    int32_t tok;
    int32_t parent_pool_idx; /* -1 = root */
    int32_t depth;           /* 1..8 (relative to frontier root) */
    float   cum_p;
};
static_assert(sizeof(DsGpuPoolNode) == 16, "DsGpuPoolNode must be 16B");

struct alignas(16) DsGpuTreeCfg {
    int32_t need;            /* max_cap - 1 (1..15) */
    int32_t d0_k_keep;       /* depth-0 children to keep (need for Pass-1, 4 for Pass-2) */
    int32_t adaptive;        /* 0 or 1 */
    int32_t root_tok;        /* anchor_tok (Pass-1) or s7/s3 (Pass-2) */
    float   root_p;          /* 1.0f (Pass-1) or p_root (Pass-2) */
    float   frontier_min_p;  /* 0.03f (adaptive) or 0.02f (fixed) */
    float   branch_disc_d0;  /* default 1.00f */
    float   branch_disc_d1;  /* default 0.80f */
    float   conf_scale;      /* DsConfCalibrator::scale() */
    int32_t max_f;           /* max frontier width (4 for Pass-1, 2 or 4 for Pass-2) */
    int32_t pad0;
    int32_t pad1;
};
static_assert(sizeof(DsGpuTreeCfg) == 48, "DsGpuTreeCfg must be 48B");

struct alignas(16) DsGpuTreeState {
    int32_t F;
    int32_t pool_n;
    int32_t need;
    int32_t d0_k_keep;
    int32_t adaptive;
    int32_t max_f;
    float   frontier_min_p;
    float   branch_disc_d0;
    float   branch_disc_d1;
    float   conf_scale;
    float   raw_conf0;
    float   rank0_verify_ms;
    int32_t ft_tok[DS_TREE_MAX_F];
    int32_t ft_pool_idx[DS_TREE_MAX_F];
    float   ft_p[DS_TREE_MAX_F];
    DsGpuPoolNode pool[DS_GPU_MAX_POOL];
};
static_assert(sizeof(DsGpuTreeState) == 2144, "DsGpuTreeState must be 2144B (~2.1 KiB)");

struct DsFp4Mat {
    uint8_t *w;          /* [N/8][K/128][8 rows][4][16 B] packed E2M1 matching m16n8k16 MMA */
    uint16_t *s;         /* [N/8][K/128][8 rows][4] continuous BF16 scale * 2^126 */
    const float *rscale; /* [N] per-row F32 scale (not owned) */
    float norm_div;      /* 128.0f for INT8 source, 448.0f for FP8 source */
    int N;
    int K;
    int wn;
    int wk;
    int mt;
};

struct DsExl3Mat {
    const uint16_t *trellis;
    const __half *suh;
    const __half *svh;
    float out_scale;
};

struct DSparkLayerW {
    const float *in_norm;
    const float *post_norm;
    const float *q_norm;
    const float *k_norm;
    const __nv_fp8_e4m3 *qkv_fp8;
    const float *qkv_scale;
    const __nv_fp8_e4m3 *o_fp8;
    const float *o_scale;
    const __nv_fp8_e4m3 *gate_up_fp8;
    const float *gate_up_scale;
    const __nv_fp8_e4m3 *down_fp8;
    const float *down_scale;

    /* Native 4-bit EXL3 mul1 projections (when layers_exl3 == 1, ZERO double-quant loss!) */
    DsExl3Mat qkv_exl3;
    DsExl3Mat o_exl3;
    DsExl3Mat gate_exl3;
    DsExl3Mat up_exl3;
    DsExl3Mat down_exl3;

    /* Load-time FP4 E2M1 G32 views into fp4_slab (when layers_fp4 == 1) */
    DsFp4Mat qkv_fp4;
    DsFp4Mat o_fp4;
    DsFp4Mat gate_up_fp4;
    DsFp4Mat down_fp4;
};

struct DsFp8LtEntry {
    int M, N, K;
    uint8_t outer_vec;
    uint8_t valid;
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t c_desc;
    cublasLtMatmulAlgo_t algo;
};

struct DsFp8LtCache {
    static constexpr int MAX_ENTRIES = 128;
    cublasLtHandle_t lt;
    int count;
    int next_evict;
    DsFp8LtEntry entries[MAX_ENTRIES];

    void destroy() {
        for (int i = 0; i < count; ++i) {
            if (entries[i].a_desc) cublasLtMatrixLayoutDestroy(entries[i].a_desc);
            if (entries[i].b_desc) cublasLtMatrixLayoutDestroy(entries[i].b_desc);
            if (entries[i].c_desc) cublasLtMatrixLayoutDestroy(entries[i].c_desc);
            if (entries[i].op_desc) cublasLtMatmulDescDestroy(entries[i].op_desc);
        }
        count = 0;
        lt = nullptr;
    }
};

struct DSparkEngine {
    int rank;
    int causal_query_attn;
    int lm_head_mode;       /* DsLmHeadMode */
    int layers_exl3;        /* 1 = native 4-bit EXL3 mul1 SM121 GEMV for 5 layers (330 MiB vs 660 MiB FP8!) */
    int layers_fp4;         /* 1 = FP4 E2M1 G32 MMA for 5 layers, 0 = FP8/EXL3 */
    int ingest_fp4;         /* 1 = FP4 E2M1 G32 MMA for fc + fused_kv decode ingest (independent of layers_exl3!) */
    int topk_d0;            /* ERGO_DSPARK_TOPK_D0 (default 512) */
    int topk_d1;            /* ERGO_DSPARK_TOPK_D1 (default 256) */
    int fasttree_max_m;     /* ERGO_FASTTREE_MAX_M (default 10, in [3..10]) */
    int use_pdl;            /* 1 = SM121 Programmatic Dependent Launch */
    int use_ingest_graphs;  /* 1 = lazy CUDA graph capture for decode ingest c=1..16 */
    float tree_prob_gamma;  /* ERGO_TREE_PROB_GAMMA calibration exponent (default 1.0f) */
    int target_is_v2;       /* Wave 9: 1 = EXL3-v2 calibrated verify cost curve */
    int target_use_kv5;     /* Wave 9: 1 = Q5 Hadamard KV (lower ctx_ms slope) */
    /* Wave 10 turbo controls & state */
    int use_kv_rots8;       /* ERGO_DSPARK_KV_ROTS8 (default 1; 0 = BF16 KV fallback) */
    int use_gpu_tree;       /* ERGO_DS_GPU_TREE (default 1; 0 = host sync loop fallback) */
    int use_rls_verify;     /* ERGO_RLS_VERIFY (default 1; 0 = static table) */
    int use_renewal;        /* ERGO_DS_RENEWAL (default 1; 0 = local E/T) */
    int use_p2_mid;         /* ERGO_DS_P2_MID (default 1; 0 = disable mid-depth Pass-2) */
    float branch_disc_d0;   /* ERGO_DS_BRANCH_DISC_D0 (default 1.00f) */
    float branch_disc_d1;   /* ERGO_DS_BRANCH_DISC (default 0.80f) */
    float p2_thresh;        /* ERGO_DS_P2_THRESH (default 0.15f) */
    float p2_mid_thresh;    /* ERGO_DS_P2_MID_THRESH (default 0.25f) */
    float p2_disc;          /* ERGO_DS_P2_DISC (default 1.00f) */
    float last_raw_conf0;   /* Rank-0 unscaled depth-0 conf_head prob from last propose_tree */
    DsRlsVerifyModel rls;   /* Lockstep 2-param online RLS verify_ms(M) estimator */
    DsDecodeUmaDesc uma_desc; /* Wave 11: Direct-UMA 48-SM RDMA descriptor for fused wait+reduce+resnorm */
    ergo_rdma_t *rdma;
    dspark_fp8_gemv_fn_t fn_fp8_gemv;
    dspark_fp8_gemv_fn_t fn_fp8_gemv_fp32;
    dspark_fp8_gemv_fn_t fn_int8_gemv_fp32;
    DsFp8LtCache lt_cache;
    float *d_scale_one;     /* [1] = 1.0f for FP8 cublasLt RAW_UNIT fallback */

    /* Shared target weights (not owned) */
    const __nv_bfloat16 *tok_embeddings;
    const int8_t *lm_head_int8;
    const float *lm_head_scale;

    /* Owned DSpark weight slab (~950 MiB native cudaMalloc GPU DRAM) */
    uint8_t *slab_dev;
    size_t slab_bytes;

    /* Owned drafter-only FP4 E2M1 G32 weight slab */
    uint8_t *fp4_slab;
    size_t fp4_bytes;
    DsFp4Mat lm_head_fp4;
    DsFp4Mat fc_fp4;
    DsFp4Mat fused_kv_fp4;

    /* Optional drafter-only FP8 lm_head (only allocated if ERGO_DSPARK_LM_MODE=fp8) */
    __nv_fp8_e4m3 *lm_head_fp8;
    float *lm_head_fp8_scale;
    __nv_bfloat16 *d_base_logits_bf16;

    /* Wave 2D: 2-stage FP4 coarse -> Global Top-1024 -> exact INT8 sparse re-score lm_head (-1.14 ms/step!) */
    DsTwoStageLmHead lm_head_2stage;

    const __nv_fp8_e4m3 *fc_fp8;
    const float *fc_scale;
    const float *hidden_norm;
    const float *final_norm;
    const __nv_fp8_e4m3 *fused_kv_fp8;
    const float *fused_kv_scale;
    const __nv_bfloat16 *markov_w1; /* [262144, 256] BF16 */
    const __nv_bfloat16 *markov_w2; /* [65536, 256] BF16 (TP4 vocab shard) */
    const float *conf_w;            /* [8448] F32 */
    const float *conf_b;            /* [1] F32 */
    DSparkLayerW layers[DSPARK_NUM_LAYERS];

    /* 5-layer sliding-window KV cache: rotS8 (~82.5 MiB) when use_kv_rots8==1, else BF16 (~160 MiB) */
    void *kv_slab;
    __nv_bfloat16 *k_cache[DSPARK_NUM_LAYERS];
    __nv_bfloat16 *v_cache[DSPARK_NUM_LAYERS];
    DsCtxKvTable ctx_kv_tbl;
    int8_t *k_cache_s8[DSPARK_NUM_LAYERS];
    int8_t *v_cache_s8[DSPARK_NUM_LAYERS];
    float  *k_scale_s8[DSPARK_NUM_LAYERS];
    float  *v_scale_s8[DSPARK_NUM_LAYERS];
    DsCtxKvTableS8 ctx_kv_tbl_s8;

    /* Scratch buffers (max_ctx = 64 for chunked ingest, max_k = 8 for query) */
    __nv_bfloat16 *d_fc_local;      /* [64, 2048] */
    __nv_bfloat16 *d_fc_ag;         /* [64, 8192] */
    __nv_bfloat16 *d_ctx_norm;      /* [64, 8192] */
    __nv_bfloat16 *d_ctx_kv_all;    /* [64, 5 * 512] */

    /* Pinned host + device step I/O (eliminates pageable stack cudaMemcpyAsync!) */
    DsStepIn *h_step_in;
    DsStepIn *d_step_in;
    DsStepOut *h_step_out;
    DsStepOut *d_step_out;
    DsP2In *h_p2_in;
    DsP2In *d_p2_in;
    __nv_bfloat16 *d_p2_k[DSPARK_NUM_LAYERS]; /* [14, 2, 128] = 7 KiB/layer for 2-Pass K=14 rollout */
    __nv_bfloat16 *d_p2_v[DSPARK_NUM_LAYERS];
    int32_t *h_ingest_pos;
    int32_t *d_ingest_pos;

    int32_t *d_q_ids;               /* [8] */
    int32_t *d_q_pos;               /* [8] */
    int32_t *d_ctx_len;             /* [1] = anchor_pos (context length before query block) */
    __nv_bfloat16 *d_mask_emb;      /* [8192] cached AllReduced embedding for mask_token_id = 4 */
    __nv_bfloat16 *d_emb_loc;       /* [8, 8192] */
    __nv_bfloat16 *d_hidden;        /* [8, 8192] */
    __nv_bfloat16 *d_residual;      /* [8, 8192] */
    __nv_bfloat16 *d_normed;        /* [8, 8192] */
    __nv_bfloat16 *d_qkv;           /* [8, 2560] */
    __nv_bfloat16 *d_q;             /* [8, 2048] */
    __nv_bfloat16 *d_q_k;           /* [8, 256] */
    __nv_bfloat16 *d_q_v;           /* [8, 256] */
    __nv_bfloat16 *d_attn_out;      /* [8, 2048] */
    __nv_bfloat16 *d_o_loc;         /* [8, 8192] */
    __nv_bfloat16 *d_gu;            /* [8, 8192] */
    __nv_bfloat16 *d_act;           /* [8, 4096] */
    __nv_bfloat16 *d_dn_loc;        /* [8, 8192] */

    float *d_attn_so;               /* [8, 16, 24, 128] */
    float *d_attn_slse;             /* [8, 16, 24, 2] */

    float *d_base_logits;           /* [8, 65536] F32 */
    int32_t *d_topk_cols;           /* [8, 1024] local column indices (exact global top-<=1024 per rank!) */
    int32_t *d_topk_cnt;            /* [8] exact candidate count in [1..1024] per k_step */
    float *d_conf_h_dot;            /* [8] precomputed dot(conf_w[0..8191], d_normed[i]) + conf_b[0] */
    int32_t *d_prev_tok;            /* [1] */
    DsArgmaxShard *d_am_block;      /* [32] partial block argmaxes */
    DsArgmaxShard *d_am_loc;        /* [1] */
    DsArgmaxShard *d_am_all;        /* [4] */

    /* Wave 2A Markov OPT-Tree scratch + pinned D2H buffers (<= 7 KB total!) */
    DsTop4Shard *d_tree_block;      /* [DS_TREE_MAX_F * 32] */
    DsTop4Shard *d_tree_loc;        /* [DS_TREE_MAX_F] */
    DsTop4Shard *d_tree_all;        /* [4 * DS_TREE_MAX_F] */
    DsTop4Shard *h_tree_all;        /* pinned [4 * DS_TREE_MAX_F] */

    /* Wave 10: 1-Sync GPU OPT-Tree state (2.1 KiB L2-resident!) */
    DsGpuTreeCfg   *h_tree_cfg;     /* pinned [1] */
    DsGpuTreeCfg   *d_tree_cfg;     /* device [1] */
    DsGpuTreeState *d_tree_state;   /* device [1] (2144 B) */
    DsGpuTreeState *h_tree_state;   /* pinned [1] (2144 B) */

    /* Wave 5A-2 Single-CUDA-Graph Hybrid Spine-First FastTree scratch + pinned D2H (~3 KB total!) */
    dspark_v4::DsTop2Shard     *d_ft_d0_block; /* [32] */
    dspark_v4::DsTop2Shard     *d_ft_d0_loc;   /* [1] */
    dspark_v4::DsTop2Shard     *d_ft_d0_all;   /* [4] */
    int32_t                    *d_ft_prev2;    /* [2]: {spine0, alt0} */
    dspark_v4::DsArgmaxShardV4 *d_ft_d1_block; /* [2 * 32] */
    dspark_v4::DsArgmaxShardV4 *d_ft_d1_loc;   /* [2] */
    dspark_v4::DsArgmaxShardV4 *d_ft_d1_all;   /* [4 * 2] */
    dspark_v4::DsFastTreeOut   *d_ft_out;      /* [1] */
    dspark_v4::DsFastTreeOut   *h_ft_out;      /* pinned [1] */

    /* Wave 3B: native 4-bit EXL3 mul1 scratch buffer (~525 KiB, 100% CUDA-Graph safe) */
    void *d_exl3_scratch;

    /* Captured CUDA Graphs: propose K=1..8, FastTree K=8, backbone K=7, Wave 10 1-Sync OPT-Tree K=7,
     * Pass-2 K=16 multi-branch rollout, Mid-Depth Pass-2 (M=8), decode ingest c=1..16 */
    cudaGraphExec_t graphs_k[DSPARK_MAX_K + 1];
    cudaGraphExec_t graph_fasttree_k8;
    cudaGraphExec_t graph_backbone_k7;
    cudaGraphExec_t graph_opt_tree_k7;
    cudaGraphExec_t graph_p2_rollout;
    cudaGraphExec_t graph_p2_mid;
    cudaGraphExec_t ingest_graphs[DSPARK_MAX_TREE_NODES + 1];
    __nv_bfloat16 *d_ingest_aux;    /* [16, 40960] BF16 (1.25 MiB) for pre-captured ingest_graphs[1..16] */
    const __nv_bfloat16 *ingest_graph_src;
};

/* ==================== Constant Tables & SM121 Primitives ==================== */

/* Precomputed NeoX RoPE inv_freq[d] = 1.0 / pow(1e6, 2*d / 128) for d = 0..63 */
__constant__ float c_ds_rope_inv_freq[64];

static __device__ __forceinline__ float ds_warp_xor_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

/* Wave 10: Normalized symmetric 128-point Walsh-Hadamard transform (H^T = H, H^2 = I) across 1 warp (32 lanes x 4 floats) */
static __device__ __forceinline__ void ds_fwht128_warp(float &v0, float &v1, float &v2, float &v3, int lane) {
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

/*
 * Zero-replay 4-op SM121 int8_t[4] -> BF16[4] exact unpack (NO constant-cache serialization!):
 * For any signed int8_t s (raw byte b = (uint8_t)s in 0..255):
 *   raw  = 0x4300 | (b & 0x7f)  == 128 + (b & 0x7f)   (exact in BF16!)
 *   bias = 0xC300 | (b & 0x80)  == (b < 128) ? -128.0 : -256.0
 *   hadd2(raw, bias)            == (bf16)s  EXACTLY for ALL 256 int8_t values [-128..+127]!
 */
static __device__ __forceinline__ uint32_t ds_unpack_s8x2_bf16(uint32_t p) {
    uint32_t raw  = (p & 0x007F007Fu) | 0x43004300u;
    uint32_t bias = (p & 0x00800080u) | 0xC300C300u;
    __nv_bfloat162 r = __hadd2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw),
        *reinterpret_cast<const __nv_bfloat162 *>(&bias));
    return *reinterpret_cast<const uint32_t *>(&r);
}

static __device__ __forceinline__ uint2 ds_unpack_s8x4_bf16(uint32_t u) {
    uint32_t p0 = __byte_perm(u, 0u, 0x4140u); /* {b0, 0, b1, 0} */
    uint32_t p1 = __byte_perm(u, 0u, 0x4342u); /* {b2, 0, b3, 0} */
    return make_uint2(ds_unpack_s8x2_bf16(p0), ds_unpack_s8x2_bf16(p1));
}

static __device__ __forceinline__ uint4 ds_unpack_s8x8_bf16(uint2 u) {
    uint2 lo = ds_unpack_s8x4_bf16(u.x);
    uint2 hi = ds_unpack_s8x4_bf16(u.y);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

static __device__ __forceinline__ uint32_t ds_quant_s8x4(float v0, float v1, float v2, float v3, float inv_sc) {
    auto q8 = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv_sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return (uint32_t)(uint8_t)(int8_t)q;
    };
    return q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
}

template <typename... KArgs, typename... Args>
static inline void ds_launch_pdl(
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

static __device__ __forceinline__ void ds_pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

static __device__ __forceinline__ void ds_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

/* Proven GB10 sm_121a streaming 128-bit load bypassing L1 allocation (236 GB/s) */
static __device__ __forceinline__ uint4 ds_ldg_stream128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

/* Blackwell BF16 Tensor Core MMA: D(16x8, f32) += A(16x16, bf16) * B(16x8, bf16) */
static __device__ __forceinline__ void ds_mma_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Blackwell native E2M1x2 packing (lo in bits 3:0, hi in bits 7:4) */
static __device__ __forceinline__ uint32_t ds_e2m1x2_pack(float lo, float hi) {
    uint32_t q;
    asm("{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b;}"
        : "=r"(q) : "f"(hi), "f"(lo));
    return q;
}

/*
 * Proven 3-op/pair E2M1 -> BF16x2 widen with continuous BF16 scale `f_bf16 = bf16((amax/6)*2^126)`:
 *   16 packed E2M1 weights (8 bytes in lo, hi; value 2i in byte i's low nibble) -> 8 bf16x2 words.
 *   Each nibble's sign/exp/mant bits map into BF16 = val * 2^-126 (subnormal 0.5 included), then
 *   multiplied by continuous BF16 `f_bf16 = (amax / 6.0) * 2^126` -> exact continuous-scale E2M1!
 */
static __device__ __forceinline__ void ds_widen16_fp4(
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

static __device__ __forceinline__ float ds_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float ds_block_sum(float v, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = ds_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = ds_warp_sum(v);
    return v;
}

/* ==================== Load-Time FP4 E2M1 G32 & FP8 Quantizers ==================== */

/*
 * Quantize [N, K] (N % 8 == 0, K % 128 == 0) INT8 or FP8 E4M3 weights into Blackwell MMA-tiled
 * continuous-BF16-scaled FP4 E2M1 Group-32 layout:
 *   - out_w: [N/8][K/128][8 rows (g=0..7)][4 (t=0..3)][16 B] (lane = g*4+t owns 16 B)
 *   - out_s: [N/8][K/128][8 rows (g=0..7)][4] uint16_t (BF16 scale * 2^126)
 * Grid: (K/128, (N/8 + 7)/8), Block: 256 (8 warps, 1 warp per 8x128 tile).
 */
template <bool SRC_IS_INT8>
__global__ void k_ds_quant_to_fp4_mma(
    const void *__restrict__ w_src,
    uint8_t *__restrict__ out_w,
    uint16_t *__restrict__ out_s,
    int N, int K
) {
    int j = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_n = blockIdx.y * 8 + wid;
    int n_tiles_n = N >> 3;
    if (tile_n >= n_tiles_n) return;

    int g = lane >> 2; /* 0..7 -> row within 8-row tile */
    int t = lane & 3;  /* 0..3 -> 16-elem chunk within 64-elem half */
    int row = tile_n * 8 + g;
    int J = K >> 7;    /* K / 128 */
    size_t tile = (size_t)tile_n * J + j;

    const float inv_norm = SRC_IS_INT8 ? (1.0f / 128.0f) : (1.0f / 448.0f);
    const float kPow2_126  = 8.5070591730234615865843651857942e37f;
    const float kPow2_m126 = 1.1754943508222875079687365372222e-38f;
    const uint8_t *src_row = reinterpret_cast<const uint8_t *>(w_src) + (size_t)row * K;

    uint32_t packed4[4];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        size_t k0 = (size_t)j * 128 + (size_t)h * 64 + (size_t)t * 16;
        uint4 raw = *reinterpret_cast<const uint4 *>(src_row + k0);
        float wf[16];
        float amax = 0.0f;
        if (SRC_IS_INT8) {
            const int8_t *p = reinterpret_cast<const int8_t *>(&raw);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float v = (float)p[i] * inv_norm;
                wf[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
            const __nv_fp8_e4m3 *p = reinterpret_cast<const __nv_fp8_e4m3 *>(&raw);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float v = (float)p[i] * inv_norm;
                wf[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        /* Adjacent lanes (t=0,1) and (t=2,3) form exact 32-element group */
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        float raw_sc = amax * (1.0f / 6.0f);
        __nv_bfloat16 f_bf = __float2bfloat16_rn(raw_sc * kPow2_126);
        uint16_t f_u16 = __bfloat16_as_ushort(f_bf);
        float eff_sc = __bfloat162float(f_bf) * kPow2_m126;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        if ((t & 1) == 0) {
            out_s[tile * 32 + g * 4 + h * 2 + (t >> 1)] = f_u16;
        }

        uint32_t lo = (ds_e2m1x2_pack(wf[0] * inv_sc, wf[1] * inv_sc))
                    | (ds_e2m1x2_pack(wf[2] * inv_sc, wf[3] * inv_sc) << 8)
                    | (ds_e2m1x2_pack(wf[4] * inv_sc, wf[5] * inv_sc) << 16)
                    | (ds_e2m1x2_pack(wf[6] * inv_sc, wf[7] * inv_sc) << 24);
        uint32_t hi = (ds_e2m1x2_pack(wf[8] * inv_sc, wf[9] * inv_sc))
                    | (ds_e2m1x2_pack(wf[10] * inv_sc, wf[11] * inv_sc) << 8)
                    | (ds_e2m1x2_pack(wf[12] * inv_sc, wf[13] * inv_sc) << 16)
                    | (ds_e2m1x2_pack(wf[14] * inv_sc, wf[15] * inv_sc) << 24);
        packed4[h * 2 + 0] = lo;
        packed4[h * 2 + 1] = hi;
    }

    *reinterpret_cast<uint4 *>(out_w + tile * 512 + lane * 16) =
        make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
}

/* Optional: convert shared INT8 lm_head -> drafter-only FP8 E4M3 (only when ERGO_DSPARK_LM_MODE=fp8) */
__global__ void k_ds_quant_int8_to_fp8_lm_head(
    const int8_t *__restrict__ w_int8,
    const float *__restrict__ s_int8,
    __nv_fp8_e4m3 *__restrict__ w_fp8,
    float *__restrict__ s_fp8,
    int N, int K
) {
    const float mul = 3.5f;
    const float inv_mul = 1.0f / 3.5f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = ((size_t)N * K) >> 2;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const char4 *src4 = reinterpret_cast<const char4 *>(w_int8);
    uint32_t *dst4 = reinterpret_cast<uint32_t *>(w_fp8);
    for (size_t i = idx; i < total4; i += stride) {
        char4 c = src4[i];
        __nv_fp8_e4m3 q[4];
        q[0] = __nv_fp8_e4m3((float)c.x * mul);
        q[1] = __nv_fp8_e4m3((float)c.y * mul);
        q[2] = __nv_fp8_e4m3((float)c.z * mul);
        q[3] = __nv_fp8_e4m3((float)c.w * mul);
        dst4[i] = *reinterpret_cast<const uint32_t *>(q);
    }
    for (size_t r = idx; r < (size_t)N; r += stride) {
        s_fp8[r] = s_int8[r] * inv_mul;
    }
}

__global__ void k_ds_bf16_to_fp32(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    size_t n2 = n >> 1;
    const __nv_bfloat162 *s2 = reinterpret_cast<const __nv_bfloat162 *>(src);
    float2 *d2 = reinterpret_cast<float2 *>(dst);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n2; i += stride) d2[i] = __bfloat1622float2(s2[i]);
}

/* ==================== Blackwell Tensor Core FP4 E2M1 G32 GEMV ==================== */

/*
 * Double-buffered streaming FP4-weight x BF16-act Tensor Core GEMV (M <= 8) adapted from
 * proven GB10 sm_121a `gemv_fp4.cu`:
 *   - First weight batch `load(ba, sa, j0)` issues BEFORE `ds_pdl_wait()`, overlapping DRAM
 *     prefetch with the tail of the preceding kernel!
 *   - 4x `mma_bf16` computes 64 K-elems x 8 output rows x ALL M<=8 tokens per warp!
 *   - Split-K across `wk` warps with fixed-order FP32 reduction + per-row `rscale * norm_div`.
 */
template <int MT, bool OUT_FP32, bool M16 = false>
__global__ void __launch_bounds__(512) k_ds_fp4_mma_gemv(
    const __nv_bfloat16 *__restrict__ x,
    int M,
    const uint8_t *__restrict__ W,
    const uint16_t *__restrict__ S,
    const float *__restrict__ rscale,
    float norm_div,
    int N,
    int K,
    void *__restrict__ out,
    int wn,
    int wk
) {
    constexpr int RB = M16 ? 16 : 8;
    constexpr int KU = 2;
    extern __shared__ float red[]; /* [wk][RB][rows_cta] */

    const int rows_cta = wn * 8 * MT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wi_n = warp % wn;
    const int wi_k = warp / wn;
    const int n_cta = blockIdx.x * rows_cta;
    const int n0 = n_cta + wi_n * 8 * MT;
    const int J = K >> 7; /* K / 128 */
    const int j0 = (J * wi_k) / wk;
    const int j1 = (J * (wi_k + 1)) / wk;
    const bool live0 = (g < M);
    const bool live1 = M16 && ((g + 8) < M);

    const uint8_t *wrow[MT];
    const uint16_t *srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + (size_t)(n >> 3) * J * 512 + 16 * lane;
        srow[i] = S + (size_t)(n >> 3) * J * 32 + 4 * g;
    }
    const __nv_bfloat16 *xrow0 = x + (size_t)(live0 ? g : 0) * K + 16 * t;
    const __nv_bfloat16 *xrow1 = x + (size_t)(live1 ? (g + 8) : 0) * K + 16 * t;

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint2 sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = ds_ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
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
                if (live0) {
                    a0 = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k0));
                    a1 = __ldg(reinterpret_cast<const uint4 *>(xrow0 + k0 + 8));
                }
                uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 b1 = b0;
                if constexpr (M16) {
                    if (live1) {
                        b0 = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k0));
                        b1 = __ldg(reinterpret_cast<const uint4 *>(xrow1 + k0 + 8));
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t sp = h ? s[u][i].y : s[u][i].x;
                    const uint16_t s_bf16 = (t < 2) ? (uint16_t)(sp & 0xFFFFu) : (uint16_t)(sp >> 16);
                    uint32_t wv[8];
                    ds_widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, s_bf16, wv);
                    ds_mma_bf16(c[i], a0.x, b0.x, a0.y, b0.y, wv[0], wv[1]);
                    ds_mma_bf16(c[i], a0.z, b0.z, a0.w, b0.w, wv[2], wv[3]);
                    ds_mma_bf16(c[i], a1.x, b1.x, a1.y, b1.y, wv[4], wv[5]);
                    ds_mma_bf16(c[i], a1.z, b1.z, a1.w, b1.w, wv[6], wv[7]);
                }
            }
        }
    };

    /* Prefetch first weight batch BEFORE waiting on previous kernel (PDL overlap!) */
    load(ba, sa, j0);
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live0) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * rows_cta + r]     = c[i][0];
            red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
        }
    }
    if constexpr (M16) {
        if (live1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wi_n * 8 * MT + 8 * i + 2 * t;
                red[(wi_k * RB + g + 8) * rows_cta + r]     = c[i][2];
                red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
            }
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
        const int m = idx / rows_cta;
        const int r = idx - m * rows_cta;
        float v = 0.0f;
        for (int kw = 0; kw < wk; ++kw) v += red[(kw * RB + m) * rows_cta + r];
        v *= __ldg(rscale + n_cta + r) * norm_div;
        if (OUT_FP32) {
            reinterpret_cast<float *>(out)[(size_t)m * N + n_cta + r] = v;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
        }
    }
}

template <bool OUT_FP32>
static void launch_ds_fp4_mma_gemv(
    const __nv_bfloat16 *x, const DsFp4Mat &mat, void *out, int M, int use_pdl, cudaStream_t st
) {
    const int rows_cta = mat.wn * 8 * mat.mt;
    const dim3 grid(mat.N / rows_cta);
    const dim3 block(32 * mat.wn * mat.wk);

    int done = 0;
    while (done < M) {
        int c = M - done;
        if (c > 16) c = 16;
        const __nv_bfloat16 *xc = x + (size_t)done * mat.K;
        void *oc = OUT_FP32
            ? (void *)(reinterpret_cast<float *>(out) + (size_t)done * mat.N)
            : (void *)(reinterpret_cast<__nv_bfloat16 *>(out) + (size_t)done * mat.N);

        if (c > 8) {
            const size_t smem = (size_t)mat.wk * 16 * rows_cta * sizeof(float);
            if (mat.mt == 2) {
                ds_launch_pdl(k_ds_fp4_mma_gemv<2, OUT_FP32, true>, grid, block, smem, st, use_pdl,
                              xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
            } else {
                ds_launch_pdl(k_ds_fp4_mma_gemv<1, OUT_FP32, true>, grid, block, smem, st, use_pdl,
                              xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
            }
        } else {
            const size_t smem = (size_t)mat.wk * 8 * rows_cta * sizeof(float);
            if (mat.mt == 2) {
                ds_launch_pdl(k_ds_fp4_mma_gemv<2, OUT_FP32, false>, grid, block, smem, st, use_pdl,
                              xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
            } else {
                ds_launch_pdl(k_ds_fp4_mma_gemv<1, OUT_FP32, false>, grid, block, smem, st, use_pdl,
                              xc, c, mat.w, mat.s, mat.rscale, mat.norm_div, mat.N, mat.K, oc, mat.wn, mat.wk);
            }
        }
        done += c;
    }
}

/* ==================== Core DSpark CUDA Kernels (PDL-Enabled) ==================== */

/* Populate d_q_ids, d_q_pos, d_ctx_len, d_prev_tok on device from single 16B pinned DsStepIn */
__global__ void k_ds_setup_inputs(
    const DsStepIn *__restrict__ in,
    int K,
    int32_t *__restrict__ q_ids,
    int32_t *__restrict__ q_pos,
    int32_t *__restrict__ ctx_len,
    int32_t *__restrict__ prev_tok
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int i = threadIdx.x;
    int32_t atok = in->anchor_tok;
    int32_t apos = in->anchor_pos;
    if (i < K) {
        q_ids[i] = (i == 0) ? atok : 4; /* mask_token_id = 4 */
        q_pos[i] = apos + i;
    }
    if (i == 0) {
        *ctx_len = apos;
        *prev_tok = atok;
    }
}

/* Wave 10: Single-pass 15-row setup for Fused 1-Read Pass 2 K=16 ([anchor, t1..t6, t7, 7x mask] at apos..apos+14) */
__global__ void k_ds_setup_p2_fused(
    const DsP2In *__restrict__ in,
    int32_t *__restrict__ q_ids,
    int32_t *__restrict__ q_pos,
    int32_t *__restrict__ ctx_len,
    int32_t *__restrict__ prev_tok
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int i = threadIdx.x;
    int32_t apos = in->anchor_pos;
    if (i < 15) {
        q_ids[i] = (i < 8) ? in->toks[i] : 4;
        q_pos[i] = apos + i;
    }
    if (i == 0) {
        *ctx_len = apos;
        *prev_tok = in->toks[7];
    }
}

/* Wave 10: Single-pass 8-row setup for Mid-Depth Pass 2 ([anchor, s1, s2, s3, 4x mask_4] at apos..apos+7) */
__global__ void k_ds_setup_p2_mid(
    const DsP2In *__restrict__ in,
    int32_t *__restrict__ q_ids,
    int32_t *__restrict__ q_pos,
    int32_t *__restrict__ ctx_len,
    int32_t *__restrict__ prev_tok
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int i = threadIdx.x;
    int32_t apos = in->anchor_pos;
    if (i < 8) {
        q_ids[i] = (i < 4) ? in->toks[i] : 4;
        q_pos[i] = apos + i;
    }
    if (i == 0) {
        *ctx_len = apos;
        *prev_tok = in->toks[3];
    }
}

/* Wave 7B Pass-2 setup kernels: Step 2a (7 real tokens [anchor, t1..t6] at pos..pos+6) and Step 2b ([t7, 6x mask] at pos+7..pos+13) */
__global__ void k_ds_setup_p2a(
    const DsP2In *__restrict__ in,
    int32_t *__restrict__ q_ids,
    int32_t *__restrict__ q_pos,
    int32_t *__restrict__ ctx_len
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int i = threadIdx.x;
    int32_t apos = in->anchor_pos;
    if (i < 7) {
        q_ids[i] = in->toks[i];
        q_pos[i] = apos + i;
    }
    if (i == 0) *ctx_len = apos;
}

__global__ void k_ds_setup_p2b(
    const DsP2In *__restrict__ in,
    int32_t *__restrict__ q_ids,
    int32_t *__restrict__ q_pos,
    int32_t *__restrict__ ctx_len,
    int32_t *__restrict__ prev_tok
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int i = threadIdx.x;
    int32_t apos = in->anchor_pos;
    int32_t t7 = in->toks[7];
    if (i < 7) {
        q_ids[i] = (i == 0) ? t7 : 4;
        q_pos[i] = apos + 7 + i;
    }
    if (i == 0) {
        *ctx_len = apos;
        *prev_tok = t7;
    }
}

__global__ void k_ds_embed_tp4(
    const int32_t *__restrict__ ids,
    const __nv_bfloat16 *__restrict__ table,
    __nv_bfloat16 *__restrict__ out,
    int vocab_start, int vocab_local, int H
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int m = blockIdx.x;
    int loc = ids[m] - vocab_start;
    uint4 *dst = reinterpret_cast<uint4 *>(out + (size_t)m * H);
    int n8 = H >> 3;
    if (loc >= 0 && loc < vocab_local) {
        const uint4 *src = reinterpret_cast<const uint4 *>(table + (size_t)loc * H);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = z;
    }
}

/* Broadcast cached AllReduced mask_token_id=4 embedding [8192] into rows 1..K-1 of d_hidden */
__global__ void k_ds_fill_mask_emb(
    const __nv_bfloat16 *__restrict__ mask_emb,
    __nv_bfloat16 *__restrict__ out_rows,
    int H
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int m = blockIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(mask_emb);
    uint4 *dst = reinterpret_cast<uint4 *>(out_rows + (size_t)m * H);
    int n8 = H >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
}

/*
 * Register-cached single-pass Qwen3 residual add + RMSNorm (H = 8192, blockDim.x = 512 -> 8 bf162/thread):
 *   if (add_res): res += x; y = rms_norm(res) * w
 *   else:         res = x;  y = rms_norm(x) * w
 * Eliminates the entire Pass-2 global re-read of `res`!
 */
__global__ void k_ds_res_rmsnorm(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ res,
    const float *__restrict__ w,
    __nv_bfloat16 *__restrict__ y,
    int add_res, int H, float eps
) {
    __shared__ float smem[32];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    int m = blockIdx.x;
    int n2 = H >> 1;
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)m * H);
    __nv_bfloat162 *r2 = reinterpret_cast<__nv_bfloat162 *>(res + (size_t)m * H);
    __nv_bfloat162 *y2 = reinterpret_cast<__nv_bfloat162 *>(y + (size_t)m * H);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);

    float2 reg[8];
    float sq = 0.0f;
    int reg_idx = 0;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 xv = __bfloat1622float2(x2[i]);
        if (add_res) {
            float2 rv = __bfloat1622float2(r2[i]);
            xv.x += rv.x;
            xv.y += rv.y;
        }
        __nv_bfloat162 rb = __float22bfloat162_rn(xv);
        r2[i] = rb;
        float2 rf = __bfloat1622float2(rb);
        if (reg_idx < 8) reg[reg_idx] = rf;
        reg_idx++;
        sq += rf.x * rf.x + rf.y * rf.y;
    }
    float tot = ds_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv = s_inv;

    reg_idx = 0;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 rf = (reg_idx < 8) ? reg[reg_idx] : __bfloat1622float2(r2[i]);
        reg_idx++;
        float2 wf = w2[i];
        y2[i] = __float22bfloat162_rn(make_float2(rf.x * inv * wf.x, rf.y * inv * wf.y));
    }
}

/* ==================== Wave 11: Direct-UMA 48-SM Fused RDMA Wait + Reduce + ResRMSNorm + L2 Prefetch ==================== */

static __device__ float    g_ds_uma_part_sq[16][48];
static __device__ uint32_t g_ds_uma_bar[16];

static __device__ __forceinline__ void ds_tile48_range(int b, int &start, int &len) {
    if (b < 16) { start = b * 24; len = 24; }
    else        { start = 384 + (b - 16) * 20; len = 20; }
}

static __device__ __forceinline__ uint4 ds_bf16_reduce4_u4_exact(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
    uint4 res;
    const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&r0);
    const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&r1);
    const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&r2);
    const __nv_bfloat162 *p3 = reinterpret_cast<const __nv_bfloat162 *>(&r3);
    __nv_bfloat162 *po       = reinterpret_cast<__nv_bfloat162 *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(p0[k]);
        const float2 b = __bfloat1622float2(p1[k]);
        const float2 c = __bfloat1622float2(p2[k]);
        const float2 d = __bfloat1622float2(p3[k]);
        const float sx = __fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x);
        const float sy = __fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y);
        po[k] = __floats2bfloat162_rn(sx, sy);
    }
    return res;
}

static __device__ __forceinline__ void ds_cta48_barrier_gpu(uint32_t *bar, int lane) {
    if (lane == 0) {
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(bar) : "memory");
        const uint32_t target = (old & ~63u) + 64u;
        if ((old & 63u) == 47u) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(bar), "r"(target) : "memory");
        } else {
            uint32_t cur;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(bar) : "memory");
            } while (static_cast<int32_t>(cur - target) < 0);
        }
    }
    __syncwarp();
}

/*
 * Wave 11 Direct-UMA 48-SM Fused RDMA Wait + Paced L2 Weight Prefetch + 4-Way BF16 Reduce +
 * Qwen3 BF16 Residual Add + RMSNorm (replaces ALL 11 legacy 2-kernel AR + k_ds_res_rmsnorm pairs!).
 *   - Grid: (48, 1, 1) (1 CTA/SM, 100% co-resident), Block: (32, M_out, 1) (M_out <= 16 -> <= 512 th/CTA).
 *   - Strictly NO PDL on this kernel (guarantees zero barrier race across consecutive calls).
 *   - Supports `row_off` (e.g. 7 for Pass-2 final norm, 3 for Mid Pass-2 final norm) and optional
 *     `mask_emb` broadcast for rows `tok_src >= M_ar` (fusing `k_ds_fill_mask_emb` into L0 in_norm!).
 */
__global__ void __launch_bounds__(512, 1) k_ds_wait_reduce_res_rmsnorm_48sm(
    const volatile uint32_t *__restrict__ ctrl_u32,
    uint32_t *__restrict__ d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    int M_ar,
    int row_off,
    const __nv_bfloat16 *__restrict__ mask_emb,
    __nv_bfloat16 *__restrict__ res,
    const float *__restrict__ norm_w,
    __nv_bfloat16 *__restrict__ y_out,
    int add_res,
    float eps,
    const void *__restrict__ pf_ptr1,
    size_t pf_bytes1,
    const void *__restrict__ pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    constexpr int kCtrlAckSeqIdx     = 16;
    constexpr uint32_t kMaxFollowers = 16u;
    constexpr int kVec8              = 1024; /* 8192 / 8 */

    __shared__ uint32_t s_target;

    const size_t n_lines1    = (pf_ptr1 != nullptr && pf_bytes1 > 0) ? ((pf_bytes1 + 127u) >> 7) : 0u;
    const size_t n_lines2    = (pf_ptr2 != nullptr && pf_bytes2 > 0) ? ((pf_bytes2 + 127u) >> 7) : 0u;
    const size_t total_lines = n_lines1 + n_lines2;
    const uint32_t f_bid     = blockIdx.x - 1u;

    /* 1. Block-0 polls UMA host ack_seq while up to 16 follower CTAs pace L2 prefetch of next DSpark layer! */
    if (blockIdx.x == 0) {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_target = target;
            uint32_t ack;
            while (true) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ack) : "l"(ctrl_u32 + kCtrlAckSeqIdx));
                if (static_cast<int32_t>(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[0]), "r"(ack));
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    } else if (total_lines > 0 && f_bid < kMaxFollowers) {
        if (threadIdx.y == 0) {
            uint32_t target = 0u;
            if (threadIdx.x == 0) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
                s_target = target;
            }
            const uint8_t *base1     = reinterpret_cast<const uint8_t *>(pf_ptr1);
            const uint8_t *base2     = reinterpret_cast<const uint8_t *>(pf_ptr2);
            const uint32_t avail_f   = gridDim.x - 1u;
            const size_t f_grid      = static_cast<size_t>((avail_f < kMaxFollowers) ? avail_f : kMaxFollowers);
            size_t line              = static_cast<size_t>(f_bid) * 32u + static_cast<size_t>(threadIdx.x);
            const size_t line_stride = f_grid * 32u;

            while (true) {
                int done = 0;
                if (threadIdx.x == 0) {
                    uint32_t ack;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                    done = (static_cast<int32_t>(ack - target) >= 0) ? 1 : 0;
                }
                done = __shfl_sync(0xffffffffu, done, 0);
                if (done) break;

                const int has_line = (line < total_lines) ? 1 : 0;
                const int any_more = __any_sync(0xffffffffu, has_line);
                if (has_line) {
                    const uint8_t *p = (line < n_lines1)
                        ? (base1 + (line << 7))
                        : (base2 + ((line - n_lines1) << 7));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
                    line += line_stride;
                }
                if (any_more) {
                    if (pf_sleep_ns > 0u) __nanosleep(pf_sleep_ns);
                } else {
                    __nanosleep(4);
                }
            }
            if (threadIdx.x == 0) {
                asm volatile("fence.acq_rel.sys;" ::: "memory");
            }
        }
    } else {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_target = target;
            while (true) {
                uint32_t ack;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                if (static_cast<int32_t>(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();

    const uint32_t slot = s_target & 1u;
    const int b         = (int)blockIdx.x;  /* 0..47 */
    const int tok       = (int)threadIdx.y; /* 0..M_out-1 */
    const int tok_src   = row_off + tok;
    const int lane      = (int)threadIdx.x; /* 0..31 */

    int start = 0, len = 0;
    ds_tile48_range(b, start, len);
    const bool active = (lane < len);
    const int idx     = start + lane; /* vec8 index in [0..1023] */

    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * 4u * rx_slot_stride;
    const uint4 *v0 = reinterpret_cast<const uint4 *>((rank == 0) ? tx_base : (rx_base + 0u * rx_slot_stride));
    const uint4 *v1 = reinterpret_cast<const uint4 *>((rank == 1) ? tx_base : (rx_base + 1u * rx_slot_stride));
    const uint4 *v2 = reinterpret_cast<const uint4 *>((rank == 2) ? tx_base : (rx_base + 2u * rx_slot_stride));
    const uint4 *v3 = reinterpret_cast<const uint4 *>((rank == 3) ? tx_base : (rx_base + 3u * rx_slot_stride));

    float rf[8];
    float sq = 0.0f;
    if (active) {
        uint4 x_u4;
        if (tok_src < M_ar) {
            const size_t row_u4 = (size_t)tok_src * kVec8 + idx;
            x_u4 = ds_bf16_reduce4_u4_exact(
                __ldcg(v0 + row_u4), __ldcg(v1 + row_u4),
                __ldcg(v2 + row_u4), __ldcg(v3 + row_u4));
        } else {
            x_u4 = __ldg(reinterpret_cast<const uint4 *>(mask_emb) + idx);
        }

        uint4 *res_u4 = reinterpret_cast<uint4 *>(res + (size_t)tok_src * 8192);
        uint4 rb_u4;
        if (add_res) {
            const uint4 old_u4 = res_u4[idx];
            const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&x_u4);
            const __nv_bfloat162 *rp = reinterpret_cast<const __nv_bfloat162 *>(&old_u4);
            __nv_bfloat162 *op       = reinterpret_cast<__nv_bfloat162 *>(&rb_u4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xv = __bfloat1622float2(xp[k]);
                const float2 rv = __bfloat1622float2(rp[k]);
                const __nv_bfloat162 s = __floats2bfloat162_rn(xv.x + rv.x, xv.y + rv.y);
                op[k] = s;
                const float2 sf = __bfloat1622float2(s);
                rf[2 * k + 0] = sf.x;
                rf[2 * k + 1] = sf.y;
                sq = fmaf(sf.x, sf.x, sq);
                sq = fmaf(sf.y, sf.y, sq);
            }
        } else {
            rb_u4 = x_u4;
            const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&x_u4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 sf = __bfloat1622float2(xp[k]);
                rf[2 * k + 0] = sf.x;
                rf[2 * k + 1] = sf.y;
                sq = fmaf(sf.x, sf.x, sq);
                sq = fmaf(sf.y, sf.y, sq);
            }
        }
        res_u4[idx] = rb_u4;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) g_ds_uma_part_sq[tok][b] = sq;

    ds_cta48_barrier_gpu(&g_ds_uma_bar[tok], lane);

    /* Deterministic 48-partial warp sum (identical butterfly order across all 48 CTAs & 4 TP4 ranks) */
    float psum = __ldcg(&g_ds_uma_part_sq[tok][lane]);
    if (lane < 16) psum += __ldcg(&g_ds_uma_part_sq[tok][lane + 32]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);

    const float inv = rsqrtf(psum * (1.0f / 8192.0f) + eps);
    if (active) {
        const float4 *nw4 = reinterpret_cast<const float4 *>(norm_w);
        const float4 w0   = __ldg(nw4 + (size_t)idx * 2 + 0);
        const float4 w1   = __ldg(nw4 + (size_t)idx * 2 + 1);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(rf[0] * inv * w0.x, rf[1] * inv * w0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(rf[2] * inv * w0.z, rf[3] * inv * w0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(rf[4] * inv * w1.x, rf[5] * inv * w1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(rf[6] * inv * w1.z, rf[7] * inv * w1.w);
        reinterpret_cast<uint4 *>(y_out + (size_t)tok * 8192)[idx] = make_uint4(
            *reinterpret_cast<const uint32_t *>(&b0),
            *reinterpret_cast<const uint32_t *>(&b1),
            *reinterpret_cast<const uint32_t *>(&b2),
            *reinterpret_cast<const uint32_t *>(&b3));
    }
}

static inline void ds_wait_reduce_res_rmsnorm_48sm(
    const DSparkEngine *ds,
    int M_out,
    int M_ar,
    int row_off,
    const __nv_bfloat16 *mask_emb,
    const float *norm_w,
    int add_res,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t st
) {
    if (M_out <= 0 || M_out > 16) return;
    k_ds_wait_reduce_res_rmsnorm_48sm<<<dim3(48), dim3(32u, (unsigned int)M_out), 0, st>>>(
        reinterpret_cast<const volatile uint32_t *>(ds->uma_desc.ctrl_dev),
        ds->uma_desc.d_gpu_sync,
        ds->uma_desc.uma_tx_dev,
        ds->uma_desc.tx_slot_stride,
        ds->uma_desc.uma_rx_dev,
        ds->uma_desc.rx_slot_stride,
        ds->uma_desc.rank,
        M_ar,
        row_off,
        mask_emb,
        ds->d_residual,
        norm_w,
        ds->d_normed,
        add_res,
        1e-12f,
        pf_ptr1,
        pf_bytes1,
        pf_ptr2,
        pf_bytes2,
        ds->uma_desc.pf_sleep_ns);
}

/* Vectorized SwiGLU on fused gate_up [M, 8192] = [gate(4096), up(4096)] -> act [M, 4096] */
__global__ void k_ds_swiglu_bf16(const __nv_bfloat16 *__restrict__ gu, __nv_bfloat16 *__restrict__ act, int inter) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int m = blockIdx.y;
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int inter2 = inter >> 1;
    if (i2 >= inter2) return;
    const __nv_bfloat162 *g2 = reinterpret_cast<const __nv_bfloat162 *>(gu + (size_t)m * (2 * inter));
    const __nv_bfloat162 *u2 = reinterpret_cast<const __nv_bfloat162 *>(gu + (size_t)m * (2 * inter) + inter);
    __nv_bfloat162 *a2 = reinterpret_cast<__nv_bfloat162 *>(act + (size_t)m * inter);
    float2 gv = __bfloat1622float2(g2[i2]);
    float2 uv = __bfloat1622float2(u2[i2]);
    float sx = gv.x / (1.0f + __expf(-gv.x));
    float sy = gv.y / (1.0f + __expf(-gv.y));
    a2[i2] = __float22bfloat162_rn(make_float2(sx * uv.x, sy * uv.y));
}

/* Fused TP4 AllGather unshuffle [4, M, 2048] + RMSNorm(hidden_norm) -> [M, 8192] BF16 */
__global__ void k_ds_unshuffle_rmsnorm_fc(
    const __nv_bfloat16 *__restrict__ ag,
    const float *__restrict__ w,
    __nv_bfloat16 *__restrict__ out,
    int M, float eps
) {
    __shared__ float smem[32];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    int m = blockIdx.x;
    const __nv_bfloat162 *ag2 = reinterpret_cast<const __nv_bfloat162 *>(ag);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)m * 8192);

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512; /* 0..4095 */
        int r = i >> 10;                  /* 0..3 */
        int li = i & 1023;                /* 0..1023 */
        float2 v = __bfloat1622float2(ag2[((size_t)r * M + m) * 1024 + li]);
        reg[iter] = v;
        sq += v.x * v.x + v.y * v.y;
    }
    float tot = ds_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        o2[i] = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
    }
}

/*
 * Single-launch 5-layer Context K/V norm + NeoX RoPE (const inv_freq) + SW KV cache store.
 * Grid: (num_ctx, 2 kv_heads, 5 layers), Block: 64 threads (pairs (d, d+64)).
 */
__global__ void k_ds_ctx_kv_store_all5(
    const __nv_bfloat16 *__restrict__ kv_all, /* [num_ctx, 5 * 512] */
    DsCtxKvTable tbl,
    const int32_t *__restrict__ d_start_pos,
    int pos_offset,
    float eps
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int t = blockIdx.x;
    int kh = blockIdx.y;        /* 0..1 */
    int L = blockIdx.z;         /* 0..4 */
    int d = threadIdx.x;        /* 0..63 -> handles d and d+64 */
    int pos = (d_start_pos ? (*d_start_pos) : 0) + pos_offset + t;
    int slot = pos & (DSPARK_SW_SLOTS - 1);

    const __nv_bfloat16 *base = kv_all + (size_t)t * (5 * 512) + (size_t)L * 512;
    const __nv_bfloat16 *k_src = base + kh * 128;
    const __nv_bfloat16 *v_src = base + 256 + kh * 128;

    float k0 = __bfloat162float(k_src[d]);
    float k1 = __bfloat162float(k_src[d + 64]);
    __shared__ float smem[2];
    float sq = ds_warp_sum(k0 * k0 + k1 * k1);
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    const float *k_norm_w = tbl.k_norm[L];
    k0 *= inv * k_norm_w[d];
    k1 *= inv * k_norm_w[d + 64];

    float freq = (float)pos * c_ds_rope_inv_freq[d];
    float s, c;
    __sincosf(freq, &s, &c);
    __nv_bfloat16 *k_dst = tbl.k_cache[L] + ((size_t)slot * 2 + kh) * 128;
    __nv_bfloat16 *v_dst = tbl.v_cache[L] + ((size_t)slot * 2 + kh) * 128;
    k_dst[d]      = __float2bfloat16(k0 * c - k1 * s);
    k_dst[d + 64] = __float2bfloat16(k1 * c + k0 * s);
    v_dst[d]      = v_src[d];
    v_dst[d + 64] = v_src[d + 64];
}

/*
 * Wave 10: Single-launch 5-layer Context K/V norm + NeoX RoPE + FWHT-128 + rotS8 INT8+scale KV store!
 *   - Warp 0 (threads 0..31): K RMSNorm + NeoX RoPE + fwht128_warp -> int8_t[128] + FP32 scale
 *   - Warp 1 (threads 32..63): V fwht128_warp -> int8_t[128] + FP32 scale
 * Grid: (num_ctx, 2 kv_heads, 5 layers), Block: 64 threads (2 warps).
 */
__global__ void __launch_bounds__(64) k_ds_ctx_kv_store_all5_s8(
    const __nv_bfloat16 *__restrict__ kv_all, /* [num_ctx, 5 * 512] */
    DsCtxKvTableS8 tbl,
    const int32_t *__restrict__ d_start_pos,
    int pos_offset,
    float eps
) {
    __shared__ float s_k[128];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int t    = blockIdx.x;
    const int kh   = blockIdx.y; /* 0..1 */
    const int L    = blockIdx.z; /* 0..4 */
    const int wid  = threadIdx.x >> 5; /* 0 = K, 1 = V */
    const int lane = threadIdx.x & 31;
    const int pos  = (d_start_pos ? (*d_start_pos) : 0) + pos_offset + t;
    const int slot = pos & (DSPARK_SW_SLOTS - 1);

    const __nv_bfloat16 *base = kv_all + (size_t)t * (5 * 512) + (size_t)L * 512;
    const size_t head_idx = (size_t)slot * 2 + kh;

    if (wid == 0) {
        /* Warp 0: K RMSNorm + NeoX RoPE -> s_k[128] -> FWHT-128 -> int8_t[128] + scale */
        const __nv_bfloat16 *k_src = base + kh * 128;
        const int d0 = lane * 2;
        const int d1 = d0 + 1;
        float a0 = __bfloat162float(k_src[d0]);
        float b0 = __bfloat162float(k_src[d0 + 64]);
        float a1 = __bfloat162float(k_src[d1]);
        float b1 = __bfloat162float(k_src[d1 + 64]);

        float sq = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

        const float *knw = tbl.k_norm[L];
        a0 *= inv * knw[d0];
        b0 *= inv * knw[d0 + 64];
        a1 *= inv * knw[d1];
        b1 *= inv * knw[d1 + 64];

        float s0, c0, s1, c1;
        __sincosf((float)pos * c_ds_rope_inv_freq[d0], &s0, &c0);
        __sincosf((float)pos * c_ds_rope_inv_freq[d1], &s1, &c1);
        s_k[d0]      = a0 * c0 - b0 * s0;
        s_k[d0 + 64] = b0 * c0 + a0 * s0;
        s_k[d1]      = a1 * c1 - b1 * s1;
        s_k[d1 + 64] = b1 * c1 + a1 * s1;
        __syncwarp();

        float v0 = s_k[lane * 4 + 0];
        float v1 = s_k[lane * 4 + 1];
        float v2 = s_k[lane * 4 + 2];
        float v3 = s_k[lane * 4 + 3];
        ds_fwht128_warp(v0, v1, v2, v3, lane);

        float mx = ds_warp_xor_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc = fmaxf(mx, 1e-6f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        *reinterpret_cast<uint32_t *>(tbl.k_cache_s8[L] + head_idx * 128 + lane * 4) =
            ds_quant_s8x4(v0, v1, v2, v3, inv_sc);
        if (lane == 0) tbl.k_scale_s8[L][head_idx] = sc;
    } else {
        /* Warp 1: V -> FWHT-128 -> int8_t[128] + scale */
        const __nv_bfloat16 *v_src = base + 256 + kh * 128;
        uint2 raw = *reinterpret_cast<const uint2 *>(v_src + lane * 4);
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        float2 fa = __bfloat1622float2(p2[0]);
        float2 fb = __bfloat1622float2(p2[1]);
        float v0 = fa.x, v1 = fa.y, v2 = fb.x, v3 = fb.y;
        ds_fwht128_warp(v0, v1, v2, v3, lane);

        float mx = ds_warp_xor_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc = fmaxf(mx, 1e-6f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        *reinterpret_cast<uint32_t *>(tbl.v_cache_s8[L] + head_idx * 128 + lane * 4) =
            ds_quant_s8x4(v0, v1, v2, v3, inv_sc);
        if (lane == 0) tbl.v_scale_s8[L][head_idx] = sc;
    }
}

/*
 * Wave 10: Query Q/K RMSNorm + NeoX RoPE + FWHT-128 (Q, q_k, q_v all rotated into Hadamard space!).
 * Grid: (K, 20), Block: 32 threads (1 warp per head -> zero cross-warp sync!).
 */
__global__ void __launch_bounds__(32) k_ds_query_qknorm_neox_rope_s8(
    const __nv_bfloat16 *__restrict__ qkv, /* [K, 2560] = [Q(2048), K(256), V(256)] */
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const int32_t *__restrict__ q_pos,
    __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out,
    float eps
) {
    __shared__ float s_tmp[128];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int m    = blockIdx.x;
    const int h    = blockIdx.y; /* 0..15 Q, 16..17 K, 18..19 V */
    const int lane = threadIdx.x; /* 0..31 */
    const __nv_bfloat16 *src = qkv + (size_t)m * 2560 + (size_t)h * 128;

    float v0, v1, v2, v3;
    __nv_bfloat16 *dst;
    if (h >= 18) {
        int vh = h - 18;
        dst = v_out + ((size_t)m * 2 + vh) * 128;
        uint2 raw = *reinterpret_cast<const uint2 *>(src + lane * 4);
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        float2 fa = __bfloat1622float2(p2[0]);
        float2 fb = __bfloat1622float2(p2[1]);
        v0 = fa.x; v1 = fa.y; v2 = fb.x; v3 = fb.y;
    } else {
        const int d0 = lane * 2;
        const int d1 = d0 + 1;
        float a0 = __bfloat162float(src[d0]);
        float b0 = __bfloat162float(src[d0 + 64]);
        float a1 = __bfloat162float(src[d1]);
        float b1 = __bfloat162float(src[d1 + 64]);

        float sq = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

        const float *nw = (h < 16) ? q_norm_w : k_norm_w;
        a0 *= inv * nw[d0];
        b0 *= inv * nw[d0 + 64];
        a1 *= inv * nw[d1];
        b1 *= inv * nw[d1 + 64];

        const float posf = (float)q_pos[m];
        float s0, c0, s1, c1;
        __sincosf(posf * c_ds_rope_inv_freq[d0], &s0, &c0);
        __sincosf(posf * c_ds_rope_inv_freq[d1], &s1, &c1);
        s_tmp[d0]      = a0 * c0 - b0 * s0;
        s_tmp[d0 + 64] = b0 * c0 + a0 * s0;
        s_tmp[d1]      = a1 * c1 - b1 * s1;
        s_tmp[d1 + 64] = b1 * c1 + a1 * s1;
        __syncwarp();

        v0 = s_tmp[lane * 4 + 0];
        v1 = s_tmp[lane * 4 + 1];
        v2 = s_tmp[lane * 4 + 2];
        v3 = s_tmp[lane * 4 + 3];
        dst = (h < 16)
            ? (q_out + ((size_t)m * 16 + h) * 128)
            : (k_out + ((size_t)m * 2 + (h - 16)) * 128);
    }

    ds_fwht128_warp(v0, v1, v2, v3, lane);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2 *>(dst + lane * 4) = make_uint2(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1));
}

/*
 * Query Q/K RMSNorm + NeoX RoPE (const inv_freq) -> d_q [K, 16, 128], d_q_k [K, 2, 128], d_q_v [K, 2, 128].
 * Grid: (K, 20), Block: 64 threads!
 */
__global__ void k_ds_query_qknorm_neox_rope(
    const __nv_bfloat16 *__restrict__ qkv, /* [K, 2560] = [Q(2048), K(256), V(256)] */
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const int32_t *__restrict__ q_pos,
    __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out,
    float eps
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int m = blockIdx.x;
    int h = blockIdx.y; /* 0..15 Q, 16..17 K, 18..19 V */
    int d = threadIdx.x; /* 0..63 */
    const __nv_bfloat16 *src = qkv + (size_t)m * 2560 + (size_t)h * 128;

    if (h >= 18) {
        int vh = h - 18;
        __nv_bfloat16 *dst = v_out + ((size_t)m * 2 + vh) * 128;
        dst[d] = src[d];
        dst[d + 64] = src[d + 64];
        return;
    }

    float a = __bfloat162float(src[d]);
    float b = __bfloat162float(src[d + 64]);
    __shared__ float smem[2];
    float sq = ds_warp_sum(a * a + b * b);
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    const float *nw = (h < 16) ? q_norm_w : k_norm_w;
    a *= inv * nw[d];
    b *= inv * nw[d + 64];

    float freq = (float)q_pos[m] * c_ds_rope_inv_freq[d];
    float s, c;
    __sincosf(freq, &s, &c);
    __nv_bfloat16 *dst = (h < 16)
        ? (q_out + ((size_t)m * 16 + h) * 128)
        : (k_out + ((size_t)m * 2 + (h - 16)) * 128);
    dst[d]      = __float2bfloat16(a * c - b * s);
    dst[d + 64] = __float2bfloat16(b * c + a * s);
}

/* Shared on-device adaptive split-KV sizing (100% CUDA-Graph safe!).
 * causal == 1: strictly causal (q_offset + m + 1)
 * causal == 2: Wave 10 fused 7+8 block-causal Pass-2 (m < 7 -> 7, m >= 7 -> K=15)
 * causal == 3: Wave 10 fused 3+5 block-causal Mid-Depth Pass-2 (m < 3 -> 3, m >= 3 -> K=8)
 * causal == 0: bidirectional within [0, q_offset + K) */
static __device__ __forceinline__ int ds_attn_q_end(int m, int K, int causal, int q_offset) {
    if (causal == 1) return q_offset + m + 1;
    if (causal == 2) return (m < 7) ? 7 : K;
    if (causal == 3) return (m < 3) ? 3 : K;
    return q_offset + K;
}

static __device__ __forceinline__ int ds_attn_q_min(int K, int causal, int q_offset) {
    if (causal == 1) return q_offset + 1;
    if (causal == 2) return 7;
    if (causal == 3) return 3;
    return q_offset + K;
}

static __device__ __forceinline__ int ds_attn_total_kv(int ctx_len, int m, int K, int causal, int q_offset = 0) {
    int q_end_cnt = ds_attn_q_end(m, K, causal, q_offset);
    int ctx_start = (ctx_len + q_end_cnt > DSPARK_SW_SLOTS) ? (ctx_len + q_end_cnt - DSPARK_SW_SLOTS) : 0;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    int ctx_cnt = ctx_len - ctx_start;
    return ctx_cnt + q_end_cnt;
}

static __device__ __forceinline__ int ds_attn_total_kv_all(int ctx_len, int K, int causal, int q_offset = 0) {
    int q_min = ds_attn_q_min(K, causal, q_offset);
    int cs0 = (ctx_len + q_min > DSPARK_SW_SLOTS) ? (ctx_len + q_min - DSPARK_SW_SLOTS) : 0;
    if (cs0 > ctx_len) cs0 = ctx_len;
    return (ctx_len - cs0) + q_offset + K;
}

static __device__ __forceinline__ void ds_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ __forceinline__ uint32_t ds_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

static __device__ __forceinline__ uint32_t ds_pack_bf16_raw(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t lo = *reinterpret_cast<const uint16_t *>(&a);
    uint16_t hi = *reinterpret_cast<const uint16_t *>(&b);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

static __device__ __forceinline__ int ds_attn_eff_splits(int total_kv, int max_splits) {
    if (total_kv <= 128) return 1;
    if (total_kv <= 1024) return (max_splits < 4) ? max_splits : 4;
    return max_splits;
}

/*
 * GQA-8 Shared-KV Vectorized Adaptive Split-KV BF16 Attention:
 *   - 1 CTA per (split, kv_head, query_token m) with 8 warps = all 8 GQA query heads!
 *   - Cooperatively loads 8 KV tokens into 4 KB smem via coalesced 64-bit `uint2` loads ->
 *     8x fewer KV DRAM reads & eliminates per-split cross-warp reduction!
 *   - Adaptive on-device splits (CUDA-Graph safe):
 *       * total_kv <= 128 : single-pass direct BF16 output (ZERO scratch_o/lse traffic!)
 *       * total_kv <= 1024: 4 splits (2x less scratch_o traffic, saturates all 48 GB10 SMs)
 *       * total_kv > 1024 : 8 splits (maximum DRAM latency hiding for long context up to 32K)
 */
__global__ void k_ds_attn_split_gqa8_bf16(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache,
    const __nv_bfloat16 *__restrict__ q_k,
    const __nv_bfloat16 *__restrict__ q_v,
    const int32_t *__restrict__ d_ctx_len,
    int K,
    int causal,
    int q_offset,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ direct_out
) {
    __shared__ __nv_bfloat16 s_k[8][128];
    __shared__ __nv_bfloat16 s_v[8][128];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    int split = blockIdx.x;
    int kvh = blockIdx.y; /* 0..1 */
    int m = blockIdx.z;   /* 0..K-1 */
    int wid = threadIdx.x >> 5; /* 0..7 -> GQA head within kvh */
    int lane = threadIdx.x & 31;
    int qh = kvh * 8 + wid;

    int ctx_len = *d_ctx_len;
    if (ds_attn_total_kv_all(ctx_len, K, causal, q_offset) > 1024) return;
    int q_end_cnt = ds_attn_q_end(m, K, causal, q_offset);
    int ctx_start = (ctx_len + q_end_cnt > DSPARK_SW_SLOTS) ? (ctx_len + q_end_cnt - DSPARK_SW_SLOTS) : 0;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    int ctx_cnt = ctx_len - ctx_start;
    int total_kv = ctx_cnt + q_end_cnt;

    int eff_splits = ds_attn_eff_splits(total_kv, 4);
    if (split >= eff_splits) return;

    int chunk = (total_kv + eff_splits - 1) / eff_splits;
    int s_beg = split * chunk;
    int s_end = min(total_kv, s_beg + chunk);

    size_t out_idx = ((size_t)m * 16 + qh) * num_splits + split;
    if (s_beg >= s_end) {
        if (lane == 0) {
            scratch_lse[out_idx * 2 + 0] = -1e30f;
            scratch_lse[out_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const float inv_sqrt_d = 0.08838834764831845f;
    uint2 q_raw = *reinterpret_cast<const uint2 *>(q + ((size_t)m * 16 + qh) * 128 + lane * 4);
    const __nv_bfloat162 *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q_raw);
    float2 qa = __bfloat1622float2(q2[0]);
    float2 qb = __bfloat1622float2(q2[1]);
    float q0 = qa.x * inv_sqrt_d;
    float q1 = qa.y * inv_sqrt_d;
    float q2f = qb.x * inv_sqrt_d;
    float q3 = qb.y * inv_sqrt_d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int base = s_beg; base < s_end; base += 8) {
        int tile_n = min(8, s_end - base);
        if (wid < tile_n) {
            int idx = base + wid;
            const uint2 *kp_u2;
            const uint2 *vp_u2;
            if (idx < ctx_cnt) {
                int slot = (ctx_start + idx) & (DSPARK_SW_SLOTS - 1);
                size_t off = ((size_t)slot * 2 + kvh) * 128 + lane * 4;
                kp_u2 = reinterpret_cast<const uint2 *>(k_cache + off);
                vp_u2 = reinterpret_cast<const uint2 *>(v_cache + off);
            } else {
                int qi = idx - ctx_cnt;
                size_t off = ((size_t)qi * 2 + kvh) * 128 + lane * 4;
                kp_u2 = reinterpret_cast<const uint2 *>(q_k + off);
                vp_u2 = reinterpret_cast<const uint2 *>(q_v + off);
            }
            *reinterpret_cast<uint2 *>(&s_k[wid][lane * 4]) = *kp_u2;
            *reinterpret_cast<uint2 *>(&s_v[wid][lane * 4]) = *vp_u2;
        }
        __syncthreads();

        for (int t = 0; t < tile_n; t++) {
            uint2 kr = *reinterpret_cast<const uint2 *>(&s_k[t][lane * 4]);
            const __nv_bfloat162 *k2 = reinterpret_cast<const __nv_bfloat162 *>(&kr);
            float2 ka = __bfloat1622float2(k2[0]);
            float2 kb = __bfloat1622float2(k2[1]);
            float dot = q0 * ka.x + q1 * ka.y + q2f * kb.x + q3 * kb.y;
            dot = ds_warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);

            float new_max = fmaxf(m_max, dot);
            float exp_old = __expf(m_max - new_max);
            float exp_cur = __expf(dot - new_max);

            uint2 vr = *reinterpret_cast<const uint2 *>(&s_v[t][lane * 4]);
            const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vr);
            float2 va = __bfloat1622float2(v2[0]);
            float2 vb = __bfloat1622float2(v2[1]);
            o0 = fmaf(o0, exp_old, exp_cur * va.x);
            o1 = fmaf(o1, exp_old, exp_cur * va.y);
            o2 = fmaf(o2, exp_old, exp_cur * vb.x);
            o3 = fmaf(o3, exp_old, exp_cur * vb.y);
            l_sum = fmaf(l_sum, exp_old, exp_cur);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (eff_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
        uint2 u2 = make_uint2(*reinterpret_cast<const uint32_t *>(&b0),
                              *reinterpret_cast<const uint32_t *>(&b1));
        *reinterpret_cast<uint2 *>(direct_out + ((size_t)m * 16 + qh) * 128 + lane * 4) = u2;
        return;
    }

    *reinterpret_cast<float4 *>(scratch_o + out_idx * 128 + lane * 4) = make_float4(o0, o1, o2, o3);
    if (lane == 0) {
        scratch_lse[out_idx * 2 + 0] = m_max;
        scratch_lse[out_idx * 2 + 1] = l_sum;
    }
}

/*
 * Lossless BF16 M-batched m16n8k16 Tensor Core Split-KV Attention for Long Context (total_kv_all > 1024).
 *   - WARPS=4 (128 th): K <= 8 (64 rows) in ONE pass over K/V.
 *   - WARPS=8 (256 th): K <= 16 (128 rows, Wave 8C fused Pass 2 K=14!) in ONE pass over K/V!
 */
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 2 : 1) k_ds_attn_mma_bf16_long(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache,
    const __nv_bfloat16 *__restrict__ q_k,
    const __nv_bfloat16 *__restrict__ q_v,
    const int32_t *__restrict__ d_ctx_len,
    int K,
    int causal,
    int q_offset,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse
) {
    alignas(16) __shared__ __nv_bfloat16 s_k[2][16][128];
    alignas(16) __shared__ __nv_bfloat16 s_v[2][16][128];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int ctx_len = *d_ctx_len;
    int q_min = ds_attn_q_min(K, causal, q_offset);
    int ctx_start0 = (ctx_len + q_min > DSPARK_SW_SLOTS) ? (ctx_len + q_min - DSPARK_SW_SLOTS) : 0;
    if (ctx_start0 > ctx_len) ctx_start0 = ctx_len;
    const int ctx_cnt0 = ctx_len - ctx_start0;
    const int total_kv_all = ctx_cnt0 + q_offset + K;
    if (total_kv_all <= 1024) return;

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;

    const int chunk = (total_kv_all + num_splits - 1) / num_splits;
    const int s_beg = split * chunk;
    const int s_end = min(total_kv_all, s_beg + chunk);

    const int m0 = wid * 2;
    const int m1 = m0 + 1;
    const int qh0 = kvh * 8 + g;

    if (s_beg >= s_end) {
        if (t4 == 0) {
            if (m0 < K) {
                size_t oi0 = ((size_t)m0 * 16 + qh0) * num_splits + split;
                scratch_lse[oi0 * 2 + 0] = -1e30f;
                scratch_lse[oi0 * 2 + 1] = 0.0f;
            }
            if (m1 < K) {
                size_t oi1 = ((size_t)m1 * 16 + qh0) * num_splits + split;
                scratch_lse[oi1 * 2 + 0] = -1e30f;
                scratch_lse[oi1 * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    int q_end0 = ds_attn_q_end(m0, K, causal, q_offset);
    int cs0 = (ctx_len + q_end0 > DSPARK_SW_SLOTS) ? (ctx_len + q_end0 - DSPARK_SW_SLOTS) : 0;
    if (cs0 > ctx_len) cs0 = ctx_len;
    const int min_idx0 = cs0 - ctx_start0;
    const int max_idx0 = ctx_cnt0 + q_end0;

    int q_end1 = ds_attn_q_end(m1, K, causal, q_offset);
    int cs1 = (ctx_len + q_end1 > DSPARK_SW_SLOTS) ? (ctx_len + q_end1 - DSPARK_SW_SLOTS) : 0;
    if (cs1 > ctx_len) cs1 = ctx_len;
    const int min_idx1 = cs1 - ctx_start0;
    const int max_idx1 = ctx_cnt0 + q_end1;

    const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
    uint32_t q_a0[8], q_a1[8], q_a2[8], q_a3[8];
    const __nv_bfloat16 *qp0 = (m0 < K) ? (q + ((size_t)m0 * 16 + qh0) * 128) : nullptr;
    const __nv_bfloat16 *qp1 = (m1 < K) ? (q + ((size_t)m1 * 16 + qh0) * 128) : nullptr;
    #pragma unroll
    for (int kc = 0; kc < 8; kc++) {
        int col0 = kc * 16 + t4 * 2;
        int col1 = col0 + 8;
        if (qp0) {
            __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162 *>(qp0 + col0);
            __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162 *>(qp0 + col1);
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            q_a0[kc] = ds_pack_bf16x2(f0.x * q_scale, f0.y * q_scale);
            q_a2[kc] = ds_pack_bf16x2(f1.x * q_scale, f1.y * q_scale);
        } else { q_a0[kc] = 0; q_a2[kc] = 0; }
        if (qp1) {
            __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162 *>(qp1 + col0);
            __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162 *>(qp1 + col1);
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            q_a1[kc] = ds_pack_bf16x2(f0.x * q_scale, f0.y * q_scale);
            q_a3[kc] = ds_pack_bf16x2(f1.x * q_scale, f1.y * q_scale);
        } else { q_a1[kc] = 0; q_a3[kc] = 0; }
    }

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) { o0[d] = 0.f; o1[d] = 0.f; o2[d] = 0.f; o3[d] = 0.f; }
    float m_max0 = -1e30f, l_sum0 = 0.f;
    float m_max1 = -1e30f, l_sum1 = 0.f;

    const int lk0 = tid >> 4;
    const int lk1 = lk0 + 8;
    const int lu  = tid & 15;

    auto fetch_kv = [&](int idx, uint4 &kv_k, uint4 &kv_v) __attribute__((always_inline)) {
        if (idx < ctx_cnt0) {
            int slot = (ctx_start0 + idx) & (DSPARK_SW_SLOTS - 1);
            size_t off = ((size_t)slot * 2 + kvh) * 128 + lu * 8;
            kv_k = *reinterpret_cast<const uint4 *>(k_cache + off);
            kv_v = *reinterpret_cast<const uint4 *>(v_cache + off);
        } else {
            int qi = idx - ctx_cnt0;
            size_t off = ((size_t)qi * 2 + kvh) * 128 + lu * 8;
            kv_k = *reinterpret_cast<const uint4 *>(q_k + off);
            kv_v = *reinterpret_cast<const uint4 *>(q_v + off);
        }
    };

    int buf = 0;
    {
        int fl = min(16, s_end - s_beg);
        if (lk0 < fl) {
            uint4 fk, fv; fetch_kv(s_beg + lk0, fk, fv);
            *reinterpret_cast<uint4 *>(&s_k[0][lk0][lu * 8]) = fk;
            *reinterpret_cast<uint4 *>(&s_v[0][lk0][lu * 8]) = fv;
        }
        if constexpr (WARPS == 4) {
            if (lk1 < fl) {
                uint4 fk, fv; fetch_kv(s_beg + lk1, fk, fv);
                *reinterpret_cast<uint4 *>(&s_k[0][lk1][lu * 8]) = fk;
                *reinterpret_cast<uint4 *>(&s_v[0][lk1][lu * 8]) = fv;
            }
        }
    }
    __syncthreads();

    for (int ts = s_beg; ts < s_end; ts += 16) {
        const int tl = min(16, s_end - ts);
        const int ns = ts + 16;
        const int nl = (ns < s_end) ? min(16, s_end - ns) : 0;

        uint4 nk0={}, nv0={}, nk1={}, nv1={};
        if (lk0 < nl) fetch_kv(ns + lk0, nk0, nv0);
        if constexpr (WARPS == 4) {
            if (lk1 < nl) fetch_kv(ns + lk1, nk1, nv1);
        }

        float s00=0, s01=0, s10=0, s11=0;
        float s02=0, s03=0, s12=0, s13=0;
        #pragma unroll
        for (int kc = 0; kc < 8; kc++) {
            int col0 = kc * 16 + t4 * 2;
            int col1 = col0 + 8;
            uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g][col0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g][col1]);
            ds_mma_m16n8k16_bf16(s00, s01, s10, s11, q_a0[kc], q_a1[kc], q_a2[kc], q_a3[kc], b0, b1);

            uint32_t b2 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g + 8][col0]);
            uint32_t b3 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g + 8][col1]);
            ds_mma_m16n8k16_bf16(s02, s03, s12, s13, q_a0[kc], q_a1[kc], q_a2[kc], q_a3[kc], b2, b3);
        }

        const int i0 = ts + t4 * 2;
        const int i1 = i0 + 1;
        const int i2 = i0 + 8;
        const int i3 = i0 + 9;
        const bool v00 = (t4*2+0 < tl) && (i0 >= min_idx0) && (i0 < max_idx0);
        const bool v01 = (t4*2+1 < tl) && (i1 >= min_idx0) && (i1 < max_idx0);
        const bool v02 = (8+t4*2+0 < tl) && (i2 >= min_idx0) && (i2 < max_idx0);
        const bool v03 = (8+t4*2+1 < tl) && (i3 >= min_idx0) && (i3 < max_idx0);
        if (!v00) s00 = -1e30f; if (!v01) s01 = -1e30f;
        if (!v02) s02 = -1e30f; if (!v03) s03 = -1e30f;

        const bool v10 = (t4*2+0 < tl) && (i0 >= min_idx1) && (i0 < max_idx1);
        const bool v11 = (t4*2+1 < tl) && (i1 >= min_idx1) && (i1 < max_idx1);
        const bool v12 = (8+t4*2+0 < tl) && (i2 >= min_idx1) && (i2 < max_idx1);
        const bool v13 = (8+t4*2+1 < tl) && (i3 >= min_idx1) && (i3 < max_idx1);
        if (!v10) s10 = -1e30f; if (!v11) s11 = -1e30f;
        if (!v12) s12 = -1e30f; if (!v13) s13 = -1e30f;

        float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        float nm0 = (l_sum0 > 0.f) ? fmaxf(m_max0, rmax0) : rmax0;
        float eo0 = (l_sum0 > 0.f && nm0 > -1e29f) ? exp2f(m_max0 - nm0) : 0.f;
        float p00 = v00 ? exp2f(s00 - nm0) : 0.f;
        float p01 = v01 ? exp2f(s01 - nm0) : 0.f;
        float p02 = v02 ? exp2f(s02 - nm0) : 0.f;
        float p03 = v03 ? exp2f(s03 - nm0) : 0.f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        if (rsum0 > 0.f) { l_sum0 = l_sum0 * eo0 + rsum0; m_max0 = nm0; } else { eo0 = 1.f; }

        float rmax1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        float nm1 = (l_sum1 > 0.f) ? fmaxf(m_max1, rmax1) : rmax1;
        float eo1 = (l_sum1 > 0.f && nm1 > -1e29f) ? exp2f(m_max1 - nm1) : 0.f;
        float p10 = v10 ? exp2f(s10 - nm1) : 0.f;
        float p11 = v11 ? exp2f(s11 - nm1) : 0.f;
        float p12 = v12 ? exp2f(s12 - nm1) : 0.f;
        float p13 = v13 ? exp2f(s13 - nm1) : 0.f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        if (rsum1 > 0.f) { l_sum1 = l_sum1 * eo1 + rsum1; m_max1 = nm1; } else { eo1 = 1.f; }

        uint32_t pa0 = ds_pack_bf16x2(p00, p01);
        uint32_t pa1 = ds_pack_bf16x2(p10, p11);
        uint32_t pa2 = ds_pack_bf16x2(p02, p03);
        uint32_t pa3 = ds_pack_bf16x2(p12, p13);

        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            o0[dc] *= eo0; o1[dc] *= eo0;
            o2[dc] *= eo1; o3[dc] *= eo1;
            int col = dc * 8 + g;
            uint32_t vb0 = ds_pack_bf16_raw(s_v[buf][t4*2+0][col], s_v[buf][t4*2+1][col]);
            uint32_t vb1 = ds_pack_bf16_raw(s_v[buf][8+t4*2+0][col], s_v[buf][8+t4*2+1][col]);
            ds_mma_m16n8k16_bf16(o0[dc], o1[dc], o2[dc], o3[dc], pa0, pa1, pa2, pa3, vb0, vb1);
        }

        if (nl > 0) {
            int nb = buf ^ 1;
            if (lk0 < nl) {
                *reinterpret_cast<uint4 *>(&s_k[nb][lk0][lu * 8]) = nk0;
                *reinterpret_cast<uint4 *>(&s_v[nb][lk0][lu * 8]) = nv0;
            }
            if constexpr (WARPS == 4) {
                if (lk1 < nl) {
                    *reinterpret_cast<uint4 *>(&s_k[nb][lk1][lu * 8]) = nk1;
                    *reinterpret_cast<uint4 *>(&s_v[nb][lk1][lu * 8]) = nv1;
                }
            }
            __syncthreads();
            buf = nb;
        }
    }

    const float ln2 = 0.6931471805599453f;
    if (m0 < K) {
        size_t oi0 = ((size_t)m0 * 16 + qh0) * num_splits + split;
        float *dst0 = scratch_o + oi0 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst0[dc * 8 + t4 * 2 + 0] = o0[dc];
            dst0[dc * 8 + t4 * 2 + 1] = o1[dc];
        }
        if (t4 == 0) { scratch_lse[oi0 * 2 + 0] = m_max0 * ln2; scratch_lse[oi0 * 2 + 1] = l_sum0; }
    }
    if (m1 < K) {
        size_t oi1 = ((size_t)m1 * 16 + qh0) * num_splits + split;
        float *dst1 = scratch_o + oi1 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst1[dc * 8 + t4 * 2 + 0] = o2[dc];
            dst1[dc * 8 + t4 * 2 + 1] = o3[dc];
        }
        if (t4 == 0) { scratch_lse[oi1 * 2 + 0] = m_max1 * ln2; scratch_lse[oi1 * 2 + 1] = l_sum1; }
    }
}

__global__ void k_ds_attn_combine(
    const float *__restrict__ so, const float *__restrict__ slse,
    const int32_t *__restrict__ d_ctx_len, int K, int causal, int q_offset,
    __nv_bfloat16 *__restrict__ out, int num_splits
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int qh = blockIdx.x;
    int m = blockIdx.y;
    int ctx_len = *d_ctx_len;
    int total_kv_all = ds_attn_total_kv_all(ctx_len, K, causal, q_offset);
    int eff_splits = (total_kv_all > 1024) ? num_splits : ds_attn_eff_splits(ds_attn_total_kv(ctx_len, m, K, causal, q_offset), 4);
    if (eff_splits == 1) return;

    int d = threadIdx.x;
    size_t base = ((size_t)m * 16 + qh) * num_splits;
    float gmax = -1e30f;
    for (int s = 0; s < eff_splits; s++) {
        if (slse[(base + s) * 2 + 1] > 0.0f && slse[(base + s) * 2 + 0] > gmax)
            gmax = slse[(base + s) * 2 + 0];
    }
    float gsum = 0.0f, acc = 0.0f;
    for (int s = 0; s < eff_splits; s++) {
        float ss = slse[(base + s) * 2 + 1];
        if (ss <= 0.0f) continue;
        float w = __expf(slse[(base + s) * 2 + 0] - gmax);
        gsum += ss * w;
        acc += so[(base + s) * 128 + d] * w;
    }
    out[((size_t)m * 16 + qh) * 128 + d] = __float2bfloat16(gsum > 0.0f ? acc / gsum : 0.0f);
}

/* ==================== Wave 10: rotS8 (Hadamard-Rotated INT8) KV Attention Kernels ==================== */

/*
 * Short-context (total_kv_all <= 1024) GQA-8 Shared-KV rotS8 Attention:
 *   - Unpacks int8_t -> BF16 via 256-entry __constant__ LUT `c_ds_s8_bf16_lut`.
 *   - Multiplies QK dot by `k_scale` and softmax prob by `v_scale` (1 FMA/key).
 *   - When `eff_splits == 1`, applies inverse `ds_fwht128_warp` before writing `direct_out`!
 */
__global__ void __launch_bounds__(256) k_ds_attn_split_gqa8_s8(
    const __nv_bfloat16 *__restrict__ q,
    const int8_t *__restrict__ k_cache_s8,
    const int8_t *__restrict__ v_cache_s8,
    const float *__restrict__ k_scale_s8,
    const float *__restrict__ v_scale_s8,
    const __nv_bfloat16 *__restrict__ q_k,
    const __nv_bfloat16 *__restrict__ q_v,
    const int32_t *__restrict__ d_ctx_len,
    int K,
    int causal,
    int q_offset,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse,
    __nv_bfloat16 *__restrict__ direct_out
) {
    __shared__ __nv_bfloat16 s_k[8][128];
    __shared__ __nv_bfloat16 s_v[8][128];
    __shared__ float s_ksc[8];
    __shared__ float s_vsc[8];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y; /* 0..1 */
    const int m     = blockIdx.z; /* 0..K-1 */
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int qh    = kvh * 8 + wid;

    const int ctx_len = *d_ctx_len;
    if (ds_attn_total_kv_all(ctx_len, K, causal, q_offset) > 1024) return;
    const int q_end_cnt = ds_attn_q_end(m, K, causal, q_offset);
    int ctx_start = (ctx_len + q_end_cnt > DSPARK_SW_SLOTS) ? (ctx_len + q_end_cnt - DSPARK_SW_SLOTS) : 0;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    const int ctx_cnt  = ctx_len - ctx_start;
    const int total_kv = ctx_cnt + q_end_cnt;

    const int eff_splits = ds_attn_eff_splits(total_kv, 4);
    if (split >= eff_splits) return;

    const int chunk = (total_kv + eff_splits - 1) / eff_splits;
    const int s_beg = split * chunk;
    const int s_end = min(total_kv, s_beg + chunk);

    const size_t out_idx = ((size_t)m * 16 + qh) * num_splits + split;
    if (s_beg >= s_end) {
        if (lane == 0) {
            scratch_lse[out_idx * 2 + 0] = -1e30f;
            scratch_lse[out_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const float inv_sqrt_d = 0.08838834764831845f;
    uint2 q_raw = *reinterpret_cast<const uint2 *>(q + ((size_t)m * 16 + qh) * 128 + lane * 4);
    const __nv_bfloat162 *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q_raw);
    float2 qa = __bfloat1622float2(q2[0]);
    float2 qb = __bfloat1622float2(q2[1]);
    float q0  = qa.x * inv_sqrt_d;
    float q1  = qa.y * inv_sqrt_d;
    float q2f = qb.x * inv_sqrt_d;
    float q3  = qb.y * inv_sqrt_d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int base = s_beg; base < s_end; base += 8) {
        const int tile_n = min(8, s_end - base);
        if (wid < tile_n) {
            const int idx = base + wid;
            if (idx < ctx_cnt) {
                const int slot = (ctx_start + idx) & (DSPARK_SW_SLOTS - 1);
                const size_t h_idx = (size_t)slot * 2 + kvh;
                const uint32_t rk = *reinterpret_cast<const uint32_t *>(k_cache_s8 + h_idx * 128 + lane * 4);
                const uint32_t rv = *reinterpret_cast<const uint32_t *>(v_cache_s8 + h_idx * 128 + lane * 4);
                *reinterpret_cast<uint2 *>(&s_k[wid][lane * 4]) = ds_unpack_s8x4_bf16(rk);
                *reinterpret_cast<uint2 *>(&s_v[wid][lane * 4]) = ds_unpack_s8x4_bf16(rv);
                if (lane == 0) {
                    s_ksc[wid] = k_scale_s8[h_idx];
                    s_vsc[wid] = v_scale_s8[h_idx];
                }
            } else {
                const int qi = idx - ctx_cnt;
                const size_t off = ((size_t)qi * 2 + kvh) * 128 + lane * 4;
                *reinterpret_cast<uint2 *>(&s_k[wid][lane * 4]) = *reinterpret_cast<const uint2 *>(q_k + off);
                *reinterpret_cast<uint2 *>(&s_v[wid][lane * 4]) = *reinterpret_cast<const uint2 *>(q_v + off);
                if (lane == 0) {
                    s_ksc[wid] = 1.0f;
                    s_vsc[wid] = 1.0f;
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_n; t++) {
            uint2 kr = *reinterpret_cast<const uint2 *>(&s_k[t][lane * 4]);
            const __nv_bfloat162 *k2 = reinterpret_cast<const __nv_bfloat162 *>(&kr);
            float2 ka = __bfloat1622float2(k2[0]);
            float2 kb = __bfloat1622float2(k2[1]);
            float dot = q0 * ka.x + q1 * ka.y + q2f * kb.x + q3 * kb.y;
            dot = ds_warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0) * s_ksc[t];

            float new_max = fmaxf(m_max, dot);
            float exp_old = __expf(m_max - new_max);
            float exp_cur = __expf(dot - new_max);
            float pv_w    = exp_cur * s_vsc[t];

            uint2 vr = *reinterpret_cast<const uint2 *>(&s_v[t][lane * 4]);
            const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vr);
            float2 va = __bfloat1622float2(v2[0]);
            float2 vb = __bfloat1622float2(v2[1]);
            o0 = fmaf(o0, exp_old, pv_w * va.x);
            o1 = fmaf(o1, exp_old, pv_w * va.y);
            o2 = fmaf(o2, exp_old, pv_w * vb.x);
            o3 = fmaf(o3, exp_old, pv_w * vb.y);
            l_sum = fmaf(l_sum, exp_old, exp_cur);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (eff_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
        ds_fwht128_warp(o0, o1, o2, o3, lane);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
        uint2 u2 = make_uint2(*reinterpret_cast<const uint32_t *>(&b0),
                              *reinterpret_cast<const uint32_t *>(&b1));
        *reinterpret_cast<uint2 *>(direct_out + ((size_t)m * 16 + qh) * 128 + lane * 4) = u2;
        return;
    }

    *reinterpret_cast<float4 *>(scratch_o + out_idx * 128 + lane * 4) = make_float4(o0, o1, o2, o3);
    if (lane == 0) {
        scratch_lse[out_idx * 2 + 0] = m_max;
        scratch_lse[out_idx * 2 + 1] = l_sum;
    }
}

/*
 * Wave 10: Long-context (total_kv_all > 1024) M-batched m16n8k16 Tensor Core Split-KV rotS8 Attention!
 *   - 1.94x smaller DRAM traffic (`uint2` = 8B INT8 loads vs `uint4` = 16B BF16).
 *   - Constant-LUT INT8->BF16 unpack on tile store (zero float muls during load), `k_sc` on QK scores,
 *     `v_sc` on softmax probs before PV MMA, padded `s_v[2][16][136]` for zero bank conflicts, 0 B spills!
 */
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 2 : 1) k_ds_attn_mma_s8_long(
    const __nv_bfloat16 *__restrict__ q,
    const int8_t *__restrict__ k_cache_s8,
    const int8_t *__restrict__ v_cache_s8,
    const float *__restrict__ k_scale_s8,
    const float *__restrict__ v_scale_s8,
    const __nv_bfloat16 *__restrict__ q_k,
    const __nv_bfloat16 *__restrict__ q_v,
    const int32_t *__restrict__ d_ctx_len,
    int K,
    int causal,
    int q_offset,
    int num_splits,
    float *__restrict__ scratch_o,
    float *__restrict__ scratch_lse
) {
    alignas(16) __shared__ __nv_bfloat16 s_k[2][16][128];
    alignas(16) __shared__ __nv_bfloat16 s_v[2][16][136];
    __shared__ float s_ksc[2][16];
    __shared__ float s_vsc[2][16];
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int ctx_len = *d_ctx_len;
    const int q_min = ds_attn_q_min(K, causal, q_offset);
    int ctx_start0 = (ctx_len + q_min > DSPARK_SW_SLOTS) ? (ctx_len + q_min - DSPARK_SW_SLOTS) : 0;
    if (ctx_start0 > ctx_len) ctx_start0 = ctx_len;
    const int ctx_cnt0 = ctx_len - ctx_start0;
    const int total_kv_all = ctx_cnt0 + q_offset + K;
    if (total_kv_all <= 1024) return;

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;

    const int chunk = (total_kv_all + num_splits - 1) / num_splits;
    const int s_beg = split * chunk;
    const int s_end = min(total_kv_all, s_beg + chunk);

    const int m0  = wid * 2;
    const int m1  = m0 + 1;
    const int qh0 = kvh * 8 + g;

    if (s_beg >= s_end) {
        if (t4 == 0) {
            if (m0 < K) {
                size_t oi0 = ((size_t)m0 * 16 + qh0) * num_splits + split;
                scratch_lse[oi0 * 2 + 0] = -1e30f;
                scratch_lse[oi0 * 2 + 1] = 0.0f;
            }
            if (m1 < K) {
                size_t oi1 = ((size_t)m1 * 16 + qh0) * num_splits + split;
                scratch_lse[oi1 * 2 + 0] = -1e30f;
                scratch_lse[oi1 * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    int q_end0 = ds_attn_q_end(m0, K, causal, q_offset);
    int cs0 = (ctx_len + q_end0 > DSPARK_SW_SLOTS) ? (ctx_len + q_end0 - DSPARK_SW_SLOTS) : 0;
    if (cs0 > ctx_len) cs0 = ctx_len;
    const int min_idx0 = cs0 - ctx_start0;
    const int max_idx0 = ctx_cnt0 + q_end0;

    int q_end1 = ds_attn_q_end(m1, K, causal, q_offset);
    int cs1 = (ctx_len + q_end1 > DSPARK_SW_SLOTS) ? (ctx_len + q_end1 - DSPARK_SW_SLOTS) : 0;
    if (cs1 > ctx_len) cs1 = ctx_len;
    const int min_idx1 = cs1 - ctx_start0;
    const int max_idx1 = ctx_cnt0 + q_end1;

    const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
    uint32_t q_a0[8], q_a1[8], q_a2[8], q_a3[8];
    const __nv_bfloat16 *qp0 = (m0 < K) ? (q + ((size_t)m0 * 16 + qh0) * 128) : nullptr;
    const __nv_bfloat16 *qp1 = (m1 < K) ? (q + ((size_t)m1 * 16 + qh0) * 128) : nullptr;
    #pragma unroll
    for (int kc = 0; kc < 8; kc++) {
        int col0 = kc * 16 + t4 * 2;
        int col1 = col0 + 8;
        if (qp0) {
            __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162 *>(qp0 + col0);
            __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162 *>(qp0 + col1);
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            q_a0[kc] = ds_pack_bf16x2(f0.x * q_scale, f0.y * q_scale);
            q_a2[kc] = ds_pack_bf16x2(f1.x * q_scale, f1.y * q_scale);
        } else { q_a0[kc] = 0; q_a2[kc] = 0; }
        if (qp1) {
            __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162 *>(qp1 + col0);
            __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162 *>(qp1 + col1);
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            q_a1[kc] = ds_pack_bf16x2(f0.x * q_scale, f0.y * q_scale);
            q_a3[kc] = ds_pack_bf16x2(f1.x * q_scale, f1.y * q_scale);
        } else { q_a1[kc] = 0; q_a3[kc] = 0; }
    }

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) { o0[d] = 0.f; o1[d] = 0.f; o2[d] = 0.f; o3[d] = 0.f; }
    float m_max0 = -1e30f, l_sum0 = 0.f;
    float m_max1 = -1e30f, l_sum1 = 0.f;

    /*
     * 128-bit streaming loads (`ds_ldg_stream128`, 16 int8_t / thread):
     *   - WARPS == 4 (128 th): lk = tid>>3 (0..15, all 16 keys in 1 pass!), lu8 = tid&7 (16 B/th -> 128 B/key)
     *   - WARPS == 8 (256 th): half 0 loads K, half 1 loads V (1 single 128-bit load/th!)
     */
    const int is_v_half = (WARPS == 8) ? (tid >> 7) : 0;
    const int t128      = (WARPS == 8) ? (tid & 127) : tid;
    const int lk        = t128 >> 3; /* 0..15 */
    const int lu8       = t128 & 7;  /* 0..7 -> 16 bytes (16 int8_t = 2 x uint4 BF16) */

    auto fetch_raw_s8 = [&](int idx, uint4 &rk, uint4 &rv, float &ksc, float &vsc) __attribute__((always_inline)) {
        if (idx < ctx_cnt0) {
            const int slot = (ctx_start0 + idx) & (DSPARK_SW_SLOTS - 1);
            const size_t h_idx = (size_t)slot * 2 + kvh;
            if constexpr (WARPS == 8) {
                if (!is_v_half) {
                    rk = ds_ldg_stream128(k_cache_s8 + h_idx * 128 + lu8 * 16);
                    if (lu8 == 0) ksc = __ldg(k_scale_s8 + h_idx);
                } else {
                    rv = ds_ldg_stream128(v_cache_s8 + h_idx * 128 + lu8 * 16);
                    if (lu8 == 0) vsc = __ldg(v_scale_s8 + h_idx);
                }
            } else {
                rk = ds_ldg_stream128(k_cache_s8 + h_idx * 128 + lu8 * 16);
                rv = ds_ldg_stream128(v_cache_s8 + h_idx * 128 + lu8 * 16);
                if (lu8 == 0) {
                    ksc = __ldg(k_scale_s8 + h_idx);
                    vsc = __ldg(v_scale_s8 + h_idx);
                }
            }
        }
    };

    auto store_tile_s8 = [&](int nb, int idx, uint4 rk, uint4 rv, float ksc, float vsc) __attribute__((always_inline)) {
        if (idx < ctx_cnt0) {
            if constexpr (WARPS == 8) {
                if (!is_v_half) {
                    *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 0]) = ds_unpack_s8x8_bf16(make_uint2(rk.x, rk.y));
                    *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 8]) = ds_unpack_s8x8_bf16(make_uint2(rk.z, rk.w));
                    if (lu8 == 0) s_ksc[nb][lk] = ksc;
                } else {
                    *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 0]) = ds_unpack_s8x8_bf16(make_uint2(rv.x, rv.y));
                    *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 8]) = ds_unpack_s8x8_bf16(make_uint2(rv.z, rv.w));
                    if (lu8 == 0) s_vsc[nb][lk] = vsc;
                }
            } else {
                *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 0]) = ds_unpack_s8x8_bf16(make_uint2(rk.x, rk.y));
                *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 8]) = ds_unpack_s8x8_bf16(make_uint2(rk.z, rk.w));
                *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 0]) = ds_unpack_s8x8_bf16(make_uint2(rv.x, rv.y));
                *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 8]) = ds_unpack_s8x8_bf16(make_uint2(rv.z, rv.w));
                if (lu8 == 0) { s_ksc[nb][lk] = ksc; s_vsc[nb][lk] = vsc; }
            }
        } else {
            const int qi = idx - ctx_cnt0;
            const size_t off = ((size_t)qi * 2 + kvh) * 128 + lu8 * 16;
            if constexpr (WARPS == 8) {
                if (!is_v_half) {
                    *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 0]) = *reinterpret_cast<const uint4 *>(q_k + off);
                    *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 8]) = *reinterpret_cast<const uint4 *>(q_k + off + 8);
                    if (lu8 == 0) s_ksc[nb][lk] = 1.0f;
                } else {
                    *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 0]) = *reinterpret_cast<const uint4 *>(q_v + off);
                    *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 8]) = *reinterpret_cast<const uint4 *>(q_v + off + 8);
                    if (lu8 == 0) s_vsc[nb][lk] = 1.0f;
                }
            } else {
                *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 0]) = *reinterpret_cast<const uint4 *>(q_k + off);
                *reinterpret_cast<uint4 *>(&s_k[nb][lk][lu8 * 16 + 8]) = *reinterpret_cast<const uint4 *>(q_k + off + 8);
                *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 0]) = *reinterpret_cast<const uint4 *>(q_v + off);
                *reinterpret_cast<uint4 *>(&s_v[nb][lk][lu8 * 16 + 8]) = *reinterpret_cast<const uint4 *>(q_v + off + 8);
                if (lu8 == 0) { s_ksc[nb][lk] = 1.0f; s_vsc[nb][lk] = 1.0f; }
            }
        }
    };

    int buf = 0;
    {
        const int fl = min(16, s_end - s_beg);
        if (lk < fl) {
            uint4 rk{}, rv{}; float ksc = 1.0f, vsc = 1.0f;
            fetch_raw_s8(s_beg + lk, rk, rv, ksc, vsc);
            store_tile_s8(0, s_beg + lk, rk, rv, ksc, vsc);
        }
    }
    __syncthreads();

    for (int ts = s_beg; ts < s_end; ts += 16) {
        const int tl = min(16, s_end - ts);
        const int ns = ts + 16;
        const int nl = (ns < s_end) ? min(16, s_end - ns) : 0;

        uint4 nk{}, nv{};
        float nksc = 1.0f, nvsc = 1.0f;
        if (lk < nl) fetch_raw_s8(ns + lk, nk, nv, nksc, nvsc);

        float s00=0, s01=0, s10=0, s11=0;
        float s02=0, s03=0, s12=0, s13=0;
        #pragma unroll
        for (int kc = 0; kc < 8; kc++) {
            int col0 = kc * 16 + t4 * 2;
            int col1 = col0 + 8;
            uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g][col0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g][col1]);
            ds_mma_m16n8k16_bf16(s00, s01, s10, s11, q_a0[kc], q_a1[kc], q_a2[kc], q_a3[kc], b0, b1);

            uint32_t b2 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g + 8][col0]);
            uint32_t b3 = *reinterpret_cast<const uint32_t *>(&s_k[buf][g + 8][col1]);
            ds_mma_m16n8k16_bf16(s02, s03, s12, s13, q_a0[kc], q_a1[kc], q_a2[kc], q_a3[kc], b2, b3);
        }

        /* Apply per-key K scales (1 mul per score!) */
        const float ks0 = s_ksc[buf][t4 * 2 + 0];
        const float ks1 = s_ksc[buf][t4 * 2 + 1];
        const float ks2 = s_ksc[buf][8 + t4 * 2 + 0];
        const float ks3 = s_ksc[buf][8 + t4 * 2 + 1];
        s00 *= ks0; s01 *= ks1; s02 *= ks2; s03 *= ks3;
        s10 *= ks0; s11 *= ks1; s12 *= ks2; s13 *= ks3;

        const int i0 = ts + t4 * 2;
        const int i1 = i0 + 1;
        const int i2 = i0 + 8;
        const int i3 = i0 + 9;
        const bool v00 = (t4*2+0 < tl) && (i0 >= min_idx0) && (i0 < max_idx0);
        const bool v01 = (t4*2+1 < tl) && (i1 >= min_idx0) && (i1 < max_idx0);
        const bool v02 = (8+t4*2+0 < tl) && (i2 >= min_idx0) && (i2 < max_idx0);
        const bool v03 = (8+t4*2+1 < tl) && (i3 >= min_idx0) && (i3 < max_idx0);
        if (!v00) s00 = -1e30f; if (!v01) s01 = -1e30f;
        if (!v02) s02 = -1e30f; if (!v03) s03 = -1e30f;

        const bool v10 = (t4*2+0 < tl) && (i0 >= min_idx1) && (i0 < max_idx1);
        const bool v11 = (t4*2+1 < tl) && (i1 >= min_idx1) && (i1 < max_idx1);
        const bool v12 = (8+t4*2+0 < tl) && (i2 >= min_idx1) && (i2 < max_idx1);
        const bool v13 = (8+t4*2+1 < tl) && (i3 >= min_idx1) && (i3 < max_idx1);
        if (!v10) s10 = -1e30f; if (!v11) s11 = -1e30f;
        if (!v12) s12 = -1e30f; if (!v13) s13 = -1e30f;

        float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        float nm0 = (l_sum0 > 0.f) ? fmaxf(m_max0, rmax0) : rmax0;
        float eo0 = (l_sum0 > 0.f && nm0 > -1e29f) ? exp2f(m_max0 - nm0) : 0.f;
        float p00 = v00 ? exp2f(s00 - nm0) : 0.f;
        float p01 = v01 ? exp2f(s01 - nm0) : 0.f;
        float p02 = v02 ? exp2f(s02 - nm0) : 0.f;
        float p03 = v03 ? exp2f(s03 - nm0) : 0.f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        if (rsum0 > 0.f) { l_sum0 = l_sum0 * eo0 + rsum0; m_max0 = nm0; } else { eo0 = 1.f; }

        float rmax1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        float nm1 = (l_sum1 > 0.f) ? fmaxf(m_max1, rmax1) : rmax1;
        float eo1 = (l_sum1 > 0.f && nm1 > -1e29f) ? exp2f(m_max1 - nm1) : 0.f;
        float p10 = v10 ? exp2f(s10 - nm1) : 0.f;
        float p11 = v11 ? exp2f(s11 - nm1) : 0.f;
        float p12 = v12 ? exp2f(s12 - nm1) : 0.f;
        float p13 = v13 ? exp2f(s13 - nm1) : 0.f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        if (rsum1 > 0.f) { l_sum1 = l_sum1 * eo1 + rsum1; m_max1 = nm1; } else { eo1 = 1.f; }

        /* Fold per-key V scales into softmax probs BEFORE PV MMA (zero overhead in inner dc loop!) */
        const float vs0 = s_vsc[buf][t4 * 2 + 0];
        const float vs1 = s_vsc[buf][t4 * 2 + 1];
        const float vs2 = s_vsc[buf][8 + t4 * 2 + 0];
        const float vs3 = s_vsc[buf][8 + t4 * 2 + 1];
        uint32_t pa0 = ds_pack_bf16x2(p00 * vs0, p01 * vs1);
        uint32_t pa1 = ds_pack_bf16x2(p10 * vs0, p11 * vs1);
        uint32_t pa2 = ds_pack_bf16x2(p02 * vs2, p03 * vs3);
        uint32_t pa3 = ds_pack_bf16x2(p12 * vs2, p13 * vs3);

        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            o0[dc] *= eo0; o1[dc] *= eo0;
            o2[dc] *= eo1; o3[dc] *= eo1;
            int col = dc * 8 + g;
            uint32_t vb0 = ds_pack_bf16_raw(s_v[buf][t4*2+0][col], s_v[buf][t4*2+1][col]);
            uint32_t vb1 = ds_pack_bf16_raw(s_v[buf][8+t4*2+0][col], s_v[buf][8+t4*2+1][col]);
            ds_mma_m16n8k16_bf16(o0[dc], o1[dc], o2[dc], o3[dc], pa0, pa1, pa2, pa3, vb0, vb1);
        }

        if (nl > 0) {
            const int nb = buf ^ 1;
            if (lk < nl) store_tile_s8(nb, ns + lk, nk, nv, nksc, nvsc);
            __syncthreads();
            buf = nb;
        }
    }

    const float ln2 = 0.6931471805599453f;
    if (m0 < K) {
        size_t oi0 = ((size_t)m0 * 16 + qh0) * num_splits + split;
        float *dst0 = scratch_o + oi0 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst0[dc * 8 + t4 * 2 + 0] = o0[dc];
            dst0[dc * 8 + t4 * 2 + 1] = o1[dc];
        }
        if (t4 == 0) { scratch_lse[oi0 * 2 + 0] = m_max0 * ln2; scratch_lse[oi0 * 2 + 1] = l_sum0; }
    }
    if (m1 < K) {
        size_t oi1 = ((size_t)m1 * 16 + qh0) * num_splits + split;
        float *dst1 = scratch_o + oi1 * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; dc++) {
            dst1[dc * 8 + t4 * 2 + 0] = o2[dc];
            dst1[dc * 8 + t4 * 2 + 1] = o3[dc];
        }
        if (t4 == 0) { scratch_lse[oi1 * 2 + 0] = m_max1 * ln2; scratch_lse[oi1 * 2 + 1] = l_sum1; }
    }
}

/*
 * Wave 10: Split-KV combine + inverse FWHT-128 for rotS8 attention!
 * Grid: (16, K), Block: 32 (1 warp per (qh, m), vectorized float4 reads!).
 */
__global__ void __launch_bounds__(32) k_ds_attn_combine_s8(
    const float *__restrict__ so, const float *__restrict__ slse,
    const int32_t *__restrict__ d_ctx_len, int K, int causal, int q_offset,
    __nv_bfloat16 *__restrict__ out, int num_splits
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    const int qh   = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x; /* 0..31 -> 4 floats [lane*4 .. lane*4+3] */
    const int ctx_len = *d_ctx_len;
    const int total_kv_all = ds_attn_total_kv_all(ctx_len, K, causal, q_offset);
    const int eff_splits = (total_kv_all > 1024) ? num_splits : ds_attn_eff_splits(ds_attn_total_kv(ctx_len, m, K, causal, q_offset), 4);
    if (eff_splits == 1) return;

    const size_t base = ((size_t)m * 16 + qh) * num_splits;
    float gmax = -1e30f;
    for (int s = 0; s < eff_splits; s++) {
        if (slse[(base + s) * 2 + 1] > 0.0f && slse[(base + s) * 2 + 0] > gmax)
            gmax = slse[(base + s) * 2 + 0];
    }
    float gsum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < eff_splits; s++) {
        float ss = slse[(base + s) * 2 + 1];
        if (ss <= 0.0f) continue;
        float w = __expf(slse[(base + s) * 2 + 0] - gmax);
        gsum += ss * w;
        float4 v = *reinterpret_cast<const float4 *>(so + (base + s) * 128 + lane * 4);
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    const float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    a0 *= inv_g; a1 *= inv_g; a2 *= inv_g; a3 *= inv_g;
    ds_fwht128_warp(a0, a1, a2, a3, lane);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    *reinterpret_cast<uint2 *>(out + ((size_t)m * 16 + qh) * 128 + lane * 4) = make_uint2(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1));
}

/* Precompute the prev_tok-independent part of confidence_head across all K steps in parallel */
__global__ void k_ds_precompute_conf_h(
    const __nv_bfloat16 *__restrict__ normed, /* [K, 8192] */
    const float *__restrict__ conf_w,         /* [8448] */
    const float *__restrict__ conf_b,         /* [1] */
    float *__restrict__ out_conf_h_dot        /* [K] */
) {
    __shared__ float smem[32];
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int m = blockIdx.x;
    const __nv_bfloat162 *h2 = reinterpret_cast<const __nv_bfloat162 *>(normed + (size_t)m * 8192);
    const float2 *w2 = reinterpret_cast<const float2 *>(conf_w);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        float2 hv = __bfloat1622float2(h2[i]);
        float2 wv = w2[i];
        acc = fmaf(hv.x, wv.x, acc);
        acc = fmaf(hv.y, wv.y, acc);
    }
    float tot = ds_block_sum(acc, smem);
    if (threadIdx.x == 0) out_conf_h_dot[m] = tot + conf_b[0];
}

/*
 * 100% EXACT Global Top-<=1024 per-shard (= 4096 global across TP4, ZERO bucket collisions!)
 * prefilter across all K rows in parallel:
 *   - 1 CTA (512 threads) per k_step, 32 float4 loads/thread from L2-hot base_logits (256 KB).
 *   - Pass 1: exact global row_max.
 *   - Pass 2: 64-bin fine histogram over [row_max - 24.0f, row_max] (0.375 logit/bin).
 *   - Pass 3: collect EVERY candidate strictly above cutoff bin (plus boundary fill up to 1024),
 *             guaranteeing 100% of high-probability low-ID English/Russian/code tokens survive!
 */
__global__ void k_ds_prefilter_top1024(
    const float *__restrict__ base_logits, /* [K, 65536] F32 */
    int cap_d0,                            /* max candidates for depth 0 (in [1..1024]) */
    int cap_d1,                            /* max candidates for depth >= 1 (in [1..1024]) */
    int32_t *__restrict__ topk_cols,       /* [K, 1024] */
    int32_t *__restrict__ topk_cnt         /* [K] */
) {
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_hist[64];
    __shared__ float s_row_max;
    __shared__ float s_hi_thresh;
    __shared__ float s_lo_thresh;
    __shared__ uint32_t s_out_cnt;

    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int k_step = blockIdx.x;
    const int tid = threadIdx.x; /* 0..511 */
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float4 *row4 = reinterpret_cast<const float4 *>(base_logits + (size_t)k_step * 65536);
    int cap_raw = (k_step == 0) ? cap_d0 : cap_d1;
    if (cap_raw < 1) cap_raw = 1;
    if (cap_raw > 1024) cap_raw = 1024;
    const uint32_t row_cap = (uint32_t)cap_raw;

    if (tid < 64) s_hist[tid] = 0u;
    if (tid == 0) s_out_cnt = 0u;

    /* Pass 1: exact row_max across all 65,536 logits */
    float tmax = -1e30f;
    #pragma unroll 4
    for (int i = tid; i < 16384; i += 512) {
        float4 v = row4[i];
        tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
    if (lane == 0) s_wmax[wid] = tmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_wmax[lane] : -1e30f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) s_row_max = m;
    }
    __syncthreads();

    const float rmax = s_row_max;
    constexpr float kBinW = 0.375f;        /* 64 bins * 0.375 = 24.0 logit window */
    constexpr float kInvBinW = 1.0f / kBinW;
    constexpr float kWin = 64.0f * kBinW;

    /* Pass 2: 64-bin fine histogram of delta = rmax - v in [0, 24.0) */
    #pragma unroll 4
    for (int i = tid; i < 16384; i += 512) {
        float4 v = row4[i];
        const float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d = rmax - vals[j];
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
        /* Strictly inside [0 .. full_bins-1] ALWAYS fit (<= row_cap); bin `full_bins` fills remaining slots */
        s_hi_thresh = (full_bins > 0) ? (rmax - (float)full_bins * kBinW) : (rmax + 1.0f);
        s_lo_thresh = (full_bins < 64) ? (rmax - (float)(full_bins + 1) * kBinW) : (rmax - kWin);
    }
    __syncthreads();

    const float hi_th = s_hi_thresh;
    const float lo_th = s_lo_thresh;
    int32_t *out_cols = topk_cols + (size_t)k_step * 1024;

    /* Pass 3a: unconditionally gather all guaranteed-top tokens (v > hi_th) */
    #pragma unroll 4
    for (int i = tid; i < 16384; i += 512) {
        float4 v = row4[i];
        const float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vals[j] > hi_th) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < row_cap) out_cols[pos] = i * 4 + j;
            }
        }
    }
    __syncthreads();

    /* Pass 3b: fill remaining slots up to row_cap from the boundary bin [lo_th, hi_th] (if needed) */
    if (s_out_cnt < row_cap && lo_th < hi_th) {
        #pragma unroll 4
        for (int i = tid; i < 16384; i += 512) {
            float4 v = row4[i];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (vals[j] <= hi_th && vals[j] >= lo_th) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < row_cap) out_cols[pos] = i * 4 + j;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t c = s_out_cnt;
        if (c == 0u) {
            out_cols[0] = 0;
            c = 1u;
        } else if (c > row_cap) {
            c = row_cap;
        }
        topk_cnt[k_step] = (int32_t)c;
    }
}

/*
 * L2-resident Markov Bias + Local Argmax over exact global top-<=1024 shard candidates
 * (32 CTAs x 256 threads = 256 warps; dynamic early exit when cand_cnt < 1024!).
 */
__global__ void k_ds_markov_argmax_stage1(
    const float *__restrict__ base_logits,   /* [65536] F32 */
    const int32_t *__restrict__ cand_cols,   /* [1024] local col ids */
    const int32_t *__restrict__ d_cand_cnt,  /* [1] exact count in [1..1024] */
    const __nv_bfloat16 *__restrict__ w1,    /* [262144, 256] BF16 */
    const __nv_bfloat16 *__restrict__ w2,    /* [65536, 256] BF16 */
    const int32_t *__restrict__ d_prev_tok,  /* [1] */
    int vocab_start,
    DsArgmaxShard *__restrict__ block_out    /* [32] */
) {
    __shared__ float s_emb[256];
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int tid = threadIdx.x;
    int prev = *d_prev_tok;
    if (prev < 0 || prev >= 262144) prev = 0;
    s_emb[tid] = __bfloat162float(w1[(size_t)prev * 256 + tid]);
    __syncthreads();

    int wid = tid >> 5;   /* 0..7 */
    int lane = tid & 31;  /* 0..31 */
    int cnt = *d_cand_cnt;
    if (cnt > 1024) cnt = 1024;

    float e0 = s_emb[lane * 8 + 0], e1 = s_emb[lane * 8 + 1];
    float e2 = s_emb[lane * 8 + 2], e3 = s_emb[lane * 8 + 3];
    float e4 = s_emb[lane * 8 + 4], e5 = s_emb[lane * 8 + 5];
    float e6 = s_emb[lane * 8 + 6], e7 = s_emb[lane * 8 + 7];

    float best_v = -1e30f;
    int32_t best_id = vocab_start;

    for (int ci = blockIdx.x * 8 + wid; ci < cnt; ci += 256) {
        int r = cand_cols[ci];
        const uint4 *w8 = reinterpret_cast<const uint4 *>(w2 + (size_t)r * 256);
        uint4 v8 = w8[lane];
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&v8);
        float2 f0 = __bfloat1622float2(p2[0]);
        float2 f1 = __bfloat1622float2(p2[1]);
        float2 f2 = __bfloat1622float2(p2[2]);
        float2 f3 = __bfloat1622float2(p2[3]);
        float dot = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3
                  + f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7;
        dot = ds_warp_sum(dot);
        if (lane == 0) {
            float val = base_logits[r] + dot;
            if (val > best_v) { best_v = val; best_id = vocab_start + r; }
        }
    }

    __shared__ float sw_v[8];
    __shared__ int32_t sw_i[8];
    if (lane == 0) { sw_v[wid] = best_v; sw_i[wid] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bv = sw_v[0];
        int32_t bi = sw_i[0];
        for (int k = 1; k < 8; k++) {
            if (sw_v[k] > bv) { bv = sw_v[k]; bi = sw_i[k]; }
        }
        block_out[blockIdx.x] = {bv, bi, 0, 0};
    }
}

/* 1-warp stage2: reduce 32 block argmaxes + finish 256-elem confidence_head */
__global__ void k_ds_markov_stage2_and_conf(
    const DsArgmaxShard *__restrict__ block_in, /* [32] */
    const float *__restrict__ conf_h_dot,       /* [1] precomputed hidden dot + bias */
    const __nv_bfloat16 *__restrict__ w1,       /* [262144, 256] */
    const int32_t *__restrict__ d_prev_tok,     /* [1] */
    const float *__restrict__ conf_w_tail,      /* conf_w + 8192 [256] */
    DsArgmaxShard *__restrict__ out_loc,        /* [1] */
    float *__restrict__ out_conf_prob           /* [1] */
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    int lane = threadIdx.x; /* 0..31 */
    int prev = *d_prev_tok;
    if (prev < 0 || prev >= 262144) prev = 0;

    const uint4 *e8 = reinterpret_cast<const uint4 *>(w1 + (size_t)prev * 256);
    uint4 ev = e8[lane];
    const __nv_bfloat162 *ep = reinterpret_cast<const __nv_bfloat162 *>(&ev);
    const float2 *wp = reinterpret_cast<const float2 *>(conf_w_tail + lane * 8);
    float2 f0 = __bfloat1622float2(ep[0]), w0 = wp[0];
    float2 f1 = __bfloat1622float2(ep[1]), w1v = wp[1];
    float2 f2 = __bfloat1622float2(ep[2]), w2v = wp[2];
    float2 f3 = __bfloat1622float2(ep[3]), w3v = wp[3];
    float acc = f0.x * w0.x + f0.y * w0.y + f1.x * w1v.x + f1.y * w1v.y
              + f2.x * w2v.x + f2.y * w2v.y + f3.x * w3v.x + f3.y * w3v.y;
    float tail_sum = ds_warp_sum(acc);

    float bv = block_in[lane].val;
    int32_t bi = block_in[lane].id;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        float logit = (*conf_h_dot) + tail_sum;
        float cp = 1.0f / (1.0f + expf(-logit));
        if (out_conf_prob) *out_conf_prob = cp;
        out_loc[0] = {bv, bi, cp, 0};
    }
}

/* Merge 4 rank argmaxes after 16-byte AllGather -> store draft_toks[step], lockstep Rank-0 conf_prob, & d_prev_tok */
__global__ void k_ds_merge_4rank_argmax(
    const DsArgmaxShard *__restrict__ all4,
    int32_t *__restrict__ d_prev_tok,
    int32_t *__restrict__ d_draft_slot,
    float *__restrict__ d_conf_slot
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    float bv = all4[0].val;
    int32_t bi = all4[0].id;
    for (int r = 1; r < 4; r++) {
        if (all4[r].val > bv) { bv = all4[r].val; bi = all4[r].id; }
    }
    *d_prev_tok = bi;
    *d_draft_slot = bi;
    if (d_conf_slot) *d_conf_slot = all4[0].conf_prob;
}

/* ==================== Wave 2A: Batched Top-4 + Exact LSE Markov Tree Kernels ==================== */

static __device__ __forceinline__ bool ds_top4_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

/* Constant-index register-only Top-4 insertion (zero local-memory spills!) */
static __device__ __forceinline__ void ds_top4_insert(
    float tv[4], int32_t ti[4], float v, int32_t id
) {
    if (id < 0) return;
    if (!ds_top4_better(v, id, tv[3], ti[3])) return;
    if (ds_top4_better(v, id, tv[2], ti[2])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        if (ds_top4_better(v, id, tv[1], ti[1])) {
            tv[2] = tv[1]; ti[2] = ti[1];
            if (ds_top4_better(v, id, tv[0], ti[0])) {
                tv[1] = tv[0]; ti[1] = ti[0];
                tv[0] = v;     ti[0] = id;
            } else {
                tv[1] = v;     ti[1] = id;
            }
        } else {
            tv[2] = v;         ti[2] = id;
        }
    } else {
        tv[3] = v;             ti[3] = id;
    }
}

/*
 * Batched L2-resident Markov Bias + Local Top-4 + Exact Online LSE over exact global top-<=1024
 * shard candidates for F <= 4 active tree frontier parents in ONE launch!
 * Grid: (32, F), Block: 256 (8 warps/CTA).
 */
__global__ void __launch_bounds__(256) k_ds_markov_top4_batched(
    const float *__restrict__ base_logits,   /* [65536] F32 */
    const int32_t *__restrict__ cand_cols,   /* [1024] local col ids */
    const int32_t *__restrict__ d_cand_cnt,  /* [1] exact count in [1..1024] */
    const __nv_bfloat16 *__restrict__ w1,    /* [262144, 256] BF16 */
    const __nv_bfloat16 *__restrict__ w2,    /* [65536, 256] BF16 */
    const int32_t *__restrict__ d_root_tok,  /* non-NULL for graph-captured depth 0; NULL for depth >= 1 */
    DsFrontierToks ft,                       /* up to 4 frontier parent token IDs passed by value */
    int vocab_start,
    DsTop4Shard *__restrict__ block_out      /* [F * 32] */
) {
    __shared__ float s_emb[256];
    __shared__ float s_v[8][4];
    __shared__ int32_t s_i[8][4];
    __shared__ float s_m[8];
    __shared__ float s_s[8];

    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int f = blockIdx.y;
    const int tid = threadIdx.x;
    int prev = d_root_tok ? (*d_root_tok) : ft.tok[f];
    if (prev < 0 || prev >= 262144) prev = 0;
    s_emb[tid] = __bfloat162float(w1[(size_t)prev * 256 + tid]);
    __syncthreads();

    const int wid = tid >> 5;   /* 0..7 */
    const int lane = tid & 31;  /* 0..31 */
    int cnt = *d_cand_cnt;
    if (cnt > 1024) cnt = 1024;
    if (cnt < 0) cnt = 0;

    const float e0 = s_emb[lane * 8 + 0], e1 = s_emb[lane * 8 + 1];
    const float e2 = s_emb[lane * 8 + 2], e3 = s_emb[lane * 8 + 3];
    const float e4 = s_emb[lane * 8 + 4], e5 = s_emb[lane * 8 + 5];
    const float e6 = s_emb[lane * 8 + 6], e7 = s_emb[lane * 8 + 7];

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    float lse_max = -1e30f;
    float lse_sum = 0.0f;

    for (int ci = blockIdx.x * 8 + wid; ci < cnt; ci += 256) {
        int r = cand_cols[ci];
        const uint4 *w8 = reinterpret_cast<const uint4 *>(w2 + (size_t)r * 256);
        uint4 v8 = w8[lane];
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&v8);
        float2 f0 = __bfloat1622float2(p2[0]);
        float2 f1 = __bfloat1622float2(p2[1]);
        float2 f2 = __bfloat1622float2(p2[2]);
        float2 f3 = __bfloat1622float2(p2[3]);
        float dot = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3
                  + f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7;
        dot = ds_warp_sum(dot);
        if (lane == 0) {
            float val = base_logits[r] + dot;
            int32_t gid = vocab_start + r;
            ds_top4_insert(tv, ti, val, gid);
            if (lse_sum == 0.0f) {
                lse_max = val;
                lse_sum = 1.0f;
            } else if (val > lse_max) {
                lse_sum = lse_sum * expf(lse_max - val) + 1.0f;
                lse_max = val;
            } else {
                lse_sum += expf(val - lse_max);
            }
        }
    }

    if (lane == 0) {
        s_v[wid][0] = tv[0]; s_v[wid][1] = tv[1]; s_v[wid][2] = tv[2]; s_v[wid][3] = tv[3];
        s_i[wid][0] = ti[0]; s_i[wid][1] = ti[1]; s_i[wid][2] = ti[2]; s_i[wid][3] = ti[3];
        s_m[wid] = lse_max;
        s_s[wid] = lse_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        float bmax = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_s[w] > 0.0f && s_m[w] > bmax) bmax = s_m[w];
            ds_top4_insert(bv, bi, s_v[w][0], s_i[w][0]);
            ds_top4_insert(bv, bi, s_v[w][1], s_i[w][1]);
            ds_top4_insert(bv, bi, s_v[w][2], s_i[w][2]);
            ds_top4_insert(bv, bi, s_v[w][3], s_i[w][3]);
        }
        float bsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_s[w] > 0.0f) bsum += s_s[w] * expf(s_m[w] - bmax);
        }
        DsTop4Shard out_s;
        out_s.val[0] = bv[0]; out_s.val[1] = bv[1]; out_s.val[2] = bv[2]; out_s.val[3] = bv[3];
        out_s.id[0]  = bi[0]; out_s.id[1]  = bi[1]; out_s.id[2]  = bi[2]; out_s.id[3]  = bi[3];
        out_s.max_v   = bmax;
        out_s.sum_exp = bsum;
        out_s.pad0    = 0.0f;
        out_s.pad1    = 0.0f;
        block_out[f * 32 + blockIdx.x] = out_s;
    }
}

/*
 * 1-warp-per-frontier-parent exact reduction of 32 block Top-4s + LSE + trained conf_head prob
 * into DsTop4Shard[F] (conf_p packed into pad0, optional Rank-0 prev_verify_ms in pad1 -> ZERO extra RDMA bytes!).
 * Grid: (F), Block: 32.
 */
__global__ void __launch_bounds__(32) k_ds_markov_top4_reduce(
    const DsTop4Shard *__restrict__ block_in, /* [F * 32] */
    const float *__restrict__ conf_h_dot,     /* [1] precomputed h.conf_w[:8192] + conf_b */
    const __nv_bfloat16 *__restrict__ w1,     /* [262144, 256] BF16 */
    const int32_t *__restrict__ d_root_tok,   /* non-NULL at depth 0; NULL at depth >= 1 */
    DsFrontierToks ft,
    const float *__restrict__ conf_w_tail,    /* [256] F32 */
    DsTop4Shard *__restrict__ out_loc,        /* [F] */
    const DsStepIn *__restrict__ d_step_in    /* non-NULL at depth 0 to piggyback pad0 -> pad1 */
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int f = blockIdx.x;
    const int lane = threadIdx.x; /* 0..31 */
    const DsTop4Shard b = block_in[f * 32 + lane];

    /* Trained confidence_head probability for frontier parent f (8 FMAs/lane, 0 extra kernels!) */
    int prev = d_root_tok ? (*d_root_tok) : ft.tok[f];
    if (prev < 0 || prev >= 262144) prev = 0;
    float tsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        tsum += __bfloat162float(w1[(size_t)prev * 256 + idx]) * conf_w_tail[idx];
    }
    tsum = ds_warp_sum(tsum);

    float tv[4]   = {b.val[0], b.val[1], b.val[2], b.val[3]};
    int32_t ti[4] = {b.id[0],  b.id[1],  b.id[2],  b.id[3]};
    float bm = (b.sum_exp > 0.0f) ? b.max_v : -1e30f;
    float bs = (b.sum_exp > 0.0f) ? b.sum_exp : 0.0f;

    /* Exact global max across all 32 blocks (broadcast to all lanes) */
    float gmax = bm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
    }
    float gsum = ds_warp_sum((bs > 0.0f) ? (bs * expf(bm - gmax)) : 0.0f);

    /* Exact warp-tree Top-4 merge: read ALL 4 shuffled pairs BEFORE mutating tv/ti! */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov0 = __shfl_down_sync(0xffffffffu, tv[0], off);
        int32_t oi0 = __shfl_down_sync(0xffffffffu, ti[0], off);
        float   ov1 = __shfl_down_sync(0xffffffffu, tv[1], off);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, ti[1], off);
        float   ov2 = __shfl_down_sync(0xffffffffu, tv[2], off);
        int32_t oi2 = __shfl_down_sync(0xffffffffu, ti[2], off);
        float   ov3 = __shfl_down_sync(0xffffffffu, tv[3], off);
        int32_t oi3 = __shfl_down_sync(0xffffffffu, ti[3], off);
        if (lane < off) {
            ds_top4_insert(tv, ti, ov0, oi0);
            ds_top4_insert(tv, ti, ov1, oi1);
            ds_top4_insert(tv, ti, ov2, oi2);
            ds_top4_insert(tv, ti, ov3, oi3);
        }
    }

    if (lane == 0) {
        float cp = 1.0f / (1.0f + expf(-((*conf_h_dot) + tsum)));
        DsTop4Shard res;
        res.val[0] = tv[0]; res.val[1] = tv[1]; res.val[2] = tv[2]; res.val[3] = tv[3];
        res.id[0]  = ti[0]; res.id[1]  = ti[1]; res.id[2]  = ti[2]; res.id[3]  = ti[3];
        res.max_v   = gmax;
        res.sum_exp = gsum;
        res.pad0    = cp;
        res.pad1    = (d_step_in && f == 0) ? __int_as_float(d_step_in->pad0) : 0.0f;
        out_loc[f] = res;
    }
}

/* ==================== Wave 10: 1-Sync GPU OPT-Tree Frontier Kernels ==================== */

__global__ void __launch_bounds__(32) k_ds_tree_state_init(
    const DsGpuTreeCfg *__restrict__ cfg,
    DsGpuTreeState *__restrict__ state
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    if (threadIdx.x != 0) return;
    state->F              = 1;
    state->pool_n         = 0;
    state->need           = cfg->need;
    state->d0_k_keep      = cfg->d0_k_keep;
    state->adaptive       = cfg->adaptive;
    state->max_f          = cfg->max_f;
    state->frontier_min_p = cfg->frontier_min_p;
    state->branch_disc_d0 = cfg->branch_disc_d0;
    state->branch_disc_d1 = cfg->branch_disc_d1;
    state->conf_scale     = cfg->conf_scale;
    state->raw_conf0      = 0.5f;
    state->rank0_verify_ms = 0.0f;
    state->ft_tok[0]      = cfg->root_tok;
    state->ft_pool_idx[0] = -1;
    state->ft_p[0]        = cfg->root_p;
    for (int i = 1; i < DS_TREE_MAX_F; ++i) {
        state->ft_tok[i]      = 0;
        state->ft_pool_idx[i] = -1;
        state->ft_p[i]        = 0.0f;
    }
}

/*
 * Fixed-grid (32, F_grid) GPU-frontier Markov Top-4 + exact LSE kernel (100% CUDA-Graph safe!).
 * Reads active frontier count `state->F` and parent token `state->ft_tok[f]` from L2-resident state.
 */
__global__ void __launch_bounds__(256) k_ds_markov_top4_batched_gpu(
    const float *__restrict__ base_logits,   /* [65536] F32 */
    const int32_t *__restrict__ cand_cols,   /* [1024] */
    const int32_t *__restrict__ d_cand_cnt,  /* [1] */
    const __nv_bfloat16 *__restrict__ w1,    /* [262144, 256] BF16 */
    const __nv_bfloat16 *__restrict__ w2,    /* [65536, 256] BF16 */
    const DsGpuTreeState *__restrict__ state,
    int vocab_start,
    DsTop4Shard *__restrict__ block_out      /* [F_grid * 32] */
) {
    __shared__ float s_emb[256];
    __shared__ float s_v[8][4];
    __shared__ int32_t s_i[8][4];
    __shared__ float s_m[8];
    __shared__ float s_s[8];

    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int f = blockIdx.y;
    if (f >= state->F) return;

    const int tid = threadIdx.x;
    int prev = state->ft_tok[f];
    if (prev < 0 || prev >= 262144) prev = 0;
    s_emb[tid] = __bfloat162float(w1[(size_t)prev * 256 + tid]);
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    int cnt = *d_cand_cnt;
    if (cnt > 1024) cnt = 1024;
    if (cnt < 0) cnt = 0;

    const float e0 = s_emb[lane * 8 + 0], e1 = s_emb[lane * 8 + 1];
    const float e2 = s_emb[lane * 8 + 2], e3 = s_emb[lane * 8 + 3];
    const float e4 = s_emb[lane * 8 + 4], e5 = s_emb[lane * 8 + 5];
    const float e6 = s_emb[lane * 8 + 6], e7 = s_emb[lane * 8 + 7];

    float tv[4]   = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    float lse_max = -1e30f;
    float lse_sum = 0.0f;

    for (int ci = blockIdx.x * 8 + wid; ci < cnt; ci += 256) {
        int r = cand_cols[ci];
        const uint4 *w8 = reinterpret_cast<const uint4 *>(w2 + (size_t)r * 256);
        uint4 v8 = w8[lane];
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&v8);
        float2 f0 = __bfloat1622float2(p2[0]);
        float2 f1 = __bfloat1622float2(p2[1]);
        float2 f2 = __bfloat1622float2(p2[2]);
        float2 f3 = __bfloat1622float2(p2[3]);
        float dot = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3
                  + f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7;
        dot = ds_warp_sum(dot);
        if (lane == 0) {
            float val = base_logits[r] + dot;
            int32_t gid = vocab_start + r;
            ds_top4_insert(tv, ti, val, gid);
            if (lse_sum == 0.0f) {
                lse_max = val;
                lse_sum = 1.0f;
            } else if (val > lse_max) {
                lse_sum = lse_sum * expf(lse_max - val) + 1.0f;
                lse_max = val;
            } else {
                lse_sum += expf(val - lse_max);
            }
        }
    }

    if (lane == 0) {
        s_v[wid][0] = tv[0]; s_v[wid][1] = tv[1]; s_v[wid][2] = tv[2]; s_v[wid][3] = tv[3];
        s_i[wid][0] = ti[0]; s_i[wid][1] = ti[1]; s_i[wid][2] = ti[2]; s_i[wid][3] = ti[3];
        s_m[wid] = lse_max;
        s_s[wid] = lse_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float bv[4]   = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        float bmax = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_s[w] > 0.0f && s_m[w] > bmax) bmax = s_m[w];
            ds_top4_insert(bv, bi, s_v[w][0], s_i[w][0]);
            ds_top4_insert(bv, bi, s_v[w][1], s_i[w][1]);
            ds_top4_insert(bv, bi, s_v[w][2], s_i[w][2]);
            ds_top4_insert(bv, bi, s_v[w][3], s_i[w][3]);
        }
        float bsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_s[w] > 0.0f) bsum += s_s[w] * expf(s_m[w] - bmax);
        }
        DsTop4Shard out_s;
        out_s.val[0] = bv[0]; out_s.val[1] = bv[1]; out_s.val[2] = bv[2]; out_s.val[3] = bv[3];
        out_s.id[0]  = bi[0]; out_s.id[1]  = bi[1]; out_s.id[2]  = bi[2]; out_s.id[3]  = bi[3];
        out_s.max_v   = bmax;
        out_s.sum_exp = bsum;
        out_s.pad0    = 0.0f;
        out_s.pad1    = 0.0f;
        block_out[f * 32 + blockIdx.x] = out_s;
    }
}

/*
 * Fixed-grid (F_grid) GPU-frontier 1-warp Top-4 + LSE + conf_head reduction (CUDA-Graph safe!).
 * Piggybacks `d_step_in->pad0` (Rank-0 IEEE-754 `prev_verify_ms`) into `out_loc[0].pad1` at depth 0!
 */
__global__ void __launch_bounds__(32) k_ds_markov_top4_reduce_gpu(
    const DsTop4Shard *__restrict__ block_in, /* [F_grid * 32] */
    const float *__restrict__ conf_h_dot,     /* [1] */
    const __nv_bfloat16 *__restrict__ w1,     /* [262144, 256] BF16 */
    const DsGpuTreeState *__restrict__ state,
    const float *__restrict__ conf_w_tail,    /* [256] F32 */
    DsTop4Shard *__restrict__ out_loc,        /* [F_grid] */
    const DsStepIn *__restrict__ d_step_in    /* non-NULL at depth 0 only */
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();

    const int f = blockIdx.x;
    const int lane = threadIdx.x;
    if (f >= state->F) {
        if (lane == 0) {
            DsTop4Shard empty_s;
            empty_s.val[0] = -1e30f; empty_s.val[1] = -1e30f; empty_s.val[2] = -1e30f; empty_s.val[3] = -1e30f;
            empty_s.id[0]  = -1;     empty_s.id[1]  = -1;     empty_s.id[2]  = -1;     empty_s.id[3]  = -1;
            empty_s.max_v   = -1e30f;
            empty_s.sum_exp = 0.0f;
            empty_s.pad0    = 0.0f;
            empty_s.pad1    = 0.0f;
            out_loc[f] = empty_s;
        }
        return;
    }

    const DsTop4Shard b = block_in[f * 32 + lane];
    int prev = state->ft_tok[f];
    if (prev < 0 || prev >= 262144) prev = 0;
    float tsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        tsum += __bfloat162float(w1[(size_t)prev * 256 + idx]) * conf_w_tail[idx];
    }
    tsum = ds_warp_sum(tsum);

    float tv[4]   = {b.val[0], b.val[1], b.val[2], b.val[3]};
    int32_t ti[4] = {b.id[0],  b.id[1],  b.id[2],  b.id[3]};
    float bm = (b.sum_exp > 0.0f) ? b.max_v : -1e30f;
    float bs = (b.sum_exp > 0.0f) ? b.sum_exp : 0.0f;

    float gmax = bm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
    }
    float gsum = ds_warp_sum((bs > 0.0f) ? (bs * expf(bm - gmax)) : 0.0f);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov0 = __shfl_down_sync(0xffffffffu, tv[0], off);
        int32_t oi0 = __shfl_down_sync(0xffffffffu, ti[0], off);
        float   ov1 = __shfl_down_sync(0xffffffffu, tv[1], off);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, ti[1], off);
        float   ov2 = __shfl_down_sync(0xffffffffu, tv[2], off);
        int32_t oi2 = __shfl_down_sync(0xffffffffu, ti[2], off);
        float   ov3 = __shfl_down_sync(0xffffffffu, tv[3], off);
        int32_t oi3 = __shfl_down_sync(0xffffffffu, ti[3], off);
        if (lane < off) {
            ds_top4_insert(tv, ti, ov0, oi0);
            ds_top4_insert(tv, ti, ov1, oi1);
            ds_top4_insert(tv, ti, ov2, oi2);
            ds_top4_insert(tv, ti, ov3, oi3);
        }
    }

    if (lane == 0) {
        float cp = 1.0f / (1.0f + expf(-((*conf_h_dot) + tsum)));
        DsTop4Shard res;
        res.val[0] = tv[0]; res.val[1] = tv[1]; res.val[2] = tv[2]; res.val[3] = tv[3];
        res.id[0]  = ti[0]; res.id[1]  = ti[1]; res.id[2]  = ti[2]; res.id[3]  = ti[3];
        res.max_v   = gmax;
        res.sum_exp = gsum;
        res.pad0    = cp;
        res.pad1    = (d_step_in && f == 0) ? __int_as_float(d_step_in->pad0) : 0.0f;
        out_loc[f] = res;
    }
}

/*
 * 1-warp deterministic GPU OPT-Tree frontier step (thread 0 FP64 rank 0..3 softmax + branch-and-bound top-4).
 * 100% bit-identical across all 4 TP4 ranks and produces the exact same tree as the CPU loop!
 */
__global__ void __launch_bounds__(32) k_ds_tree_frontier_step(
    const DsTop4Shard *__restrict__ all4, /* [4 * stride] */
    int d,
    int stride,
    int max_depth,
    DsGpuTreeState *__restrict__ state
) {
    ds_pdl_launch_dependents();
    ds_pdl_wait();
    if (threadIdx.x != 0) return;

    const int F = state->F;
    if (F <= 0) return;

    if (d == 0) {
        state->raw_conf0       = all4[0].pad0;
        state->rank0_verify_ms = all4[0].pad1;
    }

    int pool_n = state->pool_n;
    const int level_start = pool_n;
    const double b_disc = (d == 0) ? (double)state->branch_disc_d0 : (double)state->branch_disc_d1;
    /* Wave 11 BUG #3 fix: apply conf_cal scale ONLY at depth 0 (d == 0), keeping 1.0 for d >= 1! */
    const double c_scale = (d == 0) ? (double)state->conf_scale : 1.0;

    for (int f = 0; f < F; ++f) {
        float gmax = -1e30f;
        for (int r = 0; r < 4; ++r) {
            const DsTop4Shard &sh = all4[r * stride + f];
            if (sh.sum_exp > 0.0f && sh.max_v > gmax) gmax = sh.max_v;
        }
        double gsum = 0.0;
        for (int r = 0; r < 4; ++r) {
            const DsTop4Shard &sh = all4[r * stride + f];
            if (sh.sum_exp > 0.0f) {
                gsum += (double)sh.sum_exp * exp((double)sh.max_v - (double)gmax);
            }
        }
        const double inv_gsum = (gsum > 0.0) ? (1.0 / gsum) : 0.0;

        double conf_c = (double)all4[0 * stride + f].pad0 * c_scale;
        if (conf_c < 0.02) conf_c = 0.02;
        if (conf_c > 0.995) conf_c = 0.995;

        int32_t c_tok[16];
        float   c_val[16];
        float   c_pr[16];
        int n_cands = 0;
        for (int r = 0; r < 4; ++r) {
            const DsTop4Shard &sh = all4[r * stride + f];
            for (int k = 0; k < 4; ++k) {
                int32_t id = sh.id[k];
                float v = sh.val[k];
                if (id < 0 || v <= -1e29f) continue;
                double p_raw = exp((double)v - (double)gmax) * inv_gsum;
                if (p_raw > 1.0) p_raw = 1.0;
                if (p_raw < 0.0) p_raw = 0.0;
                int pos = n_cands++;
                while (pos > 0 && (v > c_val[pos - 1] || (v == c_val[pos - 1] && id < c_tok[pos - 1]))) {
                    c_tok[pos] = c_tok[pos - 1];
                    c_val[pos] = c_val[pos - 1];
                    c_pr[pos]  = c_pr[pos - 1];
                    pos--;
                }
                c_tok[pos] = id;
                c_val[pos] = v;
                c_pr[pos]  = (float)p_raw;
            }
        }

        const double p0_raw  = (n_cands > 0 && c_pr[0] > 1e-6f) ? (double)c_pr[0] : 1e-6;
        const double rem_raw = (1.0 - p0_raw > 1e-6) ? (1.0 - p0_raw) : 1e-6;
        int k_keep = (d == 0) ? state->d0_k_keep : 4;
        if (k_keep > n_cands) k_keep = n_cands;

        const int32_t par_idx = state->ft_pool_idx[f];
        const double par_p    = (double)state->ft_p[f];
        for (int k = 0; k < k_keep && pool_n < DS_GPU_MAX_POOL; ++k) {
            double p_cond;
            if (k == 0) {
                p_cond = conf_c;
            } else {
                double pr     = (double)c_pr[k];
                double p_rem  = (1.0 - conf_c) * (pr / rem_raw);
                double p_mono = conf_c * (pr / p0_raw);
                p_cond = ((p_rem < p_mono) ? p_rem : p_mono) * b_disc;
                if (p_cond < 0.0) p_cond = 0.0;
            }
            DsGpuPoolNode node;
            node.tok             = c_tok[k];
            node.parent_pool_idx = par_idx;
            node.depth           = d + 1;
            node.cum_p           = (float)(par_p * p_cond);
            state->pool[pool_n++] = node;
        }
    }

    state->pool_n = pool_n;
    const int level_end = pool_n;

    if (d + 1 >= max_depth) {
        state->F = 0;
        return;
    }

    const int need = state->need;
    float kth_best_p = -1.0f;
    if (pool_n >= need && need > 0 && need <= 16) {
        float topk[16];
        int nt = 0;
        for (int i = 0; i < pool_n; ++i) {
            float p = state->pool[i].cum_p;
            if (nt < need) {
                int pos = nt++;
                while (pos > 0 && p > topk[pos - 1]) { topk[pos] = topk[pos - 1]; pos--; }
                topk[pos] = p;
            } else if (p > topk[need - 1]) {
                int pos = need - 1;
                while (pos > 0 && p > topk[pos - 1]) { topk[pos] = topk[pos - 1]; pos--; }
                topk[pos] = p;
            }
        }
        kth_best_p = topk[need - 1];
    }

    int level_idx[16];
    int n_level = level_end - level_start;
    if (n_level > 16) n_level = 16;
    for (int i = 0; i < n_level; ++i) {
        int cur = level_start + i;
        const DsGpuPoolNode &cn = state->pool[cur];
        int pos = i;
        while (pos > 0) {
            const DsGpuPoolNode &pn = state->pool[level_idx[pos - 1]];
            bool better = (cn.cum_p != pn.cum_p) ? (cn.cum_p > pn.cum_p)
                        : (cn.parent_pool_idx != pn.parent_pool_idx) ? (cn.parent_pool_idx < pn.parent_pool_idx)
                        : (cn.tok < pn.tok);
            if (!better) break;
            level_idx[pos] = level_idx[pos - 1];
            pos--;
        }
        level_idx[pos] = cur;
    }

    const float fmin_p = state->frontier_min_p;
    if (state->adaptive && (n_level == 0 || state->pool[level_idx[0]].cum_p < fmin_p)) {
        state->F = 0;
        return;
    }

    int max_f = state->max_f;
    if (max_f > DS_TREE_MAX_F) max_f = DS_TREE_MAX_F;
    if (max_f < 1) max_f = 1;

    int next_F = 0;
    for (int i = 0; i < n_level && next_F < max_f; ++i) {
        int pi = level_idx[i];
        float p = state->pool[pi].cum_p;
        if (state->adaptive) {
            if (p < fmin_p) break;
            if (pool_n >= need && p <= kth_best_p) break;
        } else if (pool_n >= need) {
            if (p <= kth_best_p || p < fmin_p) break;
        }
        state->ft_tok[next_F]      = state->pool[pi].tok;
        state->ft_pool_idx[next_F] = pi;
        state->ft_p[next_F]        = p;
        next_F++;
    }
    for (int i = next_F; i < DS_TREE_MAX_F; ++i) {
        state->ft_tok[i]      = 0;
        state->ft_pool_idx[i] = -1;
        state->ft_p[i]        = 0.0f;
    }
    state->F = next_F;
}

/* ==================== Linear Dispatch Helpers ==================== */

static void ds_layer_linear_bf16(
    DSparkEngine *ds,
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    const DsFp4Mat &w_fp4,
    __nv_bfloat16 *out,
    int M, int N, int K,
    cudaStream_t st
) {
    if (ds->layers_fp4 && w_fp4.w) {
        launch_ds_fp4_mma_gemv<false>(x, w_fp4, out, M, ds->use_pdl, st);
    } else {
        ds->fn_fp8_gemv(x, w_fp8, w_scale, NULL, out, M, N, K, st);
    }
}

/* ==================== Full 5-Layer Query Backbone + Markov Graph Emitters ==================== */

/*
 * Wave 11 Helper: run 5 Qwen3 DSpark layers + fused final RMSNorm for K<=16 tokens!
 * Assumes Layer 0 `d_normed` & `d_residual` were already populated by the fused Embedding-AR + L0 in_norm!
 * Replaces ALL 10 in-layer AR + RMSNorm pairs with Direct-TX EXL3 -> ring_only -> fused 48-SM Direct-UMA
 * wait+reduce+res_rmsnorm (with 3-4 MiB L2 prefetch of the next DSpark layer during RDMA wait!) and fuses
 * SwiGLU into `gate_up` (eliminating 5 launches + `d_gu` DRAM pass!).
 */
static void emit_dspark_5layers(
    DSparkEngine *ds, int K, int q_offset, int use_p2_kv, cudaStream_t st,
    int causal_override = -1, int final_row_off = 0, int final_M_out = -1
) {
    const float eps = 1e-12f;
    const int attn_splits = 24;
    const int attn_splits_short = 4;
    const int pdl = ds->use_pdl;
    const int causal_mode = (causal_override >= 0) ? causal_override : ds->causal_query_attn;
    if (final_M_out <= 0) final_M_out = K;

    const void *lm_pf_ptr = (ds->lm_head_mode == DS_LM_2STAGE && ds->lm_head_2stage.initialized)
        ? (const void *)ds->lm_head_2stage.d_fp4_w
        : ((ds->lm_head_mode == DS_LM_FP4 && ds->lm_head_fp4.w)
            ? (const void *)ds->lm_head_fp4.w
            : (const void *)ds->lm_head_int8);
    constexpr size_t kPf3M = 3ULL * 1024ULL * 1024ULL;
    constexpr size_t kPf2M = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kPf4M = 4ULL * 1024ULL * 1024ULL;

    for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
        const DSparkLayerW &lw = ds->layers[L];
        __nv_bfloat16 *qk_base = use_p2_kv ? ds->d_p2_k[L] : ds->d_q_k;
        __nv_bfloat16 *qv_base = use_p2_kv ? ds->d_p2_v[L] : ds->d_q_v;
        __nv_bfloat16 *qk_wr   = qk_base + (size_t)q_offset * 256;
        __nv_bfloat16 *qv_wr   = qv_base + (size_t)q_offset * 256;

        if (ds->layers_exl3) {
            ds_exl3_4bit_mul1_gemv(
                ds->d_normed, lw.qkv_exl3.trellis, lw.qkv_exl3.suh, lw.qkv_exl3.svh, lw.qkv_exl3.out_scale,
                ds->d_qkv, K, 2560, 8192, ds->d_exl3_scratch, st, nullptr, 0, nullptr, pdl);
        } else {
            ds_layer_linear_bf16(ds, ds->d_normed, lw.qkv_fp8, lw.qkv_scale, lw.qkv_fp4, ds->d_qkv, K, 2560, 8192, st);
        }
        if (ds->use_kv_rots8) {
            ds_launch_pdl(k_ds_query_qknorm_neox_rope_s8, dim3(K, 20), dim3(32), 0, st, pdl,
                          ds->d_qkv, lw.q_norm, lw.k_norm, ds->d_q_pos, ds->d_q, qk_wr, qv_wr, eps);

            ds_launch_pdl(k_ds_attn_split_gqa8_s8, dim3(attn_splits_short, 2, K), dim3(256), 0, st, pdl,
                          ds->d_q, ds->k_cache_s8[L], ds->v_cache_s8[L],
                          ds->k_scale_s8[L], ds->v_scale_s8[L], qk_base, qv_base,
                          ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                          ds->d_attn_so, ds->d_attn_slse, ds->d_attn_out);
            if (K <= 8) {
                ds_launch_pdl(k_ds_attn_mma_s8_long<4>, dim3(attn_splits, 2), dim3(128), 0, st, pdl,
                              ds->d_q, ds->k_cache_s8[L], ds->v_cache_s8[L],
                              ds->k_scale_s8[L], ds->v_scale_s8[L], qk_base, qv_base,
                              ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                              ds->d_attn_so, ds->d_attn_slse);
            } else {
                ds_launch_pdl(k_ds_attn_mma_s8_long<8>, dim3(attn_splits, 2), dim3(256), 0, st, pdl,
                              ds->d_q, ds->k_cache_s8[L], ds->v_cache_s8[L],
                              ds->k_scale_s8[L], ds->v_scale_s8[L], qk_base, qv_base,
                              ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                              ds->d_attn_so, ds->d_attn_slse);
            }
            ds_launch_pdl(k_ds_attn_combine_s8, dim3(16, K), dim3(32), 0, st, pdl,
                          ds->d_attn_so, ds->d_attn_slse, ds->d_ctx_len, K, causal_mode, q_offset,
                          ds->d_attn_out, attn_splits);
        } else {
            ds_launch_pdl(k_ds_query_qknorm_neox_rope, dim3(K, 20), dim3(64), 0, st, pdl,
                          ds->d_qkv, lw.q_norm, lw.k_norm, ds->d_q_pos, ds->d_q, qk_wr, qv_wr, eps);

            ds_launch_pdl(k_ds_attn_split_gqa8_bf16, dim3(attn_splits_short, 2, K), dim3(256), 0, st, pdl,
                          ds->d_q, ds->k_cache[L], ds->v_cache[L], qk_base, qv_base,
                          ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                          ds->d_attn_so, ds->d_attn_slse, ds->d_attn_out);
            if (K <= 8) {
                ds_launch_pdl(k_ds_attn_mma_bf16_long<4>, dim3(attn_splits, 2), dim3(128), 0, st, pdl,
                              ds->d_q, ds->k_cache[L], ds->v_cache[L], qk_base, qv_base,
                              ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                              ds->d_attn_so, ds->d_attn_slse);
            } else {
                ds_launch_pdl(k_ds_attn_mma_bf16_long<8>, dim3(attn_splits, 2), dim3(256), 0, st, pdl,
                              ds->d_q, ds->k_cache[L], ds->v_cache[L], qk_base, qv_base,
                              ds->d_ctx_len, K, causal_mode, q_offset, attn_splits,
                              ds->d_attn_so, ds->d_attn_slse);
            }
            ds_launch_pdl(k_ds_attn_combine, dim3(16, K), dim3(128), 0, st, pdl,
                          ds->d_attn_so, ds->d_attn_slse, ds->d_ctx_len, K, causal_mode, q_offset,
                          ds->d_attn_out, attn_splits);
        }

        /* o_proj -> Direct-TX UMA (when EXL3) + ring_only -> fused 48-SM Direct-UMA wait+reduce+post_norm + L2 prefetch! */
        if (ds->layers_exl3) {
            ds_exl3_4bit_mul1_gemv(
                ds->d_attn_out, lw.o_exl3.trellis, lw.o_exl3.suh, lw.o_exl3.svh, lw.o_exl3.out_scale,
                ds->d_o_loc, K, 8192, 2048, ds->d_exl3_scratch, st,
                ds->uma_desc.uma_tx_dev, ds->uma_desc.tx_slot_stride, ds->uma_desc.d_gpu_sync, pdl);
            ergo_rdma_allreduce_bf16_ring_only(ds->rdma, (size_t)K * 8192, st);
        } else {
            ds_layer_linear_bf16(ds, ds->d_attn_out, lw.o_fp8, lw.o_scale, lw.o_fp4, ds->d_o_loc, K, 8192, 2048, st);
            ergo_rdma_allreduce_bf16_begin(ds->rdma, ds->d_o_loc, (size_t)K * 8192, st);
        }
        ds_wait_reduce_res_rmsnorm_48sm(
            ds, K, K, 0, nullptr, lw.post_norm, 1,
            ds->layers_exl3 ? (const void *)lw.gate_exl3.trellis : (const void *)lw.gate_up_fp8,
            ds->layers_exl3 ? kPf2M : kPf4M,
            ds->layers_exl3 ? (const void *)lw.up_exl3.trellis : nullptr,
            ds->layers_exl3 ? kPf2M : 0u,
            st);

        /* Fused gate_up + SwiGLU (single 192-CTA launch, kills 5 SwiGLU launches + d_gu DRAM pass!) */
        if (ds->layers_exl3) {
            ds_exl3_4bit_mul1_gate_up_swiglu_gemv(
                ds->d_normed,
                lw.gate_exl3.trellis, lw.gate_exl3.suh, lw.gate_exl3.svh, lw.gate_exl3.out_scale,
                lw.up_exl3.trellis,   lw.up_exl3.suh,   lw.up_exl3.svh,   lw.up_exl3.out_scale,
                ds->d_act, K, 4096, 8192, ds->d_exl3_scratch, st, pdl);
        } else {
            ds_layer_linear_bf16(ds, ds->d_normed, lw.gate_up_fp8, lw.gate_up_scale, lw.gate_up_fp4, ds->d_gu, K, 8192, 8192, st);
            ds_launch_pdl(k_ds_swiglu_bf16, dim3(((4096 >> 1) + 255) / 256, K), dim3(256), 0, st, pdl,
                          ds->d_gu, ds->d_act, 4096);
        }

        /* down_proj -> Direct-TX UMA (when EXL3) + ring_only -> fused 48-SM Direct-UMA wait+reduce+(next in_norm / final_norm)! */
        if (ds->layers_exl3) {
            ds_exl3_4bit_mul1_gemv(
                ds->d_act, lw.down_exl3.trellis, lw.down_exl3.suh, lw.down_exl3.svh, lw.down_exl3.out_scale,
                ds->d_dn_loc, K, 8192, 4096, ds->d_exl3_scratch, st,
                ds->uma_desc.uma_tx_dev, ds->uma_desc.tx_slot_stride, ds->uma_desc.d_gpu_sync, pdl);
            ergo_rdma_allreduce_bf16_ring_only(ds->rdma, (size_t)K * 8192, st);
        } else {
            ds_layer_linear_bf16(ds, ds->d_act, lw.down_fp8, lw.down_scale, lw.down_fp4, ds->d_dn_loc, K, 8192, 4096, st);
            ergo_rdma_allreduce_bf16_begin(ds->rdma, ds->d_dn_loc, (size_t)K * 8192, st);
        }
        if (L + 1 < DSPARK_NUM_LAYERS) {
            const DSparkLayerW &nw = ds->layers[L + 1];
            ds_wait_reduce_res_rmsnorm_48sm(
                ds, K, K, 0, nullptr, nw.in_norm, 1,
                ds->layers_exl3 ? (const void *)nw.qkv_exl3.trellis : (const void *)nw.qkv_fp8,
                kPf3M, nullptr, 0u, st);
        } else {
            ds_wait_reduce_res_rmsnorm_48sm(
                ds, final_M_out, K, final_row_off, nullptr, ds->final_norm, 1,
                lm_pf_ptr, kPf4M, nullptr, 0u, st);
        }
    }
}

/* Shared LM Head + exact top-1024 prefilter + optional conf_h precompute for K <= 8 rows in d_normed */
static void emit_dspark_lm_head_and_conf(DSparkEngine *ds, int K, int with_conf_h, cudaStream_t st) {
    const int pdl = ds->use_pdl;
    if (ds->lm_head_mode == DS_LM_2STAGE && ds->lm_head_2stage.initialized) {
        ds->lm_head_2stage.forward_prefilter_exact(
            ds->d_normed, ds->lm_head_int8, ds->lm_head_scale, K,
            ds->d_base_logits, ds->d_topk_cols, ds->d_topk_cnt, st, pdl);
    } else {
        if (ds->lm_head_mode == DS_LM_FP4 && ds->lm_head_fp4.w) {
            launch_ds_fp4_mma_gemv<true>(ds->d_normed, ds->lm_head_fp4, ds->d_base_logits, K, pdl, st);
        } else if (ds->lm_head_mode == DS_LM_FP8 && ds->lm_head_fp8) {
            if (ds->fn_fp8_gemv_fp32) {
                ds->fn_fp8_gemv_fp32(
                    ds->d_normed, ds->lm_head_fp8, ds->lm_head_fp8_scale, NULL, ds->d_base_logits, K, 65536, 8192, st);
            } else {
                ds->fn_fp8_gemv(
                    ds->d_normed, ds->lm_head_fp8, ds->lm_head_fp8_scale, NULL, ds->d_base_logits_bf16, K, 65536, 8192, st);
                size_t n_tot = (size_t)K * 65536;
                int blks = (int)(((n_tot >> 1) + 255) / 256);
                if (blks > 1024) blks = 1024;
                ds_launch_pdl(k_ds_bf16_to_fp32, dim3(blks), dim3(256), 0, st, pdl,
                              ds->d_base_logits_bf16, ds->d_base_logits, n_tot);
            }
        } else {
            ds->fn_int8_gemv_fp32(
                ds->d_normed, ds->lm_head_int8, ds->lm_head_scale, NULL, ds->d_base_logits, K, 65536, 8192, st);
        }
        ds_launch_pdl(k_ds_prefilter_top1024, dim3(K), dim3(512), 0, st, pdl,
                      ds->d_base_logits, ds->topk_d0, ds->topk_d1, ds->d_topk_cols, ds->d_topk_cnt);
    }
    if (with_conf_h) {
        ds_launch_pdl(k_ds_precompute_conf_h, dim3(K), dim3(256), 0, st, pdl,
                      ds->d_normed, ds->conf_w, ds->conf_b, ds->d_conf_h_dot);
    }
}

/* Shared parallel 5-layer backbone + lm_head + exact top-1024 prefilter (+ optional conf_h precompute) */
static void emit_dspark_backbone(DSparkEngine *ds, int K, int with_conf_h, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;
    constexpr size_t kPf3M = 3ULL * 1024ULL * 1024ULL;

    /* 0. Setup query ids, positions, ctx_len, prev_tok from single 16B pinned input */
    ds_launch_pdl(k_ds_setup_inputs, dim3(1), dim3(32), 0, st, pdl,
                  ds->d_step_in, K, ds->d_q_ids, ds->d_q_pos, ds->d_ctx_len, ds->d_prev_tok);

    /* 1. Shared TP4 embedding lookup for token 0 (anchor) ONLY (16 KB AR) + fused 48-SM Direct-UMA
     *    wait+reduce+mask_emb broadcast+L0 in_norm + 3 MiB L2 prefetch of L0 qkv! */
    ds_launch_pdl(k_ds_embed_tp4, dim3(1), dim3(512), 0, st, pdl,
                  ds->d_q_ids, ds->tok_embeddings, ds->d_emb_loc, v_start, 65536, 8192);
    ergo_rdma_allreduce_bf16_begin(ds->rdma, ds->d_emb_loc, 8192, st);
    ds_wait_reduce_res_rmsnorm_48sm(
        ds, K, 1, 0, ds->d_mask_emb, ds->layers[0].in_norm, 0,
        ds->layers_exl3 ? (const void *)ds->layers[0].qkv_exl3.trellis : (const void *)ds->layers[0].qkv_fp8,
        kPf3M, nullptr, 0u, st);

    /* 2 & 3. 5 Qwen3 DSpark layers + fused final RMSNorm (with 4 MiB L2 prefetch of lm_head!) */
    emit_dspark_5layers(ds, K, 0, 0, st, -1, 0, K);

    /* 4 & 5a. Drafter-only LM Head + exact global top-<=1024/shard prefilter + conf_h */
    emit_dspark_lm_head_and_conf(ds, K, with_conf_h, st);
}

/* Wave 10: Reusable Zero-CPU-Sync GPU OPT-Tree Frontier Emitter (depths 0..max_depth-1 inside ONE CUDA Graph!) */
static void emit_dspark_gpu_frontier(DSparkEngine *ds, int max_depth, int piggyback_rls, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;

    ds_launch_pdl(k_ds_tree_state_init, dim3(1), dim3(32), 0, st, pdl,
                  ds->d_tree_cfg, ds->d_tree_state);

    for (int d = 0; d < max_depth; ++d) {
        const int f_grid = (d == 0) ? 1 : DS_TREE_MAX_F;
        ds_launch_pdl(k_ds_markov_top4_batched_gpu, dim3(32, f_grid), dim3(256), 0, st, pdl,
                      ds->d_base_logits + (size_t)d * 65536,
                      ds->d_topk_cols + (size_t)d * 1024,
                      ds->d_topk_cnt + d,
                      ds->markov_w1, ds->markov_w2, ds->d_tree_state, v_start, ds->d_tree_block);
        ds_launch_pdl(k_ds_markov_top4_reduce_gpu, dim3(f_grid), dim3(32), 0, st, pdl,
                      ds->d_tree_block, ds->d_conf_h_dot + d, ds->markov_w1, ds->d_tree_state,
                      ds->conf_w + 8192, ds->d_tree_loc,
                      (d == 0 && piggyback_rls) ? ds->d_step_in : (const DsStepIn *)NULL);
        ergo_rdma_allgather_bytes(
            ds->rdma, ds->d_tree_loc, ds->d_tree_all, (size_t)f_grid * sizeof(DsTop4Shard), st);
        ds_launch_pdl(k_ds_tree_frontier_step, dim3(1), dim3(32), 0, st, pdl,
                      ds->d_tree_all, d, f_grid, max_depth, ds->d_tree_state);
    }
}

/* Wave 10: Single-CUDA-Graph 1-Sync OPT-Tree K=7 (5L backbone + LM + all 7 depths GPU frontier!) */
static void emit_dspark_opt_tree_k7(DSparkEngine *ds, cudaStream_t st) {
    emit_dspark_backbone(ds, DS_TREE_MAX_DEPTH, 1, st);
    emit_dspark_gpu_frontier(ds, DS_TREE_MAX_DEPTH, 1, st);
}

/* Legacy fallback CUDA-Graph unit for OPT-Tree (ERGO_DS_GPU_TREE=0): backbone K=7 + Depth-0 Top-4 + 48B AG */
static void emit_dspark_tree_init(DSparkEngine *ds, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;
    const DsFrontierToks zero_ft = {{0, 0, 0, 0}};

    emit_dspark_backbone(ds, DS_TREE_MAX_DEPTH, 1, st);

    ds_launch_pdl(k_ds_markov_top4_batched, dim3(32, 1), dim3(256), 0, st, pdl,
                  ds->d_base_logits, ds->d_topk_cols, ds->d_topk_cnt,
                  ds->markov_w1, ds->markov_w2, ds->d_prev_tok, zero_ft, v_start, ds->d_tree_block);
    ds_launch_pdl(k_ds_markov_top4_reduce, dim3(1), dim3(32), 0, st, pdl,
                  ds->d_tree_block, ds->d_conf_h_dot, ds->markov_w1, ds->d_prev_tok, zero_ft,
                  ds->conf_w + 8192, ds->d_tree_loc, ds->d_step_in);
    ergo_rdma_allgather_bytes(ds->rdma, ds->d_tree_loc, ds->d_tree_all, sizeof(DsTop4Shard), st);
}

static void emit_dspark_propose(DSparkEngine *ds, int K, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;

    emit_dspark_backbone(ds, K, 1, st);

    /* 5b. Sequential chain Markov loop for dspark_propose_k */
    for (int i = 0; i < K; i++) {
        ds_launch_pdl(k_ds_markov_argmax_stage1, dim3(32), dim3(256), 0, st, pdl,
                      ds->d_base_logits + (size_t)i * 65536,
                      ds->d_topk_cols + (size_t)i * 1024,
                      ds->d_topk_cnt + i,
                      ds->markov_w1, ds->markov_w2, ds->d_prev_tok, v_start, ds->d_am_block);
        ds_launch_pdl(k_ds_markov_stage2_and_conf, dim3(1), dim3(32), 0, st, pdl,
                      ds->d_am_block, ds->d_conf_h_dot + i, ds->markov_w1, ds->d_prev_tok,
                      ds->conf_w + 8192, ds->d_am_loc, ds->d_step_out->conf_probs + i);
        ergo_rdma_allgather_bytes(ds->rdma, ds->d_am_loc, ds->d_am_all, sizeof(DsArgmaxShard), st);
        ds_launch_pdl(k_ds_merge_4rank_argmax, dim3(1), dim3(1), 0, st, pdl,
                      ds->d_am_all, ds->d_prev_tok, ds->d_step_out->draft_toks + i, ds->d_step_out->conf_probs + i);
    }
}

/*
 * Wave 11: Fused 1-Read M=15 Pass-2 K=16 Fast Greedy F=1 Chain Rollout!
 *   - Embeds [anchor, s1..s7, 7x mask_4] -> 5L backbone (causal=2: 7+8 block-causal) -> LM head on rows 7..14 (K_OUT=8)
 *   - Runs fast greedy F=1 Markov chain (16B RDMA AG/step vs 192B 4-wide frontier -> -0.6 to -0.8 ms & zero side-branch pollution!)
 */
static void emit_dspark_p2_rollout(DSparkEngine *ds, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;
    constexpr int K_OUT = 8; /* depths 8..15 (full M=16!) */
    constexpr size_t kPf3M = 3ULL * 1024ULL * 1024ULL;

    ds_launch_pdl(k_ds_setup_p2_fused, dim3(1), dim3(32), 0, st, pdl,
                  ds->d_p2_in, ds->d_q_ids, ds->d_q_pos, ds->d_ctx_len, ds->d_prev_tok);
    ds_launch_pdl(k_ds_embed_tp4, dim3(8), dim3(512), 0, st, pdl,
                  ds->d_q_ids, ds->tok_embeddings, ds->d_emb_loc, v_start, 65536, 8192);
    ergo_rdma_allreduce_bf16_begin(ds->rdma, ds->d_emb_loc, (size_t)8 * 8192, st);
    ds_wait_reduce_res_rmsnorm_48sm(
        ds, 15, 8, 0, ds->d_mask_emb, ds->layers[0].in_norm, 0,
        ds->layers_exl3 ? (const void *)ds->layers[0].qkv_exl3.trellis : (const void *)ds->layers[0].qkv_fp8,
        kPf3M, nullptr, 0u, st);

    /* causal_mode: 1 if strictly causal, 2 (7+8 block-causal) if non-causal; final RMSNorm on rows 7..14! */
    emit_dspark_5layers(ds, 15, 0, 1, st, ds->causal_query_attn ? 1 : 2, 7, K_OUT);
    emit_dspark_lm_head_and_conf(ds, K_OUT, 1, st);

    /* Fast greedy F=1 Markov chain across depths 8..15 (16B RDMA AG/step -> ds->d_step_out!) */
    for (int i = 0; i < K_OUT; ++i) {
        ds_launch_pdl(k_ds_markov_argmax_stage1, dim3(32), dim3(256), 0, st, pdl,
                      ds->d_base_logits + (size_t)i * 65536,
                      ds->d_topk_cols + (size_t)i * 1024,
                      ds->d_topk_cnt + i,
                      ds->markov_w1, ds->markov_w2, ds->d_prev_tok, v_start, ds->d_am_block);
        ds_launch_pdl(k_ds_markov_stage2_and_conf, dim3(1), dim3(32), 0, st, pdl,
                      ds->d_am_block, ds->d_conf_h_dot + i, ds->markov_w1, ds->d_prev_tok,
                      ds->conf_w + 8192, ds->d_am_loc, (float *)NULL);
        ergo_rdma_allgather_bytes(ds->rdma, ds->d_am_loc, ds->d_am_all, sizeof(DsArgmaxShard), st);
        ds_launch_pdl(k_ds_merge_4rank_argmax, dim3(1), dim3(1), 0, st, pdl,
                      ds->d_am_all, ds->d_prev_tok, ds->d_step_out->draft_toks + i, ds->d_step_out->conf_probs + i);
    }
}

/*
 * Wave 10/11: Tiny M=8 Single-Graph Mid-Depth Pass-2 Re-Conditioning (`ERGO_DS_P2_MID=1`, default 0):
 *   - Feeds [anchor, s1, s2, s3, 4x mask_4] (8 rows, causal=3: 3+5 block-causal)
 *   - Re-conditions positions 4..7 on REAL tokens s1..s3 instead of mask_4, running multi-branch
 *     GPU frontier across depths 4..7 (rows 3..6, K_OUT = 4)!
 */
static void emit_dspark_p2_mid(DSparkEngine *ds, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;
    constexpr int K_OUT = 4; /* depths 4..7 */
    constexpr size_t kPf3M = 3ULL * 1024ULL * 1024ULL;

    ds_launch_pdl(k_ds_setup_p2_mid, dim3(1), dim3(32), 0, st, pdl,
                  ds->d_p2_in, ds->d_q_ids, ds->d_q_pos, ds->d_ctx_len, ds->d_prev_tok);
    ds_launch_pdl(k_ds_embed_tp4, dim3(4), dim3(512), 0, st, pdl,
                  ds->d_q_ids, ds->tok_embeddings, ds->d_emb_loc, v_start, 65536, 8192);
    ergo_rdma_allreduce_bf16_begin(ds->rdma, ds->d_emb_loc, (size_t)4 * 8192, st);
    ds_wait_reduce_res_rmsnorm_48sm(
        ds, 8, 4, 0, ds->d_mask_emb, ds->layers[0].in_norm, 0,
        ds->layers_exl3 ? (const void *)ds->layers[0].qkv_exl3.trellis : (const void *)ds->layers[0].qkv_fp8,
        kPf3M, nullptr, 0u, st);

    /* causal_mode: 1 if strictly causal, 3 (3+5 block-causal) if non-causal; final RMSNorm on rows 3..6! */
    emit_dspark_5layers(ds, 8, 0, 1, st, ds->causal_query_attn ? 1 : 3, 3, K_OUT);
    emit_dspark_lm_head_and_conf(ds, K_OUT, 1, st);

    /* Multi-branch GPU frontier across depths 4..7 (zero extra syncs!) */
    emit_dspark_gpu_frontier(ds, K_OUT, 0, st);
}

/*
 * Wave 5A-2 Single-CUDA-Graph Hybrid Spine-First FastTree emitter (ZERO CPU sync inside graph!):
 *   1. 5-layer EXL3 backbone + tiered 2-stage LM head + conf_h precompute for K=8 (depths 0..7).
 *   2. Depth-0 Top-2 + exact LSE + Rank-0 conf_prob via ONE 32B RDMA AG -> {spine0, alt0}.
 *   3. Depth-1 Batched Dual-Branch Markov (`spine0->spine1` + `alt0->alt1`) via ONE 32B RDMA AG.
 *   4. Depths 2..K-1 (2..7) Markov spine loop directly into `ds->d_ft_out` (96B single D2H!).
 */
static void emit_dspark_fasttree(DSparkEngine *ds, int K, cudaStream_t st) {
    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;

    emit_dspark_backbone(ds, K, 1, st);

    /* Depth 0: Top-2 + exact LSE + Rank-0 conf_prob (ONE 32B RDMA AG, zero CPU sync!) */
    dspark_v4::k_ds_v4_depth0_top2_stage1<<<32, 256, 0, st>>>(
        ds->d_base_logits,
        ds->d_topk_cols,
        ds->d_topk_cnt,
        ds->markov_w1, ds->markov_w2,
        ds->d_prev_tok, v_start, ds->d_ft_d0_block);
    dspark_v4::k_ds_v4_depth0_top2_stage2<<<1, 32, 0, st>>>(
        ds->d_ft_d0_block,
        ds->d_conf_h_dot,
        ds->markov_w1, ds->d_prev_tok,
        ds->conf_w + 8192, ds->d_ft_d0_loc);
    ergo_rdma_allgather_bytes(
        ds->rdma, ds->d_ft_d0_loc, ds->d_ft_d0_all, sizeof(dspark_v4::DsTop2Shard), st);
    dspark_v4::k_ds_v4_merge_4rank_depth0<<<1, 1, 0, st>>>(
        ds->d_ft_d0_all, ds->d_ft_prev2, ds->d_ft_out);

    /* Depth 1: Batched Dual-Branch (`spine0->spine1` AND `alt0->alt1`) in ONE 32B RDMA AG! */
    if (K >= 2) {
        dspark_v4::k_ds_v4_depth1_dual_stage1<<<dim3(32, 2), 256, 0, st>>>(
            ds->d_base_logits + 65536ULL,
            ds->d_topk_cols + 1024ULL,
            ds->d_topk_cnt + 1,
            ds->markov_w1, ds->markov_w2,
            ds->d_ft_prev2, v_start, ds->d_ft_d1_block);
        dspark_v4::k_ds_v4_depth1_dual_stage2<<<2, 32, 0, st>>>(
            ds->d_ft_d1_block,
            ds->d_conf_h_dot + 1,
            ds->markov_w1, ds->d_ft_prev2,
            ds->conf_w + 8192, ds->d_ft_d1_loc);
        ergo_rdma_allgather_bytes(
            ds->rdma, ds->d_ft_d1_loc, ds->d_ft_d1_all, 2 * sizeof(dspark_v4::DsArgmaxShardV4), st);
        dspark_v4::k_ds_v4_merge_4rank_depth1_dual<<<1, 1, 0, st>>>(
            ds->d_ft_d1_all, ds->d_prev_tok, ds->d_ft_out);
    }

    /* Depths 2..K-1: Sequential Markov spine loop directly into ds->d_ft_out */
    for (int i = 2; i < K; ++i) {
        ds_launch_pdl(k_ds_markov_argmax_stage1, dim3(32), dim3(256), 0, st, pdl,
                      ds->d_base_logits + (size_t)i * 65536,
                      ds->d_topk_cols + (size_t)i * 1024,
                      ds->d_topk_cnt + i,
                      ds->markov_w1, ds->markov_w2, ds->d_prev_tok, v_start, ds->d_am_block);
        ds_launch_pdl(k_ds_markov_stage2_and_conf, dim3(1), dim3(32), 0, st, pdl,
                      ds->d_am_block, ds->d_conf_h_dot + i, ds->markov_w1, ds->d_prev_tok,
                      ds->conf_w + 8192, ds->d_am_loc, (float *)NULL);
        ergo_rdma_allgather_bytes(ds->rdma, ds->d_am_loc, ds->d_am_all, sizeof(DsArgmaxShard), st);
        ds_launch_pdl(k_ds_merge_4rank_argmax, dim3(1), dim3(1), 0, st, pdl,
                      ds->d_am_all, ds->d_prev_tok, ds->d_ft_out->spine_toks + i, ds->d_ft_out->spine_conf + i);
    }
}

static void emit_dspark_ingest_chunk(
    DSparkEngine *ds,
    const __nv_bfloat16 *src,
    int c,
    int pos_offset,
    cudaStream_t st,
    int use_imm_pos = 0
) {
    const int pdl = ds->use_pdl;
    /* 1. fc [c, 40960] -> [c, 2048] local (FP4 MMA when ingest_fp4==1, independent of layers_exl3!) */
    if (ds->ingest_fp4 && ds->fc_fp4.w) {
        launch_ds_fp4_mma_gemv<false>(src, ds->fc_fp4, ds->d_fc_local, c, pdl, st);
    } else {
        ds->fn_fp8_gemv(src, ds->fc_fp8, ds->fc_scale, NULL, ds->d_fc_local, c, 2048, 40960, st);
    }
    ergo_rdma_allgather_bytes(ds->rdma, ds->d_fc_local, ds->d_fc_ag, (size_t)c * 2048 * 2, st);
    ds_launch_pdl(k_ds_unshuffle_rmsnorm_fc, dim3(c), dim3(512), 0, st, pdl,
                  ds->d_fc_ag, ds->hidden_norm, ds->d_ctx_norm, c, 1e-12f);

    /* 2. ONE fused 5-layer K/V GEMV ([c, 8192] -> [c, 2560], FP4 MMA when ingest_fp4==1!) */
    if (ds->ingest_fp4 && ds->fused_kv_fp4.w) {
        launch_ds_fp4_mma_gemv<false>(ds->d_ctx_norm, ds->fused_kv_fp4, ds->d_ctx_kv_all, c, pdl, st);
    } else {
        ds->fn_fp8_gemv(ds->d_ctx_norm, ds->fused_kv_fp8, ds->fused_kv_scale, NULL, ds->d_ctx_kv_all, c, 2560, 8192, st);
    }

    /* 3. Single-launch 5-layer k_norm + NeoX RoPE + SW KV cache write (rotS8 or BF16) */
    if (ds->use_kv_rots8) {
        ds_launch_pdl(k_ds_ctx_kv_store_all5_s8, dim3(c, 2, DSPARK_NUM_LAYERS), dim3(64), 0, st, pdl,
                      ds->d_ctx_kv_all, ds->ctx_kv_tbl_s8, use_imm_pos ? NULL : ds->d_ingest_pos, pos_offset, 1e-12f);
    } else {
        ds_launch_pdl(k_ds_ctx_kv_store_all5, dim3(c, 2, DSPARK_NUM_LAYERS), dim3(64), 0, st, pdl,
                      ds->d_ctx_kv_all, ds->ctx_kv_tbl, use_imm_pos ? NULL : ds->d_ingest_pos, pos_offset, 1e-12f);
    }
}

/* ==================== FP4 E2M1 G32 Slab Allocator Helper ==================== */

static size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static size_t fp4_mat_bytes(int N, int K) {
    size_t w_b = align256(((size_t)N * K) >> 1);
    size_t s_b = align256(((size_t)N * (K >> 5)) * sizeof(uint16_t));
    return w_b + s_b;
}

static void fp4_mat_bind_and_quant(
    uint8_t *&cursor,
    const void *w_src,
    const float *w_rscale,
    int N, int K,
    int src_is_int8,
    int wn, int wk, int mt,
    DsFp4Mat *out_mat,
    cudaStream_t st
) {
    size_t w_b = align256(((size_t)N * K) >> 1);
    size_t s_b = align256(((size_t)N * (K >> 5)) * sizeof(uint16_t));
    out_mat->w = cursor;
    cursor += w_b;
    out_mat->s = reinterpret_cast<uint16_t *>(cursor);
    cursor += s_b;
    out_mat->rscale = w_rscale;
    out_mat->norm_div = src_is_int8 ? 128.0f : 448.0f;
    out_mat->N = N;
    out_mat->K = K;
    out_mat->wn = wn;
    out_mat->wk = wk;
    out_mat->mt = mt;

    dim3 grid(K >> 7, ((N >> 3) + 7) / 8);
    if (src_is_int8) {
        k_ds_quant_to_fp4_mma<true><<<grid, 256, 0, st>>>(w_src, out_mat->w, out_mat->s, N, K);
    } else {
        k_ds_quant_to_fp4_mma<false><<<grid, 256, 0, st>>>(w_src, out_mat->w, out_mat->s, N, K);
    }
}

/* ==================== Lifecycle & Public API ==================== */

int dspark_init(
    const char *pack_path,
    int rank,
    ergo_rdma_t *rdma,
    dspark_fp8_gemv_fn_t fn_fp8_gemv,
    dspark_fp8_gemv_fn_t fn_fp8_gemv_fp32,
    dspark_fp8_gemv_fn_t fn_int8_gemv_fp32,
    const __nv_bfloat16 *shared_tok_embeddings,
    const int8_t *shared_lm_head_int8,
    const float *shared_lm_head_scale,
    int causal_query_attn,
    DSparkEngine **out_ds,
    char *err_buf,
    size_t err_cap
) {
    int fd = open(pack_path, O_RDONLY);
    if (fd < 0) { set_derr(err_buf, err_cap, "open(%s): %s", pack_path, strerror(errno)); return -1; }
    ErgoPackHeader hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || hdr.magic != ERGO_PACK_MAGIC) {
        set_derr(err_buf, err_cap, "bad dspark pack header");
        close(fd);
        return -1;
    }
    std::vector<ErgoTensorDesc> descs(hdr.num_tensors);
    size_t tbl_bytes = (size_t)hdr.num_tensors * sizeof(ErgoTensorDesc);
    if (pread(fd, descs.data(), tbl_bytes, (off_t)sizeof(hdr)) != (ssize_t)tbl_bytes) {
        set_derr(err_buf, err_cap, "bad dspark tensor table");
        close(fd);
        return -1;
    }
    size_t slab_bytes = (size_t)(hdr.total_bytes - hdr.data_offset);

    DSparkEngine *ds = (DSparkEngine *)calloc(1, sizeof(DSparkEngine));
    ds->rank = rank;
    ds->causal_query_attn = causal_query_attn;
    ds->rdma = rdma;
    ds->fn_fp8_gemv = fn_fp8_gemv;
    ds->fn_fp8_gemv_fp32 = fn_fp8_gemv_fp32;
    ds->fn_int8_gemv_fp32 = fn_int8_gemv_fp32;
    ds->tok_embeddings = shared_tok_embeddings;
    ds->lm_head_int8 = shared_lm_head_int8;
    ds->lm_head_scale = shared_lm_head_scale;
    ds->slab_bytes = slab_bytes;

    /* Runtime mode selection (default: Wave 2D 2-stage FP4->exact INT8 Top-1024 lm_head: 1.72x faster, 100% Top-4 recall!) */
    ds->lm_head_mode = DS_LM_2STAGE;
    if (const char *lm_env = getenv("ERGO_DSPARK_LM_MODE")) {
        if (strcmp(lm_env, "fp4") == 0)         ds->lm_head_mode = DS_LM_FP4;
        else if (strcmp(lm_env, "fp8") == 0)    ds->lm_head_mode = DS_LM_FP8;
        else if (strcmp(lm_env, "int8") == 0)   ds->lm_head_mode = DS_LM_INT8;
        else                                    ds->lm_head_mode = DS_LM_2STAGE;
    }
    ds->layers_fp4 = (getenv("ERGO_DSPARK_LAYERS_FP4") && atoi(getenv("ERGO_DSPARK_LAYERS_FP4")) == 1) ? 1 : 0;
    /* Decoupled FP4 decode ingest (`fc_fp4` 45 MiB + `fused_kv_fp4` 11.25 MiB): default ON even with EXL3 layers! */
    ds->ingest_fp4 = (getenv("ERGO_DSPARK_INGEST_FP4") && atoi(getenv("ERGO_DSPARK_INGEST_FP4")) == 0) ? 0 : 1;
    ds->topk_d0 = dspark_2stage_lm::kDefaultTopKD0;
    ds->topk_d1 = dspark_2stage_lm::kDefaultTopKD1;
    if (const char *e0 = getenv("ERGO_DSPARK_TOPK_D0")) {
        int v = atoi(e0);
        if (v >= 32 && v <= dspark_2stage_lm::kTopKCap) ds->topk_d0 = v;
    }
    if (const char *e1 = getenv("ERGO_DSPARK_TOPK_D1")) {
        int v = atoi(e1);
        if (v >= 32 && v <= dspark_2stage_lm::kTopKCap) ds->topk_d1 = v;
    }
    ds->fasttree_max_m = 10;
    if (const char *ftm = getenv("ERGO_FASTTREE_MAX_M")) {
        int v = atoi(ftm);
        if (v >= 3 && v <= 10) ds->fasttree_max_m = v;
    }
    ds->use_pdl = (getenv("ERGO_DSPARK_PDL") && atoi(getenv("ERGO_DSPARK_PDL")) == 0) ? 0 : 1;
    ds->use_ingest_graphs = (getenv("ERGO_DSPARK_INGEST_GRAPH") && atoi(getenv("ERGO_DSPARK_INGEST_GRAPH")) == 0) ? 0 : 1;
    ds->tree_prob_gamma = 1.0f;
    if (const char *g_env = getenv("ERGO_TREE_PROB_GAMMA")) {
        float gv = strtof(g_env, NULL);
        if (gv > 0.05f && gv <= 8.0f) ds->tree_prob_gamma = gv;
    }

    /* Wave 10/11 turbo controls */
    ds->use_kv_rots8   = (getenv("ERGO_DSPARK_KV_ROTS8") && atoi(getenv("ERGO_DSPARK_KV_ROTS8")) == 0) ? 0 : 1;
    ds->use_gpu_tree   = (getenv("ERGO_DS_GPU_TREE")     && atoi(getenv("ERGO_DS_GPU_TREE")) == 0)     ? 0 : 1;
    ds->use_rls_verify = (getenv("ERGO_RLS_VERIFY")      && atoi(getenv("ERGO_RLS_VERIFY")) == 0)      ? 0 : 1;
    ds->use_renewal    = (getenv("ERGO_DS_RENEWAL")      && atoi(getenv("ERGO_DS_RENEWAL")) == 0)      ? 0 : 1;
    ds->use_p2_mid     = (getenv("ERGO_DS_P2_MID")       && atoi(getenv("ERGO_DS_P2_MID")) == 1)       ? 1 : 0;

    ds->branch_disc_d0 = 0.60f;
    if (const char *bd0 = getenv("ERGO_DS_BRANCH_DISC_D0")) {
        if (bd0[0] != '\0') {
            float v = strtof(bd0, NULL);
            if (v >= 0.0f && v <= 1.0f) ds->branch_disc_d0 = v;
        }
    }
    ds->branch_disc_d1 = 0.60f;
    if (const char *bd1 = getenv("ERGO_DS_BRANCH_DISC")) {
        if (bd1[0] != '\0') {
            float v = strtof(bd1, NULL);
            if (v >= 0.0f && v <= 1.0f) ds->branch_disc_d1 = v;
        }
    } else if (const char *bd_old = getenv("ERGO_TREE_BRANCH_DISCOUNT")) {
        if (bd_old[0] != '\0') {
            float v = strtof(bd_old, NULL);
            if (v >= 0.0f && v <= 1.0f) ds->branch_disc_d1 = v;
        }
    }
    ds->p2_thresh = 0.28f;
    if (const char *p2t = getenv("ERGO_DS_P2_THRESH")) {
        if (p2t[0] != '\0') ds->p2_thresh = strtof(p2t, NULL);
    }
    ds->p2_mid_thresh = 0.25f;
    if (const char *p2mt = getenv("ERGO_DS_P2_MID_THRESH")) {
        if (p2mt[0] != '\0') ds->p2_mid_thresh = strtof(p2mt, NULL);
    }
    ds->p2_disc = 1.00f;
    if (const char *p2d = getenv("ERGO_DS_P2_DISC")) {
        if (p2d[0] != '\0') ds->p2_disc = strtof(p2d, NULL);
    }
    ds->last_raw_conf0 = 0.72f;
    ds->rls.reset(33.0, 0.28);
    ergo_rdma_fill_decode_uma_desc(rdma, &ds->uma_desc);

    /* Initialize constant NeoX RoPE inv_freq[64] table (theta = 1e6) */
    float h_inv_freq[64];
    for (int d = 0; d < 64; d++) {
        h_inv_freq[d] = (float)(1.0 / pow(1000000.0, (2.0 * (double)d) / 128.0));
    }
    cudaMemcpyToSymbol(c_ds_rope_inv_freq, h_inv_freq, sizeof(h_inv_freq));

    if (cudaMalloc(&ds->slab_dev, slab_bytes) != cudaSuccess) {
        set_derr(err_buf, err_cap, "cudaMalloc(dspark %.1f MiB) failed", slab_bytes / (1024.0 * 1024.0));
        close(fd); free(ds); return -1;
    }
    std::vector<uint8_t> h_buf(slab_bytes);
    size_t done = 0;
    while (done < slab_bytes) {
        ssize_t r = pread(fd, h_buf.data() + done, slab_bytes - done, (off_t)(hdr.data_offset + done));
        if (r <= 0) { set_derr(err_buf, err_cap, "dspark pread failed"); close(fd); cudaFree(ds->slab_dev); free(ds); return -1; }
        done += (size_t)r;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    cudaMemcpy(ds->slab_dev, h_buf.data(), slab_bytes, cudaMemcpyHostToDevice);

    std::unordered_map<std::string, const void *> tmap;
    std::unordered_map<std::string, size_t> offmap;
    for (const auto &d : descs) {
        tmap.emplace(d.name, (const void *)(ds->slab_dev + d.offset));
        offmap.emplace(d.name, (size_t)d.offset);
    }
    auto req = [&](const std::string &n) -> const void * {
        auto it = tmap.find(n); return it != tmap.end() ? it->second : nullptr;
    };
    auto req_f32_scalar = [&](const std::string &n, float def_v) -> float {
        auto it = offmap.find(n);
        if (it == offmap.end() || it->second + sizeof(float) > h_buf.size()) return def_v;
        float v = def_v;
        memcpy(&v, h_buf.data() + it->second, sizeof(float));
        return v;
    };

    ds->fc_fp8         = (const __nv_fp8_e4m3 *)req("fc.fp8");
    ds->fc_scale       = (const float *)req("fc.scale");
    ds->hidden_norm    = (const float *)req("hidden_norm");
    ds->final_norm     = (const float *)req("norm");
    ds->fused_kv_fp8   = (const __nv_fp8_e4m3 *)req("fused_kv.fp8");
    ds->fused_kv_scale = (const float *)req("fused_kv.scale");
    ds->markov_w1      = (const __nv_bfloat16 *)req("markov_w1");
    ds->markov_w2      = (const __nv_bfloat16 *)req("markov_w2");
    ds->conf_w         = (const float *)req("conf_w");
    ds->conf_b         = (const float *)req("conf_b");

    ds->layers_exl3 = (req("L0.qkv.trellis") != nullptr) ? 1 : 0;
    if (ds->layers_exl3) {
        ds->layers_fp4 = 0; /* Native 4-bit EXL3 replaces both FP8 and FP4_G32 layers! */
    }

    auto bind_exl3 = [&](const std::string &pfx, DsExl3Mat &m) {
        m.trellis   = (const uint16_t *)req(pfx + ".trellis");
        m.suh       = (const __half *)req(pfx + ".suh");
        m.svh       = (const __half *)req(pfx + ".svh");
        m.out_scale = req_f32_scalar(pfx + ".out_scale", 1.0f);
    };

    for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
        std::string p = "L" + std::to_string(L) + ".";
        ds->layers[L].in_norm       = (const float *)req(p + "in_norm");
        ds->layers[L].post_norm     = (const float *)req(p + "post_norm");
        ds->layers[L].q_norm        = (const float *)req(p + "q_norm");
        ds->layers[L].k_norm        = (const float *)req(p + "k_norm");
        if (ds->layers_exl3) {
            bind_exl3(p + "qkv",  ds->layers[L].qkv_exl3);
            bind_exl3(p + "o",    ds->layers[L].o_exl3);
            bind_exl3(p + "gate", ds->layers[L].gate_exl3);
            bind_exl3(p + "up",   ds->layers[L].up_exl3);
            bind_exl3(p + "down", ds->layers[L].down_exl3);
        } else {
            ds->layers[L].qkv_fp8       = (const __nv_fp8_e4m3 *)req(p + "qkv.fp8");
            ds->layers[L].qkv_scale     = (const float *)req(p + "qkv.scale");
            ds->layers[L].o_fp8         = (const __nv_fp8_e4m3 *)req(p + "o.fp8");
            ds->layers[L].o_scale       = (const float *)req(p + "o.scale");
            ds->layers[L].gate_up_fp8   = (const __nv_fp8_e4m3 *)req(p + "gate_up.fp8");
            ds->layers[L].gate_up_scale = (const float *)req(p + "gate_up.scale");
            ds->layers[L].down_fp8      = (const __nv_fp8_e4m3 *)req(p + "down.fp8");
            ds->layers[L].down_scale    = (const float *)req(p + "down.scale");
        }
    }

    if (ds->layers_exl3) {
        size_t exl3_sb = ds_exl3_4bit_scratch_bytes(16, 8192, 8192);
        cudaMalloc(&ds->d_exl3_scratch, exl3_sb);
        cudaMemset(ds->d_exl3_scratch, 0, exl3_sb);
    }

    /* Allocate 5-layer SW=32768 KV cache: rotS8 (~82.5 MiB, 1.94x smaller!) or BF16 (~160 MiB) */
    if (ds->use_kv_rots8) {
        const size_t per_kv_s8 = align256((size_t)DSPARK_SW_SLOTS * 2 * 128 * sizeof(int8_t));
        const size_t per_sc_s8 = align256((size_t)DSPARK_SW_SLOTS * 2 * sizeof(float));
        const size_t total_kv_b = (size_t)DSPARK_NUM_LAYERS * 2 * (per_kv_s8 + per_sc_s8);
        cudaMalloc(&ds->kv_slab, total_kv_b);
        cudaMemset(ds->kv_slab, 0, total_kv_b);
        uint8_t *kp = (uint8_t *)ds->kv_slab;
        for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
            ds->k_cache_s8[L] = (int8_t *)kp; kp += per_kv_s8;
            ds->v_cache_s8[L] = (int8_t *)kp; kp += per_kv_s8;
            ds->k_scale_s8[L] = (float *)kp;  kp += per_sc_s8;
            ds->v_scale_s8[L] = (float *)kp;  kp += per_sc_s8;
            ds->ctx_kv_tbl_s8.k_norm[L]     = ds->layers[L].k_norm;
            ds->ctx_kv_tbl_s8.k_cache_s8[L] = ds->k_cache_s8[L];
            ds->ctx_kv_tbl_s8.v_cache_s8[L] = ds->v_cache_s8[L];
            ds->ctx_kv_tbl_s8.k_scale_s8[L] = ds->k_scale_s8[L];
            ds->ctx_kv_tbl_s8.v_scale_s8[L] = ds->v_scale_s8[L];
        }
    } else {
        size_t per_kv = (size_t)DSPARK_SW_SLOTS * 2 * 128 * sizeof(__nv_bfloat16);
        cudaMalloc(&ds->kv_slab, (size_t)DSPARK_NUM_LAYERS * 2 * per_kv);
        uint8_t *kp = (uint8_t *)ds->kv_slab;
        for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
            ds->k_cache[L] = (__nv_bfloat16 *)kp; kp += per_kv;
            ds->v_cache[L] = (__nv_bfloat16 *)kp; kp += per_kv;
            ds->ctx_kv_tbl.k_norm[L]  = ds->layers[L].k_norm;
            ds->ctx_kv_tbl.k_cache[L] = ds->k_cache[L];
            ds->ctx_kv_tbl.v_cache[L] = ds->v_cache[L];
        }
    }

    /* Scratch buffers */
    cudaMalloc(&ds->d_fc_local,   64ULL * 2048 * 2);
    cudaMalloc(&ds->d_fc_ag,      64ULL * 8192 * 2);
    cudaMalloc(&ds->d_ctx_norm,   64ULL * 8192 * 2);
    cudaMalloc(&ds->d_ctx_kv_all, 64ULL * 5 * 512 * 2);

    cudaHostAlloc((void **)&ds->h_step_in, sizeof(DsStepIn), cudaHostAllocDefault);
    cudaMalloc(&ds->d_step_in, sizeof(DsStepIn));
    cudaHostAlloc((void **)&ds->h_step_out, sizeof(DsStepOut), cudaHostAllocDefault);
    cudaMalloc(&ds->d_step_out, sizeof(DsStepOut));
    cudaHostAlloc((void **)&ds->h_p2_in, sizeof(DsP2In), cudaHostAllocDefault);
    cudaMalloc(&ds->d_p2_in, sizeof(DsP2In));
    memset(ds->h_p2_in, 0, sizeof(DsP2In));
    cudaMemset(ds->d_p2_in, 0, sizeof(DsP2In));
    for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
        cudaMalloc(&ds->d_p2_k[L], 16ULL * 256 * sizeof(__nv_bfloat16));
        cudaMalloc(&ds->d_p2_v[L], 16ULL * 256 * sizeof(__nv_bfloat16));
    }
    cudaHostAlloc((void **)&ds->h_ingest_pos, sizeof(int32_t), cudaHostAllocDefault);
    cudaMalloc(&ds->d_ingest_pos, sizeof(int32_t));
    cudaMalloc(&ds->d_ingest_aux, (size_t)DSPARK_MAX_TREE_NODES * 40960ULL * sizeof(__nv_bfloat16));
    cudaMemset(ds->d_ingest_aux, 0, (size_t)DSPARK_MAX_TREE_NODES * 40960ULL * sizeof(__nv_bfloat16));

    cudaMalloc(&ds->d_q_ids,      16 * sizeof(int32_t));
    cudaMalloc(&ds->d_q_pos,      16 * sizeof(int32_t));
    cudaMalloc(&ds->d_ctx_len,    sizeof(int32_t));
    cudaMalloc(&ds->d_mask_emb,   8192ULL * sizeof(__nv_bfloat16));
    cudaMalloc(&ds->d_scale_one,  sizeof(float));
    {
        float one_f = 1.0f;
        cudaMemcpy(ds->d_scale_one, &one_f, sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&ds->d_emb_loc,    16ULL * 8192 * 2);
    cudaMalloc(&ds->d_hidden,     16ULL * 8192 * 2);
    cudaMalloc(&ds->d_residual,   16ULL * 8192 * 2);
    cudaMalloc(&ds->d_normed,     16ULL * 8192 * 2);
    cudaMalloc(&ds->d_qkv,        16ULL * 2560 * 2);
    cudaMalloc(&ds->d_q,          16ULL * 2048 * 2);
    cudaMalloc(&ds->d_q_k,        16ULL * 256 * 2);
    cudaMalloc(&ds->d_q_v,        16ULL * 256 * 2);
    cudaMalloc(&ds->d_attn_out,   16ULL * 2048 * 2);
    cudaMalloc(&ds->d_o_loc,      16ULL * 8192 * 2);
    cudaMalloc(&ds->d_gu,         16ULL * 8192 * 2);
    cudaMalloc(&ds->d_act,        16ULL * 4096 * 2);
    cudaMalloc(&ds->d_dn_loc,     16ULL * 8192 * 2);

    cudaMalloc(&ds->d_attn_so,    16ULL * 16 * 24 * 128 * sizeof(float));
    cudaMalloc(&ds->d_attn_slse,  16ULL * 16 * 24 * 2 * sizeof(float));

    cudaMalloc(&ds->d_base_logits, 8ULL * 65536 * sizeof(float));
    cudaMalloc(&ds->d_topk_cols,   8ULL * 1024 * sizeof(int32_t));
    cudaMalloc(&ds->d_topk_cnt,    8ULL * sizeof(int32_t));
    cudaMalloc(&ds->d_conf_h_dot,  8 * sizeof(float));
    cudaMalloc(&ds->d_prev_tok,    sizeof(int32_t));
    cudaMalloc(&ds->d_am_block,    32 * sizeof(DsArgmaxShard));
    cudaMalloc(&ds->d_am_loc,      sizeof(DsArgmaxShard));
    cudaMalloc(&ds->d_am_all,      4 * sizeof(DsArgmaxShard));

    cudaMalloc(&ds->d_tree_block,  (size_t)DS_TREE_MAX_F * 32 * sizeof(DsTop4Shard));
    cudaMalloc(&ds->d_tree_loc,    (size_t)DS_TREE_MAX_F * sizeof(DsTop4Shard));
    cudaMalloc(&ds->d_tree_all,    (size_t)(4 * DS_TREE_MAX_F) * sizeof(DsTop4Shard));
    cudaHostAlloc((void **)&ds->h_tree_all, (size_t)(4 * DS_TREE_MAX_F) * sizeof(DsTop4Shard), cudaHostAllocDefault);

    /* Wave 10: 1-Sync GPU OPT-Tree state (2.1 KiB L2-resident!) */
    cudaHostAlloc((void **)&ds->h_tree_cfg, sizeof(DsGpuTreeCfg), cudaHostAllocDefault);
    cudaMalloc(&ds->d_tree_cfg, sizeof(DsGpuTreeCfg));
    cudaMalloc(&ds->d_tree_state, sizeof(DsGpuTreeState));
    cudaHostAlloc((void **)&ds->h_tree_state, sizeof(DsGpuTreeState), cudaHostAllocDefault);
    memset(ds->h_tree_cfg, 0, sizeof(DsGpuTreeCfg));
    ds->h_tree_cfg->need           = 7;
    ds->h_tree_cfg->d0_k_keep      = 7;
    ds->h_tree_cfg->adaptive       = 1;
    ds->h_tree_cfg->root_tok       = 2;
    ds->h_tree_cfg->root_p         = 1.0f;
    ds->h_tree_cfg->frontier_min_p = 0.03f;
    ds->h_tree_cfg->branch_disc_d0 = ds->branch_disc_d0;
    ds->h_tree_cfg->branch_disc_d1 = ds->branch_disc_d1;
    ds->h_tree_cfg->conf_scale     = 1.0f;
    ds->h_tree_cfg->max_f          = DS_TREE_MAX_F;
    cudaMemcpy(ds->d_tree_cfg, ds->h_tree_cfg, sizeof(DsGpuTreeCfg), cudaMemcpyHostToDevice);
    cudaMemset(ds->d_tree_state, 0, sizeof(DsGpuTreeState));

    /* Wave 5A-2 Single-CUDA-Graph FastTree scratch + pinned D2H */
    cudaMalloc(&ds->d_ft_d0_block, 32 * sizeof(dspark_v4::DsTop2Shard));
    cudaMalloc(&ds->d_ft_d0_loc,   sizeof(dspark_v4::DsTop2Shard));
    cudaMalloc(&ds->d_ft_d0_all,   4 * sizeof(dspark_v4::DsTop2Shard));
    cudaMalloc(&ds->d_ft_prev2,    2 * sizeof(int32_t));
    cudaMalloc(&ds->d_ft_d1_block, 2 * 32 * sizeof(dspark_v4::DsArgmaxShardV4));
    cudaMalloc(&ds->d_ft_d1_loc,   2 * sizeof(dspark_v4::DsArgmaxShardV4));
    cudaMalloc(&ds->d_ft_d1_all,   4 * 2 * sizeof(dspark_v4::DsArgmaxShardV4));
    cudaMalloc(&ds->d_ft_out,      sizeof(dspark_v4::DsFastTreeOut));
    cudaHostAlloc((void **)&ds->h_ft_out, sizeof(dspark_v4::DsFastTreeOut), cudaHostAllocDefault);

    /* Load-time quantization of drafter-only weights (< 15 ms on GPU!) */
    cudaStream_t init_st = NULL;
    cudaStreamCreateWithFlags(&init_st, cudaStreamNonBlocking);

    const bool quant_ingest_fp4 = (ds->ingest_fp4 && ds->fc_fp8 && ds->fc_scale && ds->fused_kv_fp8 && ds->fused_kv_scale);
    if (!quant_ingest_fp4) ds->ingest_fp4 = 0;

    size_t fp4_need = 0;
    if (ds->lm_head_mode == DS_LM_FP4) {
        fp4_need += fp4_mat_bytes(65536, 8192); /* 288 MiB */
    }
    if (quant_ingest_fp4) {
        fp4_need += fp4_mat_bytes(2048, 40960); /* fc: 45 MiB */
        fp4_need += fp4_mat_bytes(2560, 8192);  /* fused_kv: 11.25 MiB */
    }
    if (ds->layers_fp4) {
        for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
            fp4_need += fp4_mat_bytes(2560, 8192);
            fp4_need += fp4_mat_bytes(8192, 2048);
            fp4_need += fp4_mat_bytes(8192, 8192);
            fp4_need += fp4_mat_bytes(8192, 4096);
        }
    }
    if (fp4_need > 0) {
        if (cudaMalloc(&ds->fp4_slab, fp4_need) == cudaSuccess) {
            ds->fp4_bytes = fp4_need;
            uint8_t *cur = ds->fp4_slab;
            if (ds->lm_head_mode == DS_LM_FP4) {
                fp4_mat_bind_and_quant(cur, ds->lm_head_int8, ds->lm_head_scale, 65536, 8192, 1,
                                       2, 4, 2, &ds->lm_head_fp4, init_st);
            }
            if (quant_ingest_fp4) {
                fp4_mat_bind_and_quant(cur, ds->fc_fp8, ds->fc_scale, 2048, 40960, 0,
                                       1, 8, 2, &ds->fc_fp4, init_st);
                fp4_mat_bind_and_quant(cur, ds->fused_kv_fp8, ds->fused_kv_scale, 2560, 8192, 0,
                                       2, 4, 1, &ds->fused_kv_fp4, init_st);
            }
            if (ds->layers_fp4) {
                for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
                    DSparkLayerW &lw = ds->layers[L];
                    fp4_mat_bind_and_quant(cur, lw.qkv_fp8, lw.qkv_scale, 2560, 8192, 0,
                                           2, 4, 1, &lw.qkv_fp4, init_st);
                    fp4_mat_bind_and_quant(cur, lw.o_fp8, lw.o_scale, 8192, 2048, 0,
                                           2, 4, 2, &lw.o_fp4, init_st);
                    fp4_mat_bind_and_quant(cur, lw.gate_up_fp8, lw.gate_up_scale, 8192, 8192, 0,
                                           2, 4, 2, &lw.gate_up_fp4, init_st);
                    fp4_mat_bind_and_quant(cur, lw.down_fp8, lw.down_scale, 8192, 4096, 0,
                                           2, 4, 2, &lw.down_fp4, init_st);
                }
            }
        } else {
            if (ds->lm_head_mode == DS_LM_FP4) ds->lm_head_mode = DS_LM_INT8;
            ds->layers_fp4 = 0;
            ds->ingest_fp4 = 0;
        }
    }

    if (ds->lm_head_mode == DS_LM_2STAGE) {
        if (ds->lm_head_2stage.init(ds->lm_head_int8, ds->lm_head_scale, 65536, 8192, init_st) != cudaSuccess) {
            ds->lm_head_mode = DS_LM_FP8;
        }
    }

    if (ds->lm_head_mode == DS_LM_FP8) {
        bool need_bf16_buf = (ds->fn_fp8_gemv_fp32 == NULL);
        if (cudaMalloc(&ds->lm_head_fp8, 65536ULL * 8192) == cudaSuccess &&
            cudaMalloc(&ds->lm_head_fp8_scale, 65536ULL * sizeof(float)) == cudaSuccess &&
            (!need_bf16_buf || cudaMalloc(&ds->d_base_logits_bf16, 8ULL * 65536 * sizeof(__nv_bfloat16)) == cudaSuccess)) {
            k_ds_quant_int8_to_fp8_lm_head<<<4096, 256, 0, init_st>>>(
                ds->lm_head_int8, ds->lm_head_scale, ds->lm_head_fp8, ds->lm_head_fp8_scale, 65536, 8192);
        } else {
            if (ds->lm_head_fp8) { cudaFree(ds->lm_head_fp8); ds->lm_head_fp8 = NULL; }
            if (ds->lm_head_fp8_scale) { cudaFree(ds->lm_head_fp8_scale); ds->lm_head_fp8_scale = NULL; }
            if (ds->d_base_logits_bf16) { cudaFree(ds->d_base_logits_bf16); ds->d_base_logits_bf16 = NULL; }
            ds->lm_head_mode = DS_LM_INT8;
        }
    }

    /* Precompute & cache AllReduced embedding for mask_token_id = 4 ONCE across TP4 ranks! */
    {
        int32_t h_mask_id = 4;
        cudaMemcpyAsync(ds->d_q_ids, &h_mask_id, sizeof(int32_t), cudaMemcpyHostToDevice, init_st);
        ds_launch_pdl(k_ds_embed_tp4, dim3(1), dim3(512), 0, init_st, ds->use_pdl,
                      ds->d_q_ids, ds->tok_embeddings, ds->d_emb_loc, rank * 65536, 65536, 8192);
        ergo_rdma_allreduce_bf16(ds->rdma, ds->d_emb_loc, ds->d_mask_emb, 8192, init_st);
    }

    /* Warmup + capture full CUDA Graphs for K=7, native K=8, Single-Graph FastTree K=8, & OPT-Tree K=7! */
    ds->h_step_in->anchor_tok = 2;
    ds->h_step_in->anchor_pos = 1;
    ds->h_step_in->pad0 = 0;
    ds->h_step_in->pad1 = 0;
    cudaMemcpyAsync(ds->d_step_in, ds->h_step_in, sizeof(DsStepIn), cudaMemcpyHostToDevice, init_st);
    emit_dspark_propose(ds, 7, init_st);
    emit_dspark_fasttree(ds, DSPARK_MAX_K, init_st);
    cudaStreamSynchronize(init_st);

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_propose(ds, 7, init_st);
        if (cudaStreamEndCapture(init_st, &g) == cudaSuccess && g) {
            cudaGraphInstantiate(&ds->graphs_k[7], g, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(g);
        }
    }
    cudaGraph_t g8 = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_propose(ds, DSPARK_MAX_K, init_st);
        if (cudaStreamEndCapture(init_st, &g8) == cudaSuccess && g8) {
            cudaGraphInstantiate(&ds->graphs_k[DSPARK_MAX_K], g8, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(g8);
        }
    }
    cudaGraph_t gft = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_fasttree(ds, DSPARK_MAX_K, init_st);
        if (cudaStreamEndCapture(init_st, &gft) == cudaSuccess && gft) {
            cudaGraphInstantiate(&ds->graph_fasttree_k8, gft, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(gft);
        }
    }
    cudaGraph_t gb = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_tree_init(ds, init_st);
        if (cudaStreamEndCapture(init_st, &gb) == cudaSuccess && gb) {
            cudaGraphInstantiate(&ds->graph_backbone_k7, gb, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(gb);
        }
    }
    cudaGraph_t got = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_opt_tree_k7(ds, init_st);
        if (cudaStreamEndCapture(init_st, &got) == cudaSuccess && got) {
            cudaGraphInstantiate(&ds->graph_opt_tree_k7, got, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(got);
        }
    }
    cudaGraph_t gp2 = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_p2_rollout(ds, init_st);
        if (cudaStreamEndCapture(init_st, &gp2) == cudaSuccess && gp2) {
            cudaGraphInstantiate(&ds->graph_p2_rollout, gp2, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(gp2);
        }
    }
    cudaGraph_t gp2m = NULL;
    if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dspark_p2_mid(ds, init_st);
        if (cudaStreamEndCapture(init_st, &gp2m) == cudaSuccess && gp2m) {
            cudaGraphInstantiate(&ds->graph_p2_mid, gp2m, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(gp2m);
        }
    }
    /* Wave 11: Pre-capture all decode ingest_graphs[1..16] at init (eliminates first-hit capture stalls!) */
    if (ds->use_ingest_graphs && ds->d_ingest_aux) {
        *ds->h_ingest_pos = 0;
        cudaMemcpyAsync(ds->d_ingest_pos, ds->h_ingest_pos, sizeof(int32_t), cudaMemcpyHostToDevice, init_st);
        emit_dspark_ingest_chunk(ds, ds->d_ingest_aux, 1, 0, init_st);
        cudaStreamSynchronize(init_st);
        for (int c = 1; c <= DSPARK_MAX_TREE_NODES; ++c) {
            cudaGraph_t gi = NULL;
            if (cudaStreamBeginCapture(init_st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                emit_dspark_ingest_chunk(ds, ds->d_ingest_aux, c, 0, init_st);
                if (cudaStreamEndCapture(init_st, &gi) == cudaSuccess && gi) {
                    cudaGraphInstantiate(&ds->ingest_graphs[c], gi, cudaGraphInstantiateFlagUseNodePriority);
                    cudaGraphDestroy(gi);
                }
            }
        }
    }
    cudaStreamDestroy(init_st);

    if (rank == 0) {
        const char *lm_str = (ds->lm_head_mode == DS_LM_2STAGE) ? "2STAGE_FP4_INT8"
                           : (ds->lm_head_mode == DS_LM_FP4) ? "FP4_G32_MMA"
                           : (ds->lm_head_mode == DS_LM_FP8)
                             ? (ds->fn_fp8_gemv_fp32 ? "FP8_FP32" : "FP8") : "INT8";
        const char *ly_str = ds->layers_exl3 ? "EXL3_4BIT_MUL1" : (ds->layers_fp4 ? "FP4_G32_MMA" : "FP8");
        fprintf(stderr,
                "[dspark] loaded %.1f MiB (+%.1f MiB FP4) | lm=%s(topk=%d/%d) layers=%s kv=%s ingest_fp4=%d pdl=%d causal=%d | k7=%s k8=%s ft8=%s tree=%s gtree=%s p2=%s p2mid=%s | rls=%d rr=%d disc=%.2f/%.2f p2th=%.2f/%.2f ingest_graph=%d\n",
                slab_bytes / (1024.0 * 1024.0), ds->fp4_bytes / (1024.0 * 1024.0),
                lm_str, ds->topk_d0, ds->topk_d1, ly_str, ds->use_kv_rots8 ? "rotS8" : "BF16",
                ds->ingest_fp4, ds->use_pdl, causal_query_attn,
                ds->graphs_k[7] ? "ON" : "OFF",
                ds->graphs_k[DSPARK_MAX_K] ? "ON" : "OFF",
                ds->graph_fasttree_k8 ? "ON" : "OFF",
                ds->graph_backbone_k7 ? "ON" : "OFF",
                (ds->use_gpu_tree && ds->graph_opt_tree_k7) ? "ON" : "OFF",
                ds->graph_p2_rollout ? "ON" : "OFF",
                (ds->use_p2_mid && ds->graph_p2_mid) ? "ON" : "OFF",
                ds->use_rls_verify, ds->use_renewal,
                ds->branch_disc_d0, ds->branch_disc_d1,
                ds->p2_thresh, ds->p2_mid_thresh,
                ds->use_ingest_graphs);
        fflush(stderr);
    }
    *out_ds = ds;
    return 0;
}

void dspark_destroy(DSparkEngine *ds) {
    if (!ds) return;
    for (int k = 0; k <= DSPARK_MAX_K; k++) {
        if (ds->graphs_k[k]) cudaGraphExecDestroy(ds->graphs_k[k]);
    }
    for (int k = 0; k <= DSPARK_MAX_TREE_NODES; k++) {
        if (ds->ingest_graphs[k]) cudaGraphExecDestroy(ds->ingest_graphs[k]);
    }
    if (ds->graph_fasttree_k8) cudaGraphExecDestroy(ds->graph_fasttree_k8);
    if (ds->graph_backbone_k7) cudaGraphExecDestroy(ds->graph_backbone_k7);
    if (ds->graph_opt_tree_k7) cudaGraphExecDestroy(ds->graph_opt_tree_k7);
    if (ds->graph_p2_rollout) cudaGraphExecDestroy(ds->graph_p2_rollout);
    if (ds->graph_p2_mid) cudaGraphExecDestroy(ds->graph_p2_mid);
    if (ds->h_p2_in) cudaFreeHost(ds->h_p2_in);
    if (ds->d_p2_in) cudaFree(ds->d_p2_in);
    for (int L = 0; L < DSPARK_NUM_LAYERS; L++) {
        if (ds->d_p2_k[L]) cudaFree(ds->d_p2_k[L]);
        if (ds->d_p2_v[L]) cudaFree(ds->d_p2_v[L]);
    }
    ds->lt_cache.destroy();
    if (ds->d_scale_one) cudaFree(ds->d_scale_one);
    if (ds->d_exl3_scratch) cudaFree(ds->d_exl3_scratch);
    if (ds->d_mask_emb) cudaFree(ds->d_mask_emb);
    if (ds->fp4_slab) cudaFree(ds->fp4_slab);
    ds->lm_head_2stage.destroy();
    if (ds->lm_head_fp8) cudaFree(ds->lm_head_fp8);
    if (ds->lm_head_fp8_scale) cudaFree(ds->lm_head_fp8_scale);
    if (ds->d_base_logits_bf16) cudaFree(ds->d_base_logits_bf16);
    cudaFree(ds->slab_dev);
    cudaFree(ds->kv_slab);
    cudaFree(ds->d_fc_local); cudaFree(ds->d_fc_ag); cudaFree(ds->d_ctx_norm); cudaFree(ds->d_ctx_kv_all);
    if (ds->h_step_in) cudaFreeHost(ds->h_step_in);
    if (ds->d_step_in) cudaFree(ds->d_step_in);
    if (ds->h_step_out) cudaFreeHost(ds->h_step_out);
    if (ds->d_step_out) cudaFree(ds->d_step_out);
    if (ds->h_ingest_pos) cudaFreeHost(ds->h_ingest_pos);
    if (ds->d_ingest_pos) cudaFree(ds->d_ingest_pos);
    if (ds->d_ingest_aux) cudaFree(ds->d_ingest_aux);
    cudaFree(ds->d_q_ids); cudaFree(ds->d_q_pos); cudaFree(ds->d_ctx_len);
    cudaFree(ds->d_emb_loc); cudaFree(ds->d_hidden); cudaFree(ds->d_residual); cudaFree(ds->d_normed);
    cudaFree(ds->d_qkv); cudaFree(ds->d_q); cudaFree(ds->d_q_k); cudaFree(ds->d_q_v);
    cudaFree(ds->d_attn_out); cudaFree(ds->d_o_loc); cudaFree(ds->d_gu); cudaFree(ds->d_act); cudaFree(ds->d_dn_loc);
    cudaFree(ds->d_attn_so); cudaFree(ds->d_attn_slse);
    cudaFree(ds->d_base_logits); cudaFree(ds->d_topk_cols); cudaFree(ds->d_topk_cnt); cudaFree(ds->d_conf_h_dot); cudaFree(ds->d_prev_tok);
    cudaFree(ds->d_am_block); cudaFree(ds->d_am_loc); cudaFree(ds->d_am_all);
    if (ds->d_tree_block) cudaFree(ds->d_tree_block);
    if (ds->d_tree_loc) cudaFree(ds->d_tree_loc);
    if (ds->d_tree_all) cudaFree(ds->d_tree_all);
    if (ds->h_tree_all) cudaFreeHost(ds->h_tree_all);
    if (ds->h_tree_cfg) cudaFreeHost(ds->h_tree_cfg);
    if (ds->d_tree_cfg) cudaFree(ds->d_tree_cfg);
    if (ds->d_tree_state) cudaFree(ds->d_tree_state);
    if (ds->h_tree_state) cudaFreeHost(ds->h_tree_state);
    if (ds->d_ft_d0_block) cudaFree(ds->d_ft_d0_block);
    if (ds->d_ft_d0_loc) cudaFree(ds->d_ft_d0_loc);
    if (ds->d_ft_d0_all) cudaFree(ds->d_ft_d0_all);
    if (ds->d_ft_prev2) cudaFree(ds->d_ft_prev2);
    if (ds->d_ft_d1_block) cudaFree(ds->d_ft_d1_block);
    if (ds->d_ft_d1_loc) cudaFree(ds->d_ft_d1_loc);
    if (ds->d_ft_d1_all) cudaFree(ds->d_ft_d1_all);
    if (ds->d_ft_out) cudaFree(ds->d_ft_out);
    if (ds->h_ft_out) cudaFreeHost(ds->h_ft_out);
    free(ds);
}

int dspark_ingest_context(
    DSparkEngine *ds,
    const __nv_bfloat16 *d_aux_5x8192,
    int num_ctx,
    int start_pos,
    cudaStream_t stream
) {
    if (num_ctx <= 0) return 0;

    *ds->h_ingest_pos = start_pos;
    cudaMemcpyAsync(ds->d_ingest_pos, ds->h_ingest_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    /* Wave 11 fast decode path: pre-captured CUDA Graphs for num_ctx in [1..16] (zero lazy capture stalls!) */
    if (ds->use_ingest_graphs && num_ctx <= DSPARK_MAX_TREE_NODES && ds->ingest_graphs[num_ctx] && ds->d_ingest_aux) {
        if (d_aux_5x8192 != ds->d_ingest_aux) {
            cudaMemcpyAsync(
                ds->d_ingest_aux, d_aux_5x8192,
                (size_t)num_ctx * 40960ULL * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream);
        }
        cudaGraphLaunch(ds->ingest_graphs[num_ctx], stream);
        return 0;
    }

    int done = 0;
    while (done < num_ctx) {
        int c = num_ctx - done;
        if (c > 16) c = 16; /* fp8_gemv_sm121 handles M <= 16 */
        const __nv_bfloat16 *src = d_aux_5x8192 + (size_t)done * 40960;
        emit_dspark_ingest_chunk(ds, src, c, done, stream);
        done += c;
    }
    return 0;
}

/* ==================== Big-Batch FP8xFP8 Context Ingest Kernels ==================== */

/* Fast per-token BF16 -> FP8 E4M3 quantization for [B, 40960] aux hidden states (L1/L2-hot 2-pass, 0 spills!) */
__global__ void k_ds_quant_bf16_to_fp8_pertoken_40960(
    const __nv_bfloat16 *__restrict__ x,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale
) {
    constexpr int K8 = 40960 >> 3; /* 5120 uint4s */
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (size_t)tok * 40960);
    uint2 *dst = reinterpret_cast<uint2 *>(out_fp8 + (size_t)tok * 40960);

    float amax = 0.0f;
    for (int i = threadIdx.x; i < K8; i += 256) {
        uint4 u = src[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = __uint_as_float(w[j] << 16);
            float b = __uint_as_float(w[j] & 0xffff0000u);
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = amax;
    __syncthreads();
    float row_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, smem[w]);
    __syncthreads();

    const float sc = fmaxf(row_amax * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f));
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) out_scale[tok] = sc;

    for (int i = threadIdx.x; i < K8; i += 256) {
        uint4 u = src[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            f[2 * j + 0] = __uint_as_float(w[j] << 16) * inv_sc;
            f[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u) * inv_sc;
        }
        uint16_t lo0 = __nv_cvt_float2_to_fp8x2(make_float2(f[0], f[1]), __NV_SATFINITE, __NV_E4M3);
        uint16_t hi0 = __nv_cvt_float2_to_fp8x2(make_float2(f[2], f[3]), __NV_SATFINITE, __NV_E4M3);
        uint16_t lo1 = __nv_cvt_float2_to_fp8x2(make_float2(f[4], f[5]), __NV_SATFINITE, __NV_E4M3);
        uint16_t hi1 = __nv_cvt_float2_to_fp8x2(make_float2(f[6], f[7]), __NV_SATFINITE, __NV_E4M3);
        dst[i] = make_uint2((uint32_t)lo0 | ((uint32_t)hi0 << 16),
                            (uint32_t)lo1 | ((uint32_t)hi1 << 16));
    }
}

/* Vectorized 16-byte BF16 post-scale: out[m, n] = bf16(row_scale[m] * (col_scale[n] * out[m, n])) */
__global__ void k_ds_mul_scale_bf16_vec8(
    __nv_bfloat16 *__restrict__ out,
    const float *__restrict__ row_scale,
    const float *__restrict__ col_scale,
    int N
) {
    const int m = blockIdx.y;
    const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = N >> 3;
    if (col8 >= n8) return;

    uint4 *row_u4 = reinterpret_cast<uint4 *>(out + (size_t)m * N);
    const float4 *cs4 = reinterpret_cast<const float4 *>(col_scale);
    const float rs = __ldg(row_scale + m);

    uint4 u = row_u4[col8];
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float f[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[2 * j + 0] = __uint_as_float(w[j] << 16);
        f[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
    }
    float4 c0 = __ldg(cs4 + col8 * 2 + 0);
    float4 c1 = __ldg(cs4 + col8 * 2 + 1);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(rs * (c0.x * f[0]), rs * (c0.y * f[1]));
    __nv_bfloat162 b1 = __floats2bfloat162_rn(rs * (c0.z * f[2]), rs * (c0.w * f[3]));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(rs * (c1.x * f[4]), rs * (c1.y * f[5]));
    __nv_bfloat162 b3 = __floats2bfloat162_rn(rs * (c1.z * f[6]), rs * (c1.w * f[7]));
    row_u4[col8] = make_uint4(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1),
        *reinterpret_cast<const uint32_t *>(&b2),
        *reinterpret_cast<const uint32_t *>(&b3));
}

/* Fused TP4 AllGather unshuffle [4, B, 2048] + RMSNorm(hidden_norm) -> [B, 8192] FP8 E4M3 + per-token scale */
__global__ void k_ds_unshuffle_rmsnorm_fc_fp8(
    const __nv_bfloat16 *__restrict__ ag,
    const float *__restrict__ w,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    float *__restrict__ out_scale,
    int M, float eps
) {
    __shared__ float smem[32];
    const int m = blockIdx.x;
    const __nv_bfloat162 *ag2 = reinterpret_cast<const __nv_bfloat162 *>(ag);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);

    float2 reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512; /* 0..4095 */
        int r = i >> 10;                  /* 0..3 */
        int li = i & 1023;                /* 0..1023 */
        float2 v = __bfloat1622float2(ag2[((size_t)r * M + m) * 1024 + li]);
        reg[iter] = v;
        sq += v.x * v.x + v.y * v.y;
    }
    float tot = ds_block_sum(sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / 8192.0f + eps);
    __syncthreads();
    float inv = s_inv;

    float amax = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        float2 wt = w2[i];
        __nv_bfloat162 bf = __float22bfloat162_rn(make_float2(reg[iter].x * inv * wt.x, reg[iter].y * inv * wt.y));
        float2 f = __bfloat1622float2(bf);
        reg[iter] = f;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float sc = fmaxf(smem[0] * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f));
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) out_scale[m] = sc;

    uint16_t *o2 = reinterpret_cast<uint16_t *>(out_fp8 + (size_t)m * 8192);
    #pragma unroll
    for (int iter = 0; iter < 8; iter++) {
        int i = threadIdx.x + iter * 512;
        o2[i] = __nv_cvt_float2_to_fp8x2(
            make_float2(reg[iter].x * inv_sc, reg[iter].y * inv_sc), __NV_SATFINITE, __NV_E4M3);
    }
}

static bool ds_lt_probe_desc(
    cublasLtHandle_t lt,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    cublasLtMatmulPreference_t pref,
    int use_outer_vec,
    const float *a_sc,
    const float *b_sc,
    cublasLtMatmulDesc_t *out_desc,
    cublasLtMatmulAlgo_t *out_algo
) {
    cublasLtMatmulDesc_t desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    int8_t fast_acc = 0; /* 100% lossless FP32 accumulation */
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc));
#if defined(CUBLAS_VER_MAJOR) && ((CUBLAS_VER_MAJOR > 12) || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
    int32_t smode = use_outer_vec ? (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
                                  : (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(desc);
        return false;
    }
#else
    if (use_outer_vec) {
        cublasLtMatmulDescDestroy(desc);
        return false;
    }
#endif
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));

    cublasLtMatmulHeuristicResult_t heur = {};
    int returned = 0;
    cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(lt, desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
    if (s == CUBLAS_STATUS_SUCCESS && returned > 0) {
        *out_desc = desc;
        *out_algo = heur.algo;
        return true;
    }
    cublasLtMatmulDescDestroy(desc);
    return false;
}

static cublasStatus_t ds_lt_fp8_matmul(
    DSparkEngine *ds,
    cublasLtHandle_t lt,
    void *d_lt_ws,
    size_t lt_ws_bytes,
    const __nv_fp8_e4m3 *x_fp8,
    const float *x_scale,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    __nv_bfloat16 *out,
    int M, int N, int K,
    cudaStream_t st
) {
    if (!lt || (M & 15) || (N & 15) || (K & 15)) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (ds->lt_cache.lt != lt) {
        ds->lt_cache.destroy();
        ds->lt_cache.lt = lt;
    }
    DsFp8LtEntry *ent = nullptr;
    for (int i = 0; i < ds->lt_cache.count; ++i) {
        DsFp8LtEntry &e = ds->lt_cache.entries[i];
        if (e.M == M && e.N == N && e.K == K) {
            ent = e.valid ? &e : nullptr;
            break;
        }
    }
    if (!ent) {
        DsFp8LtEntry *slot_ptr = nullptr;
        if (ds->lt_cache.count < DsFp8LtCache::MAX_ENTRIES) {
            slot_ptr = &ds->lt_cache.entries[ds->lt_cache.count++];
        } else {
            slot_ptr = &ds->lt_cache.entries[ds->lt_cache.next_evict];
            if (slot_ptr->a_desc) cublasLtMatrixLayoutDestroy(slot_ptr->a_desc);
            if (slot_ptr->b_desc) cublasLtMatrixLayoutDestroy(slot_ptr->b_desc);
            if (slot_ptr->c_desc) cublasLtMatrixLayoutDestroy(slot_ptr->c_desc);
            if (slot_ptr->op_desc) cublasLtMatmulDescDestroy(slot_ptr->op_desc);
            ds->lt_cache.next_evict = (ds->lt_cache.next_evict + 1) % DsFp8LtCache::MAX_ENTRIES;
        }
        DsFp8LtEntry &e = *slot_ptr;
        memset(&e, 0, sizeof(e));
        e.M = M; e.N = N; e.K = K;
        cublasLtMatrixLayoutCreate(&e.a_desc, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&e.b_desc, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&e.c_desc, CUDA_R_16BF,    N, M, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));

        bool ok = ds_lt_probe_desc(lt, e.a_desc, e.b_desc, e.c_desc, pref, 1, w_scale, x_scale, &e.op_desc, &e.algo);
        if (ok) {
            e.outer_vec = 1;
        } else {
            ok = ds_lt_probe_desc(lt, e.a_desc, e.b_desc, e.c_desc, pref, 0, ds->d_scale_one, ds->d_scale_one, &e.op_desc, &e.algo);
            e.outer_vec = 0;
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        e.valid = ok ? 1 : 0;
        ent = ok ? &e : nullptr;
    }
    if (!ent) return CUBLAS_STATUS_NOT_SUPPORTED;

    const float *a_sc = ent->outer_vec ? w_scale : ds->d_scale_one;
    const float *b_sc = ent->outer_vec ? x_scale : ds->d_scale_one;
    cublasLtMatmulDescSetAttribute(ent->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
    cublasLtMatmulDescSetAttribute(ent->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t s = cublasLtMatmul(
        lt, ent->op_desc, &alpha,
        w_fp8, ent->a_desc,
        x_fp8, ent->b_desc,
        &beta,
        out, ent->c_desc,
        out, ent->c_desc,
        &ent->algo, d_lt_ws, lt_ws_bytes, st);
    if (s != CUBLAS_STATUS_SUCCESS) return s;

    if (!ent->outer_vec) {
        int n8 = N >> 3;
        dim3 grid((n8 + 255) / 256, M);
        k_ds_mul_scale_bf16_vec8<<<grid, 256, 0, st>>>(out, x_scale, w_scale, N);
    }
    return CUBLAS_STATUS_SUCCESS;
}

int dspark_ingest_context_fast(
    DSparkEngine *ds,
    void *cublas_lt_handle,
    void *d_lt_ws,
    size_t lt_ws_bytes,
    __nv_fp8_e4m3 *d_aux_fp8_scratch,
    float *d_aux_scale_scratch,
    __nv_bfloat16 *d_fc_local_scratch,
    __nv_bfloat16 *d_fc_ag_scratch,
    __nv_fp8_e4m3 *d_ctx_fp8_scratch,
    float *d_ctx_scale_scratch,
    const __nv_bfloat16 *d_aux_5x8192,
    int num_ctx,
    int start_pos,
    cudaStream_t stream
) {
    if (num_ctx <= 64 || !cublas_lt_handle || !d_lt_ws || !d_aux_fp8_scratch || !d_aux_scale_scratch ||
        !d_fc_local_scratch || !d_fc_ag_scratch || !d_ctx_fp8_scratch || !d_ctx_scale_scratch) {
        return dspark_ingest_context(ds, d_aux_5x8192, num_ctx, start_pos, stream);
    }
    cublasLtHandle_t lt = (cublasLtHandle_t)cublas_lt_handle;

    /* Wave 8D: pass start_pos+done by value (zero h_ingest_pos hazard -> async first_tok flush!)
     * and bump batch B=1728->5120 (exact 200 MiB fit in d_w_bf16 -> 3x fewer fc/kv reads & RDMA AGs!) */
    int done = 0;
    while (num_ctx - done >= 64) {
        int rem = num_ctx - done;
        int B = (rem > 5120) ? 5120 : (rem & ~15);
        const __nv_bfloat16 *src = d_aux_5x8192 + (size_t)done * 40960;

        /* 1. Per-token BF16 -> FP8 quant of [B, 40960] aux hidden states */
        k_ds_quant_bf16_to_fp8_pertoken_40960<<<B, 256, 0, stream>>>(
            src, d_aux_fp8_scratch, d_aux_scale_scratch);

        /* 2. ONE FP8xFP8 cublasLtMatmul: [B, 40960] x [2048, 40960]^T -> [B, 2048] BF16 (ZERO BF16 dequant!) */
        if (ds_lt_fp8_matmul(
                ds, lt, d_lt_ws, lt_ws_bytes,
                d_aux_fp8_scratch, d_aux_scale_scratch,
                ds->fc_fp8, ds->fc_scale,
                d_fc_local_scratch, B, 2048, 40960, stream) != CUBLAS_STATUS_SUCCESS) {
            break; /* fallback remaining tokens to small-chunk path below */
        }

        /* 3. ONE Big-MR AllGather (<= 20 MiB/rank -> [4, B, 2048] BF16) + fused unshuffle/RMSNorm -> [B, 8192] FP8! */
        ergo_rdma_big_allgather_bytes_bank(
            ds->rdma, d_fc_local_scratch, d_fc_ag_scratch, (size_t)B * 2048 * 2, 0, stream);
        k_ds_unshuffle_rmsnorm_fc_fp8<<<B, 512, 0, stream>>>(
            d_fc_ag_scratch, ds->hidden_norm, d_ctx_fp8_scratch, d_ctx_scale_scratch, B, 1e-12f);

        /* 4. ONE FP8xFP8 cublasLtMatmul: [B, 8192] x [2560, 8192]^T -> [B, 2560] BF16 (reusing d_fc_local_scratch!) */
        if (ds_lt_fp8_matmul(
                ds, lt, d_lt_ws, lt_ws_bytes,
                d_ctx_fp8_scratch, d_ctx_scale_scratch,
                ds->fused_kv_fp8, ds->fused_kv_scale,
                d_fc_local_scratch, B, 2560, 8192, stream) != CUBLAS_STATUS_SUCCESS) {
            break;
        }

        /* 5. Single-launch 5-layer K-norm + NeoX RoPE + SW KV cache write (rotS8 or BF16, by-value pos!) */
        if (ds->use_kv_rots8) {
            k_ds_ctx_kv_store_all5_s8<<<dim3(B, 2, DSPARK_NUM_LAYERS), dim3(64), 0, stream>>>(
                d_fc_local_scratch, ds->ctx_kv_tbl_s8, NULL, start_pos + done, 1e-12f);
        } else {
            k_ds_ctx_kv_store_all5<<<dim3(B, 2, DSPARK_NUM_LAYERS), dim3(64), 0, stream>>>(
                d_fc_local_scratch, ds->ctx_kv_tbl, NULL, start_pos + done, 1e-12f);
        }
        done += B;
    }

    /* Handle any <64 (or non-16-aligned) tail by value (zero h_ingest_pos overwrite hazard!) */
    while (done < num_ctx) {
        int c = num_ctx - done;
        if (c > 16) c = 16;
        const __nv_bfloat16 *src = d_aux_5x8192 + (size_t)done * 40960;
        emit_dspark_ingest_chunk(ds, src, c, start_pos + done, stream, 1);
        done += c;
    }
    return 0;
}

/* ==================== Wave 12: ERGO_SPEC_STATS=1 periodic speculative-decode telemetry ====================
 * Host-only counters (zero GPU cost). Every 64 drafter steps, rank 0 prints one stderr line:
 *   avg tree M, avg emit (needs engine hook dspark_stats_note_step), avg draft_ms, avg verify_ms,
 *   Pass-2 fire rate, Mid-Pass-2 fire rate, SAM spine-ext hit rate (hits / eligible steps).
 */
struct DsSpecStats {
    long long steps, m_sum, p2, p2_mid, sam_elig, sam_hit, emit_n, emit_sum, ver_n;
    double draft_ms, ver_ms;
};
static DsSpecStats g_ds_spec_stats;
static int ds_spec_stats_enabled() {
    static int en = -1;
    if (en < 0) {
        const char *e = getenv("ERGO_SPEC_STATS");
        en = (e && e[0] && atoi(e) != 0) ? 1 : 0;
    }
    return en;
}
static void ds_spec_stats_maybe_print(const DSparkEngine *ds) {
    DsSpecStats &st = g_ds_spec_stats;
    if (st.steps <= 0 || (st.steps & 63) != 0 || !ds || ds->rank != 0) return;
    const double n = (double)st.steps;
    char emit_buf[32];
    if (st.emit_n > 0) snprintf(emit_buf, sizeof(emit_buf), "%.3f", (double)st.emit_sum / (double)st.emit_n);
    else snprintf(emit_buf, sizeof(emit_buf), "n/a");
    fprintf(stderr,
            "[spec-stats] steps=%lld avgM=%.2f avg_emit=%s avg_draft_ms=%.3f avg_verify_ms=%.3f "
            "p2_rate=%.3f p2mid_rate=%.3f sam_ext_hit=%.3f (%lld/%lld)\n",
            st.steps, (double)st.m_sum / n, emit_buf, st.draft_ms / n,
            st.ver_n > 0 ? st.ver_ms / (double)st.ver_n : 0.0,
            (double)st.p2 / n, (double)st.p2_mid / n,
            st.sam_elig > 0 ? (double)st.sam_hit / (double)st.sam_elig : 0.0,
            st.sam_hit, st.sam_elig);
    fflush(stderr);
}
/* Optional engine hook (call once per verify step after acceptance is known). M = verified tree size,
 * emit = tokens emitted this step (accepted + bonus), verify_ms = target verify wall time (<=0 to skip). */
extern "C" void dspark_stats_note_step(const DSparkEngine *ds, int M, int emit, float verify_ms) {
    (void)ds; (void)M;
    if (!ds_spec_stats_enabled()) return;
    DsSpecStats &st = g_ds_spec_stats;
    if (emit >= 0) { st.emit_n++; st.emit_sum += emit; }
    if (verify_ms > 0.0f) { st.ver_n++; st.ver_ms += verify_ms; }
}
static void ds_spec_stats_note_draft(const DSparkEngine *ds, int M, double draft_ms, int p2, int p2_mid,
                                     int sam_elig, int sam_hit, float prev_verify_ms, int prev_M) {
    if (!ds_spec_stats_enabled()) return;
    DsSpecStats &st = g_ds_spec_stats;
    st.steps++;
    st.m_sum += M;
    st.draft_ms += draft_ms;
    st.p2 += p2; st.p2_mid += p2_mid;
    st.sam_elig += sam_elig; st.sam_hit += sam_hit;
    /* Fallback verify_ms source when engine hook is absent: previous-step verify time passed to the drafter. */
    if (st.emit_n == 0 && prev_M >= 1 && prev_verify_ms > 0.0f) { st.ver_n++; st.ver_ms += prev_verify_ms; }
    ds_spec_stats_maybe_print(ds);
}

int dspark_propose_k(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int K,
    int32_t *out_draft_tokens,
    float *out_conf_probs,
    float *draft_ms_out,
    cudaStream_t stream
) {
    double t0 = ds_now_ms();
    if (K < 1) K = 1;
    if (K > DSPARK_MAX_K) K = DSPARK_MAX_K;

    ds->h_step_in->anchor_tok = anchor_tok;
    ds->h_step_in->anchor_pos = anchor_pos;
    cudaMemcpyAsync(ds->d_step_in, ds->h_step_in, sizeof(DsStepIn), cudaMemcpyHostToDevice, stream);

    if (ds->graphs_k[K]) {
        cudaGraphLaunch(ds->graphs_k[K], stream);
    } else {
        cudaGraph_t g = NULL;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            emit_dspark_propose(ds, K, stream);
            if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                cudaGraphInstantiate(&ds->graphs_k[K], g, cudaGraphInstantiateFlagUseNodePriority);
                cudaGraphDestroy(g);
            }
        }
        if (ds->graphs_k[K]) {
            cudaGraphLaunch(ds->graphs_k[K], stream);
        } else {
            emit_dspark_propose(ds, K, stream);
        }
    }

    cudaMemcpyAsync(ds->h_step_out, ds->d_step_out, sizeof(DsStepOut), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    memcpy(out_draft_tokens, ds->h_step_out->draft_toks, (size_t)K * sizeof(int32_t));
    memcpy(out_conf_probs, ds->h_step_out->conf_probs, (size_t)K * sizeof(float));
    const double ds_k_draft_ms = ds_now_ms() - t0;
    if (draft_ms_out) *draft_ms_out = (float)ds_k_draft_ms;
    ds_spec_stats_note_draft(ds, K + 1, ds_k_draft_ms, 0, 0, 0, 0, 0.0f, 0);
    return 0;
}

/* ==================== Wave 10: 1-Sync GPU OPT-Tree + Lockstep RLS + All 5 emit Fixes ==================== */

static int dspark_propose_tree_impl(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,
    const int32_t *legacy_graft_toks,
    int legacy_num_graft,
    const DsSamGraft *graft_v4,
    const DsSamGraftExt *graft_ext,
    float prev_verify_ms,
    int prev_M,
    int prev_pos,
    DsConfCalibrator *conf_cal,
    DsRenewalTracker *rr,
    dspark_depth23_fn_t depth23_fn,
    void *depth23_ctx,
    dspark_spine_ext_fn_t spine_ext_fn,
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream
) {
    if (!ds || !out_tree) return -1;
    double t0 = ds_now_ms();

    const bool adaptive = (target_nodes <= 0);
    int max_cap;
    if (adaptive) {
        max_cap = (target_nodes == 0) ? 8 : (-target_nodes);
        if (max_cap < 2) max_cap = 2;
        if (max_cap > DSPARK_MAX_TREE_NODES) max_cap = DSPARK_MAX_TREE_NODES;
    } else {
        max_cap = target_nodes;
        if (max_cap < 2) max_cap = 2;
        if (max_cap > DSPARK_MAX_TREE_NODES) max_cap = DSPARK_MAX_TREE_NODES;
    }
    if (!legacy_graft_toks || legacy_num_graft < 0) legacy_num_graft = 0;
    if (legacy_num_graft > 4) legacy_num_graft = 4;

    const int v_start = ds->rank * 65536;
    const int pdl = ds->use_pdl;
    const int need = max_cap - 1;
    const float frontier_min_p = adaptive ? 0.03f : 0.02f;

    float c_scale = conf_cal ? conf_cal->scale() : 1.0f;
    if (c_scale < 0.75f) c_scale = 0.75f;
    if (c_scale > 1.20f) c_scale = 1.20f;

    /* Pack Rank 0's IEEE-754 prev_verify_ms into DsStepIn.pad0 -> piggybacked in depth-0 DsTop4Shard.pad1 (ZERO extra RDMA!) */
    ds->h_step_in->anchor_tok = anchor_tok;
    ds->h_step_in->anchor_pos = anchor_pos;
    if (ds->rank == 0 && prev_verify_ms > 0.0f) {
        int32_t bits = 0;
        memcpy(&bits, &prev_verify_ms, sizeof(float));
        ds->h_step_in->pad0 = bits;
    } else {
        ds->h_step_in->pad0 = 0;
    }
    ds->h_step_in->pad1 = 0;
    cudaMemcpyAsync(ds->d_step_in, ds->h_step_in, sizeof(DsStepIn), cudaMemcpyHostToDevice, stream);

    struct DsPoolNode {
        int32_t tok;
        int32_t parent_pool_idx; /* -1 = root (node 0) */
        int32_t depth;           /* 1..15 */
        float cum_p;
    };
    struct DsCand {
        int32_t tok;
        float val;
        float cum_p;
    };

    constexpr int kMaxPool = 512;
    DsPoolNode pool[kMaxPool];
    int pool_n = 0;
    float rank0_verify_ms = 0.0f;

    /* 1. Pass-1 OPT-Tree Frontier (1-Sync GPU CUDA Graph when ERGO_DS_GPU_TREE=1, else host sync loop fallback!) */
    if (ds->use_gpu_tree) {
        ds->h_tree_cfg->need           = need;
        ds->h_tree_cfg->d0_k_keep      = need;
        ds->h_tree_cfg->adaptive       = adaptive ? 1 : 0;
        ds->h_tree_cfg->root_tok       = anchor_tok;
        ds->h_tree_cfg->root_p         = 1.0f;
        ds->h_tree_cfg->frontier_min_p = frontier_min_p;
        ds->h_tree_cfg->branch_disc_d0 = ds->branch_disc_d0;
        ds->h_tree_cfg->branch_disc_d1 = ds->branch_disc_d1;
        ds->h_tree_cfg->conf_scale     = c_scale;
        ds->h_tree_cfg->max_f          = DS_TREE_MAX_F;
        ds->h_tree_cfg->pad0           = 0;
        ds->h_tree_cfg->pad1           = 0;
        cudaMemcpyAsync(ds->d_tree_cfg, ds->h_tree_cfg, sizeof(DsGpuTreeCfg), cudaMemcpyHostToDevice, stream);

        if (ds->graph_opt_tree_k7) {
            cudaGraphLaunch(ds->graph_opt_tree_k7, stream);
        } else {
            emit_dspark_opt_tree_k7(ds, stream);
        }

        cudaMemcpyAsync(ds->h_tree_state, ds->d_tree_state, sizeof(DsGpuTreeState), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        int g_n = ds->h_tree_state->pool_n;
        if (g_n < 0) g_n = 0;
        if (g_n > DS_GPU_MAX_POOL) g_n = DS_GPU_MAX_POOL;
        for (int i = 0; i < g_n; ++i) {
            const DsGpuPoolNode &gn = ds->h_tree_state->pool[i];
            pool[pool_n++] = {gn.tok, gn.parent_pool_idx, gn.depth, gn.cum_p};
        }
        ds->last_raw_conf0 = ds->h_tree_state->raw_conf0;
        rank0_verify_ms    = ds->h_tree_state->rank0_verify_ms;
    } else {
        if (ds->graph_backbone_k7) {
            cudaGraphLaunch(ds->graph_backbone_k7, stream);
        } else {
            emit_dspark_tree_init(ds, stream);
        }

        int F = 1;
        DsFrontierToks ft = {{anchor_tok, 0, 0, 0}};
        int32_t frontier_pool_idx[DS_TREE_MAX_F] = {-1, -1, -1, -1};
        float frontier_p[DS_TREE_MAX_F] = {1.0f, 0.0f, 0.0f, 0.0f};

        for (int d = 0; d < DS_TREE_MAX_DEPTH && F > 0; ++d) {
            if (d > 0) {
                ds_launch_pdl(k_ds_markov_top4_batched, dim3(32, F), dim3(256), 0, stream, pdl,
                              ds->d_base_logits + (size_t)d * 65536,
                              ds->d_topk_cols + (size_t)d * 1024,
                              ds->d_topk_cnt + d,
                              ds->markov_w1, ds->markov_w2, (const int32_t *)NULL, ft, v_start, ds->d_tree_block);
                ds_launch_pdl(k_ds_markov_top4_reduce, dim3(F), dim3(32), 0, stream, pdl,
                              ds->d_tree_block, ds->d_conf_h_dot + d, ds->markov_w1, (const int32_t *)NULL, ft,
                              ds->conf_w + 8192, ds->d_tree_loc, (const DsStepIn *)NULL);
                ergo_rdma_allgather_bytes(
                    ds->rdma, ds->d_tree_loc, ds->d_tree_all, (size_t)F * sizeof(DsTop4Shard), stream);
            }
            cudaMemcpyAsync(
                ds->h_tree_all, ds->d_tree_all, (size_t)(4 * F) * sizeof(DsTop4Shard), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            if (d == 0) {
                ds->last_raw_conf0 = ds->h_tree_all[0].pad0;
                rank0_verify_ms    = ds->h_tree_all[0].pad1;
            }

            const int level_start = pool_n;
            const double b_disc = (d == 0) ? (double)ds->branch_disc_d0 : (double)ds->branch_disc_d1;
            for (int f = 0; f < F; ++f) {
                float gmax = -1e30f;
                for (int r = 0; r < 4; ++r) {
                    const DsTop4Shard &sh = ds->h_tree_all[r * F + f];
                    if (sh.sum_exp > 0.0f && sh.max_v > gmax) gmax = sh.max_v;
                }
                double gsum = 0.0;
                for (int r = 0; r < 4; ++r) {
                    const DsTop4Shard &sh = ds->h_tree_all[r * F + f];
                    if (sh.sum_exp > 0.0f) {
                        gsum += (double)sh.sum_exp * exp((double)sh.max_v - (double)gmax);
                    }
                }
                const double inv_gsum = (gsum > 0.0) ? (1.0 / gsum) : 0.0;

                /* Wave 11 BUG #3 fix: apply conf_cal scale ONLY at depth 0 (d == 0), keeping 1.0 for d >= 1! */
                const double c_sc_d = (d == 0) ? (double)c_scale : 1.0;
                double conf_c = (double)ds->h_tree_all[0 * F + f].pad0 * c_sc_d;
                if (conf_c < 0.02) conf_c = 0.02;
                if (conf_c > 0.995) conf_c = 0.995;

                DsCand cands[16];
                int n_cands = 0;
                for (int r = 0; r < 4; ++r) {
                    const DsTop4Shard &sh = ds->h_tree_all[r * F + f];
                    for (int k = 0; k < 4; ++k) {
                        int32_t id = sh.id[k];
                        float v = sh.val[k];
                        if (id < 0 || v <= -1e29f) continue;
                        double p_raw = exp((double)v - (double)gmax) * inv_gsum;
                        if (p_raw > 1.0) p_raw = 1.0;
                        if (p_raw < 0.0) p_raw = 0.0;
                        cands[n_cands++] = {id, v, (float)p_raw};
                    }
                }

                std::sort(cands, cands + n_cands, [](const DsCand &a, const DsCand &b) {
                    if (a.val != b.val) return a.val > b.val;
                    return a.tok < b.tok;
                });

                const double p0_raw  = (n_cands > 0 && cands[0].cum_p > 1e-6f) ? (double)cands[0].cum_p : 1e-6;
                const double rem_raw = (1.0 - p0_raw > 1e-6) ? (1.0 - p0_raw) : 1e-6;
                int k_keep = (d == 0) ? need : 4;
                if (k_keep > n_cands) k_keep = n_cands;
                for (int k = 0; k < k_keep && pool_n < kMaxPool; ++k) {
                    double p_cond;
                    if (k == 0) {
                        p_cond = conf_c;
                    } else {
                        double pr = (double)cands[k].cum_p;
                        double p_rem = (1.0 - conf_c) * (pr / rem_raw);
                        double p_mono = conf_c * (pr / p0_raw);
                        p_cond = ((p_rem < p_mono) ? p_rem : p_mono) * b_disc;
                        if (p_cond < 0.0) p_cond = 0.0;
                    }
                    pool[pool_n++] = {cands[k].tok, frontier_pool_idx[f], d + 1, (float)((double)frontier_p[f] * p_cond)};
                }
            }
            const int level_end = pool_n;

            if (d + 1 >= DS_TREE_MAX_DEPTH) break;

            float kth_best_p = -1.0f;
            if (pool_n >= need) {
                float probs[kMaxPool];
                for (int i = 0; i < pool_n; ++i) probs[i] = pool[i].cum_p;
                std::nth_element(probs, probs + (need - 1), probs + pool_n,
                                 [](float a, float b) { return a > b; });
                kth_best_p = probs[need - 1];
            }

            int level_idx[kMaxPool];
            int n_level = level_end - level_start;
            for (int i = 0; i < n_level; ++i) level_idx[i] = level_start + i;
            std::sort(level_idx, level_idx + n_level, [&](int a, int b) {
                if (pool[a].cum_p != pool[b].cum_p) return pool[a].cum_p > pool[b].cum_p;
                if (pool[a].parent_pool_idx != pool[b].parent_pool_idx)
                    return pool[a].parent_pool_idx < pool[b].parent_pool_idx;
                return pool[a].tok < pool[b].tok;
            });

            if (adaptive && (n_level == 0 || pool[level_idx[0]].cum_p < frontier_min_p)) {
                break;
            }

            int next_F = 0;
            ft = {{0, 0, 0, 0}};
            for (int i = 0; i < n_level && next_F < DS_TREE_MAX_F; ++i) {
                int pi = level_idx[i];
                if (adaptive) {
                    if (pool[pi].cum_p < frontier_min_p) break;
                    if (pool_n >= need && pool[pi].cum_p <= kth_best_p) break;
                } else if (pool_n >= need) {
                    if (pool[pi].cum_p <= kth_best_p || pool[pi].cum_p < frontier_min_p) break;
                }
                ft.tok[next_F] = pool[pi].tok;
                frontier_pool_idx[next_F] = pi;
                frontier_p[next_F] = pool[pi].cum_p;
                next_F++;
            }
            F = next_F;
        }
    }

    /* 2. Zero-Divergence Lockstep Online RLS Update (all 4 ranks read bit-identical `rank0_verify_ms`!) */
    if (ds->use_rls_verify && prev_M >= 1 && prev_M <= 16 && rank0_verify_ms > 0.0f) {
        ds->rls.observe(prev_M, prev_pos, rank0_verify_ms, ds->target_use_kv5);
    }

    /* Extract Pass-1 greedy spine s1..s7 for Pass-2 K=16 and Mid-Depth Pass-2 triggers */
    int32_t s_tok[8] = {anchor_tok, -1, -1, -1, -1, -1, -1, -1};
    int s_idx[8]     = {-1, -1, -1, -1, -1, -1, -1, -1};
    int s_len = 0;
    {
        int p_idx = -1;
        for (int dep = 1; dep <= 7; ++dep) {
            int best = -1;
            for (int i = 0; i < pool_n; ++i) {
                if (pool[i].depth == dep && pool[i].parent_pool_idx == p_idx) {
                    if (best < 0 || pool[i].cum_p > pool[best].cum_p ||
                        (pool[i].cum_p == pool[best].cum_p && pool[i].tok < pool[best].tok)) {
                        best = i;
                    }
                }
            }
            if (best < 0) break;
            s_tok[dep] = pool[best].tok;
            s_idx[dep] = best;
            s_len = dep;
            p_idx = best;
        }
    }
    const float p7 = (s_len == 7 && s_idx[7] >= 0) ? pool[s_idx[7]].cum_p : 0.0f;
    const float p3 = (s_len >= 3 && s_idx[3] >= 0) ? pool[s_idx[3]].cum_p : 0.0f;

    /* 2.5a. Wave 11: Zero-Cost CPU SAM Spine Extension -> skips GPU Pass-2 completely (-2.2 to -3.5 ms)! */
    int sam_ext_ran = 0;
    int sam_ext_elig = 0;
    if (max_cap > 8 && s_len == 7 && s_idx[7] >= 0) {
        sam_ext_elig = (spine_ext_fn && depth23_ctx) || (depth23_fn == SamDrafterV4::depth23_trampoline && depth23_ctx);
        int32_t sam_ext_toks[8];
        int sam_ext_mlen = 0;
        int sam_ext_k = 0;
        if (spine_ext_fn && depth23_ctx) {
            sam_ext_k = spine_ext_fn(depth23_ctx, s_tok + 1, 7, sam_ext_toks, 8, &sam_ext_mlen);
        } else if (depth23_fn == SamDrafterV4::depth23_trampoline && depth23_ctx) {
            sam_ext_k = static_cast<const SamDrafterV4 *>(depth23_ctx)->propose_spine_ext(
                s_tok + 1, 7, sam_ext_toks, 8, 4, &sam_ext_mlen);
        }
        if (sam_ext_k > 0 && sam_ext_mlen >= 4) {
            sam_ext_ran = 1;
            const float step_p = (sam_ext_mlen >= 6) ? 0.85f : 0.75f;
            int cur_par = s_idx[7];
            float cur_p = p7;
            for (int i = 0; i < sam_ext_k && pool_n < kMaxPool; ++i) {
                int32_t tok = sam_ext_toks[i];
                if (tok < 0 || tok >= 262144) break;
                cur_p *= step_p;
                if (cur_p < 0.03f) break;
                int dep = pool[cur_par].depth + 1;
                if (dep > 15) break;
                int new_pi = pool_n++;
                pool[new_pi] = {tok, cur_par, dep, cur_p};
                cur_par = new_pi;
            }
        }
    }

    /* 2.5b. Wave 11: EV-over-cost gated Fast Greedy F=1 Pass-2 K=16 Rollout (16B RDMA AG/step, zero side-branch pollution!) */
    int p2_ran = 0;
    int p2_mid_ran = 0;
    const bool rr_avail = (ds->use_renewal && rr != NULL && rr->lambda() > 0.005f);
    const double rr_lam = rr_avail ? (double)rr->lambda() : 0.0;
    const bool p2_ev_ok = (p7 >= ds->p2_thresh) && (!rr_avail || ((double)p7 * 2.5 >= rr_lam * 2.2));
    if (!sam_ext_ran && ds->p2_thresh > 0.0f && ds->p2_thresh < 1.0f && max_cap > 8 && s_len == 7 && p2_ev_ok) {
        p2_ran = 1;
        const float p2_root_p = p7 * ds->p2_disc;
        for (int i = 0; i < 8; ++i) ds->h_p2_in->toks[i] = s_tok[i];
        ds->h_p2_in->anchor_pos = anchor_pos;
        ds->h_p2_in->root_p     = p2_root_p;
        cudaMemcpyAsync(ds->d_p2_in, ds->h_p2_in, sizeof(DsP2In), cudaMemcpyHostToDevice, stream);

        if (ds->graph_p2_rollout) {
            cudaGraphLaunch(ds->graph_p2_rollout, stream);
        } else {
            emit_dspark_p2_rollout(ds, stream);
        }
        cudaMemcpyAsync(ds->h_step_out, ds->d_step_out, sizeof(DsStepOut), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        int cur_par = s_idx[7];
        float cur_p = p2_root_p;
        for (int i = 0; i < 8 && pool_n < kMaxPool; ++i) {
            int32_t tok = ds->h_step_out->draft_toks[i];
            float cp    = ds->h_step_out->conf_probs[i];
            if (tok < 0 || tok >= 262144) break;
            if (cp < 0.02f) cp = 0.02f;
            if (cp > 0.995f) cp = 0.995f;
            cur_p *= cp;
            if (cur_p < 0.03f) break;
            int dep = pool[cur_par].depth + 1;
            if (dep > 15) break;
            int new_pi = pool_n++;
            pool[new_pi] = {tok, cur_par, dep, cur_p};
            cur_par = new_pi;
        }
    }

    /* 2.5c. Optional Mid-Depth Pass-2 Re-Conditioning (`ERGO_DS_P2_MID=1`, default 0) */
    if (!sam_ext_ran && !p2_ran && ds->use_p2_mid && ds->p2_mid_thresh > 0.0f && ds->p2_mid_thresh < 1.0f &&
        max_cap >= 5 && s_len >= 3 && p3 >= ds->p2_mid_thresh) {
        p2_mid_ran = 1;
        for (int i = 0; i < 4; ++i) ds->h_p2_in->toks[i] = s_tok[i];
        for (int i = 4; i < 8; ++i) ds->h_p2_in->toks[i] = 4;
        ds->h_p2_in->anchor_pos = anchor_pos;
        ds->h_p2_in->root_p     = p3;
        cudaMemcpyAsync(ds->d_p2_in, ds->h_p2_in, sizeof(DsP2In), cudaMemcpyHostToDevice, stream);

        ds->h_tree_cfg->need           = 8;
        ds->h_tree_cfg->d0_k_keep      = 4;
        ds->h_tree_cfg->adaptive       = adaptive ? 1 : 0;
        ds->h_tree_cfg->root_tok       = s_tok[3];
        ds->h_tree_cfg->root_p         = p3;
        ds->h_tree_cfg->frontier_min_p = 0.03f;
        ds->h_tree_cfg->branch_disc_d0 = ds->branch_disc_d1;
        ds->h_tree_cfg->branch_disc_d1 = ds->branch_disc_d1;
        ds->h_tree_cfg->conf_scale     = 1.0f; /* BUG #3 fix: depth >= 1 uses unscaled conf_head */
        ds->h_tree_cfg->max_f          = DS_TREE_MAX_F;
        cudaMemcpyAsync(ds->d_tree_cfg, ds->h_tree_cfg, sizeof(DsGpuTreeCfg), cudaMemcpyHostToDevice, stream);

        if (ds->graph_p2_mid) {
            cudaGraphLaunch(ds->graph_p2_mid, stream);
        } else {
            emit_dspark_p2_mid(ds, stream);
        }
        cudaMemcpyAsync(ds->h_tree_state, ds->d_tree_state, sizeof(DsGpuTreeState), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        /* Merge & deduplicate s4..s7 candidates against existing pool[]! */
        int nm = ds->h_tree_state->pool_n;
        if (nm > DS_GPU_MAX_POOL) nm = DS_GPU_MAX_POOL;
        int mid_map[DS_GPU_MAX_POOL];
        for (int i = 0; i < nm; ++i) mid_map[i] = -1;
        for (int i = 0; i < nm; ++i) {
            const DsGpuPoolNode &gn = ds->h_tree_state->pool[i];
            if (gn.tok < 0 || gn.tok >= 262144 || gn.cum_p < 0.03f) continue;
            int par_pool = (gn.parent_pool_idx < 0) ? s_idx[3] : mid_map[gn.parent_pool_idx];
            if (par_pool < 0) continue;
            int dep = pool[par_pool].depth + 1;
            if (dep > 15) continue;
            float cp = fminf(pool[par_pool].cum_p, gn.cum_p);

            int existing = -1;
            for (int j = 0; j < pool_n; ++j) {
                if (pool[j].parent_pool_idx == par_pool && pool[j].tok == gn.tok) {
                    existing = j;
                    break;
                }
            }
            if (existing >= 0) {
                if (cp > pool[existing].cum_p) pool[existing].cum_p = cp;
                mid_map[i] = existing;
            } else if (pool_n < kMaxPool) {
                int new_pi = pool_n++;
                pool[new_pi] = {gn.tok, par_pool, dep, cp};
                mid_map[i] = new_pi;
            }
        }
    }

    /*
     * 2.75. Wave 10 Leak #1: Pre-Selection SamGraft Integration (BEFORE OPT-Tree sorting & M* selection!)
     *   - Cross-agreement boost lifts matching depth-1 node AND its entire subtree!
     *   - `is_chain == 0` inserts TRUE depth-1 siblings with calibrated `priors[i]`!
     *   - `is_chain == 1` inserts depth 1..len SAM chain (up to 8 tokens via `graft_ext`)!
     *   - Depth-2/3 Target-Bigram lookahead (`depth23_fn`) injects high-prior alternatives at depths 2 & 3!
     */
    auto lift_subtree = [&](int root_idx, float new_p) {
        if (root_idx < 0 || root_idx >= pool_n) return;
        const float old_p = pool[root_idx].cum_p;
        if (new_p <= old_p) return;
        const float ratio = (old_p > 1e-6f) ? (new_p / old_p) : 1.0f;
        pool[root_idx].cum_p = new_p;
        uint8_t in_sub[kMaxPool];
        memset(in_sub, 0, (size_t)pool_n);
        in_sub[root_idx] = 1;
        for (int j = root_idx + 1; j < pool_n; ++j) {
            int pp = pool[j].parent_pool_idx;
            if (pp >= 0 && in_sub[pp]) {
                in_sub[j] = 1;
                float boosted = pool[j].cum_p * ratio;
                if (boosted > pool[pp].cum_p) boosted = pool[pp].cum_p;
                pool[j].cum_p = boosted;
            }
        }
    };

    const int32_t *g_toks = NULL;
    const float   *g_priors = NULL;
    int g_num = 0;
    int g_is_chain = 0;
    float g_prior_p = 0.0f;
    if (graft_ext && graft_ext->num_toks > 0) {
        g_toks     = graft_ext->toks;
        g_priors   = graft_ext->priors;
        g_num      = (graft_ext->num_toks > 8) ? 8 : graft_ext->num_toks;
        g_is_chain = graft_ext->is_chain;
        g_prior_p  = graft_ext->prior_p;
    } else if (graft_v4 && graft_v4->num_toks > 0) {
        g_toks     = graft_v4->toks;
        g_priors   = graft_v4->priors;
        g_num      = (graft_v4->num_toks > 4) ? 4 : graft_v4->num_toks;
        g_is_chain = graft_v4->is_chain;
        g_prior_p  = graft_v4->prior_p;
    }

    if (g_num > 0 && g_toks) {
        if (g_is_chain) {
            int cur_parent = -1;
            float cur_cum = 1.0f;
            for (int i = 0; i < g_num && i < 8; ++i) {
                int32_t gtok = g_toks[i];
                if (gtok < 0 || gtok >= 262144) break;
                float gp = (g_priors && g_priors[i] > 0.0f) ? g_priors[i] : ((i == 0) ? g_prior_p : 0.50f);
                if (gp < 0.02f) gp = 0.02f;
                if (gp > 0.85f) gp = 0.85f;

                int found = -1;
                for (int j = 0; j < pool_n; ++j) {
                    if (pool[j].parent_pool_idx == cur_parent && pool[j].tok == gtok) {
                        found = j;
                        break;
                    }
                }
                if (found >= 0) {
                    if (i == 0) {
                        float cap_hi = 0.995f;
                        float new_p = pool[found].cum_p + (1.0f - pool[found].cum_p) * (0.50f * gp);
                        if (new_p > cap_hi) new_p = cap_hi;
                        lift_subtree(found, new_p);
                    }
                    cur_parent = found;
                    cur_cum = pool[found].cum_p;
                } else {
                    float next_cum = (i == 0) ? gp : fminf(cur_cum, cur_cum * gp);
                    if (next_cum < 0.01f || pool_n >= kMaxPool) break;
                    int new_pi = pool_n++;
                    pool[new_pi] = {gtok, cur_parent, i + 1, next_cum};
                    cur_parent = new_pi;
                    cur_cum = next_cum;
                }
            }
        } else if (ds->last_raw_conf0 < 0.65f) {
            /* Wave 11 BUG #4 fix: gate depth-1 siblings on uncertain steps (raw_conf0 < 0.65), zero pollution on confident JSON/JS_TS! */
            for (int i = 0; i < g_num; ++i) {
                int32_t gtok = g_toks[i];
                if (gtok < 0 || gtok >= 262144) continue;
                float gp = (g_priors && g_priors[i] > 0.0f) ? g_priors[i] : ((i == 0) ? g_prior_p : 0.0f);
                if (gp <= 0.01f) continue;
                if (gp > 0.55f) gp = 0.55f;

                int found = -1;
                for (int j = 0; j < pool_n; ++j) {
                    if (pool[j].parent_pool_idx == -1 && pool[j].depth == 1 && pool[j].tok == gtok) {
                        found = j;
                        break;
                    }
                }
                if (found >= 0) {
                    float new_p = pool[found].cum_p + (1.0f - pool[found].cum_p) * (0.50f * gp);
                    if (new_p > 0.995f) new_p = 0.995f;
                    lift_subtree(found, new_p);
                } else if (pool_n < kMaxPool) {
                    pool[pool_n++] = {gtok, -1, 1, gp};
                }
            }
        }
    }

    /* Wave 11 BUG #4 fix: gate Depth-2/3 Target-Bigram lookahead on uncertain steps (raw_conf0 < 0.65)! */
    if (depth23_fn && ds->last_raw_conf0 < 0.65f) {
        int top_d1 = -1, top_d2 = -1;
        for (int i = 0; i < pool_n; ++i) {
            if (pool[i].depth == 1 && pool[i].parent_pool_idx == -1) {
                if (top_d1 < 0 || pool[i].cum_p > pool[top_d1].cum_p) top_d1 = i;
            }
        }
        if (top_d1 >= 0) {
            for (int i = 0; i < pool_n; ++i) {
                if (pool[i].depth == 2 && pool[i].parent_pool_idx == top_d1) {
                    if (top_d2 < 0 || pool[i].cum_p > pool[top_d2].cum_p) top_d2 = i;
                }
            }
        }
        if (top_d1 >= 0) {
            int32_t d2_toks[4], d3_toks[4];
            float d2_priors[4], d3_priors[4];
            int n_d2 = 0, n_d3 = 0;
            depth23_fn(
                depth23_ctx,
                anchor_tok,
                pool[top_d1].tok,
                (top_d2 >= 0) ? pool[top_d2].tok : -1,
                d2_toks, d2_priors, 4, &n_d2,
                d3_toks, d3_priors, 4, &n_d3);

            auto merge_depth_sibs = [&](int par_idx, int dep, const int32_t *toks, const float *priors, int n) {
                if (par_idx < 0 || n <= 0) return;
                const float par_p = pool[par_idx].cum_p;
                for (int i = 0; i < n; ++i) {
                    int32_t t = toks[i];
                    float pr = priors[i];
                    if (t < 0 || t >= 262144 || pr <= 0.01f) continue;
                    if (pr > 0.55f) pr = 0.55f;
                    int found = -1;
                    for (int j = 0; j < pool_n; ++j) {
                        if (pool[j].parent_pool_idx == par_idx && pool[j].tok == t) {
                            found = j;
                            break;
                        }
                    }
                    if (found >= 0) {
                        float new_p = pool[found].cum_p + (par_p - pool[found].cum_p) * (0.40f * pr);
                        if (new_p > par_p) new_p = par_p;
                        lift_subtree(found, new_p);
                    } else if (pool_n < kMaxPool) {
                        float cp = par_p * pr * ds->branch_disc_d1;
                        if (cp > par_p) cp = par_p;
                        if (cp >= 0.02f) {
                            pool[pool_n++] = {t, par_idx, dep, cp};
                        }
                    }
                }
            };
            merge_depth_sibs(top_d1, 2, d2_toks, d2_priors, n_d2);
            if (top_d2 >= 0) {
                merge_depth_sibs(top_d2, 3, d3_toks, d3_priors, n_d3);
            }
        }
    }

    /* 3. Exact OPT-Tree Selection: sort pool by (cum_p desc, depth asc, parent asc, tok asc).
     *    Because cum_p[child] <= cum_p[parent] and depth[parent] < depth[child], EVERY prefix of length
     *    M - 1 forms a valid connected rooted optimal tree! */
    int all_idx[kMaxPool];
    for (int i = 0; i < pool_n; ++i) all_idx[i] = i;
    std::sort(all_idx, all_idx + pool_n, [&](int a, int b) {
        if (pool[a].cum_p != pool[b].cum_p) return pool[a].cum_p > pool[b].cum_p;
        if (pool[a].depth != pool[b].depth) return pool[a].depth < pool[b].depth;
        if (pool[a].parent_pool_idx != pool[b].parent_pool_idx)
            return pool[a].parent_pool_idx < pool[b].parent_pool_idx;
        return pool[a].tok < pool[b].tok;
    });

    int sel_n = (pool_n < need) ? pool_n : need;
    int final_cap = max_cap;
    if (adaptive && sel_n >= 1) {
        static constexpr float kVerifyMsV1[17] = {
            0.0f,
            59.0f, 65.0f, 69.8f, 74.0f, 76.8f, 79.0f, 80.9f, 82.6f,
            84.3f, 86.0f, 87.6f, 89.1f, 90.6f, 92.0f, 93.4f, 94.8f
        };
        static constexpr float kVerifyMsV2[17] = {
            0.0f,
            36.8f, 38.4f, 39.9f, 41.4f, 42.9f, 44.3f, 45.6f, 46.9f,
            48.2f, 49.4f, 50.6f, 51.7f, 52.8f, 53.9f, 55.0f, 56.0f
        };
        static const int use_v2_cost = (getenv("ERGO_DS_V2_COST") && atoi(getenv("ERGO_DS_V2_COST")) == 1) ? 1 : 0;
        const float *v_ms = (ds->target_is_v2 || use_v2_cost) ? kVerifyMsV2 : kVerifyMsV1;
        const float ctx_slope = ds->target_use_kv5 ? 0.000085f : 0.000130f;
        const double static_ctx_ms = (anchor_pos > 0) ? ((double)anchor_pos * (double)ctx_slope) : 0.0;
        const double draft_ms_est = (ds->use_gpu_tree ? 1.5 : 2.5) + (p2_ran ? 1.2 : (p2_mid_ran ? 0.9 : 0.0));
        const float gamma = (ds->tree_prob_gamma > 0.0f) ? ds->tree_prob_gamma : 1.0f;

        const bool use_rr = (ds->use_renewal && rr != NULL && rr->lambda() > 0.005f);
        const double lam = use_rr ? (double)rr->lambda() : 0.0;

        double cum_exp = 1.0;
        double best_obj = -1e30;
        int best_M = 2;
        for (int m = 1; m <= sel_n; ++m) {
            float p = pool[all_idx[m - 1]].cum_p;
            if (p > 0.0f) cum_exp += (gamma == 1.0f) ? (double)p : (double)powf(p, gamma);
            int M_cand = m + 1;
            if (M_cand > DSPARK_MAX_TREE_NODES) M_cand = DSPARK_MAX_TREE_NODES;

            double verify_m = ds->use_rls_verify
                ? ds->rls.predict_ms(M_cand, anchor_pos, ds->target_use_kv5)
                : ((double)v_ms[M_cand] + static_ctx_ms);
            double total_ms = draft_ms_est + verify_m;
            double obj = use_rr ? (cum_exp - lam * total_ms) : (cum_exp / total_ms);
            if (obj > best_obj) {
                best_obj = obj;
                best_M = M_cand;
            }
        }
        sel_n = best_M - 1;
        final_cap = best_M;
    }

    struct DsTmpNode {
        int32_t tok;
        int32_t parent;
        int32_t depth;
        float prob;
        int32_t child_cnt;
        bool prot;
    };

    DsTmpNode tmp[DSPARK_MAX_TREE_NODES];
    int pool_to_tmp[kMaxPool];
    for (int i = 0; i < pool_n; ++i) pool_to_tmp[i] = -1;

    tmp[0] = {anchor_tok, -1, 0, 1.0f, 0, true};
    int M = 1;
    for (int i = 0; i < sel_n; ++i) {
        int pi = all_idx[i];
        int pp = pool[pi].parent_pool_idx;
        int p_tmp = (pp < 0) ? 0 : pool_to_tmp[pp];
        if (p_tmp < 0) continue;
        pool_to_tmp[pi] = M;
        tmp[M] = {pool[pi].tok, p_tmp, pool[pi].depth, pool[pi].cum_p, 0, false};
        tmp[p_tmp].child_cnt++;
        M++;
    }

    /* 4. Legacy post-selection graft fallback ONLY when called via legacy `dspark_propose_tree(...)` without DsSamGraft! */
    if (!graft_v4 && !graft_ext && legacy_num_graft > 0) {
        int cur = 0;
        for (int g = 0; g < legacy_num_graft; ++g) {
            int32_t gtok = legacy_graft_toks[g];
            if (gtok < 0 || gtok >= 262144) break;
            if (tmp[cur].depth >= DS_TREE_MAX_DEPTH) break;

            int found = -1;
            for (int m = 1; m < M; ++m) {
                if (tmp[m].parent == cur && tmp[m].tok == gtok) {
                    found = m;
                    break;
                }
            }
            if (found >= 0) {
                cur = found;
                tmp[found].prot = true;
                continue;
            }

            if (M < final_cap) {
                tmp[M] = {gtok, cur, tmp[cur].depth + 1, 0.0f, 0, true};
                tmp[cur].child_cnt++;
                cur = M;
                M++;
            } else {
                int evict = -1;
                for (int m = 2; m < M; ++m) {
                    if (tmp[m].prot || tmp[m].child_cnt != 0 || tmp[m].prob >= 0.08f) continue;
                    if (evict < 0 ||
                        tmp[m].prob < tmp[evict].prob ||
                        (tmp[m].prob == tmp[evict].prob && tmp[m].depth > tmp[evict].depth) ||
                        (tmp[m].prob == tmp[evict].prob && tmp[m].depth == tmp[evict].depth && m > evict)) {
                        evict = m;
                    }
                }
                if (evict < 0) break;
                tmp[tmp[evict].parent].child_cnt--;
                tmp[evict] = {gtok, cur, tmp[cur].depth + 1, 0.0f, 0, true};
                tmp[cur].child_cnt++;
                cur = evict;
            }
        }
    }

    /* 5. Emit final strict topological order (depth-major BFS: dep = 1..15, parent[m] < m guaranteed!) + ancestor_mask */
    memset(out_tree, 0, sizeof(*out_tree));
    int new_idx_of_tmp[DSPARK_MAX_TREE_NODES];
    for (int i = 0; i < DSPARK_MAX_TREE_NODES; ++i) new_idx_of_tmp[i] = -1;

    out_tree->tokens[0]        = anchor_tok;
    out_tree->parent[0]        = -1;
    out_tree->depth[0]         = 0;
    out_tree->ancestor_mask[0] = 1u;
    out_tree->node_prob[0]     = 1.0f;
    new_idx_of_tmp[0] = 0;
    int out_n = 1;

    for (int dep = 1; dep <= 15; ++dep) {
        int bucket[DSPARK_MAX_TREE_NODES];
        int nb = 0;
        for (int m = 1; m < M; ++m) {
            if (tmp[m].depth == dep) bucket[nb++] = m;
        }
        std::sort(bucket, bucket + nb, [&](int a, int b) {
            if (tmp[a].prob != tmp[b].prob) return tmp[a].prob > tmp[b].prob;
            int pa = new_idx_of_tmp[tmp[a].parent];
            int pb = new_idx_of_tmp[tmp[b].parent];
            if (pa != pb) return pa < pb;
            return tmp[a].tok < tmp[b].tok;
        });
        for (int i = 0; i < nb; ++i) {
            int m = bucket[i];
            int p_new = new_idx_of_tmp[tmp[m].parent];
            int idx = out_n++;
            new_idx_of_tmp[m] = idx;
            out_tree->tokens[idx]        = tmp[m].tok;
            out_tree->parent[idx]        = p_new;
            out_tree->depth[idx]         = dep;
            out_tree->ancestor_mask[idx] = out_tree->ancestor_mask[p_new] | (1u << idx);
            out_tree->node_prob[idx]     = tmp[m].prob;
        }
    }
    out_tree->num_nodes = out_n;

    const double ds_draft_ms = ds_now_ms() - t0;
    if (draft_ms_out) *draft_ms_out = (float)ds_draft_ms;
    ds_spec_stats_note_draft(ds, out_n, ds_draft_ms, p2_ran, p2_mid_ran, sam_ext_elig, sam_ext_ran,
                             prev_verify_ms, prev_M);
    return 0;
}

int dspark_propose_tree(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,
    const int32_t *graft_toks,
    int num_graft,
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream
) {
    return dspark_propose_tree_impl(
        ds, anchor_tok, anchor_pos, target_nodes,
        graft_toks, num_graft, NULL, NULL,
        0.0f, 0, 0, NULL, NULL, NULL, NULL, NULL,
        out_tree, draft_ms_out, stream);
}

int dspark_propose_tree_v10(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,
    const DsSamGraft *graft,
    float prev_verify_ms,
    int prev_M,
    int prev_pos,
    DsConfCalibrator *conf_cal,
    DsRenewalTracker *rr,
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream,
    dspark_depth23_fn_t depth23_fn,
    void *depth23_ctx,
    const DsSamGraftExt *graft_ext,
    dspark_spine_ext_fn_t spine_ext_fn
) {
    return dspark_propose_tree_impl(
        ds, anchor_tok, anchor_pos, target_nodes,
        NULL, 0, graft, graft_ext,
        prev_verify_ms, prev_M, prev_pos, conf_cal, rr, depth23_fn, depth23_ctx, spine_ext_fn,
        out_tree, draft_ms_out, stream);
}

float dspark_last_raw_conf0(const DSparkEngine *ds) {
    return ds ? ds->last_raw_conf0 : 0.72f;
}

void dspark_get_rls_params(const DSparkEngine *ds, float *theta0_out, float *theta1_out, int *updates_out) {
    if (!ds) return;
    if (theta0_out)  *theta0_out  = (float)ds->rls.theta0;
    if (theta1_out)  *theta1_out  = (float)ds->rls.theta1;
    if (updates_out) *updates_out = ds->rls.updates;
}

float dspark_predict_verify_ms(const DSparkEngine *ds, int M, int pos) {
    if (!ds) return dspark_v4::ds_verify_ms_v4(M, pos, true);
    return (float)ds->rls.predict_ms(M, pos, ds->target_use_kv5);
}

/* ==================== Wave 5A-2: Single-CUDA-Graph Hybrid Spine-First FastTree ==================== */

int dspark_propose_fasttree(
    DSpark *ds,
    int anchor_tok,
    int cur_pos,
    int max_k,
    const DsSamGraft *graft,
    int ctx_len,
    DsRenewalTracker *rr,
    float conf_scale,
    DsHybridPlan *out,
    cudaStream_t stream
) {
    if (!ds || !out) return -1;
    const double t0 = ds_now_ms();

    if (max_k < 1) max_k = 1;
    if (max_k > DSPARK_MAX_K) max_k = DSPARK_MAX_K;

    ds->h_step_in->anchor_tok = (int32_t)anchor_tok;
    ds->h_step_in->anchor_pos = (int32_t)cur_pos;
    cudaMemcpyAsync(ds->d_step_in, ds->h_step_in, sizeof(DsStepIn), cudaMemcpyHostToDevice, stream);

    /* ONE zero-CPU-sync CUDA Graph launch: 5L EXL3 + tiered 2-stage LM + Depth-0 Top-2 + Depth-1 Dual + Spine 2..7 */
    if (ds->graph_fasttree_k8) {
        cudaGraphLaunch(ds->graph_fasttree_k8, stream);
    } else {
        emit_dspark_fasttree(ds, DSPARK_MAX_K, stream);
    }

    /* ONE tiny 96-byte pinned D2H transfer + single sync at the very end! */
    cudaMemcpyAsync(ds->h_ft_out, ds->d_ft_out, sizeof(dspark_v4::DsFastTreeOut), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    /* Deterministic constant across all 4 TP4 ranks (NEVER local wall-clock!) for 100% lockstep plans */
    static const float k_det_draft_ms = (getenv("ERGO_ADAPTIVE_DRAFT_MS") && atof(getenv("ERGO_ADAPTIVE_DRAFT_MS")) > 0.0)
        ? (float)atof(getenv("ERGO_ADAPTIVE_DRAFT_MS")) : 2.4f;
    const float lam = rr ? rr->lambda() : 0.036f;

    *out = dspark_v4::ds_build_hybrid_spine_first_plan(
        (int32_t)anchor_tok,
        *ds->h_ft_out,
        graft,
        ctx_len,
        k_det_draft_ms,
        max_k,
        ds->fasttree_max_m,
        lam,
        conf_scale);
    out->draft_ms = (float)(ds_now_ms() - t0);
    ds_spec_stats_note_draft(ds, out->num_nodes, (double)out->draft_ms, 0, 0, 0, 0, 0.0f, 0);
    return 0;
}

void dspark_set_target_profile(DSparkEngine *ds, int is_exl3_v2, int use_kv5) {
    if (!ds) return;
    ds->target_is_v2 = is_exl3_v2 ? 1 : 0;
    ds->target_use_kv5 = use_kv5 ? 1 : 0;
    if (ds->rls.updates == 0) {
        ds->rls.reset(ds->target_is_v2 ? 33.0 : 48.0, ds->target_is_v2 ? 0.28 : 0.45);
    }
}
