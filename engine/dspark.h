#pragma once
/*
 * dspark.h — Pure C++/CUDA TP4 DSpark 5-layer drafter + exact 262K-vocab Markov head
 * + acceptance confidence_head for adaptive target verification depth!
 *
 * Zero Python, zero PyTorch:
 *   - 100% lossless drafter-only continuous-scale FP4 E2M1 G32 weights + lm_head with
 *     Blackwell BF16 Tensor Core MMA (`m16n8k16`) + double-buffered `L1::no_allocate` + PDL
 *     (target Ergo-1.1T still verifies every token with exact untouched INT8 lm_head!)
 *   - GQA-8 shared-KV attention, fused norms/ingest, pinned I/O, CUDA Graphs + 18us RDMA!
 */
#include "../comm/rdma_fabric.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
#include "../kernels/dspark_drafter_v4.cuh"
using DsSamGraft       = dspark_v4::DsSamGraft;
using DsRenewalTracker = dspark_v4::DsRenewalTracker;
using DsConfCalibrator = dspark_v4::DsConfCalibrator;
using DsHybridPlan     = dspark_v4::DsHybridPlan;
using DsFastTreeOut    = dspark_v4::DsFastTreeOut;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DSPARK_NUM_LAYERS 5
#define DSPARK_MAX_K      8
#define DSPARK_SW_SLOTS   32768

typedef const char *(*dspark_fp8_gemv_fn_t)(
    const void *x, const void *w, const float *scale, const void *bias, void *out,
    int m, int n, int k, cudaStream_t stream);

struct DSparkEngine;
typedef struct DSparkEngine DSpark;

int dspark_init(
    const char *pack_path,
    int rank,
    ergo_rdma_t *rdma,
    dspark_fp8_gemv_fn_t fn_fp8_gemv,
    dspark_fp8_gemv_fn_t fn_fp8_gemv_fp32,      /* optional: direct FP8 -> FP32 GEMV for LM_MODE=fp8 */
    dspark_fp8_gemv_fn_t fn_int8_gemv_fp32,
    const __nv_bfloat16 *shared_tok_embeddings, /* [65536, 8192] BF16 */
    const int8_t *shared_lm_head_int8,          /* [65536, 8192] INT8 */
    const float *shared_lm_head_scale,          /* [65536] F32 */
    int causal_query_attn,                      /* 0 = non-causal bidirectional DFlash (default), 1 = causal SWA */
    DSparkEngine **out_ds,
    char *err_buf,
    size_t err_cap
);

void dspark_destroy(DSparkEngine *ds);

/*
 * Step 1: Project accepted target aux hidden states [num_ctx, 5 * 8192] BF16 ->
 *         fc -> hidden_norm -> fused 5-layer K/V -> k_norm + NeoX RoPE -> BF16 KV cache.
 * Runs in < 0.25 ms for typical 1..8 accepted tokens!
 */
int dspark_ingest_context(
    DSparkEngine *ds,
    const __nv_bfloat16 *d_aux_5x8192, /* [num_ctx, 40960] BF16 */
    int num_ctx,
    int start_pos,
    cudaStream_t stream
);

/* Fast SM121 FP8xFP8 cublasLt big-batch context ingest for prefill chunks (M > 64) */
int dspark_ingest_context_fast(
    DSparkEngine *ds,
    void *cublas_lt_handle,           /* cublasLtHandle_t */
    void *d_lt_ws,                    /* 32 MiB cublasLt workspace */
    size_t lt_ws_bytes,
    __nv_fp8_e4m3 *d_aux_fp8_scratch, /* >= 1728 * 40960 bytes (67.5 MiB) */
    float *d_aux_scale_scratch,       /* >= 1728 floats */
    __nv_bfloat16 *d_fc_local_scratch,/* >= 1728 * 2560 * 2 bytes (8.5 MiB) */
    __nv_bfloat16 *d_fc_ag_scratch,   /* >= 4 * 1728 * 2048 * 2 bytes (27 MiB) */
    __nv_fp8_e4m3 *d_ctx_fp8_scratch, /* >= 1728 * 8192 bytes (13.5 MiB) */
    float *d_ctx_scale_scratch,       /* >= 1728 floats */
    const __nv_bfloat16 *d_aux_5x8192,
    int num_ctx,
    int start_pos,
    cudaStream_t stream
);

/*
 * Step 2: Run 5-layer DSpark query pass for K tokens [anchor_tok, mask_4, ..., mask_4]
 *         at positions [anchor_pos .. anchor_pos + K - 1] attending to context KV [0..anchor_pos-1]
 *         + query K/V, then shared INT8 lm_head + exact 262K-vocab sequential Markov head
 *         + confidence_head!
 *
 * Outputs (host pointers, synced on return):
 *   out_draft_tokens[K]  : K drafted tokens predicting positions [anchor_pos+1 .. anchor_pos+K]
 *   out_conf_probs[K]    : K sigmoid confidence probabilities in (0, 1)
 */
int dspark_propose_k(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int K,
    int32_t *out_draft_tokens,
    float *out_conf_probs,
    float *draft_ms_out,
    cudaStream_t stream
);

#define DSPARK_MAX_TREE_NODES 16

typedef struct {
    int32_t num_nodes;                             /* Total nodes M in [2..16], node 0 = anchor_tok */
    int32_t tokens[DSPARK_MAX_TREE_NODES];         /* tokens[0] = anchor_tok, tokens[1..M-1] = drafted */
    int32_t parent[DSPARK_MAX_TREE_NODES];         /* parent[0] = -1, parent[m] in [0..m-1] (topological order!) */
    int32_t depth[DSPARK_MAX_TREE_NODES];          /* depth[0] = 0, depth[m] = depth[parent[m]] + 1 (1..7) */
    uint32_t ancestor_mask[DSPARK_MAX_TREE_NODES]; /* bit j set iff node j is an ancestor of (or equal to) node m */
    float node_prob[DSPARK_MAX_TREE_NODES];        /* cumulative path probability for telemetry/OPT selection */
} DsTreeOut;

/*
 * Run single 5-layer DSpark forward (K=7 CUDA Graph) + exact Top-B Markov branching across
 * depths 0..6, returning an optimal Markov tree in strict topological order (`parent[m] < m`),
 * 100% lockstep identical across all 4 TP4 ranks!
 *
 * `target_nodes` modes:
 *   > 0  : Fixed tree size in [2..16] (e.g. 8, 12, or 16).
 *   == 0 : Adaptive OPT-Tree size M* in [2..8] maximizing calibrated expected tok/ms.
 *   < 0  : Adaptive OPT-Tree size M* in [2..min(12, max(2, -target_nodes))] (e.g. -8 or -12)
 *          maximizing (1 + sum_{m=1}^{M-1} node_prob[m]^gamma) / (k_draft_ms + verify_ms[M]),
 *          where gamma = ERGO_TREE_PROB_GAMMA (default 1.25).
 *
 * Optional `graft_toks` (from SAM/Token-Recycling, length `num_graft` <= 4) may be grafted as
 * an extra depth-1..num_graft branch if not already present in the tree!
 */
int dspark_propose_tree(
    DSparkEngine *ds,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,            /* >0: fixed [2..16]; 0: adaptive [2..8]; <0: adaptive [2..clamp(-target_nodes,2,12)] */
    const int32_t *graft_toks,   /* optional weak SAM/recycled continuation from anchor, may be NULL */
    int num_graft,               /* 0..4 */
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream
);

/* Wave 9: Inform DSpark adaptive OPT-Tree planner of target pack version (v2 faster verify curve) and KV5 mode. */
void dspark_set_target_profile(DSparkEngine *ds, int is_exl3_v2, int use_kv5);

/* Wave 10: Extended graft struct supporting 8-token Seq-SAM / Session-SAM chains + 4 depth-1 siblings. */
typedef struct {
    int32_t toks[8];
    float   priors[8];
    int32_t num_toks;
    float   prior_p;
    int32_t is_chain;   /* 1 = depth 1..num_toks chain; 0 = ranked depth-1 siblings */
    int32_t source;     /* 0=none, 1=seq_sam, 2=sess_sam, 3=target_bi, 4=trigram, 5=target_adj, 6=mru */
} DsSamGraftExt;

/* Wave 10: Optional <1us CPU callback injecting depth-2/3 Target-Bigram/Trigram siblings into pool[] before M* selection. */
typedef void (*dspark_depth23_fn_t)(
    void *ctx,
    int32_t anchor,
    int32_t s1,
    int32_t s2,
    int32_t *out_d2_toks,
    float *out_d2_priors,
    int max_d2,
    int *out_n_d2,
    int32_t *out_d3_toks,
    float *out_d3_priors,
    int max_d3,
    int *out_n_d3
);

/* Wave 11: Optional <1us CPU callback probing SAM suffix `(s4..s7)` to extend `s8..s15` on CPU and skip GPU Pass-2. */
typedef int (*dspark_spine_ext_fn_t)(
    void *ctx,
    const int32_t *suffix,
    int suffix_len,
    int32_t *out_ext,
    int max_k,
    int *match_len_out
);

/* Wave 10: Returns Rank-0 unscaled depth-0 conf_head probability from the last propose_tree call (for DsConfCalibrator::observe). */
float dspark_last_raw_conf0(const DSparkEngine *ds);

/* Wave 10: Inspect lockstep 2-param online RLS verify_ms(M) calibration parameters (telemetry / tests). */
void dspark_get_rls_params(const DSparkEngine *ds, float *theta0_out, float *theta1_out, int *updates_out);

/* Wave 11: Predict target verify_ms(M, pos) using DSpark's lockstep RLS model (for DsRenewalTracker::observe). */
float dspark_predict_verify_ms(const DSparkEngine *ds, int M, int pos);

#ifdef __cplusplus
/*
 * Wave 10/11 Turbo OPT-Tree Drafter:
 *   - 1-Sync GPU OPT-Tree Frontier (`graph_opt_tree_k7`, `ERGO_DS_GPU_TREE=1`)
 *   - Zero-Divergence Lockstep 2-Param Online RLS `verify_ms(M)` (`ERGO_RLS_VERIFY=1`, piggybacked in existing RDMA AG!)
 *   - `rotS8` Hadamard-Rotated INT8 KV Cache (`ERGO_DSPARK_KV_ROTS8=1`)
 *   - Wave 11 fixes: RLS warm-start `(33.0, 0.28)` + warmup outlier gate `35.0`, depth-0-only `DsConfCalibrator`,
 *     selective `SamGraft` (always Seq-SAM chain; gate siblings & depth23 on `raw_conf0 < 0.65`),
 *     fast greedy `F=1` Pass-2 + Zero-Cost CPU SAM spine extension (`s8..s15`).
 */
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
    dspark_depth23_fn_t depth23_fn = NULL,
    void *depth23_ctx = NULL,
    const DsSamGraftExt *graft_ext = NULL,
    dspark_spine_ext_fn_t spine_ext_fn = NULL
);

/*
 * Wave 5A-2 Single-CUDA-Graph Hybrid Spine-First FastTree Drafter (ZERO CPU sync inside graph!):
 *   - Runs ONE captured CUDA Graph (`graph_fasttree_k8`) for 5-layer EXL3 backbone + tiered 2-stage
 *     LM head (depths 0..7) + Depth-0 Top-2 (32B AG) + Depth-1 Dual-Branch (`spine0->spine1` and
 *     `alt0->alt1`, 32B AG) + Spine Markov depths 2..7, copying one tiny 96B `DsFastTreeOut` D2H.
 *   - Runs deterministic 4-rank lockstep `ds_build_hybrid_spine_first_plan()` comparing Linear(k+1)
 *     (k = 0..max_k <= 8, 0.0 ms tree penalty) vs Spine-First Tree(M) (M = 3..10, +0.010 tok margin)
 *     with `DsRenewalTracker`, online calibrated `conf_scale`, and optional `DsSamGraft` cross-agreement!
 */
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
);
#endif

#ifdef __cplusplus
}
#endif
