#pragma once
/*
 * eagle3.h — Standalone Pure C++/CUDA SM121 TP4 1-Layer Autoregressive EAGLE-3 Runtime
 * for Amazon Ergo-1.1T (`EXL3 2.50 bpw`, 100% Lossless on Target!).
 *
 * Architecture (initialized from `Amazon-FMR/Ergo-dspark` `fc + hidden_norm + L0 + final_norm`):
 *   - Context ingest (`eagle3_ingest_context`):
 *       `g_t = RMSNorm(fc(aux_5x8192_t), hidden_norm)` -> Layer-0 BF16 sliding-window KV cache
 *       (`[32768, 2, 128]`), saving `last_ctx_h = g_{anchor_pos - 1}` for depth-0 AR fusion.
 *   - Autoregressive 1-layer step (`eagle3_propose_tree`, 6 depths, frontier width F <= 4):
 *       1. `u_f = ar_fc(concat(RMSNorm(emb(tok_f), emb_norm), RMSNorm(h_prev[f], state_norm)))`
 *       2. 1 Qwen3 Transformer Layer (GQA 64Q / 8KV, head_dim=128, NeoX RoPE theta=1e6,
 *          eps=1e-12, SwiGLU 16384) with tree-masked attention over context KV + ancestor tree KV.
 *       3. 32,768-token frequency-ranked `d2t` draft head (TP4 sharded 8,192 rows/rank ->
 *          FP4 E2M1 G32 = 36 MiB/rank = ~0.15 ms/depth!), mapped back to full 262K Ergo IDs.
 *       4. Produces a Spine-First `DsTreeOut` (strict topological order `parent[m] < m`,
 *          bit-identical across all 4 TP4 ranks, zero compaction when primary spine wins!).
 *
 * Target latency on 4x DGX Spark (GB10 sm_121a):
 *   - ~0.56 ms/depth -> ~3.36 ms full 6-depth autoregressive M=8 tree!
 */
#include "../comm/rdma_fabric.h"
#include "dspark.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EAGLE3_SW_SLOTS       32768
#define EAGLE3_DRAFT_VOCAB    32768  /* default; runtime dynamically supports 32768 / 49152 / 65536 via hdr.vocab_local */
#define EAGLE3_LOCAL_VOCAB    8192   /* default (32768 / 4); runtime supports up to 16384 (65536 / 4) */
#define EAGLE3_MAX_DEPTH      6
#define EAGLE3_MAX_FRONTIER   4
#define EAGLE3_MAX_TREE_KV    32

struct Eagle3Engine;

/*
 * Initialize TP4 1-layer EAGLE-3 drafter from `eagle3_rank{r}.ergo` (`ErgoPackHeader`).
 * `rdma` may be NULL ONLY for single-rank standalone unit tests (world_size=1 loopback).
 * `fn_fp8_gemv` is optional (FP4 E2M1 G32 Blackwell Tensor Core MMA is used by default).
 * `shared_tok_embeddings`: target's TP4-sharded [65536, 8192] BF16 embeddings (not owned).
 * `shared_lm_head_int8` / `shared_lm_head_scale`: optional fallback if lm_head_d2t is absent from pack.
 */
int eagle3_init(
    const char *pack_path,
    int rank,
    ergo_rdma_t *rdma,
    dspark_fp8_gemv_fn_t fn_fp8_gemv,
    const __nv_bfloat16 *shared_tok_embeddings,
    const int8_t *shared_lm_head_int8,
    const float *shared_lm_head_scale,
    Eagle3Engine **out_e3,
    char *err_buf,
    size_t err_cap
);

void eagle3_destroy(Eagle3Engine *e3);

/*
 * Ingest accepted target aux hidden states [num_ctx, 5 * 8192] BF16 at positions
 * [start_pos .. start_pos + num_ctx - 1] into Layer-0 BF16 sliding-window KV cache,
 * updating `last_ctx_h` to the final ingested context feature `g_{start_pos + num_ctx - 1}`.
 */
int eagle3_ingest_context(
    Eagle3Engine *e3,
    const __nv_bfloat16 *d_aux_5x8192, /* [num_ctx, 40960] BF16 */
    int num_ctx,
    int start_pos,
    cudaStream_t stream
);

/*
 * Run 6-depth autoregressive 1-layer EAGLE-3 tree drafting (`F <= 4` frontier width)
 * from `(anchor_tok, anchor_pos)`, returning a Spine-First `DsTreeOut` (default `M = 8`,
 * strict topological order `parent[m] < m`, 100% deterministic & bit-identical across TP4 ranks!).
 *
 * `target_nodes`:
 *   > 0  : Fixed tree size in [2..DSPARK_MAX_TREE_NODES (16)] (recommended: 8).
 *   <= 0 : Adaptive OPT-Tree size in [2..clamp(target_nodes == 0 ? 8 : -target_nodes, 2, 12)].
 *
 * Optional `graft_toks` (from SAM/Token-Recycling, length `num_graft` <= 4) may be grafted
 * into low-probability leaf slots if not already present in the tree.
 */
int eagle3_propose_tree(
    Eagle3Engine *e3,
    int32_t anchor_tok,
    int anchor_pos,
    int target_nodes,
    const int32_t *graft_toks,
    int num_graft,
    DsTreeOut *out_tree,
    float *draft_ms_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
