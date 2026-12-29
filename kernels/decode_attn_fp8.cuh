#pragma once
/*
 * decode_attn_fp8.cuh — CUDA-Graph-safe SM121 Split-KV FlashDecoding for Ergo-1.1T
 * Hybrid FP8 E4M3 KV cache (48 local SWA=512 + 16 global, GQA 16Q/2KV per TP4 rank, D=128).
 * Reads `seq_len` from device memory (`d_seq_len`) so one captured CUDA Graph replays
 * across all sequence lengths without recapture.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ergo_decode_attn_fp8(
    const __nv_bfloat16 *q,
    const __nv_fp8_e4m3 *k_cache,
    const __nv_fp8_e4m3 *v_cache,
    const int32_t *d_seq_len,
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
);

/*
 * OPT-Tree bitmask attention (CUDA-Graph safe, 100% lossless FP32 online softmax):
 *   - Prefix keys [kv_start_m .. base_pos - 1] are attended unconditionally, where
 *       depth_m    = d_tree_depths ? d_tree_depths[m] : max(0, popcount(tree_mask[m]) - 1)
 *       kv_start_m = (window > 0 && base_pos + depth_m + 1 > window)
 *                    ? min(base_pos, base_pos + depth_m + 1 - window) : 0
 *   - Tree keys [base_pos .. base_pos + M - 1] (j = 0..M-1) are attended iff
 *       ((d_tree_mask[m] >> j) & 1u) != 0
 *   - Supports M = 1..16 (up to 32) tree nodes, local SWA (window=512) and global (window=0),
 *     single-pass fast path (num_splits <= 1) and split-KV combine (num_splits > 1).
 */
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
);

#ifdef __cplusplus
}
#endif
