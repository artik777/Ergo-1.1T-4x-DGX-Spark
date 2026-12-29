#pragma once
/*
 * ergo_ops.cuh — Core SM121 CUDA kernels for Ergo-1.1T (zero PyTorch).
 * 100% exact mathematical parity with Amazon-FMR/Ergo:
 *   - FP32 residual stream with spherical ErgoResidual mixing:
 *       branch_coef   = sigmoid(s)
 *       residual_coef = sqrt(1 - sigmoid(s)^2)
 *   - Hybrid Local (SWA=512 + RoPE) / Global (NoPE) attention
 *   - Per-expert RMSNorm + shared_expert_output_norm combine
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* RMSNorm: y = bf16((x / rms(x)) * weight) */
void ergo_rmsnorm_bf16(
    const __nv_bfloat16 *x,
    const float *weight,
    __nv_bfloat16 *y,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream
);

/* Exact Ergo sublayer boundary (matches vllm.models.ergo.ops.residual_norm):
 *   1. If shared != NULL:
 *        branch = bf16(branch + bf16((shared / rms(shared)) * shared_scale))
 *   2. b_norm = (branch / rms(branch)) * post_norm_w
 *   3. residual (FP32) = branch_coef * b_norm + residual_coef * residual
 *   4. If norm_out != NULL:
 *        norm_out (BF16) = bf16((residual / rms(residual)) * next_norm_w)
 */
void ergo_residual_norm_fp32(
    float *residual,
    const __nv_bfloat16 *branch,
    const __nv_bfloat16 *shared,
    const float *shared_scale,
    const float *post_norm_w,
    const float *branch_coef,
    const float *residual_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream
);

/* Fused QK-RMSNorm + optional RoPE (use_rope=1 for local layers, 0 for NoPE global) + FP8 E4M3 KV write */
void ergo_qk_norm_rope_kv_fp8(
    const __nv_bfloat16 *qkv_in,
    const float *q_norm_w,
    const float *k_norm_w,
    const int32_t *positions,
    const int32_t *slot_ids,
    __nv_bfloat16 *q_out,
    __nv_fp8_e4m3 *k_cache,
    __nv_fp8_e4m3 *v_cache,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int use_rope,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

/* Exact Ergo sigmoid top-8 router with DeepSeek bias & scaling factor (2.8284271247461903) */
void ergo_router_sigmoid_topk8(
    const float *logits,
    const float *bias,
    int32_t *topk_ids,
    float *topk_weights,
    int num_tokens,
    int num_experts,
    float routing_scale,
    cudaStream_t stream
);

/* Per-expert RMSNorm + weighted top-8 combine on reduced MoE outputs:
 *   reduced_experts: [num_tokens, 8, hidden_size] BF16 (post TP4 sum)
 *   expert_out_norm: [256, hidden_size] F32
 *   topk_ids:        [num_tokens, 8] int32
 *   topk_weights:    [num_tokens, 8] F32
 *   out:             [num_tokens, hidden_size] BF16
 */
void ergo_moe_rmsnorm_combine(
    const __nv_bfloat16 *reduced_experts,
    const float *expert_out_norm,
    const int32_t *topk_ids,
    const float *topk_weights,
    __nv_bfloat16 *out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream
);

/* Fused zero-copy combine directly from routes9 [num_tokens, 9, hidden_size] (slot 0 = shared, 1..8 = experts):
 *   out = bf16(bf16(sum_k w_k * rms_norm(slot[k+1]) * exp_scale[id_k]) + bf16(rms_norm(slot[0]) * shared_scale))
 * Eliminates k_unpack_moe_slots + intermediate buffers completely!
 */
void ergo_moe_routes9_combine_bf16(
    const __nv_bfloat16 *routes9,
    const float *shared_out_norm,
    const float *expert_out_norm,
    const int32_t *topk_ids,
    const float *topk_weights,
    __nv_bfloat16 *out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream
);

/* Elementwise ReLU^2 activation in-place */
void ergo_relu2_bf16(__nv_bfloat16 *x, size_t n_elems, cudaStream_t stream);

/* Symmetric per-channel W8A16 INT8 LM Head GEMV */
void ergo_int8_lm_head_gemv(
    const __nv_bfloat16 *x,
    const int8_t *w_int8,
    const float *scale,
    float *out,
    int M,
    int N,
    int K,
    cudaStream_t stream
);

/* Single-launch 64-layer in-place FP8 KV compaction for accepted OPT-Tree path:
 *   d_k_caches, d_v_caches: device pointer arrays [64] of K/V caches ([slots, 2, 128] FP8 E4M3)
 *   d_path_idx: [n_emit] accepted tree node indices in 0..M-1, strictly increasing (path_idx[i] >= i)
 *   Local layers ((L + 1) % 4 != 0) wrap modulo local_slots; global layers use linear [0..global_slots-1].
 *   100% in-place safe with zero scratch buffers and zero race conditions.
 */
void ergo_kv_compact_accepted_64L(
    __nv_fp8_e4m3 *const *d_k_caches,
    __nv_fp8_e4m3 *const *d_v_caches,
    const int32_t *d_path_idx,
    int n_emit,
    int base_pos,
    int local_slots,
    int global_slots,
    cudaStream_t stream
);

/* In-place compaction of tapped aux hidden states d_aux_5x8192 [M, 40960] BF16:
 *   Copies row d_path_idx[i] -> row i for i = 0..n_emit-1 (strictly increasing d_path_idx).
 */
void ergo_aux_compact_accepted(
    __nv_bfloat16 *d_aux_5x8192,
    const int32_t *d_path_idx,
    int n_emit,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
