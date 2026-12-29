/*
 * ergo_engine.cu — Full 64-layer TP4 standalone C++/CUDA engine (`libergo_fast.so`)
 * for Amazon Ergo-1.1T (EXL3 2.50 bpw mcg) on 4x NVIDIA DGX Spark (GB10, sm_121a).
 *
 * Sprint A C1-focused optimizations:
 *   - Sequence-Parallel ReduceScatter on MoE routes9 for M % 4 == 0 (M=8 C1 K=7 verify!):
 *     cuts MoE RDMA traffic 4x (1152 KB -> 288 KB/peer) & norm/combine 4x!
 *   - Full 64-layer CUDA Graph capture & replay for M=1 and M=8 (C1 K=7 verify)
 *   - Fused wait+reduce 1-hop dual-rail switched RDMA (TC=106, SL=3 -> +0/+0 drops)
 *   - Overlapped shared_expert || Router + SM121 EXL3 MoE v4
 */
#include "../include/ergo_fast.h"
#include "../comm/cluster_rpc.h"
#include "../comm/rdma_fabric.h"
#include "../kernels/decode_attn_fp8.cuh"
#include "../kernels/kv_q5_hadamard.cuh"
#include "../kernels/ergo_ops.cuh"
#include "../kernels/fp8_tc_gemm_sm121.cuh"
#include "../kernels/fp8_gemv_fast_sm121.cuh"
#include "../kernels/decode_fused_sharded_ops.cuh"
#include "../kernels/gumbel.cuh"
#include "../kernels/cert_lm_head_sm121.cuh"
#include "../kernels/dspark_drafter_v4.cuh"
#include "../kernels/dense_fp8_fused_sm121.cuh"
#include "../kernels/wo_lora.cuh"
#include "../kernels/int8_lm_head_fused_sm121.cuh"
#include "../kernels/exl3_v2_dense_sm121.cuh"
#include "../kernels/router_mma_sm121.cuh"
#include "../kernels/hstripe_combine_ops.cuh"
#include "dspark.h"
#include "eagle3.h"
#include "ergo_weights.h"
#include "prefill_fast_ops.cuh"
#include "sam_drafter.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

static_assert(offsetof(ergo_config_t, eagle3_pack_path) == 80,
              "ergo_config_t::eagle3_pack_path offset mismatch with Rust ErgoConfig");
static_assert(sizeof(ergo_config_t) == 88,
              "ergo_config_t size mismatch with Rust ErgoConfig");

typedef int (*fn_moe_worklist_words_t)(void);
typedef const char *(*fn_decode_moe_v4_t)(
    const void *input, const void *ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t *const *up_trellis, const __half *const *up_suh, const __half *const *up_svh, const int *up_bits,
    const uint16_t *const *down_trellis, const __half *const *down_suh, const __half *const *down_svh, const int *down_bits,
    const float *inv_scale_sq, int *work, __half *rotated, __half *act, void *output, const void *shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream);

typedef const char *(*fn_decode_moe_v4_direct_tx_t)(
    const void *input, const void *ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t *const *up_trellis, const __half *const *up_suh, const __half *const *up_svh, const int *up_bits,
    const uint16_t *const *down_trellis, const __half *const *down_suh, const __half *const *down_svh, const int *down_bits,
    const float *inv_scale_sq, int *work, __half *rotated, __half *act,
    uint8_t *uma_tx_dev, const uint32_t *d_gpu_sync, size_t tx_slot_stride,
    const void *shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream);

typedef const char *(*fn_hs_decode_up_t)(
    const void *input, const void *ids, int rows, int top_k, int experts, int hidden, int inter_local,
    const uint16_t *const *up_trellis, const __half *const *up_suh, const __half *const *up_svh,
    const int *up_bits, const __half *const *down_suh_r, int *work,
    __half *out_xd, uint8_t *uma_tx_dev, const uint32_t *d_gpu_sync,
    size_t tx_slot_stride, size_t tx_byte_offset,
    int input_type, int ids_i64, int shared_suh, cudaStream_t stream);

typedef const char *(*fn_hs_decode_down_t)(
    const __half *contig_xd, const uint8_t *uma_tx_dev, const uint8_t *uma_rx_dev,
    const uint32_t *d_gpu_sync, size_t tx_slot_stride, size_t rx_slot_stride, size_t xd_byte_offset,
    int rank, const int *work, int rows, int top_k, int experts, int inter_full, int hidden_local,
    const uint16_t *const *down_trellis, const __half *const *down_svh, const int *down_bits,
    const float *inv_scale_sq, void *out_y_r, float *d_sum_sq,
    int slot_offset, int output_type, int zero_sum_sq, cudaStream_t stream);

typedef int64_t (*fn_hs_pf_xd_bytes_t)(int rows, int top_k, int inter_local);
typedef int64_t (*fn_hs_pf_ws_bytes_t)(int rows, int top_k, int experts, int hidden, int max_rows, int flags);
typedef const char *(*fn_hs_pf_up_t)(
    const __nv_bfloat16 *x_bf16, const uint8_t *x_fp8_in, const float *x_scales_in,
    const int32_t *topk_ids, int rows, int top_k, int experts, int hidden, int inter_local,
    const uint16_t *const *up_trellis, const __half *const *up_suh, const __half *const *up_svh,
    int up_bits, const __half *const *down_suh_r,
    void *workspace, int64_t workspace_bytes, void *out_xd_tx,
    int flags, int max_rows, cudaStream_t stream);
typedef const char *(*fn_hs_pf_down_t)(
    const void *xd_gathered, int64_t peer_stride_bytes,
    int rows, int top_k, int experts, int inter_full, int hidden_local, int slot_offset,
    const uint16_t *const *down_trellis, const __half *const *down_svh, int down_bits,
    const float *inv_scale_sq, void *workspace, int64_t workspace_bytes,
    __nv_bfloat16 *out_y_r, float *d_sum_sq, int zero_sum_sq,
    int flags, int max_rows, cudaStream_t stream);

typedef const char *(*fn_fp8_gemv_t)(
    const void *x, const void *w, const float *scale, const void *bias, void *out,
    int m, int n, int k, cudaStream_t stream);

typedef int64_t (*fn_gp_ws_bytes_t)(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags);

typedef const char *(*fn_gp_v4_t)(
    const __nv_bfloat16 *x_bf16, const int32_t *topk_ids,
    int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
    const uint16_t *const *up_trellis, const __half *const *up_suh, const __half *const *up_svh, int up_bits,
    const uint16_t *const *down_trellis, const __half *const *down_suh, const __half *const *down_svh, int down_bits,
    const float *inv_scale_sq,
    const uint8_t *rot_fp8_in, const float *rot_scales_in,
    void *workspace, int64_t workspace_bytes,
    void *out_pack, int out_fmt, const int32_t *outlier_ch, int n_outliers,
    int flags, int max_rows, int stage_mask,
    cudaStream_t stream);

typedef const char *(*fn_flash_prefill_t)(
    const void *q, const void *k, const void *v, void *out, void *part_o, void *part_lse, void *counters,
    const void *block_table, const void *seq_lens, const void *query_start_loc, const void *q_scale,
    const void *k_scale, const void *v_scale, float softmax_scale, int64_t sq0, int64_t sq1, int64_t so0,
    int64_t so1, int64_t sk0, int64_t sk1, int64_t sk2, int64_t sv0, int64_t sv1, int64_t sv2, int bt_stride,
    int num_seqs, int total_q, int kv_heads, int block_size, int window, int splits, int stages, int p_split,
    cudaStream_t stream);

/* Copy shared_down [M, 8192] into routes9 slot 0 [M, 9, 8192] on shared_stream in parallel with MoE v4! */
__global__ void k_copy_shared_to_routes9(
    const __nv_bfloat16 *__restrict__ sh_dn,
    __nv_bfloat16 *__restrict__ routes9,
    int hidden_size
) {
    int m = blockIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(sh_dn + (size_t)m * hidden_size);
    uint4 *dst = reinterpret_cast<uint4 *>(routes9 + (size_t)m * 9 * hidden_size);
    int n8 = hidden_size >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
}

/* Compact padded [4, c_max, row_elems] BF16 non-uniform AllGather output into contiguous [M, row_elems] BF16 */
__global__ void k_compact_nonuniform_ag_rows(
    const __nv_bfloat16 *__restrict__ ag_padded,
    __nv_bfloat16 *__restrict__ out_contig,
    int M,
    int c_max,
    int row_elems
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int base = M / 4;
    int rem  = M % 4;
    int split = rem * (base + 1);
    int r, loc;
    if (m < split) {
        r = m / (base + 1);
        loc = m % (base + 1);
    } else {
        r = rem + (m - split) / base;
        loc = (m - split) % base;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(ag_padded + ((size_t)r * c_max + loc) * row_elems);
    uint4 *dst = reinterpret_cast<uint4 *>(out_contig + (size_t)m * row_elems);
    int n8 = row_elems >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
}

/* Compact padded [4, c_max, 8192] BF16 non-uniform AllGather output into contiguous [M, 8192] BF16 */
__global__ void k_compact_nonuniform_ag(
    const __nv_bfloat16 *__restrict__ ag_padded,
    __nv_bfloat16 *__restrict__ out_contig,
    int M,
    int c_max
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int base = M / 4;
    int rem  = M % 4;
    int split = rem * (base + 1);
    int r, loc;
    if (m < split) {
        r = m / (base + 1);
        loc = m % (base + 1);
    } else {
        r = rem + (m - split) / base;
        loc = (m - split) % base;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(ag_padded + ((size_t)r * c_max + loc) * 8192);
    uint4 *dst = reinterpret_cast<uint4 *>(out_contig + (size_t)m * 8192);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) dst[i] = src[i];
}

/* Pack shared_down [M, 8192] BF16 -> FP8B128 (8448 B/row) into slot 0 of d_routes9_fp8 [M, 9, 8448] */
__global__ void k_pack_bf16_to_fp8b128_slot0(
    const __nv_bfloat16 *__restrict__ sh_dn,
    uint8_t *__restrict__ routes9_fp8
) {
    int m = blockIdx.x;
    int blk = blockIdx.y; /* 0..63 (each blk = 128 elems = 32 lanes x 4) */
    int lane = threadIdx.x & 31;
    const __nv_bfloat162 *src2 = reinterpret_cast<const __nv_bfloat162 *>(
        sh_dn + (size_t)m * 8192 + (size_t)blk * 128 + lane * 4);
    float2 a = __bfloat1622float2(src2[0]);
    float2 b = __bfloat1622float2(src2[1]);
    float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    float inv_sc = 1.0f / sc;

    uint8_t *dst_row = routes9_fp8 + ((size_t)m * 9 + 0) * 8448;
    __nv_fp8_e4m3 q[4];
    q[0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, a.x * inv_sc)));
    q[1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, a.y * inv_sc)));
    q[2] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, b.x * inv_sc)));
    q[3] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, b.y * inv_sc)));
    *reinterpret_cast<uint32_t *>(dst_row + blk * 128 + lane * 4) = *reinterpret_cast<const uint32_t *>(q);
    if (lane == 0) *reinterpret_cast<float *>(dst_row + 8192 + blk * 4) = sc;
}

/* Per-tensor absmax + BF16 -> FP8 E4M3 quantization for flash_prefill_fp8_sm121 Q input */
__global__ void k_absmax_bf16(const __nv_bfloat16 *__restrict__ x, uint32_t *__restrict__ out_max_bits, size_t n) {
    __shared__ float sm[8];
    float local_max = 0.0f;
    size_t n2 = n >> 1;
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += (size_t)gridDim.x * blockDim.x) {
        float2 v = __bfloat1622float2(x2[i]);
        local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) atomicMax(out_max_bits, __float_as_uint(v));
    }
}

__global__ void k_quant_bf16_to_fp8_tensor(
    const __nv_bfloat16 *__restrict__ x,
    const uint32_t *__restrict__ max_bits,
    float *__restrict__ out_scale,
    __nv_fp8_e4m3 *__restrict__ out_fp8,
    size_t n
) {
    float amax = __uint_as_float(*max_bits);
    float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) out_scale[0] = sc;
    size_t n4 = n >> 2;
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x);
    uint32_t *dst4 = reinterpret_cast<uint32_t *>(out_fp8);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float2 a = __bfloat1622float2(x2[i * 2 + 0]);
        float2 b = __bfloat1622float2(x2[i * 2 + 1]);
        __nv_fp8_e4m3 q[4];
        q[0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, a.x * inv_sc)));
        q[1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, a.y * inv_sc)));
        q[2] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, b.x * inv_sc)));
        q[3] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, b.y * inv_sc)));
        dst4[i] = *reinterpret_cast<const uint32_t *>(q);
    }
}

__global__ void k_embed_tp4(
    const int32_t *__restrict__ token_ids,
    const __nv_bfloat16 *__restrict__ table,
    __nv_bfloat16 *__restrict__ out,
    int vocab_start,
    int vocab_local,
    int hidden_size
) {
    int tok = blockIdx.x;
    int tid = token_ids[tok];
    int local_id = tid - vocab_start;
    __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)tok * hidden_size);
    int n2 = hidden_size >> 1;
    if (local_id >= 0 && local_id < vocab_local) {
        const __nv_bfloat162 *src = reinterpret_cast<const __nv_bfloat162 *>(table + (size_t)local_id * hidden_size);
        for (int i = threadIdx.x; i < n2; i += blockDim.x) dst[i] = src[i];
    } else {
        __nv_bfloat162 z = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
        for (int i = threadIdx.x; i < n2; i += blockDim.x) dst[i] = z;
    }
}

__global__ void k_bf16_to_fp32(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

/* Capture FP32 residual [M, 8192] -> BF16 slot tap_idx (0..4) of d_aux_5x8192 [M, 40960] */
__global__ void k_tap_aux_fp32_to_bf16(
    const float *__restrict__ residual,
    __nv_bfloat16 *__restrict__ aux_5x8192,
    int tap_idx,
    int hidden_size
) {
    int m = blockIdx.x;
    const float2 *src = reinterpret_cast<const float2 *>(residual + (size_t)m * hidden_size);
    __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(
        aux_5x8192 + (size_t)m * (5 * hidden_size) + (size_t)tap_idx * hidden_size);
    int n2 = hidden_size >> 1;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 v = src[i];
        dst[i] = __floats2bfloat162_rn(v.x, v.y);
    }
}

/* Register-blocked batched Router GEMV: reads gate_kernel [256, 8192] BF16 ONCE for all M tokens!
 * Cuts M=8 router DRAM reads by 8x (2.02 GiB -> 0.25 GiB across 63 layers)!
 */
template <int MAX_M>
__global__ void k_router_gemv_batched(
    const __nv_bfloat16 *__restrict__ x,    /* [M, 8192] BF16 */
    const __nv_bfloat16 *__restrict__ gate, /* [256, 8192] BF16 */
    float *__restrict__ logits,             /* [M, 256] F32 */
    int M,
    int hidden_size
) {
    int exp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (exp_id >= 256) return;

    const uint4 *g8 = reinterpret_cast<const uint4 *>(gate + (size_t)exp_id * hidden_size);
    int n8 = hidden_size >> 3; /* 8 BF16 per uint4 */
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) acc[m] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
        uint4 gv = g8[i];
        const __nv_bfloat162 *g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
        float2 gf0 = __bfloat1622float2(g2[0]);
        float2 gf1 = __bfloat1622float2(g2[1]);
        float2 gf2 = __bfloat1622float2(g2[2]);
        float2 gf3 = __bfloat1622float2(g2[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; m++) {
            if (m < M) {
                const uint4 *x8 = reinterpret_cast<const uint4 *>(x + (size_t)m * hidden_size);
                uint4 xv = x8[i];
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                float2 xf0 = __bfloat1622float2(x2[0]);
                float2 xf1 = __bfloat1622float2(x2[1]);
                float2 xf2 = __bfloat1622float2(x2[2]);
                float2 xf3 = __bfloat1622float2(x2[3]);
                acc[m] += xf0.x * gf0.x + xf0.y * gf0.y
                        + xf1.x * gf1.x + xf1.y * gf1.y
                        + xf2.x * gf2.x + xf2.y * gf2.y
                        + xf3.x * gf3.x + xf3.y * gf3.y;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) logits[(size_t)m * 256 + exp_id] = v;
        }
    }
}

static void launch_router_gemv(const __nv_bfloat16 *x, const __nv_bfloat16 *gate, float *logits, int M, cudaStream_t st) {
    if (M <= 1)      k_router_gemv_batched<1><<<64, 128, 0, st>>>(x, gate, logits, M, 8192);
    else if (M <= 4) k_router_gemv_batched<4><<<64, 128, 0, st>>>(x, gate, logits, M, 8192);
    else if (M <= 8) k_router_gemv_batched<8><<<64, 128, 0, st>>>(x, gate, logits, M, 8192);
    else             k_router_gemv_batched<16><<<64, 128, 0, st>>>(x, gate, logits, M, 8192);
}

/* Fused split-K=2 L1::no_allocate Router GEMV + Sigmoid + Bias + Last-CTA Warp-Butterfly Top-8 (M <= 8) */
template <int MAX_M>
__global__ void k_router_gemv_topk8_fused(
    const __nv_bfloat16 *__restrict__ x,      /* [M, 8192] */
    const __nv_bfloat16 *__restrict__ gate,   /* [256, 8192] */
    const float *__restrict__ bias,           /* [256] */
    float *__restrict__ scratch,              /* [2 * MAX_M * 256] F32 */
    uint32_t *__restrict__ done_cnt,          /* [1] zero-init, auto-reset by last CTA */
    int32_t *__restrict__ topk_ids,           /* [M, 8] */
    float *__restrict__ topk_w,               /* [M, 8] */
    int M, float routing_scale
) {
    __shared__ float s_part[2][MAX_M];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e_loc = wid >> 1;
    int k_half = wid & 1;
    int exp_id = blockIdx.x * 2 + e_loc;

    const uint4 *g8 = reinterpret_cast<const uint4 *>(gate + (size_t)exp_id * 8192);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) acc[m] = 0.0f;

    int i_beg = k_half * 512 + lane;
    int i_end = (k_half + 1) * 512;
    for (int i = i_beg; i < i_end; i += 32) {
        uint4 gv;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(gv.x), "=r"(gv.y), "=r"(gv.z), "=r"(gv.w) : "l"(g8 + i));
        const __nv_bfloat162 *g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
        float2 gf0 = __bfloat1622float2(g2[0]), gf1 = __bfloat1622float2(g2[1]);
        float2 gf2 = __bfloat1622float2(g2[2]), gf3 = __bfloat1622float2(g2[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; m++) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + (size_t)m * 8192) + i);
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
                float2 xf2 = __bfloat1622float2(x2[2]), xf3 = __bfloat1622float2(x2[3]);
                acc[m] += xf0.x * gf0.x + xf0.y * gf0.y + xf1.x * gf1.x + xf1.y * gf1.y
                        + xf2.x * gf2.x + xf2.y * gf2.y + xf3.x * gf3.x + xf3.y * gf3.y;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0 && k_half == 1) s_part[e_loc][m] = v;
            acc[m] = v;
        }
    }
    __syncthreads();
    if (lane == 0 && k_half == 0) {
        float b = __ldg(bias + exp_id);
        #pragma unroll
        for (int m = 0; m < MAX_M; m++) {
            if (m < M) {
                float logit = acc[m] + s_part[e_loc][m];
                float p = 1.0f / (1.0f + expf(-logit));
                __stcg(scratch + (size_t)m * 256 + exp_id, p);
                __stcg(scratch + (size_t)(MAX_M + m) * 256 + exp_id, p + b);
            }
        }
    }
    __syncthreads();
    __threadfence();

    __shared__ int s_last;
    if (threadIdx.x == 0) {
        s_last = (atomicAdd(done_cnt, 1u) == 127u) ? 1 : 0;
        if (s_last) atomicExch(done_cnt, 0u);
    }
    __syncthreads();
    if (!s_last) return;

    for (int m = wid; m < M; m += 4) {
        float pr[8], sc[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int e = lane + j * 32;
            /* MUST use __ldcg (L2-coherent load) so the last CTA never reads stale L1 from layer L-1! */
            pr[j] = __ldcg(scratch + (size_t)m * 256 + e);
            sc[j] = __ldcg(scratch + (size_t)(MAX_M + m) * 256 + e);
        }
        int best_id[8];
        float best_p[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float bv = -1e30f;
            int bj = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) { if (sc[j] > bv) { bv = sc[j]; bj = j; } }
            int be = lane + bj * 32;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oe = __shfl_xor_sync(0xffffffffu, be, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            best_id[k] = be;
            float picked = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (lane + j * 32 == be) { picked = pr[j]; sc[j] = -1e30f; }
            }
            best_p[k] = __shfl_sync(0xffffffffu, picked, be & 31);
            wsum += best_p[k];
        }
        float inv = (wsum > 0.0f) ? (routing_scale / wsum) : 0.0f;
        if (lane < 8) {
            topk_ids[(size_t)m * 8 + lane] = best_id[lane];
            topk_w[(size_t)m * 8 + lane] = best_p[lane] * inv;
        }
    }
}

/* Fused routes9_combine + post_ffn residual_norm (for non-SP M=1..2 decode graphs!) */
__global__ void k_moe_routes9_combine_resnorm_fp32(
    const __nv_bfloat16 *__restrict__ routes9,
    const float *__restrict__ shared_scale,
    const float *__restrict__ exp_scale,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_w,
    float *__restrict__ residual,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_out,
    float eps
) {
    __shared__ float smem[32];
    __shared__ float s_inv[9];
    int tok = blockIdx.x;
    int tid = threadIdx.x;

    auto blk_sum = [&](float v) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if ((tid & 31) == 0) smem[tid >> 5] = v;
        __syncthreads();
        v = (tid < 16) ? smem[tid] : 0.0f;
        if ((tid >> 5) == 0) {
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) smem[0] = v;
        }
        __syncthreads();
        return smem[0];
    };

    for (int s = 0; s < 9; s++) {
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(routes9 + ((size_t)tok * 9 + s) * 8192);
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            float2 v = __bfloat1622float2(p2[tid + it * 512]);
            sq += v.x * v.x + v.y * v.y;
        }
        float tot = blk_sum(sq);
        if (tid == 0) s_inv[s] = rsqrtf(tot / 8192.0f + eps);
        __syncthreads();
    }

    int ids[8];
    float ws[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        ids[k] = topk_ids[(size_t)tok * 8 + k];
        ws[k]  = topk_w[(size_t)tok * 8 + k] * s_inv[k + 1];
    }
    float sh_inv = s_inv[0];
    const __nv_bfloat162 *sh2 = reinterpret_cast<const __nv_bfloat162 *>(routes9 + ((size_t)tok * 9 + 0) * 8192);
    const float2 *sh_sc2 = reinterpret_cast<const float2 *>(shared_scale);

    float2 br[8];
    float b_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = tid + it * 512;
        float2 acc = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(routes9 + ((size_t)tok * 9 + (k + 1)) * 8192);
            const float2 *sc2 = reinterpret_cast<const float2 *>(exp_scale + (size_t)ids[k] * 8192);
            float2 v = __bfloat1622float2(e2[i]);
            float2 sc = sc2[i];
            acc.x += (v.x * ws[k]) * sc.x;
            acc.y += (v.y * ws[k]) * sc.y;
        }
        __nv_bfloat162 moe_bf = __float22bfloat162_rn(acc);
        float2 sh_v = __bfloat1622float2(sh2[i]);
        float2 sh_s = sh_sc2[i];
        __nv_bfloat162 sh_bf = __float22bfloat162_rn(make_float2(sh_v.x * sh_inv * sh_s.x, sh_v.y * sh_inv * sh_s.y));
        float2 mf = __bfloat1622float2(moe_bf), sf = __bfloat1622float2(sh_bf);
        __nv_bfloat162 b_bf = __float22bfloat162_rn(make_float2(mf.x + sf.x, mf.y + sf.y));
        br[it] = __bfloat1622float2(b_bf);
        b_sq += br[it].x * br[it].x + br[it].y * br[it].y;
    }
    float inv_b = rsqrtf(blk_sum(b_sq) / 8192.0f + eps);

    float2 *r2 = reinterpret_cast<float2 *>(residual + (size_t)tok * 8192);
    const float2 *pw2 = reinterpret_cast<const float2 *>(post_w);
    const float2 *bc2 = reinterpret_cast<const float2 *>(branch_coef);
    const float2 *rc2 = reinterpret_cast<const float2 *>(res_coef);
    float2 nr[8];
    float r_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = tid + it * 512;
        float2 rv = r2[i], pw = pw2[i], bc = bc2[i], rc = rc2[i];
        nr[it].x = bc.x * (br[it].x * inv_b * pw.x) + rc.x * rv.x;
        nr[it].y = bc.y * (br[it].y * inv_b * pw.y) + rc.y * rv.y;
        r2[i] = nr[it];
        r_sq += nr[it].x * nr[it].x + nr[it].y * nr[it].y;
    }
    float inv_r = rsqrtf(blk_sum(r_sq) / 8192.0f + eps);
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(norm_out + (size_t)tok * 8192);
    const float2 *nw2 = reinterpret_cast<const float2 *>(next_w);
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = tid + it * 512;
        float2 nw = nw2[i];
        o2[i] = __float22bfloat162_rn(make_float2(nr[it].x * inv_r * nw.x, nr[it].y * inv_r * nw.y));
    }
}

__global__ void k_unpack_moe_slots(
    const __nv_bfloat16 *__restrict__ routes9,
    __nv_bfloat16 *__restrict__ shared_out,
    __nv_bfloat16 *__restrict__ experts8_out,
    int hidden_size
) {
    int tok = blockIdx.y;
    int slot = blockIdx.x; /* 0..8 */
    size_t n2 = hidden_size >> 1;
    const __nv_bfloat162 *src = reinterpret_cast<const __nv_bfloat162 *>(routes9 + ((size_t)tok * 9 + slot) * hidden_size);
    __nv_bfloat162 *dst = (slot == 0)
        ? reinterpret_cast<__nv_bfloat162 *>(shared_out + (size_t)tok * hidden_size)
        : reinterpret_cast<__nv_bfloat162 *>(experts8_out + ((size_t)tok * 8 + (slot - 1)) * hidden_size);
    for (size_t i = threadIdx.x; i < n2; i += blockDim.x) dst[i] = src[i];
}

/* Dequantize per-channel FP8 E4M3 [N, K] -> BF16 [N, K] for cuBLAS Tensor Core prefill GEMM (M > 16) */
__global__ void k_dequant_fp8_to_bf16(
    const __nv_fp8_e4m3 *__restrict__ w_fp8,
    const float *__restrict__ scale,
    __nv_bfloat16 *__restrict__ w_bf16,
    int N, int K
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = ((size_t)N * K) >> 2;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const uint32_t *src4 = reinterpret_cast<const uint32_t *>(w_fp8);
    __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(w_bf16);
    int k4 = K >> 2;
    for (size_t i = idx; i < total4; i += stride) {
        int row = (int)(i / k4);
        float sc = scale[row];
        uint32_t raw = src4[i];
        const __nv_fp8_e4m3 *p = reinterpret_cast<const __nv_fp8_e4m3 *>(&raw);
        dst2[i * 2 + 0] = __floats2bfloat162_rn((float)p[0] * sc, (float)p[1] * sc);
        dst2[i * 2 + 1] = __floats2bfloat162_rn((float)p[2] * sc, (float)p[3] * sc);
    }
}

/* Multiply row-major BF16 out[M, N] column-wise by per-channel F32 w_scale[N] */
__global__ void k_mul_col_scale_bf16(
    __nv_bfloat16 *__restrict__ out,
    const float *__restrict__ w_scale,
    int M, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = ((size_t)M * N) >> 1;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int n2 = N >> 1;
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(out);
    const float2 *s2 = reinterpret_cast<const float2 *>(w_scale);
    for (size_t i = idx; i < total2; i += stride) {
        int col2 = (int)(i % n2);
        float2 v = __bfloat1622float2(o2[i]);
        float2 sc = s2[col2];
        o2[i] = __floats2bfloat162_rn(v.x * sc.x, v.y * sc.y);
    }
}

struct alignas(16) SampleCfg {
    float inv_temp;   /* 0.0f = exact greedy argmax; >0 = exact Gumbel-Max temperature draw */
    int32_t base_pos; /* starting token position for deterministic RNG */
    uint64_t seed;
};

struct alignas(16) ArgmaxShard {
    float val;
    int32_t id;
    int32_t pad0;
    int32_t pad1;
};

static __device__ __forceinline__ float gumbel_noise(uint64_t seed, int32_t pos, int32_t vid) {
    uint64_t x = seed ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL)
                      ^ ((uint64_t)(uint32_t)vid * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return ergo_gumbel_from_hash(x);
}

/* Argmax (or exact Gumbel-Max temperature sample) across M rows in parallel */
__global__ void k_local_argmax_batch(
    const float *__restrict__ logits, /* [M, vocab_local] */
    int vocab_local,
    int vocab_start,
    const SampleCfg *__restrict__ scfg,
    const int32_t *__restrict__ positions, /* optional [M] per-row position (NULL -> base_pos + m) */
    ArgmaxShard *__restrict__ out_shards   /* [M] */
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float *row = logits + (size_t)m * vocab_local;
    float inv_t = scfg ? scfg->inv_temp : 0.0f;
    int32_t pos = positions ? positions[m] : (scfg ? (scfg->base_pos + m) : m);
    uint64_t seed = scfg ? scfg->seed : 0ULL;

    float best_v = -1e30f;
    int32_t best_i = vocab_start;
    if (inv_t <= 0.0f) {
        for (int i = tid; i < vocab_local; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = vocab_start + i; }
        }
    } else {
        for (int i = tid; i < vocab_local; i += blockDim.x) {
            int32_t gid = vocab_start + i;
            float v = row[i] * inv_t + gumbel_noise(seed, pos, gid);
            if (v > best_v) { best_v = v; best_i = gid; }
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid] = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_shards[m].val = s_val[0];
        out_shards[m].id = s_id[0];
        out_shards[m].pad0 = 0;
        out_shards[m].pad1 = 0;
    }
}

/* ==================== ETAP v2 Zero-Overhead Prefill Tap + Top-16 Logit Dumper ==================== */

static constexpr uint64_t ETAP_V2_MAGIC   = 0x325041544F475245ULL; /* "ERGOTAP2" */
static constexpr uint32_t ETAP_V2_VERSION = 2u;
static constexpr int      ETAP_SLICE_MAX  = 256; /* max tokens per micro-slice (8 MiB F32 @ N_tile=8192) */
static constexpr int      ETAP_AUX_PIN_M  = 64;  /* Rank 0 pinned aux staging rows (5 MiB) */
static constexpr int      ETAP_LM_NTILE   = 8192;/* INT8->BF16 weight tile rows (128 MiB <= 200 MiB d_w_bf16) */

struct EtapHeaderV2 {
    uint64_t magic;          /*  0: 0x325041544F475245ULL ("ERGOTAP2") */
    uint32_t version;        /*  8: 2 */
    uint32_t num_tokens;     /* 12: T */
    uint32_t prompt_tokens;  /* 16: P (0 for raw prefill teacher-forcing) */
    uint32_t hidden_dim;     /* 20: 8192 */
    uint32_t num_taps;       /* 24: 5 (L in {1, 16, 31, 46, 61}) */
    uint32_t topk;           /* 28: 16 */
    uint32_t category_id;    /* 32: 0 */
    uint32_t flags;          /* 36: bit0=has_topk | bit1=vals_are_fp16 (= 3) */
    uint64_t aux_offset;     /* 40: align64(64 + 8 * T) */
    uint64_t logits_offset;  /* 48: align64(aux_offset + 81920 * T) */
    uint64_t reserved;       /* 56: 0 */
};
static_assert(sizeof(EtapHeaderV2) == 64, "ETAP v2 header must be exactly 64 bytes");

/* TP4 shard summary per token: 112 B = 7 x 16B (exact 16B multiple for ergo_rdma_allgather_bytes) */
struct alignas(16) EtapTop16Shard {
    int32_t ids[16];     /* 64 B: global vocab IDs (v_start + local_col), sorted descending */
    __half  vals[16];    /* 32 B: FP16 logits (sorted descending) */
    float   max_v;       /*  4 B: exact F32 shard max */
    float   sum_exp;     /*  4 B: exact F32 shard sum(exp(v - max_v)) */
    float   pad[2];      /*  8 B */
};
static_assert(sizeof(EtapTop16Shard) == 112, "EtapTop16Shard must be 112B (multiple of 16B for RDMA AG)");

/* Exact lossless int8 -> BF16 conversion (every int8 in [-128, 127] is 100% bit-exact in BF16!) */
__global__ void k_dequant_int8_to_bf16_raw(
    const int8_t *__restrict__ w_int8,
    __nv_bfloat16 *__restrict__ w_bf16,
    size_t n_elems
) {
    size_t total16 = n_elems >> 4;
    const uint4 *src16 = reinterpret_cast<const uint4 *>(w_int8);
    uint4 *dst16 = reinterpret_cast<uint4 *>(w_bf16);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < total16;
         i += (size_t)gridDim.x * blockDim.x) {
        uint4 raw = src16[i];
        const int8_t *q = reinterpret_cast<const int8_t *>(&raw);
        __nv_bfloat162 b[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            b[j] = __floats2bfloat162_rn((float)q[j * 2 + 0], (float)q[j * 2 + 1]);
        }
        uint4 o0, o1;
        memcpy(&o0, &b[0], 16);
        memcpy(&o1, &b[4], 16);
        dst16[i * 2 + 0] = o0;
        dst16[i * 2 + 1] = o1;
    }
}

/* Exact per-rank Top-16 + online (max_v, sum_exp) over [sc, vocab_tile] F32 logits (optional per-col F32 scale).
 * Supports single-pass full 65536 slice (merge_existing=0) OR multi-tile online merge (8 x 8192 tiles). */
__global__ void k_tap_local_top16_lse_tile(
    const float *__restrict__ logits,        /* [sc, vocab_tile] F32 */
    const float *__restrict__ col_scale,     /* optional [vocab_tile] F32 (NULL if already scaled) */
    int vocab_tile,
    int vocab_start,
    int merge_existing,                      /* 0 = init, 1 = merge into existing out_shards/out_vals_f32 */
    EtapTop16Shard *__restrict__ out_shards, /* [sc] */
    float *__restrict__ out_vals_f32         /* [sc, 16] exact F32 values across tiles */
) {
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_wtid[8];
    __shared__ float   s_bcast_val;
    __shared__ int32_t s_bcast_id;
    __shared__ int32_t s_bcast_tid;

    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float   t_val[16];
    int32_t t_id[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        t_val[k] = -INFINITY;
        t_id[k]  = 0x7fffffff;
    }
    float t_max = -INFINITY;
    float t_sum = 0.0f;

    const float *row = logits + (size_t)m * vocab_tile;
    for (int col = tid; col < vocab_tile; col += 256) {
        float v = row[col];
        if (col_scale) v *= __ldg(col_scale + col);
        if (!(v == v)) continue; /* ignore NaN */
        const int32_t gid = vocab_start + col;
        if (v > t_max) {
            t_sum = (t_sum > 0.0f) ? (t_sum * expf(t_max - v) + 1.0f) : 1.0f;
            t_max = v;
        } else {
            t_sum += expf(v - t_max);
        }
        if (v > t_val[15] || (v == t_val[15] && gid < t_id[15])) {
            int pos = 15;
            while (pos > 0 && (v > t_val[pos - 1] || (v == t_val[pos - 1] && gid < t_id[pos - 1]))) {
                t_val[pos] = t_val[pos - 1];
                t_id[pos]  = t_id[pos - 1];
                pos--;
            }
            t_val[pos] = v;
            t_id[pos]  = gid;
        }
    }

    /* 1. Block max reduction */
    float wmax = t_max;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    if (lane == 0) s_wval[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_wval[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        }
        if (lane == 0) s_bcast_val = bm;
    }
    __syncthreads();
    const float blk_max = s_bcast_val;

    /* 2. Block sum(exp(v - blk_max)) reduction */
    float my_s = (t_sum > 0.0f) ? (t_sum * expf(t_max - blk_max)) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_s += __shfl_xor_sync(0xffffffffu, my_s, off);
    }
    if (lane == 0) s_wval[warp] = my_s;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 8) ? s_wval[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bs += __shfl_xor_sync(0xffffffffu, bs, off);
        }
        if (lane == 0) s_bcast_val = bs;
    }
    __syncthreads();
    const float blk_sum = s_bcast_val;

    /* 3. Exact 16-round cursor-argmax extraction across all 256 threads (deterministic tie-break: smaller id wins) */
    int ptr = 0;
    float   top_v[16];
    int32_t top_i[16];
    for (int k = 0; k < 16; k++) {
        float   cv   = (ptr < 16) ? t_val[ptr] : -INFINITY;
        int32_t cid  = (ptr < 16) ? t_id[ptr]  : 0x7fffffff;
        int32_t ctid = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov   = __shfl_xor_sync(0xffffffffu, cv, off);
            int32_t oid  = __shfl_xor_sync(0xffffffffu, cid, off);
            int32_t otid = __shfl_xor_sync(0xffffffffu, ctid, off);
            if (ov > cv || (ov == cv && oid < cid)) {
                cv = ov; cid = oid; ctid = otid;
            }
        }
        if (lane == 0) {
            s_wval[warp] = cv;
            s_wid[warp]  = cid;
            s_wtid[warp] = ctid;
        }
        __syncthreads();
        if (warp == 0) {
            float   bv   = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bid  = (lane < 8) ? s_wid[lane]  : 0x7fffffff;
            int32_t btid = (lane < 8) ? s_wtid[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov   = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oid  = __shfl_xor_sync(0xffffffffu, bid, off);
                int32_t otid = __shfl_xor_sync(0xffffffffu, btid, off);
                if (ov > bv || (ov == bv && oid < bid)) {
                    bv = ov; bid = oid; btid = otid;
                }
            }
            if (lane == 0) {
                s_bcast_val = bv;
                s_bcast_id  = bid;
                s_bcast_tid = btid;
            }
        }
        __syncthreads();
        if (tid == 0) {
            top_v[k] = s_bcast_val;
            top_i[k] = s_bcast_id;
        }
        if (tid == s_bcast_tid) {
            ptr++;
        }
        __syncthreads();
    }

    /* 4. Store or exact-F32 merge into out_shards[m] */
    if (tid == 0) {
        EtapTop16Shard &dst = out_shards[m];
        float *vf = out_vals_f32 + (size_t)m * 16;
        if (!merge_existing) {
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                dst.ids[k]  = top_i[k];
                dst.vals[k] = __float2half_rn(top_v[k]);
                vf[k]       = top_v[k];
            }
            dst.max_v   = blk_max;
            dst.sum_exp = blk_sum;
            dst.pad[0]  = 0.0f;
            dst.pad[1]  = 0.0f;
        } else {
            float   prev_v[16];
            int32_t prev_i[16];
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                prev_v[k] = vf[k];
                prev_i[k] = dst.ids[k];
            }
            int pa = 0, pb = 0;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                bool take_a = (prev_v[pa] > top_v[pb]) ||
                              (prev_v[pa] == top_v[pb] && prev_i[pa] < top_i[pb]);
                float   mv = take_a ? prev_v[pa] : top_v[pb];
                int32_t mi = take_a ? prev_i[pa] : top_i[pb];
                if (take_a) pa++; else pb++;
                dst.ids[k]  = mi;
                dst.vals[k] = __float2half_rn(mv);
                vf[k]       = mv;
            }
            float old_max = dst.max_v;
            float old_sum = dst.sum_exp;
            float new_max = fmaxf(old_max, blk_max);
            float s_old = (old_sum > 0.0f) ? (old_sum * expf(old_max - new_max)) : 0.0f;
            float s_cur = (blk_sum > 0.0f) ? (blk_sum * expf(blk_max - new_max)) : 0.0f;
            dst.max_v   = new_max;
            dst.sum_exp = s_old + s_cur;
        }
    }
}

static inline uint64_t etap_align64(uint64_t x) {
    return (x + 63ULL) & ~63ULL;
}

static int etap_mkdir_p(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static uint64_t etap_scan_next_seq_id(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return 0ULL;
    uint64_t next_id = 0ULL;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        if (strncmp(name, "etap_", 5) == 0) {
            size_t nlen = strlen(name);
            if (nlen > 10 && strcmp(name + nlen - 5, ".etap") == 0) {
                char *endp = NULL;
                unsigned long long id = strtoull(name + 5, &endp, 10);
                if (endp && strcmp(endp, ".etap") == 0 && (uint64_t)id + 1ULL > next_id) {
                    next_id = (uint64_t)id + 1ULL;
                }
            }
        }
    }
    closedir(d);
    return next_id;
}

static int etap_pwrite_all(int fd, const void *buf, size_t nbytes, off_t offset) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = pwrite(fd, p + done, nbytes - done, offset + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

struct EtapSeqWriter {
    int active;
    int fd;
    int io_err;
    uint64_t seq_id;
    uint32_t num_tokens;
    uint64_t aux_offset;
    uint64_t logits_offset;
    char fname[64];
    char tmp_path[600];
    char final_path[600];
    std::vector<int32_t>  target_next_ids; /* [T] */
    std::vector<int32_t>  top16_ids;       /* [T * 16] */
    std::vector<uint16_t> top16_vals_u16;  /* [T * 16] raw IEEE-754 FP16 bits */
    std::vector<float>    lse;             /* [T] */
};

struct ergo_engine {
    ergo_config_t cfg;
    ErgoModelWeights *weights;
    ergo_rdma_t *rdma;
    ErgoClusterRpc rpc;
    int use_rpc;

    cublasHandle_t cublas;
    cublasHandle_t cublas_comm;
    cublasLtHandle_t cublas_lt;
    ErgoFp8LtCache lt_cache;
    ErgoMicrochunkSync mc_sync;
    void *d_lt_ws;              /* 32 MiB cublasLt FP8 matmul workspace */
    __nv_fp8_e4m3 *d_x_fp8;     /* [2048, 8192] FP8 E4M3 quantized activation for cublasLt FP8 GEMM */
    uint32_t *d_x_amax_bits;
    float *d_x_scale;           /* [2048] per-token FP8 scale */
    __nv_fp8_e4m3 *d_sh_fp8;    /* [2048, 2048] FP8 E4M3 pre-quantized shared_down input */
    float *d_sh_scale;          /* [2048] per-token FP8 scale for shared_down */
    __nv_fp8_e4m3 *d_norm_sh_fp8; /* [2048, 8192] sharded FP8 Post-FFN norm */
    float *d_norm_sh_scale;     /* [2048] sharded F32 scale */
    __nv_bfloat16 *d_tap_sh;    /* [max_m, 8192] sharded BF16 / FP8 DSpark tap */
    float *d_tap_sh_scale;      /* [max_m] sharded F32 scale for 2x smaller FP8 tap AG */
    float *d_tap_full_scale;    /* [max_m] gathered F32 scale for 2x smaller FP8 tap AG */
    int32_t *d_topk_ids_sh;     /* [2048, 8] sharded topk_ids (no AG alias!) */
    int32_t *d_outlier_ch;      /* [1] = {2094} device outlier channel for gp_v4 NVFP4B16E8 */
    uint32_t *d_router_done;    /* [1] auto-resetting counter for fused router+topk8 */
    int prefill_nvfp4;          /* 1 = NVFP4B16E8 (4704 B/row, 1.8x less RDMA), 0 = FP8B128 */
    int prefill_2mc;            /* 1 = 2-microchunk compute || Ring-RDMA overlap */
    int prefill_3mc;            /* 1 = 3-microchunk cross-layer Wavefront (CHUNK=16384, 0 ms RDMA bubble!) */
    __nv_bfloat16 *d_w_bf16;    /* [200 MiB] reusable BF16 scratch for L0 / odd-M / DSpark ingest */
    SampleCfg *d_sample_cfg;    /* [1] device sampling config (CUDA-Graph safe!) */

    void *lib_moe;
    void *lib_gemv;
    void *lib_gp;
    void *lib_flash;
    fn_decode_moe_v4_t fn_moe_v4;
    fn_decode_moe_v4_direct_tx_t fn_moe_v4_direct_tx;
    fn_moe_worklist_words_t fn_moe_work_words;
    /* Wave 10 Stage 2: hstripe TP4 EXL3-v2 (ERGO_PACK_VERSION_V2_HSTRIPE = 3) */
    void *lib_hs_moe;
    void *lib_hs_pf;
    fn_hs_decode_up_t fn_hs_up;
    fn_hs_decode_down_t fn_hs_down;
    fn_moe_worklist_words_t fn_hs_work_words;
    fn_hs_pf_xd_bytes_t fn_hs_pf_xd_bytes;
    fn_hs_pf_ws_bytes_t fn_hs_pf_ws_bytes;
    fn_hs_pf_up_t fn_hs_pf_up;
    fn_hs_pf_down_t fn_hs_pf_down;
    float *d_hs_sum_sq;            /* [max_m, 9] F32 */
    float *d_hs_sum_sq_4rank;      /* [4, max_mc, 9] F32 */
    uint8_t *d_hs_xd_gathered;     /* [4, max_xd_bytes] MXFP8 */
    __nv_fp8_e4m3 *d_hs_xs_fp8_4;  /* [4, max_mc, 2048] FP8 */
    float *d_hs_xs_sc_4;           /* [4, max_mc] F32 */
    __nv_fp8_e4m3 *d_hs_xs_fp8;    /* [max_mc, 8192] FP8 */
    float *d_hs_xs_sc;             /* [max_mc] F32 */
    __nv_bfloat16 *d_hs_y_r;       /* [max_mc, 8, 2048] BF16 */
    __nv_bfloat16 *d_hs_sh_dn_r;   /* [max_mc, 2048] BF16 */
    float *d_hs_topk_w_all;        /* [4 * max_m_loc, 8] F32 */
    cudaEvent_t ev_hs_ag1_done[ERGO_MAX_MICROCHUNKS];
    fn_fp8_gemv_t fn_fp8_gemv;
    fn_fp8_gemv_t fn_fp8_gemv_fp32;
    fn_fp8_gemv_t fn_int8_gemv_fp32;
    fn_gp_ws_bytes_t fn_gp_ws_bytes;
    fn_gp_v4_t fn_gp_v4;
    fn_flash_prefill_t fn_flash_prefill;
    int sp_enable;
    int sp_wo;
    int shared_overlap;

    /* Fast SM121 prefill scratch (PREFILL_CHUNK = 512) */
    void *d_gp_ws;
    int64_t gp_ws_bytes;
    int gp_flags;
    int use_gp_v7;
    int use_gp_v6;
    int use_gp_v5;
    int use_fused_wht;
    int use_fused_dense;
    float *d_rot_scales;           /* [max_m] F32 per-token WHT scales for stage_mask=13 */
    float2 *d_rope_cos_sin;        /* [max_m, 64] precomputed RoPE cos/sin LUT for wqkv_fused */
    uint8_t *d_routes9_fp8;        /* [512, 9, 8448] FP8B128 */
    __nv_fp8_e4m3 *d_q_fp8;        /* [512, 2048] FP8 E4M3 */
    uint32_t *d_q_amax_bits;       /* [1] */
    float *d_q_scale;              /* [1] */
    uint32_t *d_q_amax_bits_mc[ERGO_MAX_MICROCHUNKS]; /* [1] per-microchunk Q absmax bits */
    float *d_q_scale_mc[ERGO_MAX_MICROCHUNKS];        /* [1] per-microchunk Q FP8 scale */
    int32_t *d_mc_seq_len[ERGO_MAX_MICROCHUNKS];      /* [1] per-microchunk seq_len = start_pos + mc.hi */
    int32_t *d_mc_qsl[ERGO_MAX_MICROCHUNKS];          /* [2] per-microchunk query_start_loc = {0, mc.rows} */
    float *d_kv_scale_one;         /* [1] = 1.0f */
    int32_t *d_qsl;                /* [2] = {0, M} */
    int32_t *d_bt_global;          /* [32768] identity block table */
    int32_t *d_bt_local;           /* [32768] ring block table (b % 128) */
    float *d_flash_part_o;         /* [max_qb * 2 * 4 * 64 * 128] */
    float *d_flash_part_lse;       /* [max_qb * 2 * 4 * 64] */
    int32_t *d_flash_counters;     /* [max_qb * 2] */

    cudaStream_t main_stream;
    cudaStream_t shared_stream;
    cudaEvent_t ev_moe_ready;
    cudaEvent_t ev_shared_done;
    cudaEvent_t ev_sh_pf_done[ERGO_MAX_MICROCHUNKS];

    /* Captured CUDA Graphs for M=1..16 linear + M=3..16 OPT-Tree / FastTree! */
    int use_graphs;
    int use_tree;
    int use_fasttree;
    int tree_nodes;
    int decode_comp_rdma;
    int decode_r9_fmt;           /* 0=nvfp4 (4704B), 1=fp8 (8320B), 2=bf16 (16384B) */
    int use_fp8_tc;
    int use_fp8_fast;
    int use_fast_resnorm;
    int sharded_res;
    int use_sam_graft;
    int use_cert_lm;
    int use_fused_int8_lm;
    int use_direct_uma;
    int use_direct_tx;
    int use_mma_router;
    int use_pf_zc_ag;
    ErgoDecodeUmaDesc decode_uma;
    ErgoCertLmHead cert_lm;
    cudaGraphExec_t graphs[17];      /* indexed by M = 1..16 (linear: native K=8 + SAM K<=15) */
    cudaGraphExec_t graphs_tree[17]; /* indexed by M = 2..16 (FastTree / OPT-Tree / EAGLE-3) */

    int32_t *d_base_pos;             /* [1] prefix len before tree */
    uint32_t *d_tree_mask;           /* [16] 16-bit ancestor bitmask per tree node */
    int32_t *d_tree_depths;          /* [16] depth per tree node */
    int32_t *d_path_idx;             /* [16] accepted path node indices */
    /* Wave 8A: Pinned host verify I/O staging (eliminates 8 pageable stack cudaMemcpyAsync per step!) */
    int32_t *h_v_toks;
    int32_t *h_v_pos;
    int32_t *h_v_sloc;
    int32_t *h_v_sglo;
    uint32_t *h_v_mask;
    int32_t *h_v_depths;
    int32_t *h_v_scalars;            /* [2]: {seq_len, base_pos} */
    TargetTop4Shard *h_v_top4;       /* [64] */
    ArgmaxShard *h_v_argmax;         /* [64] */
    /* EXL3-v2 (ERGO_PACK_VERSION_V2) decode scratch, prefill 5b->FP8 buffers & DSpark INT8 LM bridge */
    void *d_v2_scratch;
    void *d_v2_sh_scratch;
    __nv_fp8_e4m3 *d_v2_wqkv_fp8;
    float *d_v2_wqkv_sc;
    __nv_fp8_e4m3 *d_v2_wo_fp8;
    float *d_v2_wo_sc;
    __nv_fp8_e4m3 *d_v2_sh_up_fp8;
    float *d_v2_sh_up_sc;
    __nv_fp8_e4m3 *d_v2_sh_dn_fp8;
    float *d_v2_sh_dn_sc;
    __nv_fp8_e4m3 *d_v2_l0_fp8;
    float *d_v2_l0_sc;
    int8_t *d_v2_lm_int8;
    float *d_v2_lm_scale;
    int v2_pf_fp8_cached;
    __nv_fp8_e4m3 *d_v2_pf_fp8_slab;
    float *d_v2_pf_sc_slab;
    __nv_fp8_e4m3 **d_k_caches_dev;  /* [64] device pointer table for 64L KV compaction */
    __nv_fp8_e4m3 **d_v_caches_dev;  /* [64] device pointer table for 64L KV compaction */

    /* DSpark 5-layer drafter / EAGLE-3 1L AR drafter + CPU Suffix Automaton copy-drafter */
    DSparkEngine *dspark;
    Eagle3Engine *eagle3;
    SamDrafter *sam;
    dspark_v4::DsRenewalTracker rr_tracker;
    dspark_v4::DsConfCalibrator conf_cal;
    int32_t last_anchor_prev;
    float   last_verify_ms;
    int     last_verify_m;
    int     last_verify_pos;
    __nv_bfloat16 *d_aux_5x8192; /* [max_m, 40960] BF16 tapped at end of L={1,16,31,46,61} */
    __nv_bfloat16 *d_aux_sh;     /* [4, 40960] BF16 local sharded aux taps when sharded_res == 1 */
    int fixed_k;                 /* 0 = adaptive confidence_head, 1..7 = fixed K */
    int use_sam;                 /* 1 = enable zero-cost CPU SAM copy-drafts */
    int eagle3_nodes;            /* ERGO_EAGLE3_NODES: default 8 (fixed M=8); <=0 adaptive [2..clamp(-N,2,12)] */
    int spec_stats;              /* ERGO_SPEC_STATS=1 periodic EAGLE-3 / spec telemetry */
    uint64_t e3_steps;
    uint64_t e3_sam_steps;
    uint64_t e3_acc_sum;
    uint64_t e3_emit_sum;
    uint64_t e3_spine_hit_steps;
    uint64_t e3_zero_compact_steps;
    uint64_t e3_tree_bonus_steps;
    uint64_t e3_tree_bonus_toks;
    double   e3_draft_ms_sum;

    int local_slots;
    int global_slots;
    int use_kv5;                     /* ERGO_KV5=1: 5-bit Hadamard KV on 16 global layers (-34.4% global KV!) */
    __nv_fp8_e4m3 *k_cache[ERGO_NUM_LAYERS];
    __nv_fp8_e4m3 *v_cache[ERGO_NUM_LAYERS];
    float *k_scale_q5[ERGO_NUM_LAYERS];
    float *v_scale_q5[ERGO_NUM_LAYERS];
    float **d_k_scales_q5_dev;
    float **d_v_scales_q5_dev;
    __nv_fp8_e4m3 *d_pf_kv_scratch_k; /* Shared FP8 prefill scratch for ERGO_KV5=1 (131K slots = 64 MiB total) */
    __nv_fp8_e4m3 *d_pf_kv_scratch_v;
    int pf_kv_scratch_slots;
    void *kv_slab;
    void *kv_scale_slab;
    size_t kv_bytes;

    int max_m;
    int32_t *d_token_ids;
    int32_t *d_positions;
    int32_t *d_slots_local;
    int32_t *d_slots_global;
    int32_t *d_seq_len;

    float *d_residual;          /* [max_m, 8192] F32 (sharded to [M/4, 8192] on SP M%4==0!) */
    __nv_bfloat16 *d_norm_in;   /* [max_m, 8192] BF16 (full M tokens) */
    __nv_bfloat16 *d_norm_sh;   /* [max_m/4, 8192] BF16 (local SP shard before AG) */
    __nv_bfloat16 *d_qkv;
    __nv_bfloat16 *d_q;
    float *wo_adapter;             // FP32 sidecar, immutable across graph replays
    float2 *wo_z;                  // [max_m], indexed by microchunk offset
    __nv_bfloat16 *d_attn_out;
    __nv_bfloat16 *d_wo_local;
    __nv_bfloat16 *d_wo_red;
    __nv_bfloat16 *d_l0_up;

    float *d_router_logits;
    int32_t *d_topk_ids;
    float *d_topk_w;
    __nv_bfloat16 *d_sh_up;
    __nv_bfloat16 *d_sh_dn;
    __nv_bfloat16 *d_routes9;
    __nv_bfloat16 *d_routes9_r;
    __nv_bfloat16 *d_sh_red;
    __nv_bfloat16 *d_exp8_red;
    __nv_bfloat16 *d_moe_out;

    int *d_moe_work;
    __half *d_moe_rot;
    __half *d_moe_act;

    float *d_attn_scratch_o;
    float *d_attn_scratch_lse;

    float *d_logits;               /* [16, 65536] F32 */
    ArgmaxShard *d_argmax_loc;     /* [16] */
    ArgmaxShard *d_argmax_all;     /* [4 * 16] */
    TargetTop4Shard *d_top4_loc;   /* [16] 48B/row fused sampled + raw Top-4 */
    TargetTop4Shard *d_top4_all;   /* [4 * 16] post-AG shards */

    /* Optional zero-overhead ETAP v2 prefill tap + Top-16 logit dumper
     * (ONLY allocated when ERGO_TAP_DUMP_DIR is set; 0 B VRAM & 0 overhead when unset!) */
    int tap_dump_enabled;
    int tap_min_tokens;
    char tap_dump_dir[512];
    uint64_t tap_next_seq_id;
    uint64_t tap_total_seqs;
    uint64_t tap_total_tokens;
    float *d_tap_logits;               /* [64, 65536] F32 = 16 MiB (also holds [256, 8192] = 8 MiB tiled) */
    EtapTop16Shard *d_tap_loc;         /* [256] EtapTop16Shard = 28 KiB */
    float *d_tap_vals_f32;             /* [256, 16] F32 = 16 KiB */
    EtapTop16Shard *d_tap_all;         /* [4, 256] EtapTop16Shard = 112 KiB */
    EtapTop16Shard *h_tap_shards_pin;  /* Rank 0 pinned host [4, 256] = 112 KiB */
    uint16_t *h_tap_aux_pin;           /* Rank 0 pinned host [64, 40960] BF16 = 5 MiB */

    int seq_pos[16];
    ergo_stats_t stats;
};

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static int parse_csv(const char *s, char out[][64], int max_n) {
    int n = 0;
    const char *p = s;
    while (p && *p && n < max_n) {
        const char *c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        if (len >= 64) len = 63;
        memcpy(out[n], p, len);
        out[n][len] = '\0';
        char *colon = strchr(out[n], ':');
        if (colon) *colon = '\0';
        n++;
        p = c ? c + 1 : NULL;
    }
    return n;
}

/* Auto-dispatch dense FP8 linear:
 *   M<=16 -> SM121 warp-specialized FP8 GEMV
 *   M>=32 & M%16==0 -> cached native SM121 FP8xFP8 cublasLtMatmul (0 heuristic calls, OUTER_VEC or vec8!)
 *   otherwise -> BF16 dequant + cublasGemmEx fallback
 */
static void fp8_linear_auto(
    ergo_engine_t *e,
    const __nv_bfloat16 *x,
    const __nv_fp8_e4m3 *w_fp8,
    const float *w_scale,
    __nv_bfloat16 *out,
    int M, int N, int K,
    cudaStream_t st
) {
    if (M <= 16) {
        if (e->use_fp8_tc && (N & 7) == 0 && (K & 63) == 0) {
            ergo_fp8_tc_gemm_bf16(x, w_fp8, w_scale, out, M, N, K, st);
        } else if (e->use_fp8_fast) {
            ergo_fp8_gemv_fast_sm121_bf16(x, w_fp8, w_scale, out, M, N, K, st);
        } else {
            e->fn_fp8_gemv(x, w_fp8, w_scale, NULL, out, M, N, K, st);
        }
        return;
    }
    if ((M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0) && (size_t)M * K <= (size_t)e->max_m * 8192) {
        if (e->lt_cache.linear_bf16(x, e->d_x_fp8, e->d_x_scale, w_fp8, w_scale, out, M, N, K, st) == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
    size_t total4 = ((size_t)N * K) >> 2;
    int blocks = (int)((total4 + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    k_dequant_fp8_to_bf16<<<blocks, 256, 0, st>>>(w_fp8, w_scale, e->d_w_bf16, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(e->cublas, st);
    cublasGemmEx(
        e->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        e->d_w_bf16, CUDA_R_16BF, K,
        x,           CUDA_R_16BF, K,
        &beta,
        out,         CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static inline int lt_has_outer_vec(ErgoFp8LtCache &cache, int M, int N, int K, const float *ws, const float *xs) {
    ErgoFp8LtCache::Entry *ent = cache.get_or_create(M, N, K, 1, 0, ws, xs);
    return (ent && ent->mode == ERGO_LT_SCALE_OUTER_VEC_AB) ? 1 : 0;
}

static void launch_router_fused(
    ergo_engine_t *e,
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *gate,
    const float *bias,
    int M,
    float routing_scale,
    cudaStream_t st
) {
    if (M <= 1) {
        k_router_gemv_topk8_fused<1><<<128, 128, 0, st>>>(
            x, gate, bias, e->d_router_logits, e->d_router_done, e->d_topk_ids, e->d_topk_w, M, routing_scale);
    } else if (M <= 4) {
        k_router_gemv_topk8_fused<4><<<128, 128, 0, st>>>(
            x, gate, bias, e->d_router_logits, e->d_router_done, e->d_topk_ids, e->d_topk_w, M, routing_scale);
    } else {
        k_router_gemv_topk8_fused<8><<<128, 128, 0, st>>>(
            x, gate, bias, e->d_router_logits, e->d_router_done, e->d_topk_ids, e->d_topk_w, M, routing_scale);
    }
}

static void router_gemm_on_handle(
    cublasHandle_t handle,
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *gate,
    float *logits,
    int M,
    cudaStream_t st
) {
    if (M <= 16) {
        launch_router_gemv(x, gate, logits, M, st);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, st);
    cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        256, M, 8192,
        &alpha,
        gate,   CUDA_R_16BF, 8192,
        x,      CUDA_R_16BF, 8192,
        &beta,
        logits, CUDA_R_32F,  256,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static void router_gemm_auto(
    ergo_engine_t *e,
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *gate,
    float *logits,
    int M,
    cudaStream_t st
) {
    router_gemm_on_handle(e->cublas, x, gate, logits, M, st);
}

/* ===============================================================================================
 * Wave 10 Stage 2 (`hstripe` TP4 EXL3-v2) Prefill Helpers
 *   1. `k_hs_repack_xs4_fp8`: repacks 4 gathered `[4, rows, 2048]` FP8 + `[4, rows]` F32 scales
 *      into contiguous `[rows, 8192]` FP8 + unified `[rows]` F32 `s_max` scale for `shared_down`.
 *   2. `k_hs_prefill_a2a_gather_resnorm_uma`: reads 4 peers `[m_loc, 2048]` BF16 directly from
 *      Big-MR UMA TX/RX (`Big-A2A #3`), concatenates `[4, m_val, 2048] -> [m_val, 8192]`, updates
 *      FP32 residual + `post_ffn_norm` + `next_norm_w` + optional DSpark tap + dual FP8 outputs!
 * =============================================================================================== */
__global__ void __launch_bounds__(256, 4) k_hs_repack_xs4_fp8(
    const __nv_fp8_e4m3 *__restrict__ xs_fp8_4, /* [4, rows, 2048] FP8 */
    const float *__restrict__ xs_sc_4,          /* [4, rows] F32 */
    __nv_fp8_e4m3 *__restrict__ xs_fp8_out,     /* [rows, 8192] FP8 */
    float *__restrict__ xs_sc_out,              /* [rows] F32 */
    int rows
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; /* 0..255 -> 8 elems per rank = 2048 */
    const float s0 = xs_sc_4[(size_t)0 * rows + tok];
    const float s1 = xs_sc_4[(size_t)1 * rows + tok];
    const float s2 = xs_sc_4[(size_t)2 * rows + tok];
    const float s3 = xs_sc_4[(size_t)3 * rows + tok];
    float s_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    if (s_max < ERGO_FP8_MIN_SCALE) s_max = ERGO_FP8_MIN_SCALE;
    if (tid == 0) xs_sc_out[tok] = s_max;
    const float inv_smax = 1.0f / s_max;
    const float sr[4] = {s0, s1, s2, s3};

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint2 v = reinterpret_cast<const uint2 *>(
            xs_fp8_4 + ((size_t)r * rows + tok) * 2048u)[tid];
        uint2 *dst = reinterpret_cast<uint2 *>(
            xs_fp8_out + (size_t)tok * 8192u + (size_t)r * 2048u);
        const float ratio = sr[r] * inv_smax;
        if (ratio >= 0.999999f) {
            dst[tid] = v;
        } else {
            __nv_fp8_e4m3 b[8];
            memcpy(b, &v, 8);
            const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                static_cast<float>(b[0]) * ratio, static_cast<float>(b[1]) * ratio,
                static_cast<float>(b[2]) * ratio, static_cast<float>(b[3]) * ratio);
            const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                static_cast<float>(b[4]) * ratio, static_cast<float>(b[5]) * ratio,
                static_cast<float>(b[6]) * ratio, static_cast<float>(b[7]) * ratio);
            dst[tid] = make_uint2(q0, q1);
        }
    }
}

template <int RANK>
__global__ void __launch_bounds__(512, 2) k_hs_prefill_a2a_gather_resnorm_uma(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int bank,
    size_t shard_bytes,
    float *__restrict__ residual_sh,                 /* [m_val, 8192] F32 in-place */
    const float *__restrict__ post_ffn_w,            /* [8192] F32 */
    const float *__restrict__ post_ffn_branch_coef,  /* [8192] F32 */
    const float *__restrict__ post_ffn_res_coef,     /* [8192] F32 */
    const float *__restrict__ next_norm_w,           /* [8192] F32 */
    __nv_bfloat16 *__restrict__ norm_sh_bf16,        /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ norm_sh_fp8,         /* optional [m_val, 8192] FP8 */
    float *__restrict__ norm_sh_scale,               /* optional [m_val] F32 */
    __nv_bfloat16 *__restrict__ tap_sh_out,          /* optional [m_val, 8192] BF16 */
    __nv_fp8_e4m3 *__restrict__ tap_sh_fp8,          /* optional [m_val, 8192] FP8 */
    float *__restrict__ tap_sh_scale,                /* optional [m_val] F32 */
    float eps,
    __nv_fp8_e4m3 *__restrict__ out_fp8_2,
    float *__restrict__ out_scale_2
) {
    constexpr int H = 8192;
    __shared__ uint32_t s_slot;
    __shared__ float smem[16];

    const int tok = blockIdx.x;
    const int g16 = threadIdx.x; /* 0..511 -> 16 elems/thread = 8192 */
    if (g16 == 0) s_slot = ergo_pf_detail::ld_sys_u32(d_slot);
    __syncthreads();

    const uint32_t slot = s_slot;
    const uint8_t *tx_self = big_dev
        + (size_t)((unsigned)bank % (unsigned)ergo_pf_detail::kBigTxBanks) * ergo_pf_detail::kBigTxBankStride
        + (size_t)RANK * shard_bytes;
    const uint8_t *rx_base = big_dev + ergo_pf_detail::kBigTxTotalBytes
        + (size_t)slot * 4ULL * ergo_pf_detail::kBigRxStride;

    const int p = g16 >> 7;        /* peer 0..3 owns [p*2048 .. (p+1)*2048) */
    const int loc16 = g16 & 127;   /* 0..127 groups of 16 BF16 = 32 B */
    const uint8_t *peer_base = (p == RANK) ? tx_self : (rx_base + (size_t)p * ergo_pf_detail::kBigRxStride);
    const uint4 *src_u4 = reinterpret_cast<const uint4 *>(peer_base + (size_t)tok * (2048u * 2u)) + loc16 * 2;
    const uint4 v0 = ergo_pf_detail::ld_uma<true>(src_u4 + 0);
    const uint4 v1 = ergo_pf_detail::ld_uma<true>(src_u4 + 1);

    float acc[16];
    ergo_pf_detail::unpack_bf16x8(v0, acc);
    ergo_pf_detail::unpack_bf16x8(v1, acc + 8);

    float b_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) b_sq += acc[j] * acc[j];
    const float inv_b = rsqrtf(ergo_pf_detail::block512_reduce_sum(b_sq, smem) * (1.0f / (float)H) + eps);

    float4 *r_f4      = reinterpret_cast<float4 *>(residual_sh + (size_t)tok * H);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_ffn_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(post_ffn_branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(post_ffn_res_coef);

    float r_sq = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int f4_idx = g16 * 4 + q;
        const float4 rv = r_f4[f4_idx];
        const float4 pw = __ldg(pw4 + f4_idx);
        const float4 bc = __ldg(bc4 + f4_idx);
        const float4 rc = __ldg(rc4 + f4_idx);
        const float n0 = bc.x * (acc[q * 4 + 0] * inv_b * pw.x) + rc.x * rv.x;
        const float n1 = bc.y * (acc[q * 4 + 1] * inv_b * pw.y) + rc.y * rv.y;
        const float n2 = bc.z * (acc[q * 4 + 2] * inv_b * pw.z) + rc.z * rv.z;
        const float n3 = bc.w * (acc[q * 4 + 3] * inv_b * pw.w) + rc.w * rv.w;
        acc[q * 4 + 0] = n0; acc[q * 4 + 1] = n1;
        acc[q * 4 + 2] = n2; acc[q * 4 + 3] = n3;
        r_f4[f4_idx] = make_float4(n0, n1, n2, n3);
        r_sq += n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
    }

    if (tap_sh_out || (tap_sh_fp8 && tap_sh_scale)) {
        const uint4 tp0 = ergo_pf_detail::pack_bf16x8(acc);
        const uint4 tp1 = ergo_pf_detail::pack_bf16x8(acc + 8);
        if (tap_sh_out) {
            uint4 *tap_u4 = reinterpret_cast<uint4 *>(tap_sh_out + (size_t)tok * H);
            tap_u4[g16 * 2 + 0] = tp0;
            tap_u4[g16 * 2 + 1] = tp1;
        }
        if (tap_sh_fp8 && tap_sh_scale) {
            float tv[16];
            ergo_pf_detail::unpack_bf16x8(tp0, tv);
            ergo_pf_detail::unpack_bf16x8(tp1, tv + 8);
            float t_amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) t_amax = fmaxf(t_amax, fabsf(tv[j]));
            const float row_amax = ergo_pf_detail::block512_reduce_max(t_amax, smem);
            const float sc = fmaxf(row_amax * (1.0f / ERGO_FP8_MAX_VAL), ERGO_FP8_MIN_SCALE);
            const float inv_sc = 1.0f / sc;
            if (g16 == 0) tap_sh_scale[tok] = sc;
            uint4 *fp_u4 = reinterpret_cast<uint4 *>(tap_sh_fp8 + (size_t)tok * H);
            const uint32_t q0 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                tv[0] * inv_sc, tv[1] * inv_sc, tv[2] * inv_sc, tv[3] * inv_sc);
            const uint32_t q1 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                tv[4] * inv_sc, tv[5] * inv_sc, tv[6] * inv_sc, tv[7] * inv_sc);
            const uint32_t q2 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                tv[8] * inv_sc, tv[9] * inv_sc, tv[10] * inv_sc, tv[11] * inv_sc);
            const uint32_t q3 = ergo_pf_detail::cvt_float4_to_e4m3x4(
                tv[12] * inv_sc, tv[13] * inv_sc, tv[14] * inv_sc, tv[15] * inv_sc);
            fp_u4[g16] = make_uint4(q0, q1, q2, q3);
        }
    }

    if (next_norm_w && (norm_sh_bf16 || (norm_sh_fp8 && norm_sh_scale) || (out_fp8_2 && out_scale_2))) {
        const float inv_r = rsqrtf(ergo_pf_detail::block512_reduce_sum(r_sq, smem) * (1.0f / (float)H) + eps);
        ergo_pf_detail::emit_norm_row_1x16(
            acc, inv_r, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale, tok, smem, out_fp8_2, out_scale_2);
    }
}

static inline void ergo_hs_prefill_a2a_gather_resnorm_uma(
    const uint32_t *d_slot, const uint8_t *big_dev, int rank, int bank, size_t shard_bytes,
    float *residual_sh,
    const float *post_ffn_w, const float *post_ffn_branch_coef, const float *post_ffn_res_coef,
    const float *next_norm_w,
    __nv_bfloat16 *norm_sh_bf16, __nv_fp8_e4m3 *norm_sh_fp8, float *norm_sh_scale,
    __nv_bfloat16 *tap_sh_out, __nv_fp8_e4m3 *tap_sh_fp8, float *tap_sh_scale,
    int m_val, float eps, cudaStream_t st,
    __nv_fp8_e4m3 *out_fp8_2 = NULL, float *out_scale_2 = NULL
) {
    if (m_val <= 0) return;
    switch (rank & 3) {
        case 0:
            k_hs_prefill_a2a_gather_resnorm_uma<0><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, eps, out_fp8_2, out_scale_2);
            break;
        case 1:
            k_hs_prefill_a2a_gather_resnorm_uma<1><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, eps, out_fp8_2, out_scale_2);
            break;
        case 2:
            k_hs_prefill_a2a_gather_resnorm_uma<2><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, eps, out_fp8_2, out_scale_2);
            break;
        default:
            k_hs_prefill_a2a_gather_resnorm_uma<3><<<m_val, 512, 0, st>>>(
                d_slot, big_dev, bank, shard_bytes, residual_sh, post_ffn_w, post_ffn_branch_coef,
                post_ffn_res_coef, next_norm_w, norm_sh_bf16, norm_sh_fp8, norm_sh_scale,
                tap_sh_out, tap_sh_fp8, tap_sh_scale, eps, out_fp8_2, out_scale_2);
            break;
    }
}

/* Record full 64-layer forward pass for M in [1..64] (linear or OPT-Tree!).
 * compute_lm_head: 0 = skip (prefill middle chunks), 1 = all M rows (decode/verify), 2 = last row only (final prefill chunk).
 */
static inline void check_wo_launch(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "[ergo-fast] WO LoRA failed: %s\n", cudaGetErrorString(rc));
        abort(); // Never serve a silently unadapted layer.
    }
}

static void emit_forward_64L(ergo_engine_t *e, int M, int compute_lm_head, int is_tree, cudaStream_t st) {
    const float eps = 1e-12f;
    const float rope_theta = 1000000.0f;
    const float routing_scale = 2.8284271247461903f;
    const int v_start = e->cfg.rank * 65536;

    /* 1. Embedding lookup + 1-hop AllReduce -> full FP32 residual [M, 8192] + L0 attn_norm */
    k_embed_tp4<<<M, 512, 0, st>>>(e->d_token_ids, e->weights->tok_embeddings, e->d_wo_local, v_start, 65536, 8192);
    ergo_rdma_allreduce_bf16(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, st);
    k_bf16_to_fp32<<<((size_t)M * 8192 + 255) / 256, 256, 0, st>>>(e->d_wo_red, e->d_residual, (size_t)M * 8192);
    ergo_rmsnorm_bf16(e->d_wo_red, e->weights->layers[0].attn_norm, e->d_norm_in, M, 8192, eps, st);

    const int sh_res = (e->sharded_res && e->sp_enable && M >= 3 && M <= 16) ? 1 : 0;
    int sh_tok_off = 0, sh_val = 0;
    const int sh_cmax = (M + 3) / 4;
    if (sh_res) ergo_rdma_nonuniform_slice(e->cfg.rank, M, &sh_tok_off, &sh_val);

    /* 2. All 64 layers */
    for (int L = 0; L < ERGO_NUM_LAYERS; L++) {
        const ErgoLayerWeights &lw = e->weights->layers[L];
        const int is_local = ((L + 1) % 4 != 0) ? 1 : 0;
        const int window = is_local ? 512 : 0;
        const int max_sl = is_local ? e->local_slots : e->global_slots;
        const int32_t *d_slots = is_local ? e->d_slots_local : e->d_slots_global;
        const int attn_splits = is_local ? 1 : 24;

        /* Attention + single 1-hop AllReduce on wo (or sharded RS+32SM-resnorm+AG when sh_res=1!) */
        const int is_v2 = e->weights->is_exl3_v2;
        if (is_v2) {
            ergo_exl3_5bit_mul1_gemv(
                e->d_norm_in, lw.wqkv_v2.trellis, lw.wqkv_v2.suh, lw.wqkv_v2.svh, 1.0f,
                e->d_qkv, M, 2560, 8192, e->d_v2_scratch, st);
        } else {
            fp8_linear_auto(e, e->d_norm_in, lw.wqkv_fp8, lw.wqkv_scale, e->d_qkv, M, 2560, 8192, st);
        }
        if (!is_local && e->use_kv5) {
            ergo_kv5::ergo_qk_norm_kv_q5(
                e->d_qkv, NULL, NULL, lw.q_norm, lw.k_norm, d_slots,
                e->d_q, (uint8_t *)e->k_cache[L], (uint8_t *)e->v_cache[L],
                e->k_scale_q5[L], e->v_scale_q5[L], M, 16, 2, eps, st);
            if (is_tree) {
                ergo_kv5::ergo_decode_attn_q5_tree(
                    e->d_q, (const uint8_t *)e->k_cache[L], (const uint8_t *)e->v_cache[L],
                    e->k_scale_q5[L], e->v_scale_q5[L], e->d_base_pos, e->d_tree_mask,
                    M, 16, 2, e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
            } else {
                ergo_kv5::ergo_decode_attn_q5(
                    e->d_q, (const uint8_t *)e->k_cache[L], (const uint8_t *)e->v_cache[L],
                    e->k_scale_q5[L], e->v_scale_q5[L], e->d_seq_len,
                    M, 16, 2, e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
            }
        } else {
            ergo_qk_norm_rope_kv_fp8(
                e->d_qkv, lw.q_norm, lw.k_norm, e->d_positions, d_slots,
                e->d_q, e->k_cache[L], e->v_cache[L],
                M, 16, 2, 128, is_local, rope_theta, eps, st);
            if (is_tree) {
                ergo_decode_attn_fp8_tree(
                    e->d_q, e->k_cache[L], e->v_cache[L], e->d_base_pos, e->d_tree_mask, e->d_tree_depths, window,
                    M, 16, 2, max_sl, e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
            } else {
                ergo_decode_attn_fp8(
                    e->d_q, e->k_cache[L], e->v_cache[L], e->d_seq_len, window,
                    M, 16, 2, max_sl, e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
            }
        }
        ergo_wo::Plan adapter(e->wo_adapter, e->wo_z, e->max_m, L, M, e->wo_adapter ? 1.f : 0.f);
        check_wo_launch(adapter.prepare(e->d_attn_out, 2048, st));
        // On adapted layers the ordinary BF16 path lets us add before the RDMA doorbell.
        const int wo_direct_tx = (!adapter.enabled() && is_v2 && e->use_direct_tx && !sh_res && e->use_direct_uma &&
                                  e->use_fast_resnorm && !e->decode_comp_rdma && M <= 16) ? 1 : 0;
        if (is_v2) {
            ergo_exl3_5bit_mul1_gemv(
                e->d_attn_out, lw.wo_v2.trellis, lw.wo_v2.suh, lw.wo_v2.svh, 1.0f,
                wo_direct_tx ? NULL : e->d_wo_local, M, 8192, 2048, e->d_v2_scratch, st,
                ERGO_EXL3_ACT_NONE, 0, -1, 0,
                wo_direct_tx ? e->decode_uma.uma_tx_dev : NULL,
                wo_direct_tx ? e->decode_uma.d_gpu_sync : NULL,
                wo_direct_tx ? e->decode_uma.tx_slot_stride : 0,
                0,
                wo_direct_tx ? reinterpret_cast<volatile uint32_t *>(e->decode_uma.ctrl_dev) : NULL,
                wo_direct_tx ? 1u /* OP_ALLREDUCE */ : 0u,
                wo_direct_tx ? (uint32_t)((size_t)M * 8192 * 2) : 0u);
        } else {
            fp8_linear_auto(e, e->d_attn_out, lw.wo_fp8, lw.wo_scale, e->d_wo_local, M, 8192, 2048, st);
        }

        check_wo_launch(adapter.add(e->d_wo_local, 8192, st));
        const void *wo_pf1 = (L == 0) ? (is_v2 ? (const void *)lw.l0_up_v2.trellis : (const void *)lw.l0_up_fp8)
                                      : (const void *)lw.gate_kernel;
        const size_t wo_pf1_b = (L == 0) ? (8ULL * 1024 * 1024) : (4ULL * 1024 * 1024);
        const void *wo_pf2 = (L == 0) ? NULL : (is_v2 ? (const void *)lw.shared_up_v2.trellis : (const void *)lw.shared_up_fp8);
        const size_t wo_pf2_b = (L == 0) ? 0ULL : (4ULL * 1024 * 1024);
        if (sh_res) {
            ergo_rdma_reducescatter_bf16_nonuniform_pf2(
                e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M, 1, wo_pf1, wo_pf1_b, wo_pf2, wo_pf2_b, st);
            if (sh_val > 0) {
                ergo_decode_resnorm_sharded_h8192(
                    e->d_residual + (size_t)sh_tok_off * 8192, e->d_wo_red,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm, e->d_norm_sh, sh_val, eps, st);
            }
            const void *wo_ag_pf = (L == 0)
                ? (const void *)((const uint8_t *)wo_pf1 + 8ULL * 1024 * 1024)
                : (const void *)((const uint8_t *)wo_pf2 + 4ULL * 1024 * 1024);
            const size_t wo_ag_pfb = 4ULL * 1024 * 1024;
            if ((M & 3) == 0) {
                ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_norm_in, (size_t)(M / 4) * 8192 * 2, wo_ag_pf, wo_ag_pfb, st);
            } else {
                ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_wo_local, (size_t)sh_cmax * 8192 * 2, wo_ag_pf, wo_ag_pfb, st);
                k_compact_nonuniform_ag<<<M, 256, 0, st>>>(e->d_wo_local, e->d_norm_in, M, sh_cmax);
            }
        } else if (e->use_direct_uma && e->use_fast_resnorm && !e->decode_comp_rdma && M <= 16) {
            if (!wo_direct_tx) {
                ergo_rdma_allreduce_bf16_begin(e->rdma, e->d_wo_local, (size_t)M * 8192, st);
            }
            /* When wo_direct_tx == 1, wo epilogue already rang OP_ALLREDUCE doorbell (0 extra launch!) */
            ergo_decode_wait_reduce_resnorm_48sm(
                e->decode_uma, M, 0,
                e->d_residual,
                lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                lw.ffn_norm, e->d_norm_in, NULL, -1, eps,
                wo_pf1, wo_pf1_b, wo_pf2, wo_pf2_b, st);
        } else {
            if (e->decode_comp_rdma && M <= 16) {
                ergo_rdma_allreduce_fp8b128h_bf16_pf2(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M, wo_pf1, wo_pf1_b, wo_pf2, wo_pf2_b, st);
            } else {
                ergo_rdma_allreduce_bf16_pf2(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, wo_pf1, wo_pf1_b, wo_pf2, wo_pf2_b, st);
            }
            if (e->use_fast_resnorm && M <= 16) {
                ergo_decode_resnorm_sharded_h8192(
                    e->d_residual, e->d_wo_red,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm, e->d_norm_in, M, eps, st);
            } else {
                ergo_residual_norm_fp32(
                    e->d_residual, e->d_wo_red, NULL, NULL,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm, e->d_norm_in, M, 8192, eps, st);
            }
        }

        const float *next_norm_w = (L + 1 < ERGO_NUM_LAYERS) ? e->weights->layers[L + 1].attn_norm
                                                             : e->weights->final_norm;
        const uint8_t *next_pf_u8 = (L + 1 < ERGO_NUM_LAYERS)
            ? reinterpret_cast<const uint8_t *>(is_v2 ? (const void *)e->weights->layers[L + 1].wqkv_v2.trellis
                                                      : (const void *)e->weights->layers[L + 1].wqkv_fp8)
            : reinterpret_cast<const uint8_t *>(is_v2 ? (const void *)e->weights->lm_head_v2.trellis
                                                      : (const void *)e->weights->lm_head_int8);
        const void *next_pf_ptr = reinterpret_cast<const void *>(next_pf_u8);
        int tap = -1;
        if (e->d_aux_5x8192) {
            if      (L == 1)  tap = 0;
            else if (L == 16) tap = 1;
            else if (L == 31) tap = 2;
            else if (L == 46) tap = 3;
            else if (L == 61) tap = 4;
        }
        int aux_tapped_fused = 0;

        if (L == 0) {
            if (is_v2) {
                ergo_exl3_5bit_mul1_gemv(
                    e->d_norm_in, lw.l0_up_v2.trellis, lw.l0_up_v2.suh, lw.l0_up_v2.svh, 1.0f,
                    e->d_l0_up, M, 8192, 8192, e->d_v2_scratch, st, ERGO_EXL3_ACT_RELU2);
                ergo_exl3_5bit_mul1_gemv(
                    e->d_l0_up, lw.l0_down_v2.trellis, lw.l0_down_v2.suh, lw.l0_down_v2.svh, 1.0f,
                    wo_direct_tx ? NULL : e->d_wo_local, M, 8192, 8192, e->d_v2_scratch, st,
                    ERGO_EXL3_ACT_NONE, 0, -1, 0,
                    wo_direct_tx ? e->decode_uma.uma_tx_dev : NULL,
                    wo_direct_tx ? e->decode_uma.d_gpu_sync : NULL,
                    wo_direct_tx ? e->decode_uma.tx_slot_stride : 0,
                    0,
                    wo_direct_tx ? reinterpret_cast<volatile uint32_t *>(e->decode_uma.ctrl_dev) : NULL,
                    wo_direct_tx ? 1u /* OP_ALLREDUCE */ : 0u,
                    wo_direct_tx ? (uint32_t)((size_t)M * 8192 * 2) : 0u);
            } else {
                if (M <= 16 && e->use_fp8_fast && !e->use_fp8_tc) {
                    ergo_fp8_gemv_fast_sm121_bf16_ex(
                        e->d_norm_in, lw.l0_up_fp8, lw.l0_up_scale, e->d_l0_up,
                        M, 8192, 8192, ERGO_FP8_ACT_RELU2, 0, st);
                } else {
                    fp8_linear_auto(e, e->d_norm_in, lw.l0_up_fp8, lw.l0_up_scale, e->d_l0_up, M, 8192, 8192, st);
                    ergo_relu2_bf16(e->d_l0_up, (size_t)M * 8192, st);
                }
                fp8_linear_auto(e, e->d_l0_up, lw.l0_down_fp8, lw.l0_down_scale, e->d_wo_local, M, 8192, 8192, st);
            }
            if (sh_res) {
                ergo_rdma_reducescatter_bf16_nonuniform(
                    e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M, 1, next_pf_ptr, 10ULL * 1024 * 1024, st);
                if (sh_val > 0) {
                    ergo_decode_resnorm_sharded_h8192(
                        e->d_residual + (size_t)sh_tok_off * 8192, e->d_wo_red,
                        lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                        next_norm_w, e->d_norm_sh, sh_val, eps, st);
                }
                if ((M & 3) == 0) {
                    ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_norm_in, (size_t)(M / 4) * 8192 * 2,
                                                 next_pf_u8 + 10ULL * 1024 * 1024, 6ULL * 1024 * 1024, st);
                } else {
                    ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_wo_local, (size_t)sh_cmax * 8192 * 2,
                                                 next_pf_u8 + 10ULL * 1024 * 1024, 6ULL * 1024 * 1024, st);
                    k_compact_nonuniform_ag<<<M, 256, 0, st>>>(e->d_wo_local, e->d_norm_in, M, sh_cmax);
                }
            } else if (e->use_direct_uma && e->use_fast_resnorm && !e->decode_comp_rdma && M <= 16) {
                if (!wo_direct_tx) {
                    ergo_rdma_allreduce_bf16_begin(e->rdma, e->d_wo_local, (size_t)M * 8192, st);
                }
                ergo_decode_wait_reduce_resnorm_48sm(
                    e->decode_uma, M, 0,
                    e->d_residual,
                    lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                    next_norm_w, e->d_norm_in, NULL, -1, eps,
                    next_pf_ptr, 10ULL * 1024 * 1024, NULL, 0, st);
            } else {
                if (e->decode_comp_rdma && M <= 16) {
                    ergo_rdma_allreduce_fp8b128h_bf16(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M, next_pf_ptr, 10ULL * 1024 * 1024, st);
                } else {
                    ergo_rdma_allreduce_bf16_pf(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, next_pf_ptr, 10ULL * 1024 * 1024, st);
                }
                if (e->use_fast_resnorm && M <= 16) {
                    ergo_decode_resnorm_sharded_h8192(
                        e->d_residual, e->d_wo_red,
                        lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                        next_norm_w, e->d_norm_in, M, eps, st);
                } else {
                    ergo_residual_norm_fp32(
                        e->d_residual, e->d_wo_red, NULL, NULL,
                        lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                        next_norm_w, e->d_norm_in, M, 8192, eps, st);
                }
            }
        } else if (e->weights->is_exl3_v2_hstripe && e->fn_hs_up && e->fn_hs_down && M <= 16) {
            /* Wave 10 Stage 2: Hidden-Striped (hstripe) TP4 MoE Decode (-4.7x RDMA bytes, 95.2% peak BW!) */
            const ErgoHstripeUmaDesc hs_uma = {
                e->decode_uma.ctrl_dev,
                e->decode_uma.d_gpu_sync,
                e->decode_uma.uma_tx_dev,
                e->decode_uma.uma_rx_dev,
                e->decode_uma.tx_slot_stride,
                e->decode_uma.rx_slot_stride,
                e->decode_uma.rank,
                e->decode_uma.pf_sleep_ns
            };
            cudaStream_t sh = e->shared_overlap ? e->shared_stream : st;
            if (e->shared_overlap) {
                cudaEventRecord(e->ev_moe_ready, st);
                cudaStreamWaitEvent(sh, e->ev_moe_ready, 0);
            }
            /* Stage 1: Shared UP -> uma_tx[0..M*2048*2) || Router + Routed UP -> uma_tx[M*2048*2..M*10240*2) */
            ergo_exl3_5bit_mul1_gemv(
                e->d_norm_in, lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                NULL, M, 2048, 8192, e->shared_overlap ? e->d_v2_sh_scratch : e->d_v2_scratch, sh,
                ERGO_EXL3_ACT_RELU2, 2048, -1, 0,
                hs_uma.uma_tx_dev, hs_uma.d_gpu_sync, hs_uma.tx_slot_stride, 0);
            if (e->shared_overlap) cudaEventRecord(e->ev_shared_done, sh);

            if (e->use_mma_router) {
                ergo_router_mma_topk8_sm121(
                    e->d_norm_in, lw.gate_kernel, lw.router_bias, e->d_router_logits,
                    e->d_topk_ids, e->d_topk_w, M, routing_scale, st);
            } else if (M <= 8) {
                launch_router_fused(e, e->d_norm_in, lw.gate_kernel, lw.router_bias, M, routing_scale, st);
            } else {
                router_gemm_auto(e, e->d_norm_in, lw.gate_kernel, e->d_router_logits, M, st);
                ergo_router_sigmoid_topk8(e->d_router_logits, lw.router_bias, e->d_topk_ids, e->d_topk_w, M, 256, routing_scale, st);
            }
            e->fn_hs_up(
                e->d_norm_in, e->d_topk_ids, M, 8, 256, 8192, 1024,
                lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_up_bits, lw.d_down_suh,
                e->d_moe_work, NULL,
                hs_uma.uma_tx_dev, hs_uma.d_gpu_sync, hs_uma.tx_slot_stride,
                (size_t)M * 2048 * 2, 1 /* BF16 */, 0 /* int32 */, 0 /* shared_suh */, st);
            if (e->shared_overlap) cudaStreamWaitEvent(st, e->ev_shared_done, 0);

            /* AG #1: Ring-only AllGather of xs [M, 2048] BF16 + xd [M, 8, 1024] FP16 -> pack xs + zero sum_sq + prefetch shared_down */
            ergo_rdma_allgather_bytes_ring_only(e->rdma, (size_t)M * 10240 * 2, st);
            ergo_hstripe_wait_ag1_pack_xs_48sm(
                hs_uma, M, e->d_l0_up, e->d_hs_sum_sq,
                lw.shared_down_v2.trellis, 10ULL * 1024 * 1024, NULL, 0, st);

            /* Stage 2: Shared DOWN [N=2048, K=8192] + sum_sq[0] || Routed DOWN [K=4096 -> N=2048] + sum_sq[1..8] */
            if (e->shared_overlap) {
                cudaEventRecord(e->ev_moe_ready, st);
                cudaStreamWaitEvent(sh, e->ev_moe_ready, 0);
            }
            ergo_exl3_5bit_mul1_gemv(
                e->d_l0_up, lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                e->d_sh_dn, M, 2048, 8192, e->shared_overlap ? e->d_v2_sh_scratch : e->d_v2_scratch, sh,
                ERGO_EXL3_ACT_NONE);
            ergo_hstripe_shared_sumsq(e->d_sh_dn, e->d_hs_sum_sq, M, sh);
            if (e->shared_overlap) cudaEventRecord(e->ev_shared_done, sh);

            e->fn_hs_down(
                NULL, hs_uma.uma_tx_dev, hs_uma.uma_rx_dev, hs_uma.d_gpu_sync,
                hs_uma.tx_slot_stride, hs_uma.rx_slot_stride, (size_t)M * 2048 * 2, hs_uma.rank,
                e->d_moe_work, M, 8, 256, 4096, 2048,
                lw.d_down_trellis, lw.d_down_svh, lw.d_down_bits, lw.d_inv_scale_sq,
                e->d_routes9, e->d_hs_sum_sq, 0 /* slot_offset */, 1 /* BF16 */, 0 /* zero_sum_sq */, st);
            if (e->shared_overlap) cudaStreamWaitEvent(st, e->ev_shared_done, 0);

            /* AG #2 (inline sum_sq 36..576 B) -> Fused Combine + Ring AG #3 -> Wait AG #3 + ResNorm + Tap */
            ergo_hstripe_copy_sumsq_ring_ag2(hs_uma, e->d_hs_sum_sq, M, st);
            ergo_hstripe_wait_sumsq_combine_to_tx_48sm(
                hs_uma, M, e->d_routes9, 0 /* y_slot_offset */, e->d_sh_dn,
                lw.shared_out_norm, lw.expert_out_norm, 2048 /* norm_stride */,
                e->d_topk_ids, e->d_topk_w, NULL, NULL, 1 /* ring_ag3 */, eps,
                next_pf_ptr, 6ULL * 1024 * 1024, NULL, 0, st);
            ergo_hstripe_wait_ag3_resnorm_48sm(
                hs_uma, M, e->d_residual,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w, e->d_norm_in,
                (tap >= 0) ? e->d_aux_5x8192 : NULL, tap, eps,
                next_pf_u8 + 6ULL * 1024 * 1024, 10ULL * 1024 * 1024, NULL, 0, st);
            aux_tapped_fused = 1;
        } else {
            /* Batched Fused Router+TopK8 (+ Prebuilt Worklist!) + SM121 EXL3 MoE v4 || Overlapped Shared Expert! */
            const int r9_direct_tx = (is_v2 && e->use_direct_tx && e->fn_moe_v4_direct_tx && e->shared_overlap &&
                                      (M <= 2 || e->sp_enable) && M <= 16 && e->use_direct_uma &&
                                      e->use_fast_resnorm && !sh_res && !e->decode_comp_rdma) ? 1 : 0;
            const int router_prebuilt = (is_v2 && e->use_mma_router && M <= 16) ? 1 : 0;
            if (e->shared_overlap && M <= 16) {
                cudaStream_t sh = e->shared_stream;
                cudaEventRecord(e->ev_moe_ready, st);
                cudaStreamWaitEvent(sh, e->ev_moe_ready, 0);
                if (is_v2) {
                    ergo_exl3_5bit_mul1_gemv(
                        e->d_norm_in, lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                        e->d_sh_up, M, 2048, 8192, e->d_v2_sh_scratch, sh, ERGO_EXL3_ACT_RELU2);
                    ergo_exl3_5bit_mul1_gemv(
                        e->d_sh_up, lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                        r9_direct_tx ? NULL : e->d_routes9, M, 8192, 2048, e->d_v2_sh_scratch, sh, ERGO_EXL3_ACT_NONE, 9 * 8192, -1, 0,
                        r9_direct_tx ? e->decode_uma.uma_tx_dev : NULL,
                        r9_direct_tx ? e->decode_uma.d_gpu_sync : NULL,
                        r9_direct_tx ? e->decode_uma.tx_slot_stride : 0,
                        0);
                } else if (e->use_fp8_fast && !e->use_fp8_tc) {
                    /* Wave 5A-1: Fused RELU2 + direct strided store into d_routes9 slot 0 (kills 126 launches/step!) */
                    ergo_fp8_gemv_fast_sm121_bf16_ex(
                        e->d_norm_in, lw.shared_up_fp8, lw.shared_up_scale, e->d_sh_up,
                        M, 2048, 8192, ERGO_FP8_ACT_RELU2, 0, sh);
                    ergo_fp8_gemv_fast_sm121_bf16_ex(
                        e->d_sh_up, lw.shared_down_fp8, lw.shared_down_scale, e->d_routes9,
                        M, 8192, 2048, ERGO_FP8_ACT_NONE, 9 * 8192, sh);
                } else {
                    fp8_linear_auto(e, e->d_norm_in, lw.shared_up_fp8, lw.shared_up_scale, e->d_sh_up, M, 2048, 8192, sh);
                    ergo_relu2_bf16(e->d_sh_up, (size_t)M * 2048, sh);
                    if (M == 1) {
                        fp8_linear_auto(e, e->d_sh_up, lw.shared_down_fp8, lw.shared_down_scale, e->d_routes9, 1, 8192, 2048, sh);
                    } else {
                        fp8_linear_auto(e, e->d_sh_up, lw.shared_down_fp8, lw.shared_down_scale, e->d_sh_dn, M, 8192, 2048, sh);
                        k_copy_shared_to_routes9<<<M, 512, 0, sh>>>(e->d_sh_dn, e->d_routes9, 8192);
                    }
                }
                cudaEventRecord(e->ev_shared_done, sh);

                if (e->use_mma_router && M <= 16) {
                    ergo_router_mma_topk8_sm121(
                        e->d_norm_in, lw.gate_kernel, lw.router_bias, e->d_router_logits,
                        e->d_topk_ids, e->d_topk_w, M, routing_scale, st, -1,
                        router_prebuilt ? e->d_moe_work : NULL);
                } else if (M <= 8) {
                    launch_router_fused(e, e->d_norm_in, lw.gate_kernel, lw.router_bias, M, routing_scale, st);
                } else {
                    router_gemm_auto(e, e->d_norm_in, lw.gate_kernel, e->d_router_logits, M, st);
                    ergo_router_sigmoid_topk8(e->d_router_logits, lw.router_bias, e->d_topk_ids, e->d_topk_w, M, 256, routing_scale, st);
                }
                if (r9_direct_tx) {
                    e->fn_moe_v4_direct_tx(
                        e->d_norm_in, router_prebuilt ? NULL : e->d_topk_ids, M, 8, 256, 8192, 1024,
                        lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_up_bits,
                        lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, lw.d_down_bits,
                        lw.d_inv_scale_sq, e->d_moe_work, NULL, e->d_moe_act,
                        e->decode_uma.uma_tx_dev, e->decode_uma.d_gpu_sync, e->decode_uma.tx_slot_stride,
                        NULL, 1, 1, 1, 1, 0, 0, st);
                } else {
                    e->fn_moe_v4(
                        e->d_norm_in, router_prebuilt ? NULL : e->d_topk_ids, M, 8, 256, 8192, 1024,
                        lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_up_bits,
                        lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, lw.d_down_bits,
                        lw.d_inv_scale_sq, e->d_moe_work, e->d_moe_rot, e->d_moe_act,
                        e->d_routes9, NULL, 1, 1, 1, 1, 0, 0, st);
                }
                cudaStreamWaitEvent(st, e->ev_shared_done, 0);
            } else {
                if (e->use_mma_router && M <= 16) {
                    ergo_router_mma_topk8_sm121(
                        e->d_norm_in, lw.gate_kernel, lw.router_bias, e->d_router_logits,
                        e->d_topk_ids, e->d_topk_w, M, routing_scale, st);
                } else if (M <= 8) {
                    launch_router_fused(e, e->d_norm_in, lw.gate_kernel, lw.router_bias, M, routing_scale, st);
                } else {
                    router_gemm_auto(e, e->d_norm_in, lw.gate_kernel, e->d_router_logits, M, st);
                    ergo_router_sigmoid_topk8(e->d_router_logits, lw.router_bias, e->d_topk_ids, e->d_topk_w, M, 256, routing_scale, st);
                }

                if (is_v2) {
                    ergo_exl3_5bit_mul1_gemv(
                        e->d_norm_in, lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                        e->d_sh_up, M, 2048, 8192, e->d_v2_scratch, st, ERGO_EXL3_ACT_RELU2);
                    ergo_exl3_5bit_mul1_gemv(
                        e->d_sh_up, lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                        e->d_sh_dn, M, 8192, 2048, e->d_v2_scratch, st);
                } else {
                    if (M <= 16 && e->use_fp8_fast && !e->use_fp8_tc) {
                        ergo_fp8_gemv_fast_sm121_bf16_ex(
                            e->d_norm_in, lw.shared_up_fp8, lw.shared_up_scale, e->d_sh_up,
                            M, 2048, 8192, ERGO_FP8_ACT_RELU2, 0, st);
                    } else {
                        fp8_linear_auto(e, e->d_norm_in, lw.shared_up_fp8, lw.shared_up_scale, e->d_sh_up, M, 2048, 8192, st);
                        ergo_relu2_bf16(e->d_sh_up, (size_t)M * 2048, st);
                    }
                    fp8_linear_auto(e, e->d_sh_up, lw.shared_down_fp8, lw.shared_down_scale, e->d_sh_dn, M, 8192, 2048, st);
                }

                e->fn_moe_v4(
                    e->d_norm_in, e->d_topk_ids, M, 8, 256, 8192, 1024,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, lw.d_down_bits,
                    lw.d_inv_scale_sq, e->d_moe_work, e->d_moe_rot, e->d_moe_act,
                    e->d_routes9, e->d_sh_dn, 1, 1, 1, 1, 0, 0, st);
            }

            /* Fast fused routes9_combine + residual_norm for non-SP M=1..2 decode graphs! */
            if (M <= 2) {
                if (r9_direct_tx) {
                    const size_t pf_b = (L + 1 < ERGO_NUM_LAYERS) ? (12ULL * 1024 * 1024 + 512ULL * 1024) : (16ULL * 1024 * 1024);
                    ergo_rdma_allreduce_bf16_ring_only(e->rdma, (size_t)M * 9 * 8192, st);
                    ergo_decode_wait_reduce_r9_combine_resnorm_48sm(
                        e->decode_uma, M, lw.shared_out_norm, lw.expert_out_norm,
                        e->d_topk_ids, e->d_topk_w, e->d_residual,
                        lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                        next_norm_w, e->d_norm_in,
                        (tap >= 0) ? e->d_aux_5x8192 : NULL, tap, eps,
                        next_pf_ptr, pf_b, NULL, 0, st);
                    aux_tapped_fused = 1;
                } else {
                    if (e->decode_comp_rdma) {
                        ergo_rdma_allreduce_fp8b128h_bf16(e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M * 9, next_pf_ptr, 12ULL * 1024 * 1024, st);
                    } else {
                        ergo_rdma_allreduce_bf16_pf(e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M * 9 * 8192, next_pf_ptr, 12ULL * 1024 * 1024, st);
                    }
                    if (e->use_fast_resnorm) {
                        ergo_decode_r9_combine_resnorm_sharded_h8192(
                            e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                            e->d_topk_ids, e->d_topk_w, e->d_residual,
                            lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                            next_norm_w, e->d_norm_in,
                            (tap >= 0) ? e->d_aux_5x8192 : NULL, tap, M, eps, st);
                        aux_tapped_fused = 1;
                    } else {
                        k_moe_routes9_combine_resnorm_fp32<<<M, 512, 0, st>>>(
                            e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                            e->d_topk_ids, e->d_topk_w, e->d_residual,
                            lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                            next_norm_w, e->d_norm_in, eps);
                    }
                }
            } else if (e->sp_enable && M <= 16 && e->use_direct_uma && e->use_fast_resnorm && !sh_res && !e->decode_comp_rdma) {
                /* Wave 6.5A / 11: Direct-UMA 48-SM Fused RDMA with exact 12.5 MiB wqkv_v2 L2 prefetch clamp! */
                int c_tok_off = 0, c_val = 0;
                ergo_rdma_nonuniform_slice(e->cfg.rank, M, &c_tok_off, &c_val);
                const size_t rs_pf_bytes = (is_v2 && L + 1 < ERGO_NUM_LAYERS) ? (8ULL * 1024 * 1024) : (10ULL * 1024 * 1024);
                const size_t ag_pf_bytes = (is_v2 && L + 1 < ERGO_NUM_LAYERS) ? (4ULL * 1024 * 1024 + 512ULL * 1024) : (6ULL * 1024 * 1024);
                const void *ag_pf_ptr = reinterpret_cast<const void *>(next_pf_u8 + rs_pf_bytes);
                if (r9_direct_tx) {
                    ergo_rdma_reducescatter_bf16_nonuniform_ring_only(e->rdma, (size_t)M, 9, st);
                } else {
                    ergo_rdma_reducescatter_bf16_nonuniform_begin(e->rdma, e->d_routes9, (size_t)M, 9, st);
                }
                ergo_decode_wait_reduce_r9_combine_ring_ag_48sm(
                    e->decode_uma, M, c_tok_off, c_val,
                    lw.shared_out_norm, lw.expert_out_norm,
                    e->d_topk_ids + (size_t)c_tok_off * 8,
                    e->d_topk_w + (size_t)c_tok_off * 8,
                    eps, next_pf_ptr, rs_pf_bytes, NULL, 0, st);
                ergo_decode_wait_gather_resnorm_48sm(
                    e->decode_uma, M, e->d_residual,
                    lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                    next_norm_w, e->d_norm_in,
                    (tap >= 0) ? e->d_aux_5x8192 : NULL, tap, eps,
                    ag_pf_ptr, ag_pf_bytes, NULL, 0, st);
                aux_tapped_fused = 1;
            } else if (e->sp_enable && M <= 16) {
                /* Wave 5A-1: Full-window paced L2 prefetch (10 MiB during RS + 6 MiB during AG = 16 MiB of L+1.wqkv)! */
                int c_tok_off = 0, c_val = 0;
                ergo_rdma_nonuniform_slice(e->cfg.rank, M, &c_tok_off, &c_val);
                if (e->decode_comp_rdma && e->decode_r9_fmt == 0) {
                    ergo_rdma_reducescatter_nvfp4b16e8_nonuniform(
                        e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M, 9,
                        e->d_outlier_ch, 1, next_pf_ptr, 10ULL * 1024 * 1024, st);
                } else if (e->decode_comp_rdma && e->decode_r9_fmt == 1) {
                    ergo_rdma_reducescatter_fp8b128h_nonuniform(
                        e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M, 9,
                        next_pf_ptr, 10ULL * 1024 * 1024, st);
                } else {
                    ergo_rdma_reducescatter_bf16_nonuniform(
                        e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M, 9,
                        next_pf_ptr, 10ULL * 1024 * 1024, st);
                }
                const void *ag_pf_ptr = reinterpret_cast<const void *>(next_pf_u8 + 10ULL * 1024 * 1024);
                const size_t ag_pf_bytes = 6ULL * 1024 * 1024;
                if (sh_res) {
                    if (c_val > 0) {
                        ergo_decode_r9_combine_resnorm_sharded_h8192(
                            e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                            e->d_topk_ids + (size_t)c_tok_off * 8,
                            e->d_topk_w + (size_t)c_tok_off * 8,
                            e->d_residual + (size_t)c_tok_off * 8192,
                            lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                            next_norm_w, e->d_norm_sh,
                            (tap >= 0) ? e->d_aux_sh : NULL, tap, c_val, eps, st);
                    }
                    if ((M & 3) == 0) {
                        ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_norm_in, (size_t)(M / 4) * 8192 * 2, ag_pf_ptr, ag_pf_bytes, st);
                    } else {
                        int c_max = (M + 3) / 4;
                        ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_wo_local, (size_t)c_max * 8192 * 2, ag_pf_ptr, ag_pf_bytes, st);
                        k_compact_nonuniform_ag<<<M, 256, 0, st>>>(e->d_wo_local, e->d_norm_in, M, c_max);
                    }
                    aux_tapped_fused = 1;
                    if (L == 61 && e->d_aux_5x8192) {
                        if ((M & 3) == 0) {
                            ergo_rdma_allgather_bytes(e->rdma, e->d_aux_sh, e->d_aux_5x8192, (size_t)(M / 4) * 5 * 8192 * 2, st);
                        } else {
                            int c_max = (M + 3) / 4;
                            ergo_rdma_allgather_bytes(e->rdma, e->d_aux_sh, e->d_wo_local, (size_t)c_max * 5 * 8192 * 2, st);
                            k_compact_nonuniform_ag_rows<<<M, 256, 0, st>>>(e->d_wo_local, e->d_aux_5x8192, M, c_max, 5 * 8192);
                        }
                    }
                } else {
                    if (c_val > 0) {
                        ergo_decode_r9_combine_fused_48sm(
                            e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                            e->d_topk_ids + (size_t)c_tok_off * 8,
                            e->d_topk_w + (size_t)c_tok_off * 8,
                            e->d_norm_sh, c_val, eps, st);
                    }
                    if ((M & 3) == 0) {
                        ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_moe_out, (size_t)(M / 4) * 8192 * 2, ag_pf_ptr, ag_pf_bytes, st);
                    } else {
                        int c_max = (M + 3) / 4;
                        ergo_rdma_allgather_bytes_pf(e->rdma, e->d_norm_sh, e->d_wo_local, (size_t)c_max * 8192 * 2, ag_pf_ptr, ag_pf_bytes, st);
                        k_compact_nonuniform_ag<<<M, 256, 0, st>>>(e->d_wo_local, e->d_moe_out, M, c_max);
                    }
                    if (e->use_fast_resnorm && M <= 16) {
                        ergo_decode_resnorm_48sm_h8192(
                            e->d_residual, e->d_moe_out,
                            lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                            next_norm_w, e->d_norm_in,
                            (tap >= 0) ? e->d_aux_5x8192 : NULL, tap, M, eps, st);
                        aux_tapped_fused = 1;
                    } else {
                        ergo_residual_norm_fp32(
                            e->d_residual, e->d_moe_out, NULL, NULL,
                            lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                            next_norm_w, e->d_norm_in, M, 8192, eps, st);
                    }
                }
            } else {
                /* Fallback BF16 path sliced in <=8-token chunks */
                for (int off = 0; off < M; off += 8) {
                    int c = (M - off > 8) ? 8 : (M - off);
                    const __nv_bfloat16 *r9_src = e->d_routes9 + (size_t)off * 9 * 8192;
                    __nv_bfloat16 *moe_dst = e->d_moe_out + (size_t)off * 8192;
                    if (e->sp_enable && c >= 3) {
                        int c_rs = ((c + 3) / 4) * 4;
                        int c_loc = c_rs / 4;
                        int c_tok_off = e->cfg.rank * c_loc;
                        int c_val = c - c_tok_off;
                        if (c_val < 0) c_val = 0;
                        if (c_val > c_loc) c_val = c_loc;
                        ergo_rdma_reducescatter_bf16(e->rdma, r9_src, e->d_routes9_r, (size_t)c_rs * 9 * 8192, st);
                        if (c_val > 0) {
                            ergo_moe_routes9_combine_bf16(
                                e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                                e->d_topk_ids + (size_t)(off + c_tok_off) * 8,
                                e->d_topk_w + (size_t)(off + c_tok_off) * 8,
                                e->d_norm_sh, c_val, 8192, eps, st);
                        }
                        ergo_rdma_allgather_bytes(e->rdma, e->d_norm_sh, moe_dst, (size_t)c_loc * 8192 * 2, st);
                    } else {
                        ergo_rdma_allreduce_bf16(e->rdma, r9_src, e->d_routes9_r, (size_t)c * 9 * 8192, st);
                        ergo_moe_routes9_combine_bf16(
                            e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                            e->d_topk_ids + (size_t)off * 8, e->d_topk_w + (size_t)off * 8,
                            moe_dst, c, 8192, eps, st);
                    }
                }
                ergo_residual_norm_fp32(
                    e->d_residual, e->d_moe_out, NULL, NULL,
                    lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                    next_norm_w, e->d_norm_in, M, 8192, eps, st);
            }
        }

        /* DSpark Eagle3/DFlash aux hidden-state taps: end of target layers {1, 16, 31, 46, 61} */
        if (tap >= 0 && !aux_tapped_fused) {
            k_tap_aux_fp32_to_bf16<<<M, 512, 0, st>>>(e->d_residual, e->d_aux_5x8192, tap, 8192);
        }
    }

    /* 3. TP4-sharded LM Head (v2: 6.0-bpw EXL3 fused; v1: W8A16 INT8 fused) + Zero-Cost Top-4 gather! */
    if (compute_lm_head > 0) {
        const __nv_bfloat16 *lm_in = (compute_lm_head == 2) ? (e->d_norm_in + (size_t)(M - 1) * 8192) : e->d_norm_in;
        int lm_m = (compute_lm_head == 2) ? 1 : M;
        if (e->weights->is_exl3_v2 && lm_m <= 16 && e->d_top4_loc && e->d_top4_all) {
            ergo_exl3_6bit_lm_head_fused_sm121(
                lm_in, e->weights->lm_head_v2.trellis, e->weights->lm_head_v2.suh, e->weights->lm_head_v2.svh, 1.0f,
                lm_m, 65536, 8192, v_start, e->d_sample_cfg,
                (compute_lm_head == 1) ? e->d_positions : NULL,
                NULL /* 0 B written to d_logits! */,
                e->d_top4_loc, e->d_argmax_loc, e->d_v2_scratch, st);
            ergo_rdma_allgather_bytes(
                e->rdma, e->d_top4_loc, e->d_top4_all, (size_t)lm_m * sizeof(TargetTop4Shard), st);
        } else if (e->use_cert_lm && e->cert_lm.initialized && lm_m <= 16) {
            e->cert_lm.forward_certified(
                lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale,
                lm_m, v_start, e->d_sample_cfg,
                (compute_lm_head == 1) ? e->d_positions : NULL,
                e->rdma, e->d_logits, e->d_argmax_loc, e->d_argmax_all, st);
        } else if (e->use_fused_int8_lm && lm_m <= 16 && e->d_top4_loc && e->d_top4_all) {
            ergo_int8_lm_head_fused_sm121(
                lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale,
                lm_m, 65536, 8192, v_start, e->d_sample_cfg,
                (compute_lm_head == 1) ? e->d_positions : NULL,
                NULL /* 0 B written to d_logits! */,
                e->d_top4_loc, e->d_argmax_loc, st);
            ergo_rdma_allgather_bytes(
                e->rdma, e->d_top4_loc, e->d_top4_all, (size_t)lm_m * sizeof(TargetTop4Shard), st);
        } else {
            if (e->fn_int8_gemv_fp32) {
                e->fn_int8_gemv_fp32(lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, NULL, e->d_logits, lm_m, 65536, 8192, st);
            } else {
                ergo_int8_lm_head_gemv(lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, e->d_logits, lm_m, 65536, 8192, st);
            }
            k_local_argmax_batch<<<lm_m, 256, 0, st>>>(
                e->d_logits, 65536, v_start, e->d_sample_cfg,
                (compute_lm_head == 1) ? e->d_positions : NULL, e->d_argmax_loc);
            ergo_rdma_allgather_bytes(e->rdma, e->d_argmax_loc, e->d_argmax_all, (size_t)lm_m * sizeof(ArgmaxShard), st);
        }
    }
}

/* Wave-aware SM121 FlashPrefill split planner (48 SMs x 2 CTAs/SM at stages=3 = 96 slots):
 * Returns 1 for local SWA or seq_len_q < 8192; otherwise minimizes waves * (mean_tiles / s + overhead)
 * over s = 1..4 so exact-wave microchunks (e.g. M_q=3456 -> 864 CTAs = 9.000 waves) stay splits=1! */
static inline int plan_flash_splits_sm121(int M_q, int seq_len_q, int is_local) {
    if (is_local || seq_len_q < 8192 || M_q <= 0) return 1;
    const int slots = 96;
    const int base_ctas = ((M_q + 7) / 8) * 2;
    const float mean_kv = fmaxf(64.0f, (float)seq_len_q - 0.5f * (float)M_q);
    const float mean_tiles = mean_kv / 64.0f;
    int best_s = 1;
    float best_cost = 1e30f;
    for (int s = 1; s <= 4; ++s) {
        int waves = (base_ctas * s + slots - 1) / slots;
        float cost = (float)waves * (mean_tiles / (float)s + (s > 1 ? 4.0f : 0.0f));
        if (cost < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    }
    return best_s;
}

/* High-throughput 100% lossless SM121 Tensor Core Prefill (M >= 32, M % 16 == 0):
 *   - Cached cuBLASLt FP8xFP8 GEMM (0 heuristic calls/chunk, OUTER_VEC or fused scale consumers)
 *   - flash_prefill_fp8_sm121 (FP8 Tensor Core FlashAttention on paged/ring FP8 KV)
 *   - grouped_prefill_fp8_tp4_v4 (100% lossless FP8-MMA EXL3 MoE, ZERO FP4 MMA, NVFP4B16E8 wire!)
 *   - Zero-incast 3-phase 1-to-1 dual-rail Ring RDMA (TC=106/SL=3, +0/+0 drops)
 *   - Sequence-Parallel sharded residual_norm (M/4 rows!) + fused routes9 combine + FP8 Post-FFN AG (2x smaller!)
 *   - 2-microchunk Compute || Ring-RDMA overlap across high-priority comm_stream (0-SM StreamMemOp)!
 */
static void emit_prefill_64L(ergo_engine_t *e, int M, int seq_len, int compute_last_lm, int need_dspark_taps, int need_full_hidden, cudaStream_t st) {
    const float eps = 1e-12f;
    const float rope_theta = 1000000.0f;
    const float routing_scale = 2.8284271247461903f;
    const float softmax_scale = 0.08838834764831845f;
    const int v_start = e->cfg.rank * 65536;
    const ErgoOutliers ol_host = ergo_default_outliers();

    ErgoMicrochunkPlan plan = ergo_choose_prefill_3mc(M, e->cfg.rank, e->prefill_3mc, e->prefill_2mc);
    cudaStream_t comm_st = (plan.n_chunks > 1 && e->mc_sync.initialized) ? e->mc_sync.comm_stream : st;
    uint8_t *tx_bank[ERGO_MAX_MICROCHUNKS] = {
        (uint8_t *)ergo_rdma_big_tx_bank_ptr(e->rdma, 0),
        (uint8_t *)ergo_rdma_big_tx_bank_ptr(e->rdma, 1),
        (ERGO_BIG_TX_BANKS >= 3) ? (uint8_t *)ergo_rdma_big_tx_bank_ptr(e->rdma, 2) : NULL
    };

    static int pf_prof_done = 0;
    const int prof_mode = (!pf_prof_done && M >= 256 && getenv("ERGO_PREFILL_PROFILE")) ? atoi(getenv("ERGO_PREFILL_PROFILE")) : 0;
    if (prof_mode > 0) pf_prof_done = 1;
    if (prof_mode >= 3) comm_st = st; /* ERGO_PREFILL_PROFILE=3 unlocks 12-stage breakdown on 16K 3-MC! */
    const int do_prof = (prof_mode > 0) ? 1 : 0;
    const int do_stage_prof = (prof_mode >= 2 && comm_st == st) ? 1 : 0;
    double prof_t0 = do_prof ? now_ms() : 0.0;
    cudaEvent_t pe0 = NULL, pe1 = NULL;
    double pt_emb = 0, pt_wqkv = 0, pt_flash = 0, pt_wo = 0, pt_wo_rs = 0, pt_wo_sp = 0, pt_wo_ag = 0;
    double pt_sh = 0, pt_gp = 0, pt_r9_rs = 0, pt_comb = 0, pt_r9_ag = 0;
    if (do_stage_prof) { cudaEventCreate(&pe0); cudaEventCreate(&pe1); }
    auto stic = [&]() { if (do_stage_prof) cudaEventRecord(pe0, st); };
    auto stoc = [&](double &acc) {
        if (!do_stage_prof) return;
        cudaEventRecord(pe1, st);
        cudaEventSynchronize(pe1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, pe0, pe1);
        acc += ms;
    };

    const int start_pos = seq_len - M;
    int32_t h_mc_seq_len[ERGO_MAX_MICROCHUNKS] = {0, 0, 0};
    int32_t h_mc_qsl[ERGO_MAX_MICROCHUNKS][2]  = {{0, 0}, {0, 0}, {0, 0}};
    for (int c = 0; c < plan.n_chunks; c++) {
        h_mc_seq_len[c] = start_pos + plan.mc[c].hi;
        h_mc_qsl[c][0]  = 0;
        h_mc_qsl[c][1]  = plan.mc[c].rows;
        cudaMemcpyAsync(e->d_mc_seq_len[c], &h_mc_seq_len[c], sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(e->d_mc_qsl[c], h_mc_qsl[c], 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    }

    /* 1. Precompute RoPE cos/sin LUT once for all M tokens (kills 18.8M MUFU.SIN/COS ops across 64L!) */
    if (e->d_rope_cos_sin) {
        ergo_dense_fp8::ergo_precompute_rope_lut(e->d_positions, e->d_rope_cos_sin, M, rope_theta, st);
    }
    /* 1b. Embedding lookup -> SP sharded FP32 residual [m_loc, 8192] + half-size FP8 L0 attn_norm! */
    stic();
    for (int c = 0; c < plan.n_chunks; c++) {
        const ErgoMicrochunkSlice &mc = plan.mc[c];
        k_embed_tp4<<<mc.rows, 512, 0, st>>>(
            e->d_token_ids + mc.lo, e->weights->tok_embeddings,
            e->d_wo_local + (size_t)mc.lo * 8192, v_start, 65536, 8192);
        ergo_rdma_big_rs_bf16_bank(
            e->rdma, e->d_wo_local + (size_t)mc.lo * 8192,
            e->d_wo_red + (size_t)mc.res_off * 8192, (size_t)mc.m_rs * 8192, c, st);
        const size_t emb_b0 = (size_t)mc.m_loc * 8192;
        const size_t emb_b1 = (size_t)mc.m_loc * sizeof(float);
        const size_t emb_off1 = ergo_rdma_big_piggyback_align16(emb_b0);
        uint8_t *emb_ag_tx = (uint8_t *)ergo_rdma_big_ag_tx_bank_ptr(e->rdma, c);
        if (e->use_pf_zc_ag && emb_ag_tx && (emb_off1 + emb_b1) <= ERGO_RDMA_BIG_AG_TX_BANK_STRIDE) {
            ergo_sp_embed_init_norm_fp32(
                e->d_wo_red + (size_t)mc.res_off * 8192,
                e->d_residual + (size_t)mc.res_off * 8192,
                e->weights->layers[0].attn_norm,
                NULL,
                (__nv_fp8_e4m3 *)emb_ag_tx,
                (float *)(emb_ag_tx + emb_off1),
                mc.m_val, eps, st,
                e->d_x_fp8 + (size_t)mc.tok_off * 8192,
                e->d_x_scale + mc.tok_off);
            ergo_rdma_big_allgather_piggyback_zerocopy_bank(
                e->rdma,
                e->d_x_fp8 + (size_t)mc.lo * 8192, emb_b0,
                e->d_x_scale + mc.lo, emb_b1,
                NULL, 0, c, 1, st);
        } else {
            ergo_sp_embed_init_norm_fp32(
                e->d_wo_red + (size_t)mc.res_off * 8192,
                e->d_residual + (size_t)mc.res_off * 8192,
                e->weights->layers[0].attn_norm,
                NULL,
                e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192,
                e->d_norm_sh_scale + mc.res_off,
                mc.m_val, eps, st);
            ergo_rdma_big_allgather_piggyback_bank(
                e->rdma,
                e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192, e->d_x_fp8 + (size_t)mc.lo * 8192, emb_b0,
                e->d_norm_sh_scale + mc.res_off, e->d_x_scale + mc.lo, emb_b1,
                NULL, NULL, 0, c, st);
        }
        if (comm_st != st) cudaEventRecord(e->mc_sync.ev_moe_done[c], st);
    }
    stoc(pt_emb);

    const int use_raw_wqkv = !lt_has_outer_vec(e->lt_cache, plan.mc[0].rows, 2560, 8192, e->weights->layers[0].wqkv_scale, e->d_x_scale);
    const int use_raw_wo   = !lt_has_outer_vec(e->lt_cache, plan.mc[0].rows, 8192, 2048, e->weights->layers[0].wo_scale, e->d_sh_scale);
    const int use_raw_shup = (ERGO_NUM_LAYERS > 1)
        ? !lt_has_outer_vec(e->lt_cache, plan.mc[0].rows, 2048, 8192, e->weights->layers[1].shared_up_scale, e->d_x_scale) : 0;
    const int is_hstripe_pf = (e->weights->is_exl3_v2_hstripe && e->fn_hs_pf_up && e->fn_hs_pf_down) ? 1 : 0;
    const int use_raw_shdn = (ERGO_NUM_LAYERS > 1)
        ? !lt_has_outer_vec(e->lt_cache, plan.mc[0].rows,
                            is_hstripe_pf ? 2048 : 8192, is_hstripe_pf ? 8192 : 2048,
                            e->weights->layers[1].shared_down_scale, e->d_sh_scale) : 0;
    const int use_raw_l0up = !lt_has_outer_vec(e->lt_cache, plan.mc[0].rows, 8192, 8192, e->weights->layers[0].l0_up_scale, e->d_x_scale);

    static int lt_mode_logged = 0;
    if (!lt_mode_logged && e->cfg.rank == 0) {
        lt_mode_logged = 1;
        fprintf(stderr, "[ergo-fast] Prefill Stage-C Wave5A active: M=%d 3mc=%d 2mc=%d (chunks=%d, mc0=%d) fmt=%s wo=FP8B128H-UMA sh_ovl=%d outer_vec=%d fused_dense=%d\n",
                M, e->prefill_3mc, e->prefill_2mc, plan.n_chunks, plan.mc[0].rows,
                e->prefill_nvfp4 ? "NVFP4B16E8-UMA(4704B)" : "FP8B128(8448B)",
                e->shared_overlap, use_raw_wqkv ? 0 : 1, e->use_fused_dense);
        fflush(stderr);
    }

    auto run_attn = [&](int L, int c) {
        const ErgoLayerWeights &lw = e->weights->layers[L];
        const int is_local = ((L + 1) % 4 != 0) ? 1 : 0;
        const int window = is_local ? 512 : 0;
        const int32_t *d_slots = is_local ? e->d_slots_local : e->d_slots_global;
        const ErgoMicrochunkSlice &mc = plan.mc[c];
        if (comm_st != st) cudaStreamWaitEvent(st, e->mc_sync.ev_moe_done[c], 0);
        const __nv_fp8_e4m3 *x_fp8_mc = e->d_x_fp8 + (size_t)mc.lo * 8192;
        const float *x_sc_mc          = e->d_x_scale + mc.lo;
        __nv_bfloat16 *qkv_mc         = e->d_qkv + (size_t)mc.lo * 2560;
        __nv_bfloat16 *q_mc           = e->d_q + (size_t)mc.lo * 2048;
        __nv_fp8_e4m3 *q_fp8_mc       = e->d_q_fp8 + (size_t)mc.lo * 2048;
        __nv_bfloat16 *ao_mc          = e->d_attn_out + (size_t)mc.lo * 2048;

        const bool kv5_glob = (!is_local && e->use_kv5);
        __nv_fp8_e4m3 *pf_k_dst = kv5_glob ? e->d_pf_kv_scratch_k : e->k_cache[L];
        __nv_fp8_e4m3 *pf_v_dst = kv5_glob ? e->d_pf_kv_scratch_v : e->v_cache[L];
        if (kv5_glob && c == 0 && start_pos > 0) {
            ergo_kv5::k_q5_hadamard_to_fp8<<<dim3(start_pos, 4), 32, 0, st>>>(
                (const uint8_t *)e->k_cache[L], (const uint8_t *)e->v_cache[L],
                e->k_scale_q5[L], e->v_scale_q5[L],
                pf_k_dst, pf_v_dst, 0, 2);
        }

        const int is_v2 = e->weights->is_exl3_v2;
        const int v2_dyn_dense = (is_v2 && !e->v2_pf_fp8_cached) ? 1 : 0;
        if (v2_dyn_dense && c == 0) {
            ergo_exl3_5bit_to_fp8_rowwise(
                lw.wqkv_v2.trellis, lw.wqkv_v2.suh, lw.wqkv_v2.svh, 1.0f,
                e->d_v2_wqkv_fp8, e->d_v2_wqkv_sc, 2560, 8192, st);
            ergo_exl3_5bit_to_fp8_rowwise(
                lw.wo_v2.trellis, lw.wo_v2.suh, lw.wo_v2.svh, 1.0f,
                e->d_v2_wo_fp8, e->d_v2_wo_sc, 8192, 2048, st);
        }
        const __nv_fp8_e4m3 *wqkv_fp8_use = v2_dyn_dense ? e->d_v2_wqkv_fp8 : lw.wqkv_fp8;
        const float *wqkv_sc_use          = v2_dyn_dense ? e->d_v2_wqkv_sc  : lw.wqkv_scale;
        const __nv_fp8_e4m3 *wo_fp8_use   = v2_dyn_dense ? e->d_v2_wo_fp8   : lw.wo_fp8;
        const float *wo_sc_use            = v2_dyn_dense ? e->d_v2_wo_sc    : lw.wo_scale;

        stic();
        cudaMemsetAsync(e->d_q_amax_bits_mc[c], 0, sizeof(uint32_t), st);
        if (e->use_fused_dense && mc.rows >= 64) {
            ergo_dense_fp8::ergo_dense_fp8_wqkv_fused(
                x_fp8_mc, x_sc_mc, wqkv_fp8_use, wqkv_sc_use,
                lw.q_norm, lw.k_norm, e->d_positions + mc.lo, d_slots + mc.lo,
                q_mc, e->d_q_amax_bits_mc[c], pf_k_dst, pf_v_dst,
                mc.rows, 16, 2, 128, is_local, rope_theta, eps, st, -1,
                e->d_rope_cos_sin ? (e->d_rope_cos_sin + (size_t)mc.lo * 64) : NULL);
        } else {
            e->lt_cache.matmul_prequant(
                x_fp8_mc, x_sc_mc, 1, wqkv_fp8_use, wqkv_sc_use, qkv_mc,
                mc.rows, 2560, 8192, (uint8_t)use_raw_wqkv, st);
            ergo_fused_scaled_qk_norm_rope_kv_fp8_amax(
                qkv_mc,
                use_raw_wqkv ? x_sc_mc : NULL,
                use_raw_wqkv ? wqkv_sc_use : NULL,
                lw.q_norm, lw.k_norm, e->d_positions + mc.lo, d_slots + mc.lo,
                q_mc, e->d_q_amax_bits_mc[c], pf_k_dst, pf_v_dst,
                mc.rows, 16, 2, 128, is_local, rope_theta, eps, st);
        }
        if (kv5_glob) {
            ergo_kv5::k_fp8_to_q5_hadamard<<<dim3(mc.rows, 4), 32, 0, st>>>(
                pf_k_dst, pf_v_dst, d_slots + mc.lo,
                (uint8_t *)e->k_cache[L], (uint8_t *)e->v_cache[L],
                e->k_scale_q5[L], e->v_scale_q5[L], 2);
        }
        stoc(pt_wqkv);

        /* Per-microchunk FP8 FlashPrefill (100% bit-exact causal: mc0 KV already written before mc1 < mc2!) */
        stic();
        ergo_quant_bf16_to_fp8_fast(
            q_mc, e->d_q_amax_bits_mc[c], e->d_q_scale_mc[c], q_fp8_mc, (size_t)mc.rows * 2048, st);

        int splits = plan_flash_splits_sm121(mc.rows, h_mc_seq_len[c], is_local);
        if (splits > 1) {
            int num_qb = mc.rows / 8 + 1;
            cudaMemsetAsync(e->d_flash_counters, 0, (size_t)num_qb * 2 * sizeof(int32_t), st);
        }
        const char *ferr = e->fn_flash_prefill(
            q_fp8_mc, pf_k_dst, pf_v_dst, ao_mc,
            e->d_flash_part_o, e->d_flash_part_lse, e->d_flash_counters,
            is_local ? e->d_bt_local : e->d_bt_global, e->d_mc_seq_len[c], e->d_mc_qsl[c],
            e->d_q_scale_mc[c], e->d_kv_scale_one, e->d_kv_scale_one, softmax_scale,
            2048, 128, 2048, 128,
            16 * 2 * 128, 2 * 128, 128,
            16 * 2 * 128, 2 * 128, 128,
            32768, 1, mc.rows, 2, 16, window, splits, 3 /* stages=3 */, 0, st);
        if (ferr && e->cfg.rank == 0) {
            fprintf(stderr, "[ergo-fast] flash_prefill L=%d c=%d err: %s\n", L, c, ferr);
            fflush(stderr);
        }
        stoc(pt_flash);

        /* Attention wo: TMA FP8 -> Zero-Copy FP8B128H Pack -> Direct-UMA RS + Fused SP Residual-Norm! */
        stic();
        __nv_fp8_e4m3 *ao_fp8_mc = e->d_sh_fp8 + (size_t)mc.lo * 2048;
        float *ao_sc_mc          = e->d_sh_scale + mc.lo;
        __nv_bfloat16 *wo_raw_mc = e->d_wo_local + (size_t)mc.lo * 8192;
        float2 *z = e->wo_z ? e->wo_z + mc.lo : nullptr;
        ergo_wo::Plan adapter(e->wo_adapter, z, e->max_m - mc.lo, L, mc.rows, e->wo_adapter ? 1.f : 0.f);
        check_wo_launch(adapter.prepare(ao_mc, 2048, st));
        ergo_quant_bf16_to_fp8_pertoken(ao_mc, ao_fp8_mc, ao_sc_mc, mc.rows, 2048, st);
        if (e->use_fused_dense && mc.rows >= 64) {
            const float* b = adapter.enabled() ? e->wo_adapter + (L - ergo_wo::kFirst) * ergo_wo::kStride + ergo_wo::kLocal * ergo_wo::kR : nullptr;
            check_wo_launch(ergo_dense_fp8::ergo_dense_fp8_wo_fp8b128h(
                ao_fp8_mc, ao_sc_mc, wo_fp8_use, wo_sc_use,
                tx_bank[c], mc.rows, 8192, 2048, st, -1,
                b ? z : nullptr, reinterpret_cast<const float2*>(b)));
        } else {
            const bool raw = use_raw_wo && !adapter.enabled();
            e->lt_cache.matmul_prequant(
                ao_fp8_mc, ao_sc_mc, 1, wo_fp8_use, wo_sc_use, wo_raw_mc,
                mc.rows, 8192, 2048, (uint8_t)raw, st);
            check_wo_launch(adapter.add(wo_raw_mc, 8192, st));
            ergo_pack_scaled_bf16_to_fp8b128h(
                wo_raw_mc,
                raw ? ao_sc_mc : NULL,
                raw ? wo_sc_use : NULL,
                tx_bank[c], mc.rows, st);
        }
        stoc(pt_wo);
        if (comm_st != st) {
            cudaEventRecord(e->mc_sync.ev_wo_ready[c], st);
            cudaStreamWaitEvent(comm_st, e->mc_sync.ev_wo_ready[c], 0);
        }

        size_t wo_shard_bytes = (size_t)mc.m_loc * ERGO_FP8B128H_ROW_BYTES;
        const uint32_t *wo_d_slot = NULL;
        const uint8_t *wo_big_dev = NULL;
        stic();
        ergo_rdma_big_rs_begin(e->rdma, NULL, wo_shard_bytes, c, comm_st);
        ergo_rdma_big_wait_only_ptrs(e->rdma, &wo_d_slot, &wo_big_dev, comm_st);
        stoc(pt_wo_rs);

        const size_t ag_b0 = (size_t)mc.m_loc * 8192;
        const size_t ag_b1 = (size_t)mc.m_loc * sizeof(float);
        const size_t ag_b2 = (size_t)mc.m_loc * 8 * sizeof(int32_t);
        const size_t ag_off1 = ergo_rdma_big_piggyback_align16(ag_b0);
        const size_t ag_off2 = ag_off1 + ergo_rdma_big_piggyback_align16(ag_b1);
        uint8_t *ag_tx_c = (uint8_t *)ergo_rdma_big_ag_tx_bank_ptr(e->rdma, c);
        const int zc_ag = (e->use_pf_zc_ag && ag_tx_c && (ag_off2 + ag_b2) <= ERGO_RDMA_BIG_AG_TX_BANK_STRIDE) ? 1 : 0;

        if (L == 0) {
            stic();
            if (zc_ag) {
                ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
                    wo_d_slot, wo_big_dev, e->cfg.rank, c, wo_shard_bytes,
                    e->d_residual + (size_t)mc.res_off * 8192,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm,
                    NULL,
                    (__nv_fp8_e4m3 *)ag_tx_c,
                    (float *)(ag_tx_c + ag_off1),
                    NULL, mc.m_val, eps, comm_st,
                    e->d_x_fp8 + (size_t)mc.tok_off * 8192,
                    e->d_x_scale + mc.tok_off);
                stoc(pt_wo_sp);
                stic();
                ergo_rdma_big_allgather_piggyback_zerocopy_bank(
                    e->rdma,
                    e->d_x_fp8 + (size_t)mc.lo * 8192, ag_b0,
                    e->d_x_scale + mc.lo, ag_b1,
                    NULL, 0, c, 1, comm_st);
                stoc(pt_wo_ag);
            } else {
                ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
                    wo_d_slot, wo_big_dev, e->cfg.rank, c, wo_shard_bytes,
                    e->d_residual + (size_t)mc.res_off * 8192,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm,
                    NULL,
                    e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192,
                    e->d_norm_sh_scale + mc.res_off,
                    NULL, mc.m_val, eps, comm_st);
                stoc(pt_wo_sp);
                stic();
                ergo_rdma_big_allgather_piggyback_bank(
                    e->rdma,
                    e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192, e->d_x_fp8 + (size_t)mc.lo * 8192, ag_b0,
                    e->d_norm_sh_scale + mc.res_off, e->d_x_scale + mc.lo, ag_b1,
                    NULL, NULL, 0, c, comm_st);
                stoc(pt_wo_ag);
            }
        } else {
            __nv_bfloat16 *norm_sh_mc   = e->d_norm_sh + (size_t)mc.res_off * 8192;
            __nv_fp8_e4m3 *norm_fp8_mc  = e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192;
            float *norm_sc_mc           = e->d_norm_sh_scale + mc.res_off;
            float *rlog_mc              = e->d_router_logits + (size_t)mc.res_off * 256;
            int32_t *tids_sh_mc         = e->d_topk_ids_sh + (size_t)mc.res_off * 8;
            float *tw_sh_mc             = e->d_topk_w + (size_t)mc.tok_off * 8;

            stic();
            if (zc_ag) {
                ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
                    wo_d_slot, wo_big_dev, e->cfg.rank, c, wo_shard_bytes,
                    e->d_residual + (size_t)mc.res_off * 8192,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm,
                    norm_sh_mc,
                    (__nv_fp8_e4m3 *)ag_tx_c,
                    (float *)(ag_tx_c + ag_off1),
                    NULL, mc.m_val, eps, comm_st,
                    e->d_x_fp8 + (size_t)mc.tok_off * 8192,
                    e->d_x_scale + mc.tok_off);

                router_gemm_on_handle(
                    (comm_st != st) ? e->cublas_comm : e->cublas,
                    norm_sh_mc, lw.gate_kernel, rlog_mc, mc.m_val, comm_st);
                ergo_router_sigmoid_topk8(
                    rlog_mc, lw.router_bias,
                    (int32_t *)(ag_tx_c + ag_off2), tw_sh_mc,
                    mc.m_val, 256, routing_scale, comm_st,
                    e->d_topk_ids + (size_t)mc.tok_off * 8);
                stoc(pt_wo_sp);

                stic();
                ergo_rdma_big_allgather_piggyback_zerocopy_bank(
                    e->rdma,
                    e->d_x_fp8 + (size_t)mc.lo * 8192, ag_b0,
                    e->d_x_scale + mc.lo, ag_b1,
                    e->d_topk_ids + (size_t)mc.lo * 8, ag_b2,
                    c, 1, comm_st);
                stoc(pt_wo_ag);
            } else {
                ergo_sp_wo_fp8b128h_reduce4_residual_norm_uma(
                    wo_d_slot, wo_big_dev, e->cfg.rank, c, wo_shard_bytes,
                    e->d_residual + (size_t)mc.res_off * 8192,
                    lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
                    lw.ffn_norm,
                    norm_sh_mc, norm_fp8_mc, norm_sc_mc, NULL, mc.m_val, eps, comm_st);

                router_gemm_on_handle(
                    (comm_st != st) ? e->cublas_comm : e->cublas,
                    norm_sh_mc, lw.gate_kernel, rlog_mc, mc.m_val, comm_st);
                ergo_router_sigmoid_topk8(
                    rlog_mc, lw.router_bias, tids_sh_mc, tw_sh_mc,
                    mc.m_val, 256, routing_scale, comm_st);
                stoc(pt_wo_sp);

                stic();
                ergo_rdma_big_allgather_piggyback_bank(
                    e->rdma,
                    norm_fp8_mc, e->d_x_fp8 + (size_t)mc.lo * 8192, ag_b0,
                    norm_sc_mc, e->d_x_scale + mc.lo, ag_b1,
                    tids_sh_mc, e->d_topk_ids + (size_t)mc.lo * 8, ag_b2,
                    c, comm_st);
                stoc(pt_wo_ag);
            }
        }
        if (comm_st != st) cudaEventRecord(e->mc_sync.ev_wo_done[c], comm_st);
    };

    auto run_l0_ffn = [&](int c) {
        const ErgoLayerWeights &lw = e->weights->layers[0];
        const float *next_norm_w = e->weights->layers[1].attn_norm;
        const ErgoMicrochunkSlice &mc = plan.mc[c];
        if (comm_st != st) cudaStreamWaitEvent(st, e->mc_sync.ev_wo_done[c], 0);
        __nv_fp8_e4m3 *x_fp8_mc = e->d_x_fp8 + (size_t)mc.lo * 8192;
        float *x_sc_mc          = e->d_x_scale + mc.lo;
        __nv_bfloat16 *l0_mc    = e->d_l0_up + (size_t)mc.lo * 8192;
        __nv_bfloat16 *wo_mc    = e->d_wo_local + (size_t)mc.lo * 8192;

        const int is_v2 = e->weights->is_exl3_v2;
        const int v2_dyn_dense = (is_v2 && !e->v2_pf_fp8_cached) ? 1 : 0;
        const __nv_fp8_e4m3 *l0_up_fp8_use = v2_dyn_dense ? e->d_v2_l0_fp8 : lw.l0_up_fp8;
        const float *l0_up_sc_use          = v2_dyn_dense ? e->d_v2_l0_sc  : lw.l0_up_scale;
        if (v2_dyn_dense) {
            ergo_exl3_5bit_to_fp8_rowwise(
                lw.l0_up_v2.trellis, lw.l0_up_v2.suh, lw.l0_up_v2.svh, 1.0f,
                e->d_v2_l0_fp8, e->d_v2_l0_sc, 8192, 8192, st);
        }
        if (e->use_fused_dense && mc.rows >= 64) {
            /* Disjoint out_scale (d_sh_scale) because L0 has no shared expert! */
            float *l0_sc_mc = e->d_sh_scale + mc.lo;
            ergo_dense_fp8::ergo_dense_fp8_shared_up_relu2_fp8(
                x_fp8_mc, x_sc_mc, l0_up_fp8_use, l0_up_sc_use,
                l0_mc, x_fp8_mc, l0_sc_mc, mc.rows, 8192, 8192, st);
            if (v2_dyn_dense) {
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.l0_down_v2.trellis, lw.l0_down_v2.suh, lw.l0_down_v2.svh, 1.0f,
                    e->d_v2_l0_fp8, e->d_v2_l0_sc, 8192, 8192, st);
            }
            ergo_dense_fp8::ergo_dense_fp8_bf16(
                x_fp8_mc, l0_sc_mc, v2_dyn_dense ? e->d_v2_l0_fp8 : lw.l0_down_fp8, v2_dyn_dense ? e->d_v2_l0_sc : lw.l0_down_scale,
                wo_mc, mc.rows, 8192, 8192, st);
        } else {
            e->lt_cache.matmul_prequant(
                x_fp8_mc, x_sc_mc, 1, l0_up_fp8_use, l0_up_sc_use, l0_mc,
                mc.rows, 8192, 8192, (uint8_t)use_raw_l0up, st);
            ergo_fused_scaled_relu2_quant_fp8(
                l0_mc,
                use_raw_l0up ? x_sc_mc : NULL,
                use_raw_l0up ? l0_up_sc_use : NULL,
                x_fp8_mc, x_sc_mc, mc.rows, 8192, st);
            if (v2_dyn_dense) {
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.l0_down_v2.trellis, lw.l0_down_v2.suh, lw.l0_down_v2.svh, 1.0f,
                    e->d_v2_l0_fp8, e->d_v2_l0_sc, 8192, 8192, st);
            }
            e->lt_cache.matmul_prequant(
                x_fp8_mc, x_sc_mc, 1, v2_dyn_dense ? e->d_v2_l0_fp8 : lw.l0_down_fp8, v2_dyn_dense ? e->d_v2_l0_sc : lw.l0_down_scale, wo_mc,
                mc.rows, 8192, 8192, 0, st);
        }

        if (comm_st != st) {
            cudaEventRecord(e->mc_sync.ev_moe_ready[c], st);
            cudaStreamWaitEvent(comm_st, e->mc_sync.ev_moe_ready[c], 0);
        }
        ergo_rdma_big_rs_bf16_bank(
            e->rdma, wo_mc, e->d_wo_red + (size_t)mc.res_off * 8192, (size_t)mc.m_rs * 8192, c, comm_st);
        const size_t l0_b0 = (size_t)mc.m_loc * 8192;
        const size_t l0_b1 = (size_t)mc.m_loc * sizeof(float);
        const size_t l0_off1 = ergo_rdma_big_piggyback_align16(l0_b0);
        uint8_t *l0_ag_tx = (uint8_t *)ergo_rdma_big_ag_tx_bank_ptr(e->rdma, c);
        if (e->use_pf_zc_ag && l0_ag_tx && (l0_off1 + l0_b1) <= ERGO_RDMA_BIG_AG_TX_BANK_STRIDE) {
            ergo_sp_residual_norm_fp32_vec8(
                e->d_residual + (size_t)mc.res_off * 8192,
                e->d_wo_red + (size_t)mc.res_off * 8192,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w, NULL,
                (__nv_fp8_e4m3 *)l0_ag_tx,
                (float *)(l0_ag_tx + l0_off1),
                NULL, mc.m_val, eps, comm_st,
                e->d_x_fp8 + (size_t)mc.tok_off * 8192,
                e->d_x_scale + mc.tok_off);
            ergo_rdma_big_allgather_piggyback_zerocopy_bank(
                e->rdma,
                x_fp8_mc, l0_b0,
                x_sc_mc, l0_b1,
                NULL, 0, c, 1, comm_st);
        } else {
            ergo_sp_residual_norm_fp32_vec8(
                e->d_residual + (size_t)mc.res_off * 8192,
                e->d_wo_red + (size_t)mc.res_off * 8192,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w, NULL,
                e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192,
                e->d_norm_sh_scale + mc.res_off,
                NULL, mc.m_val, eps, comm_st);
            ergo_rdma_big_allgather_piggyback_bank(
                e->rdma,
                e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192, x_fp8_mc, l0_b0,
                e->d_norm_sh_scale + mc.res_off, x_sc_mc, l0_b1,
                NULL, NULL, 0, c, comm_st);
        }
        if (comm_st != st) cudaEventRecord(e->mc_sync.ev_moe_done[c], comm_st);
    };

    auto run_moe = [&](int L, int c) {
        const ErgoLayerWeights &lw = e->weights->layers[L];
        const float *next_norm_w = (L + 1 < ERGO_NUM_LAYERS) ? e->weights->layers[L + 1].attn_norm
                                                             : e->weights->final_norm;
        int tap = -1;
        if      (L == 1)  tap = 0;
        else if (L == 16) tap = 1;
        else if (L == 31) tap = 2;
        else if (L == 46) tap = 3;
        else if (L == 61) tap = 4;
        const int do_tap = (e->d_aux_5x8192 && need_dspark_taps && tap >= 0) ? 1 : 0;
        const int use_fp8_tap_ag = (do_tap && !need_full_hidden && e->prefill_nvfp4 && e->d_tap_sh_scale && e->d_tap_full_scale) ? 1 : 0;

        const ErgoMicrochunkSlice &mc = plan.mc[c];
        if (comm_st != st) cudaStreamWaitEvent(st, e->mc_sync.ev_wo_done[c], 0);

        __nv_bfloat16 *norm_in_mc       = e->d_norm_in + (size_t)mc.lo * 8192;
        __nv_fp8_e4m3 *x_fp8_mc         = e->d_x_fp8 + (size_t)mc.lo * 8192;
        float *x_sc_mc                  = e->d_x_scale + mc.lo;
        __nv_bfloat16 *sh_up_mc         = e->d_sh_up + (size_t)mc.lo * 2048;
        __nv_fp8_e4m3 *sh_fp8_mc        = e->d_sh_fp8 + (size_t)mc.lo * 2048;
        float *sh_sc_mc                 = e->d_sh_scale + mc.lo;
        __nv_bfloat16 *sh_dn_mc         = e->d_sh_dn + (size_t)mc.lo * 8192;

        const int is_v2 = e->weights->is_exl3_v2;
        const int is_hstripe = is_hstripe_pf;
        const int v2_dyn_dense = (is_v2 && !e->v2_pf_fp8_cached) ? 1 : 0;
        const int gp_up_bits = is_v2 ? 5 : 2;
        const int gp_dn_bits = is_v2 ? 5 : 3;
        const int gp_flags_eff = is_v2 ? (e->gp_flags & ~1) : e->gp_flags;
        const __nv_fp8_e4m3 *sh_up_fp8_use = v2_dyn_dense ? e->d_v2_sh_up_fp8 : lw.shared_up_fp8;
        const float *sh_up_sc_use          = v2_dyn_dense ? e->d_v2_sh_up_sc  : lw.shared_up_scale;
        const __nv_fp8_e4m3 *sh_dn_fp8_use = v2_dyn_dense ? e->d_v2_sh_dn_fp8 : lw.shared_down_fp8;
        const float *sh_dn_sc_use          = v2_dyn_dense ? e->d_v2_sh_dn_sc  : lw.shared_down_scale;

        const int need_fp8_next  = (L + 1 < ERGO_NUM_LAYERS) ? 1 : 0;
        const int need_bf16_next = (L + 1 == ERGO_NUM_LAYERS && (need_full_hidden || (compute_last_lm && c == plan.n_chunks - 1))) ? 1 : 0;
        __nv_bfloat16 *tap_sh_mc = (do_tap && !use_fp8_tap_ag) ? (e->d_tap_sh + (size_t)mc.res_off * 8192) : NULL;
        __nv_fp8_e4m3 *tap_sh_fp8_mc = use_fp8_tap_ag ? (reinterpret_cast<__nv_fp8_e4m3 *>(e->d_tap_sh) + (size_t)mc.res_off * 8192) : NULL;
        float *tap_sh_sc_mc = use_fp8_tap_ag ? (e->d_tap_sh_scale + mc.res_off) : NULL;

        const size_t moe_b0 = (size_t)mc.m_loc * 8192;
        const size_t moe_b1 = (size_t)mc.m_loc * sizeof(float);
        const size_t moe_b2 = (size_t)mc.m_loc * 8 * sizeof(int32_t);
        const size_t moe_off1 = ergo_rdma_big_piggyback_align16(moe_b0);
        const size_t moe_off2 = moe_off1 + ergo_rdma_big_piggyback_align16(moe_b1);
        uint8_t *moe_ag_tx = (uint8_t *)ergo_rdma_big_ag_tx_bank_ptr(e->rdma, c);
        const int zc_ag = (e->use_pf_zc_ag && moe_ag_tx && (moe_off2 + moe_b2) <= ERGO_RDMA_BIG_AG_TX_BANK_STRIDE) ? 1 : 0;
        const int32_t *moe_tids_sh = zc_ag ? (e->d_topk_ids + (size_t)mc.tok_off * 8)
                                           : (e->d_topk_ids_sh + (size_t)mc.res_off * 8);
        __nv_fp8_e4m3 *moe_fp8_dst1 = need_fp8_next ? (zc_ag ? (__nv_fp8_e4m3 *)moe_ag_tx : (e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192)) : NULL;
        float         *moe_sc_dst1  = need_fp8_next ? (zc_ag ? (float *)(moe_ag_tx + moe_off1) : (e->d_norm_sh_scale + mc.res_off)) : NULL;
        __nv_fp8_e4m3 *moe_fp8_dst2 = (need_fp8_next && zc_ag) ? (e->d_x_fp8 + (size_t)mc.tok_off * 8192) : NULL;
        float         *moe_sc_dst2  = (need_fp8_next && zc_ag) ? (e->d_x_scale + mc.tok_off) : NULL;

        if (is_hstripe) {
            /* Wave 10 Stage 2: Hidden-Striped (hstripe) TP4 Prefill (zero NVFP4 pack/unpack, K=4096 N=2048 DOWN!) */
            const int use_sh_ovl = (e->shared_overlap && !do_stage_prof) ? 1 : 0;
            cudaStream_t sh = use_sh_ovl ? e->shared_stream : st;
            const int64_t xd_bytes = e->fn_hs_pf_xd_bytes(mc.rows, 8, 1024);

            /* 1. Shared UP [N=2048, K=8192] || Routed UP [K=8192 -> N=1024] into tx_bank[c] (disjoint from d_hs_*!) */
            if (use_sh_ovl) {
                cudaEventRecord(e->ev_moe_ready, st);
                cudaStreamWaitEvent(sh, e->ev_moe_ready, 0);
            }
            stic();
            if (v2_dyn_dense && c == 0) {
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                    e->d_v2_sh_up_fp8, e->d_v2_sh_up_sc, 2048, 8192, sh);
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                    e->d_v2_sh_dn_fp8, e->d_v2_sh_dn_sc, 2048, 8192, sh);
            }
            if (e->use_fused_dense && mc.rows >= 64) {
                ergo_dense_fp8::ergo_dense_fp8_shared_up_relu2_fp8(
                    x_fp8_mc, x_sc_mc, sh_up_fp8_use, sh_up_sc_use,
                    sh_up_mc, sh_fp8_mc, sh_sc_mc, mc.rows, 2048, 8192, sh);
            } else {
                e->lt_cache.matmul_prequant(
                    x_fp8_mc, x_sc_mc, 1, sh_up_fp8_use, sh_up_sc_use, sh_up_mc,
                    mc.rows, 2048, 8192, (uint8_t)use_raw_shup, sh);
                ergo_fused_scaled_relu2_quant_fp8(
                    sh_up_mc,
                    use_raw_shup ? x_sc_mc : NULL,
                    use_raw_shup ? sh_up_sc_use : NULL,
                    sh_fp8_mc, sh_sc_mc, mc.rows, 2048, sh);
            }
            if (use_sh_ovl) cudaEventRecord(e->ev_sh_pf_done[c], sh);
            stoc(pt_sh);

            stic();
            const char *gerr = e->fn_hs_pf_up(
                NULL, reinterpret_cast<const uint8_t *>(x_fp8_mc), x_sc_mc,
                e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024,
                lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, 5, lw.d_down_suh,
                e->d_gp_ws, e->gp_ws_bytes, tx_bank[c], e->gp_flags, 128, st);
            if (gerr && e->cfg.rank == 0) {
                fprintf(stderr, "[ergo-fast] hstripe_up L=%d c=%d err: %s\n", L, c, gerr);
                fflush(stderr);
            }
            stoc(pt_gp);

            /* 2. Big-AG #1 piggyback on comm_st (tx_bank[c] xd_fp8 zero-copy + sh_fp8_mc + sh_sc_mc <= 56 MiB!)
             *    Also zeroes d_hs_sum_sq strictly after prev_mc finished on comm_st, then records ev_hs_ag1_done[c]. */
            if (comm_st != st) {
                cudaEventRecord(e->mc_sync.ev_moe_ready[c], st);
                cudaStreamWaitEvent(comm_st, e->mc_sync.ev_moe_ready[c], 0);
            }
            if (use_sh_ovl) cudaStreamWaitEvent(comm_st, e->ev_sh_pf_done[c], 0);
            stic();
            ergo_rdma_big_allgather_piggyback_bank(
                e->rdma,
                tx_bank[c], e->d_hs_xd_gathered, (size_t)xd_bytes,
                sh_fp8_mc,  e->d_hs_xs_fp8_4,    (size_t)mc.rows * 2048,
                sh_sc_mc,   e->d_hs_xs_sc_4,     (size_t)mc.rows * sizeof(float),
                c, comm_st);
            cudaMemsetAsync(e->d_hs_sum_sq, 0, (size_t)mc.rows * 9 * sizeof(float), comm_st);
            stoc(pt_r9_rs);
            cudaEventRecord(e->ev_hs_ag1_done[c], comm_st);

            /* 3. Shared DOWN [N=2048, K=8192] + sum_sq[0] || Routed DOWN [K=4096 -> N=2048] + sum_sq[1..8] */
            cudaStreamWaitEvent(st, e->ev_hs_ag1_done[c], 0);
            if (use_sh_ovl) cudaStreamWaitEvent(sh, e->ev_hs_ag1_done[c], 0);
            stic();
            k_hs_repack_xs4_fp8<<<mc.rows, 256, 0, sh>>>(
                e->d_hs_xs_fp8_4, e->d_hs_xs_sc_4, e->d_hs_xs_fp8, e->d_hs_xs_sc, mc.rows);
            if (e->use_fused_dense && mc.rows >= 64) {
                ergo_dense_fp8::ergo_dense_fp8_bf16(
                    e->d_hs_xs_fp8, e->d_hs_xs_sc, sh_dn_fp8_use, sh_dn_sc_use,
                    e->d_hs_sh_dn_r, mc.rows, 2048, 8192, sh);
            } else {
                e->lt_cache.matmul_prequant(
                    e->d_hs_xs_fp8, e->d_hs_xs_sc, 1, sh_dn_fp8_use, sh_dn_sc_use,
                    e->d_hs_sh_dn_r, mc.rows, 2048, 8192, 0, sh);
            }
            ergo_hstripe_shared_sumsq(e->d_hs_sh_dn_r, e->d_hs_sum_sq, mc.rows, sh);
            if (use_sh_ovl) cudaEventRecord(e->ev_sh_pf_done[c], sh);
            stoc(pt_sh);

            stic();
            gerr = e->fn_hs_pf_down(
                e->d_hs_xd_gathered, xd_bytes, mc.rows, 8, 256, 4096, 2048, 0 /* slot_offset */,
                lw.d_down_trellis, lw.d_down_svh, 5, lw.d_inv_scale_sq,
                e->d_gp_ws, e->gp_ws_bytes, e->d_hs_y_r, e->d_hs_sum_sq, 0 /* zero_sum_sq */,
                e->gp_flags, 128, st);
            if (gerr && e->cfg.rank == 0) {
                fprintf(stderr, "[ergo-fast] hstripe_down L=%d c=%d err: %s\n", L, c, gerr);
                fflush(stderr);
            }
            stoc(pt_gp);

            /* 4. Big-AG #2 (sum_sq + topk_w ~231 KiB) -> combine_2048 into tx_bank[c] -> Big-A2A #3 + ResNorm! */
            if (comm_st != st) {
                cudaEventRecord(e->mc_sync.ev_moe_ready[c], st);
                cudaStreamWaitEvent(comm_st, e->mc_sync.ev_moe_ready[c], 0);
            }
            if (use_sh_ovl) cudaStreamWaitEvent(comm_st, e->ev_sh_pf_done[c], 0);

            stic();
            ergo_rdma_big_allgather_piggyback_bank(
                e->rdma,
                e->d_hs_sum_sq, e->d_hs_sum_sq_4rank, (size_t)mc.rows * 9 * sizeof(float),
                e->d_topk_w + (size_t)mc.tok_off * 8, e->d_hs_topk_w_all, (size_t)mc.m_loc * 8 * sizeof(float),
                NULL, NULL, 0, c, comm_st);
            stoc(pt_r9_rs);

            stic();
            ergo_hstripe_prefill_combine_2048(
                e->d_hs_y_r, 0 /* y_slot_offset */, e->d_hs_sh_dn_r, e->d_hs_sum_sq_4rank,
                lw.shared_out_norm, lw.expert_out_norm, 2048 /* norm_stride */, e->cfg.rank,
                e->d_topk_ids + (size_t)mc.lo * 8, e->d_hs_topk_w_all,
                reinterpret_cast<__nv_bfloat16 *>(tx_bank[c]), mc.rows, eps, comm_st);
            stoc(pt_comb);

            const size_t a2a_shard_bytes = (size_t)mc.m_loc * 2048 * 2;
            const uint32_t *a2a_d_slot = NULL;
            const uint8_t *a2a_big_dev = NULL;
            stic();
            ergo_rdma_big_rs_begin(e->rdma, NULL, a2a_shard_bytes, c, comm_st);
            ergo_rdma_big_wait_only_ptrs(e->rdma, &a2a_d_slot, &a2a_big_dev, comm_st);
            stoc(pt_r9_rs);

            stic();
            ergo_hs_prefill_a2a_gather_resnorm_uma(
                a2a_d_slot, a2a_big_dev, e->cfg.rank, c, a2a_shard_bytes,
                e->d_residual + (size_t)mc.res_off * 8192,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w,
                need_bf16_next ? (e->d_norm_sh + (size_t)mc.res_off * 8192) : NULL,
                moe_fp8_dst1, moe_sc_dst1,
                tap_sh_mc, tap_sh_fp8_mc, tap_sh_sc_mc,
                mc.m_val, eps, comm_st,
                moe_fp8_dst2, moe_sc_dst2);
            stoc(pt_comb);
        } else {
        if (e->shared_overlap && !do_stage_prof) {
            cudaStream_t sh = e->shared_stream;
            cudaEventRecord(e->ev_moe_ready, st);
            cudaStreamWaitEvent(sh, e->ev_moe_ready, 0);

            if (v2_dyn_dense && c == 0) {
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                    e->d_v2_sh_up_fp8, e->d_v2_sh_up_sc, 2048, 8192, sh);
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                    e->d_v2_sh_dn_fp8, e->d_v2_sh_dn_sc, 8192, 2048, sh);
            }
            if (e->use_fused_dense && mc.rows >= 64) {
                ergo_dense_fp8::ergo_dense_fp8_shared_up_relu2_fp8(
                    x_fp8_mc, x_sc_mc, sh_up_fp8_use, sh_up_sc_use,
                    sh_up_mc, sh_fp8_mc, sh_sc_mc, mc.rows, 2048, 8192, sh);
            } else {
                e->lt_cache.matmul_prequant(
                    x_fp8_mc, x_sc_mc, 1, sh_up_fp8_use, sh_up_sc_use, sh_up_mc,
                    mc.rows, 2048, 8192, (uint8_t)use_raw_shup, sh);
                ergo_fused_scaled_relu2_quant_fp8(
                    sh_up_mc,
                    use_raw_shup ? x_sc_mc : NULL,
                    use_raw_shup ? sh_up_sc_use : NULL,
                    sh_fp8_mc, sh_sc_mc, mc.rows, 2048, sh);
            }
            if (e->use_fused_dense && mc.rows >= 64) {
                if (e->prefill_nvfp4) {
                    ergo_dense_fp8::ergo_dense_fp8_shdn_nvfp4_slot0(
                        sh_fp8_mc, sh_sc_mc, sh_dn_fp8_use, sh_dn_sc_use,
                        tx_bank[c], mc.rows, 8192, 2048, 9, ol_host.n, ol_host.ch, sh);
                } else {
                    ergo_dense_fp8::ergo_dense_fp8_shdn_fp8b128_slot0(
                        sh_fp8_mc, sh_sc_mc, sh_dn_fp8_use, sh_dn_sc_use,
                        tx_bank[c], mc.rows, 8192, 2048, 9, sh);
                }
            } else {
                e->lt_cache.matmul_prequant(
                    sh_fp8_mc, sh_sc_mc, 1, sh_dn_fp8_use, sh_dn_sc_use, sh_dn_mc,
                    mc.rows, 8192, 2048, (uint8_t)use_raw_shdn, sh);
                if (e->prefill_nvfp4) {
                    ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0(
                        sh_dn_mc,
                        use_raw_shdn ? sh_sc_mc : NULL,
                        use_raw_shdn ? sh_dn_sc_use : NULL,
                        tx_bank[c], mc.rows, 9, ol_host, sh);
                } else {
                    ergo_pack_scaled_bf16_to_fp8b128_slot0(
                        sh_dn_mc,
                        use_raw_shdn ? sh_sc_mc : NULL,
                        use_raw_shdn ? sh_dn_sc_use : NULL,
                        tx_bank[c], mc.rows, sh);
                }
            }
            cudaEventRecord(e->ev_sh_pf_done[c], sh);

            const char *gerr = NULL;
            if (e->use_fused_wht && lw.up_suh0 && e->d_rot_scales) {
                uint8_t *rot_fp8_mc = reinterpret_cast<uint8_t *>(norm_in_mc);
                float *rot_sc_mc = e->d_rot_scales + mc.lo;
                ergo_fused_fp8_to_rot_fp8_wht(
                    x_fp8_mc, x_sc_mc, lw.up_suh0, rot_fp8_mc, rot_sc_mc, mc.rows, 8192, st);
                gerr = e->fn_gp_v4(
                    NULL, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, rot_fp8_mc, rot_sc_mc,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 13 /* STAGE_ALL_NO_ROT */, st);
            } else if (is_v2) {
                gerr = e->fn_gp_v4(
                    NULL, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, reinterpret_cast<const uint8_t *>(x_fp8_mc), x_sc_mc,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 15 /* STAGE_ALL */, st);
            } else {
                ergo_dequant_fp8_pertoken_to_bf16(x_fp8_mc, x_sc_mc, norm_in_mc, mc.rows, 8192, st);
                gerr = e->fn_gp_v4(
                    norm_in_mc, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, NULL, NULL,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 15 /* STAGE_ALL */, st);
            }
            if (gerr && e->cfg.rank == 0) {
                fprintf(stderr, "[ergo-fast] grouped_prefill_v4 L=%d c=%d err: %s\n", L, c, gerr);
                fflush(stderr);
            }

            if (comm_st != st) {
                cudaEventRecord(e->mc_sync.ev_moe_ready[c], st);
                cudaStreamWaitEvent(comm_st, e->mc_sync.ev_moe_ready[c], 0);
                cudaStreamWaitEvent(comm_st, e->ev_sh_pf_done[c], 0);
            } else {
                cudaStreamWaitEvent(st, e->ev_sh_pf_done[c], 0);
            }
        } else {
            stic();
            if (v2_dyn_dense && c == 0) {
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f,
                    e->d_v2_sh_up_fp8, e->d_v2_sh_up_sc, 2048, 8192, st);
                ergo_exl3_5bit_to_fp8_rowwise(
                    lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f,
                    e->d_v2_sh_dn_fp8, e->d_v2_sh_dn_sc, 8192, 2048, st);
            }
            if (e->use_fused_dense && mc.rows >= 64) {
                ergo_dense_fp8::ergo_dense_fp8_shared_up_relu2_fp8(
                    x_fp8_mc, x_sc_mc, sh_up_fp8_use, sh_up_sc_use,
                    sh_up_mc, sh_fp8_mc, sh_sc_mc, mc.rows, 2048, 8192, st);
            } else {
                e->lt_cache.matmul_prequant(
                    x_fp8_mc, x_sc_mc, 1, sh_up_fp8_use, sh_up_sc_use, sh_up_mc,
                    mc.rows, 2048, 8192, (uint8_t)use_raw_shup, st);
                ergo_fused_scaled_relu2_quant_fp8(
                    sh_up_mc,
                    use_raw_shup ? x_sc_mc : NULL,
                    use_raw_shup ? sh_up_sc_use : NULL,
                    sh_fp8_mc, sh_sc_mc, mc.rows, 2048, st);
            }
            if (e->use_fused_dense && mc.rows >= 64) {
                if (!is_v2 && (!e->use_fused_wht || !lw.up_suh0 || !e->d_rot_scales)) {
                    ergo_dequant_fp8_pertoken_to_bf16(x_fp8_mc, x_sc_mc, norm_in_mc, mc.rows, 8192, st);
                }
                if (e->prefill_nvfp4) {
                    ergo_dense_fp8::ergo_dense_fp8_shdn_nvfp4_slot0(
                        sh_fp8_mc, sh_sc_mc, sh_dn_fp8_use, sh_dn_sc_use,
                        tx_bank[c], mc.rows, 8192, 2048, 9, ol_host.n, ol_host.ch, st);
                } else {
                    ergo_dense_fp8::ergo_dense_fp8_shdn_fp8b128_slot0(
                        sh_fp8_mc, sh_sc_mc, sh_dn_fp8_use, sh_dn_sc_use,
                        tx_bank[c], mc.rows, 8192, 2048, 9, st);
                }
            } else {
                e->lt_cache.matmul_prequant(
                    sh_fp8_mc, sh_sc_mc, 1, sh_dn_fp8_use, sh_dn_sc_use, sh_dn_mc,
                    mc.rows, 8192, 2048, (uint8_t)use_raw_shdn, st);
                if (!is_v2 && (!e->use_fused_wht || !lw.up_suh0 || !e->d_rot_scales)) {
                    ergo_dequant_fp8_pertoken_to_bf16(x_fp8_mc, x_sc_mc, norm_in_mc, mc.rows, 8192, st);
                }
                if (e->prefill_nvfp4) {
                    ergo_pack_scaled_bf16_to_nvfp4b16e8_slot0(
                        sh_dn_mc,
                        use_raw_shdn ? sh_sc_mc : NULL,
                        use_raw_shdn ? sh_dn_sc_use : NULL,
                        tx_bank[c], mc.rows, 9, ol_host, st);
                } else {
                    ergo_pack_scaled_bf16_to_fp8b128_slot0(
                        sh_dn_mc,
                        use_raw_shdn ? sh_sc_mc : NULL,
                        use_raw_shdn ? sh_dn_sc_use : NULL,
                        tx_bank[c], mc.rows, st);
                }
            }
            stoc(pt_sh);

            stic();
            const char *gerr = NULL;
            if (e->use_fused_wht && lw.up_suh0 && e->d_rot_scales) {
                uint8_t *rot_fp8_mc = reinterpret_cast<uint8_t *>(norm_in_mc);
                float *rot_sc_mc = e->d_rot_scales + mc.lo;
                ergo_fused_fp8_to_rot_fp8_wht(
                    x_fp8_mc, x_sc_mc, lw.up_suh0, rot_fp8_mc, rot_sc_mc, mc.rows, 8192, st);
                gerr = e->fn_gp_v4(
                    NULL, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, rot_fp8_mc, rot_sc_mc,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 13 /* STAGE_ALL_NO_ROT */, st);
            } else if (is_v2) {
                gerr = e->fn_gp_v4(
                    NULL, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, reinterpret_cast<const uint8_t *>(x_fp8_mc), x_sc_mc,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 15 /* STAGE_ALL */, st);
            } else {
                gerr = e->fn_gp_v4(
                    norm_in_mc, e->d_topk_ids + (size_t)mc.lo * 8, mc.rows, 8, 256, 8192, 1024, 9,
                    lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, gp_up_bits,
                    lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, gp_dn_bits,
                    lw.d_inv_scale_sq, NULL, NULL,
                    e->d_gp_ws, e->gp_ws_bytes,
                    tx_bank[c], e->prefill_nvfp4 ? 4 /* NVFP4B16E8 */ : 0 /* FP8B128 */,
                    e->prefill_nvfp4 ? e->d_outlier_ch : NULL, e->prefill_nvfp4 ? 1 : 0,
                    gp_flags_eff, 128 /* max_rows */, 15 /* STAGE_ALL */, st);
            }
            if (gerr && e->cfg.rank == 0) {
                fprintf(stderr, "[ergo-fast] grouped_prefill_v4 L=%d c=%d err: %s\n", L, c, gerr);
                fflush(stderr);
            }
            stoc(pt_gp);

            if (comm_st != st) {
                cudaEventRecord(e->mc_sync.ev_moe_ready[c], st);
                cudaStreamWaitEvent(comm_st, e->mc_sync.ev_moe_ready[c], 0);
            }
        }

        if (e->prefill_nvfp4) {
            size_t r9_shard_bytes = (size_t)mc.m_loc * 9 * ergo_rdma_nvfp4b16e8_row_bytes(1);
            const uint32_t *r9_d_slot = NULL;
            const uint8_t *r9_big_dev = NULL;
            stic();
            ergo_rdma_big_rs_begin(e->rdma, NULL, r9_shard_bytes, c, comm_st);
            ergo_rdma_big_wait_only_ptrs(e->rdma, &r9_d_slot, &r9_big_dev, comm_st);
            stoc(pt_r9_rs);

            stic();
            ergo_sp_routes9_nvfp4_combine_residual_norm_uma_ext(
                r9_d_slot, r9_big_dev, e->cfg.rank, c, r9_shard_bytes, ol_host,
                lw.shared_out_norm, lw.expert_out_norm,
                moe_tids_sh,
                e->d_topk_w + (size_t)mc.tok_off * 8,
                e->d_residual + (size_t)mc.res_off * 8192,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w,
                need_bf16_next ? (e->d_norm_sh + (size_t)mc.res_off * 8192) : NULL,
                moe_fp8_dst1, moe_sc_dst1,
                tap_sh_mc, tap_sh_fp8_mc, tap_sh_sc_mc, NULL, -1,
                mc.m_val, eps, comm_st,
                moe_fp8_dst2, moe_sc_dst2);
            stoc(pt_comb);
        } else {
            __nv_bfloat16 *r9_r_mc = e->d_routes9_r + (size_t)mc.res_off * 9 * 8192;
            stic();
            ergo_rdma_big_rs_fp8b128_zerocopy_bank(
                e->rdma, r9_r_mc, (size_t)mc.m_rs * 9, c, comm_st);
            stoc(pt_r9_rs);

            stic();
            ergo_sp_routes9_combine_residual_norm_bf16(
                r9_r_mc, lw.shared_out_norm, lw.expert_out_norm,
                moe_tids_sh,
                e->d_topk_w + (size_t)mc.tok_off * 8,
                e->d_residual + (size_t)mc.res_off * 8192,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w,
                need_bf16_next ? (e->d_norm_sh + (size_t)mc.res_off * 8192) : NULL,
                moe_fp8_dst1, moe_sc_dst1,
                tap_sh_mc, mc.m_val, eps, comm_st,
                moe_fp8_dst2, moe_sc_dst2);
            stoc(pt_comb);
        }
        } /* end if (is_hstripe) else */

        stic();
        if (need_fp8_next) {
            if (zc_ag) {
                ergo_rdma_big_allgather_piggyback_zerocopy_bank(
                    e->rdma,
                    x_fp8_mc, moe_b0,
                    x_sc_mc, moe_b1,
                    NULL, 0, c, 1, comm_st);
            } else {
                ergo_rdma_big_allgather_piggyback_bank(
                    e->rdma,
                    e->d_norm_sh_fp8 + (size_t)mc.res_off * 8192, x_fp8_mc, moe_b0,
                    e->d_norm_sh_scale + mc.res_off, x_sc_mc, moe_b1,
                    NULL, NULL, 0, c, comm_st);
            }
        } else if (need_bf16_next) {
            ergo_rdma_big_allgather_bytes_bank(
                e->rdma, e->d_norm_sh + (size_t)mc.res_off * 8192,
                e->d_norm_in + (size_t)mc.lo * 8192, (size_t)mc.m_loc * 8192 * 2, c, comm_st);
        }

        if (do_tap) {
            if (use_fp8_tap_ag) {
                /* Wave 5A-3: 2x smaller FP8 piggyback tap AG (10.7 MiB vs 21.4 MiB BF16!) */
                __nv_fp8_e4m3 *tap_full_fp8 = reinterpret_cast<__nv_fp8_e4m3 *>(e->d_moe_out) + (size_t)mc.lo * 8192;
                float *tap_full_sc = e->d_tap_full_scale + mc.lo;
                ergo_rdma_big_allgather_piggyback_bank(
                    e->rdma,
                    tap_sh_fp8_mc, tap_full_fp8, (size_t)mc.m_loc * 8192,
                    tap_sh_sc_mc,  tap_full_sc,  (size_t)mc.m_loc * sizeof(float),
                    NULL, NULL, 0, c, comm_st);
                ergo_scatter_tap_fp8_to_bf16(
                    tap_full_fp8, tap_full_sc, e->d_aux_5x8192 + (size_t)mc.lo * 5 * 8192, tap, mc.rows, 8192, comm_st);
            } else {
                __nv_bfloat16 *tap_full_mc = e->d_moe_out + (size_t)mc.lo * 8192;
                ergo_rdma_big_allgather_bytes_bank(
                    e->rdma, tap_sh_mc, tap_full_mc, (size_t)mc.m_loc * 8192 * 2, c, comm_st);
                ergo_scatter_tap_bf16(
                    tap_full_mc, e->d_aux_5x8192 + (size_t)mc.lo * 5 * 8192, tap, mc.rows, 8192, comm_st);
            }
        }
        stoc(pt_r9_ag);
        if (comm_st != st) cudaEventRecord(e->mc_sync.ev_moe_done[c], comm_st);
    };

    /* Wave 5A-3: Exact race-free 3-MC Cross-Layer Wavefront (0.0 ms exposed RDMA bubble, 100% causal KV!) */
    if (plan.n_chunks == 3 && comm_st != st) {
        run_attn(0, 0);
        run_attn(0, 1);
        run_attn(0, 2);
        run_l0_ffn(0);
        run_l0_ffn(1);
        run_attn(1, 0);
        run_l0_ffn(2);
        run_attn(1, 1);
        for (int L = 1; L < ERGO_NUM_LAYERS - 1; L++) {
            run_moe(L, 0);
            run_attn(L, 2);
            run_moe(L, 1);
            run_attn(L + 1, 0);
            run_moe(L, 2);
            run_attn(L + 1, 1);
        }
        const int Llast = ERGO_NUM_LAYERS - 1;
        run_moe(Llast, 0);
        run_attn(Llast, 2);
        run_moe(Llast, 1);
        run_moe(Llast, 2);
    } else {
        for (int L = 0; L < ERGO_NUM_LAYERS; L++) {
            for (int c = 0; c < plan.n_chunks; c++) run_attn(L, c);
            if (L == 0) {
                for (int c = 0; c < plan.n_chunks; c++) run_l0_ffn(c);
            } else {
                for (int c = 0; c < plan.n_chunks; c++) run_moe(L, c);
            }
        }
    }

    if (comm_st != st) {
        for (int c = 0; c < plan.n_chunks; c++) {
            cudaStreamWaitEvent(st, e->mc_sync.ev_moe_done[c], 0);
        }
    }

    if (do_prof) {
        cudaStreamSynchronize(st);
        if (e->cfg.rank == 0) {
            double tot = now_ms() - prof_t0;
            if (do_stage_prof) {
                double stot = pt_emb + pt_wqkv + pt_flash + pt_wo + pt_wo_rs + pt_wo_sp + pt_wo_ag + pt_sh + pt_gp + pt_r9_rs + pt_comb + pt_r9_ag;
                fprintf(stderr,
                    "[PF_STAGE M=%d] WALL=%.1fms SUM=%.1fms (%.0f tok/s) | emb=%.1f wqkv=%.1f flash=%.1f wo=%.1f wo_rs=%.1f wo_sp=%.1f wo_ag=%.1f sh=%.1f gp=%.1f r9_rs=%.1f comb=%.1f r9_ag=%.1f\n",
                    M, tot, stot, M * 1000.0 / tot, pt_emb, pt_wqkv, pt_flash, pt_wo, pt_wo_rs, pt_wo_sp, pt_wo_ag, pt_sh, pt_gp, pt_r9_rs, pt_comb, pt_r9_ag);
            } else {
                fprintf(stderr,
                    "[PF_PROFILE M=%d] TOTAL=%.1fms (%.0f tok/s) | chunks=%d fmt=%s outer_vec=%d\n",
                    M, tot, M * 1000.0 / tot, plan.n_chunks, e->prefill_nvfp4 ? "nvfp4" : "fp8", use_raw_wqkv ? 0 : 1);
            }
            fflush(stderr);
        }
        if (do_stage_prof) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
    }

    if (compute_last_lm) {
        const __nv_bfloat16 *lm_in = e->d_norm_in + (size_t)(M - 1) * 8192;
        if (e->weights->is_exl3_v2 && e->d_top4_loc && e->d_top4_all) {
            ergo_exl3_6bit_lm_head_fused_sm121(
                lm_in, e->weights->lm_head_v2.trellis, e->weights->lm_head_v2.suh, e->weights->lm_head_v2.svh, 1.0f,
                1, 65536, 8192, v_start, e->d_sample_cfg, NULL, NULL,
                e->d_top4_loc, e->d_argmax_loc, e->d_v2_scratch, st);
            ergo_rdma_allgather_bytes(e->rdma, e->d_top4_loc, e->d_top4_all, sizeof(TargetTop4Shard), st);
        } else if (e->use_fused_int8_lm && !e->use_cert_lm && e->d_top4_loc && e->d_top4_all) {
            ergo_int8_lm_head_fused_sm121(
                lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale,
                1, 65536, 8192, v_start, e->d_sample_cfg, NULL, NULL,
                e->d_top4_loc, e->d_argmax_loc, st);
            ergo_rdma_allgather_bytes(e->rdma, e->d_top4_loc, e->d_top4_all, sizeof(TargetTop4Shard), st);
        } else {
            if (e->fn_int8_gemv_fp32) {
                e->fn_int8_gemv_fp32(lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, NULL, e->d_logits, 1, 65536, 8192, st);
            } else {
                ergo_int8_lm_head_gemv(lm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, e->d_logits, 1, 65536, 8192, st);
            }
            k_local_argmax_batch<<<1, 256, 0, st>>>(e->d_logits, 65536, v_start, e->d_sample_cfg, NULL, e->d_argmax_loc);
            ergo_rdma_allgather_bytes(e->rdma, e->d_argmax_loc, e->d_argmax_all, sizeof(ArgmaxShard), st);
        }
    }
}

static cudaGraphExec_t capture_graph_for_m(ergo_engine_t *e, int M, int is_tree) {
    /* Warmup once eagerly before capture */
    int32_t dummy_pos[16] = {0}, dummy_tok[16] = {2}, dummy_depths[16] = {0};
    uint32_t dummy_mask[16] = {0};
    int32_t sl = M, bp = 0;
    for (int i = 0; i < M; i++) {
        dummy_pos[i] = i;
        dummy_tok[i] = 2;
        dummy_depths[i] = (i == 0) ? 0 : 1;
        dummy_mask[i] = (i == 0) ? 1u : (1u | (1u << i));
    }
    cudaMemcpyAsync(e->d_token_ids, dummy_tok, M * sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    cudaMemcpyAsync(e->d_positions, dummy_pos, M * sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    cudaMemcpyAsync(e->d_slots_local, dummy_pos, M * sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    cudaMemcpyAsync(e->d_slots_global, dummy_pos, M * sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    cudaMemcpyAsync(e->d_seq_len, &sl, sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    if (is_tree) {
        cudaMemcpyAsync(e->d_base_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
        cudaMemcpyAsync(e->d_tree_mask, dummy_mask, M * sizeof(uint32_t), cudaMemcpyHostToDevice, e->main_stream);
        cudaMemcpyAsync(e->d_tree_depths, dummy_depths, M * sizeof(int32_t), cudaMemcpyHostToDevice, e->main_stream);
    }
    emit_forward_64L(e, M, 1, is_tree, e->main_stream);
    cudaError_t we = cudaStreamSynchronize(e->main_stream);
    if (e->cfg.rank == 0) {
        fprintf(stderr, "[ergo-fast] warmup %sM=%d done (err=%s)\n", is_tree ? "tree-" : "", M, cudaGetErrorString(we));
        fflush(stderr);
    }

    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    cudaError_t ce = cudaStreamBeginCapture(e->main_stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
        if (e->cfg.rank == 0) fprintf(stderr, "[ergo-fast] BeginCapture %sM=%d err=%s\n", is_tree ? "tree-" : "", M, cudaGetErrorString(ce));
        return NULL;
    }
    emit_forward_64L(e, M, 1, is_tree, e->main_stream);
    ce = cudaStreamEndCapture(e->main_stream, &graph);
    if (ce != cudaSuccess || !graph) {
        if (e->cfg.rank == 0) fprintf(stderr, "[ergo-fast] EndCapture %sM=%d err=%s\n", is_tree ? "tree-" : "", M, cudaGetErrorString(ce));
        return NULL;
    }
    ce = cudaGraphInstantiate(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
    if (ce != cudaSuccess) {
        if (e->cfg.rank == 0) fprintf(stderr, "[ergo-fast] Instantiate %sM=%d err=%s\n", is_tree ? "tree-" : "", M, cudaGetErrorString(ce));
        cudaGraphDestroy(graph);
        return NULL;
    }
    cudaGraphDestroy(graph);
    if (e->cfg.rank == 0) {
        fprintf(stderr, "[ergo-fast] graph %sM=%d instantiated OK!\n", is_tree ? "tree-" : "", M);
        fflush(stderr);
    }
    return exec;
}

int ergo_init(const ergo_config_t *cfg, ergo_engine_t **out_engine, char *err_buf, size_t err_cap) {
    if (!cfg || !out_engine || cfg->abi_version != ERGO_FAST_ABI_VERSION) {
        snprintf(err_buf, err_cap, "ABI version mismatch (expected %u)", ERGO_FAST_ABI_VERSION);
        return -1;
    }

    ergo_engine_t *e = (ergo_engine_t *)calloc(1, sizeof(ergo_engine_t));
    if (!e) return -1;
    e->cfg = *cfg;
    e->prefill_2mc = (getenv("ERGO_PREFILL_2MC") && atoi(getenv("ERGO_PREFILL_2MC")) == 0) ? 0 : 1;
    e->prefill_3mc = (ERGO_BIG_TX_BANKS >= 3)
        ? ((getenv("ERGO_PREFILL_3MC") && atoi(getenv("ERGO_PREFILL_3MC")) == 0) ? 0 : 1)
        : 0;
    e->max_m = e->prefill_3mc ? 16384 : (e->prefill_2mc ? 10240 : 5120); /* 3 x 5456/5456/5472 Wavefront! */
    e->use_graphs = (cfg->flags & 1u) ? 1 : 0;
    e->use_rpc = (cfg->flags & 2u) ? 1 : 0;

    const char *lib_dir = getenv("ERGO_FAST_LIB_DIR");
    if (!lib_dir || !*lib_dir) lib_dir = "./lib";
    char p_moe[256], p_gemv[256], p_gp[256], p_gp5[256], p_gp6[256], p_gp7[256], p_flash[256];
    snprintf(p_moe, sizeof(p_moe), "%s/libdecode_moe_sm121.so", lib_dir);
    snprintf(p_gemv, sizeof(p_gemv), "%s/libfp8_gemv_sm121.so", lib_dir);
    snprintf(p_gp7, sizeof(p_gp7), "%s/libgrouped_prefill_fp8_v7.so", lib_dir);
    snprintf(p_gp6, sizeof(p_gp6), "%s/libgrouped_prefill_fp8_v6.so", lib_dir);
    snprintf(p_gp5, sizeof(p_gp5), "%s/libgrouped_prefill_fp8_v5.so", lib_dir);
    snprintf(p_gp, sizeof(p_gp), "%s/libgrouped_prefill_fp8_v4.so", lib_dir);
    snprintf(p_flash, sizeof(p_flash), "%s/libflash_prefill_fp8_sm121.so", lib_dir);

    e->lib_moe = dlopen(p_moe, RTLD_NOW);
    e->lib_gemv = dlopen(p_gemv, RTLD_NOW);
    e->use_gp_v7 = (getenv("ERGO_PREFILL_V7") && atoi(getenv("ERGO_PREFILL_V7")) == 1) ? 1 : 0;
    e->use_gp_v6 = (getenv("ERGO_PREFILL_V6") && atoi(getenv("ERGO_PREFILL_V6")) == 0) ? 0 : 1;
    e->use_gp_v5 = (getenv("ERGO_PREFILL_V5") && atoi(getenv("ERGO_PREFILL_V5")) == 0) ? 0 : 1;
    e->use_fused_wht = (getenv("ERGO_FUSED_WHT") && atoi(getenv("ERGO_FUSED_WHT")) == 0) ? 0 : 1;
    e->use_fused_dense = (getenv("ERGO_FUSED_DENSE") && atoi(getenv("ERGO_FUSED_DENSE")) == 0) ? 0 : 1;
    if (e->use_gp_v7) {
        e->lib_gp = dlopen(p_gp7, RTLD_NOW);
        if (!e->lib_gp) e->use_gp_v7 = 0;
    }
    if (!e->lib_gp && e->use_gp_v6) {
        e->lib_gp = dlopen(p_gp6, RTLD_NOW);
        if (!e->lib_gp) e->use_gp_v6 = 0;
    }
    if (!e->lib_gp && e->use_gp_v5) {
        e->lib_gp = dlopen(p_gp5, RTLD_NOW);
        if (!e->lib_gp) e->use_gp_v5 = 0;
    }
    if (!e->lib_gp) {
        e->lib_gp = dlopen(p_gp, RTLD_NOW);
    }
    e->lib_flash = dlopen(p_flash, RTLD_NOW);
    if (!e->lib_moe || !e->lib_gemv) {
        snprintf(err_buf, err_cap, "dlopen failed: %s", dlerror());
        free(e);
        return -1;
    }
    int use_shared_suh = (getenv("ERGO_MOE_SHARED_SUH") && atoi(getenv("ERGO_MOE_SHARED_SUH")) == 0) ? 0 : 1;
    e->fn_moe_v4 = use_shared_suh ? (fn_decode_moe_v4_t)dlsym(e->lib_moe, "spark_ergo_decode_moe_sm121_v4_shared_suh") : NULL;
    if (!e->fn_moe_v4) {
        e->fn_moe_v4 = (fn_decode_moe_v4_t)dlsym(e->lib_moe, "spark_ergo_decode_moe_sm121_v4");
    }
    e->fn_moe_work_words = (fn_moe_worklist_words_t)dlsym(e->lib_moe, "spark_ergo_decode_moe_sm121_worklist_words");
    e->fn_fp8_gemv = (fn_fp8_gemv_t)dlsym(e->lib_gemv, "spark_ergo_fp8_gemv_sm121");
    e->fn_fp8_gemv_fp32 = (fn_fp8_gemv_t)dlsym(e->lib_gemv, "spark_ergo_fp8_gemv_sm121_fp32");
    e->fn_int8_gemv_fp32 = (fn_fp8_gemv_t)dlsym(e->lib_gemv, "spark_ergo_int8_gemv_sm121_fp32");
    if (e->lib_gp) {
        e->fn_gp_ws_bytes = (fn_gp_ws_bytes_t)dlsym(e->lib_gp, "spark_ergo_grouped_prefill_fp8_v4_workspace_bytes");
        e->fn_gp_v4 = (fn_gp_v4_t)dlsym(e->lib_gp, "spark_ergo_grouped_prefill_fp8_tp4_v4");
    }
    if (e->lib_flash) {
        e->fn_flash_prefill = (fn_flash_prefill_t)dlsym(e->lib_flash, "spark_ergo_flash_prefill_fp8_sm121");
    }
    e->sp_enable = (getenv("ERGO_SP") && atoi(getenv("ERGO_SP")) == 0) ? 0 : 1;
    e->sp_wo = (getenv("ERGO_SP_WO") && atoi(getenv("ERGO_SP_WO")) == 0) ? 0 : 1;
    e->shared_overlap = (getenv("ERGO_SHARED_OVERLAP") && atoi(getenv("ERGO_SHARED_OVERLAP")) == 0) ? 0 : 1;
    if (getenv("ERGO_NO_GRAPHS") && atoi(getenv("ERGO_NO_GRAPHS")) == 1) e->use_graphs = 0;
    if (!e->fn_moe_v4 || !e->fn_fp8_gemv) {
        snprintf(err_buf, err_cap, "dlsym failed for SM121 kernels");
        free(e);
        return -1;
    }

    if (cfg->rank == 0) { fprintf(stderr, "[ergo-fast] loading pack...\n"); fflush(stderr); }
    if (ergo_weights_load(cfg->pack_path, &e->weights, err_buf, err_cap) != 0) {
        free(e);
        return -1;
    }
    if (e->weights->is_exl3_v2) {
        char p_moe_v2[256], p_gp7_v2[256], p_gp6_v2[256];
        snprintf(p_moe_v2, sizeof(p_moe_v2), "%s/libdecode_moe_v2_25bpw_sm121.so", lib_dir);
        snprintf(p_gp7_v2, sizeof(p_gp7_v2), "%s/libgrouped_prefill_fp8_v7_v2.so", lib_dir);
        snprintf(p_gp6_v2, sizeof(p_gp6_v2), "%s/libgrouped_prefill_fp8_v6_v2.so", lib_dir);
        void *lm2 = dlopen(p_moe_v2, RTLD_NOW);
        if (!lm2) {
            snprintf(err_buf, err_cap, "EXL3-v2 dlopen(%s) failed: %s", p_moe_v2, dlerror());
            ergo_weights_free(e->weights); free(e); return -1;
        }
        e->lib_moe = lm2;
        e->fn_moe_v4 = (fn_decode_moe_v4_t)dlsym(lm2, "ergo_decode_moe_v2_25bpw_sm121");
        e->fn_moe_v4_direct_tx = (fn_decode_moe_v4_direct_tx_t)dlsym(lm2, "ergo_decode_moe_v2_25bpw_sm121_direct_tx");
        e->fn_moe_work_words = (fn_moe_worklist_words_t)dlsym(lm2, "ergo_decode_moe_v2_25bpw_sm121_worklist_words");
        if (!e->fn_moe_v4) {
            snprintf(err_buf, err_cap, "EXL3-v2 dlsym(ergo_decode_moe_v2_25bpw_sm121) failed");
            ergo_weights_free(e->weights); free(e); return -1;
        }
        const int want_v7_v2 = (getenv("ERGO_GP_V7_V2") && atoi(getenv("ERGO_GP_V7_V2")) == 0) ? 0 : 1;
        void *lg2 = want_v7_v2 ? dlopen(p_gp7_v2, RTLD_NOW) : NULL;
        if (lg2) {
            e->lib_gp = lg2;
            e->fn_gp_ws_bytes = (fn_gp_ws_bytes_t)dlsym(lg2, "spark_ergo_grouped_prefill_fp8_v4_workspace_bytes");
            e->fn_gp_v4 = (fn_gp_v4_t)dlsym(lg2, "spark_ergo_grouped_prefill_fp8_tp4_v4");
            e->use_gp_v7 = 1; e->use_gp_v6 = 0;
        } else {
            lg2 = dlopen(p_gp6_v2, RTLD_NOW);
            if (lg2) {
                e->lib_gp = lg2;
                e->fn_gp_ws_bytes = (fn_gp_ws_bytes_t)dlsym(lg2, "spark_ergo_grouped_prefill_fp8_v4_workspace_bytes");
                e->fn_gp_v4 = (fn_gp_v4_t)dlsym(lg2, "spark_ergo_grouped_prefill_fp8_tp4_v4");
                e->use_gp_v7 = 0; e->use_gp_v6 = 1;
            } else if (cfg->rank == 0) {
                fprintf(stderr, "[ergo-fast] WARN: %s not found (%s); prefill MoE unavailable for v2\n", p_gp6_v2, dlerror());
            }
        }
        e->use_fused_wht = 0; /* EXL3-v2 has distinct per-expert up_suh */
        size_t v2_sb = ergo_exl3_v2_scratch_bytes(16, 8192, 8192);
        cudaMalloc(&e->d_v2_scratch, v2_sb);
        cudaMalloc(&e->d_v2_sh_scratch, v2_sb);
        cudaMalloc(&e->d_v2_wqkv_fp8,  2560ULL * 8192);
        cudaMalloc(&e->d_v2_wqkv_sc,   2560ULL * sizeof(float));
        cudaMalloc(&e->d_v2_wo_fp8,    8192ULL * 2048);
        cudaMalloc(&e->d_v2_wo_sc,     8192ULL * sizeof(float));
        cudaMalloc(&e->d_v2_sh_up_fp8, 2048ULL * 8192);
        cudaMalloc(&e->d_v2_sh_up_sc,  2048ULL * sizeof(float));
        cudaMalloc(&e->d_v2_sh_dn_fp8, 8192ULL * 2048);
        cudaMalloc(&e->d_v2_sh_dn_sc,  8192ULL * sizeof(float));
        cudaMalloc(&e->d_v2_l0_fp8,    8192ULL * 8192);
        cudaMalloc(&e->d_v2_l0_sc,     8192ULL * sizeof(float));
        if (e->weights->is_exl3_v2_hstripe) {
            char p_hs_moe[256], p_hs_pf[256];
            snprintf(p_hs_moe, sizeof(p_hs_moe), "%s/libdecode_moe_v2_hstripe_sm121.so", lib_dir);
            snprintf(p_hs_pf,  sizeof(p_hs_pf),  "%s/libgrouped_prefill_fp8_v7_v2_hstripe.so", lib_dir);
            e->lib_hs_moe = dlopen(p_hs_moe, RTLD_NOW);
            if (!e->lib_hs_moe) {
                snprintf(err_buf, err_cap, "EXL3-v2 hstripe dlopen(%s) failed: %s", p_hs_moe, dlerror());
                ergo_weights_free(e->weights); free(e); return -1;
            }
            e->fn_hs_up         = (fn_hs_decode_up_t)dlsym(e->lib_hs_moe, "ergo_decode_moe_v2_hstripe_up_sm121");
            e->fn_hs_down       = (fn_hs_decode_down_t)dlsym(e->lib_hs_moe, "ergo_decode_moe_v2_hstripe_down_sm121");
            e->fn_hs_work_words = (fn_moe_worklist_words_t)dlsym(e->lib_hs_moe, "ergo_decode_moe_v2_hstripe_sm121_worklist_words");
            if (!e->fn_hs_up || !e->fn_hs_down) {
                snprintf(err_buf, err_cap, "EXL3-v2 hstripe dlsym(decode) failed");
                ergo_weights_free(e->weights); free(e); return -1;
            }
            e->lib_hs_pf = dlopen(p_hs_pf, RTLD_NOW);
            if (!e->lib_hs_pf) {
                snprintf(err_buf, err_cap, "EXL3-v2 hstripe dlopen(%s) failed: %s", p_hs_pf, dlerror());
                ergo_weights_free(e->weights); free(e); return -1;
            }
            e->fn_hs_pf_xd_bytes = (fn_hs_pf_xd_bytes_t)dlsym(e->lib_hs_pf, "ergo_grouped_prefill_v7_v2_hstripe_xd_bytes");
            e->fn_hs_pf_ws_bytes = (fn_hs_pf_ws_bytes_t)dlsym(e->lib_hs_pf, "ergo_grouped_prefill_v7_v2_hstripe_workspace_bytes");
            e->fn_hs_pf_up       = (fn_hs_pf_up_t)dlsym(e->lib_hs_pf, "ergo_grouped_prefill_v7_v2_hstripe_up");
            e->fn_hs_pf_down     = (fn_hs_pf_down_t)dlsym(e->lib_hs_pf, "ergo_grouped_prefill_v7_v2_hstripe_down");
            if (!e->fn_hs_pf_xd_bytes || !e->fn_hs_pf_ws_bytes || !e->fn_hs_pf_up || !e->fn_hs_pf_down) {
                snprintf(err_buf, err_cap, "EXL3-v2 hstripe dlsym(prefill) failed");
                ergo_weights_free(e->weights); free(e); return -1;
            }
        }
        if (cfg->rank == 0) {
            fprintf(stderr, "[ergo-fast] EXL3-v2%s mode ACTIVE (5b dense + 6b lm_head + 2.5b mul1 MoE, scratch=%.2f MiB)\n",
                    e->weights->is_exl3_v2_hstripe ? "-HSTRIPE" : "",
                    (2.0 * v2_sb + 132.0 * 1024 * 1024) / (1024.0 * 1024.0));
            fflush(stderr);
        }
    }
    if (cfg->rank == 0) { fprintf(stderr, "[ergo-fast] pack loaded, init RDMA...\n"); fflush(stderr); }
    e->stats.weights_bytes = e->weights->slab_bytes;

    char peers[ERGO_MAX_WORLD][64];
    char hcas[ERGO_MAX_RAILS][64];
    int np = parse_csv(cfg->peer_addrs, peers, ERGO_MAX_WORLD);
    int nh = parse_csv(cfg->roce_hcas, hcas, ERGO_MAX_RAILS);
    ergo_rdma_cfg_t rcfg = {};
    rcfg.rank = cfg->rank;
    rcfg.world_size = cfg->world_size;
    for (int i = 0; i < np; i++) rcfg.peer_ips[i] = peers[i];
    rcfg.tcp_port = 29600;
    rcfg.num_rails = nh;
    for (int i = 0; i < nh; i++) rcfg.hca_names[i] = hcas[i];
    rcfg.rail_subnets[0] = "10.0.0.";
    rcfg.rail_subnets[1] = "10.0.1.";
    rcfg.max_bytes = 1536 * 1024; /* 1.5 MiB slot stride -> 2 slots x 5 = 15 MiB total, 100% IOTLB hot! */
    rcfg.traffic_class = cfg->roce_tc ? cfg->roce_tc : 106;
    rcfg.sl = cfg->roce_sl ? cfg->roce_sl : 3;
    rcfg.timeout_ms = 60000;

    if (ergo_rdma_init(&rcfg, &e->rdma, err_buf, err_cap) != 0) {
        ergo_weights_free(e->weights);
        free(e);
        return -1;
    }
    if (e->use_rpc) {
        if (ergo_rpc_init(&e->rpc, cfg->rank, cfg->world_size, peers[0], 29601) != 0) {
            snprintf(err_buf, err_cap, "ergo_rpc_init(rank=%d, head=%s:29601) failed", cfg->rank, peers[0]);
            ergo_rdma_destroy(e->rdma);
            ergo_weights_free(e->weights);
            free(e);
            return -1;
        }
    }
    if (cfg->rank == 0) { fprintf(stderr, "[ergo-fast] RDMA%s ready, alloc KV + capture graphs...\n", e->use_rpc ? "+RPC" : ""); fflush(stderr); }

    int lo_pri = 0, hi_pri = 0;
    cudaDeviceGetStreamPriorityRange(&lo_pri, &hi_pri);
    /* P4: main_stream at default priority 0; shared_stream & comm_stream at hi_pri so
     * shared_expert never starves behind 2,560-CTA moe_v4 / gp_v4! */
    cudaStreamCreateWithFlags(&e->main_stream, cudaStreamNonBlocking);
    cudaStreamCreateWithPriority(&e->shared_stream, cudaStreamNonBlocking, hi_pri);
    cudaEventCreateWithFlags(&e->ev_moe_ready, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&e->ev_shared_done, cudaEventDisableTiming);
    for (int i = 0; i < ERGO_MAX_MICROCHUNKS; i++) {
        cudaEventCreateWithFlags(&e->ev_sh_pf_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&e->ev_hs_ag1_done[i], cudaEventDisableTiming);
    }
    e->mc_sync.init();
    cublasCreate(&e->cublas);
    cublasSetStream(e->cublas, e->main_stream);
    cublasCreate(&e->cublas_comm);
    cublasSetStream(e->cublas_comm, e->mc_sync.comm_stream);
    cublasLtCreate(&e->cublas_lt);
    const int M = e->max_m;
    if (const char *dir = getenv("ERGO_WO_LORA_DIR")) {
        std::vector<float> host;
        std::string why;
        const std::string path = std::string(dir) + "/wo-rank" + std::to_string(cfg->rank) + ".bin";
        if (!e->weights->is_exl3_v2 || e->weights->is_exl3_v2_hstripe ||
            !ergo_wo::read_file(path, cfg->rank, "d65f7c24d5cd2e5aba89f29f1b164e38", host, why) ||
            ergo_wo::upload(host, &e->wo_adapter) != cudaSuccess ||
            cudaMalloc(&e->wo_z, sizeof(float2) * M) != cudaSuccess) {
            snprintf(err_buf, err_cap, "V2 WO LoRA load failed: %s (%s)", path.c_str(), why.c_str());
            if (e->wo_adapter) cudaFree(e->wo_adapter);
            ergo_weights_free(e->weights); free(e); return -1;
        }
        fprintf(stderr, "[ergo-fast] WO LoRA ready rank=%d layers=14..52 scale=1\n", cfg->rank);
    }
    cudaMalloc(&e->d_lt_ws, 32ULL * 1024 * 1024);
    cudaMalloc(&e->d_x_fp8, (size_t)M * 8192);
    cudaMalloc(&e->d_x_amax_bits, sizeof(uint32_t));
    cudaMalloc(&e->d_x_scale, (size_t)M * sizeof(float));
    cudaMalloc(&e->d_sh_fp8, (size_t)M * 2048);
    cudaMalloc(&e->d_sh_scale, (size_t)M * sizeof(float));
    cudaMalloc(&e->d_norm_sh_fp8, (size_t)M * 8192);
    cudaMalloc(&e->d_norm_sh_scale, (size_t)M * sizeof(float));
    cudaMalloc(&e->d_tap_sh, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_tap_sh_scale, (size_t)M * sizeof(float));
    cudaMalloc(&e->d_tap_full_scale, (size_t)M * sizeof(float));
    cudaMalloc(&e->d_topk_ids_sh, (size_t)M * 8 * sizeof(int32_t));
    cudaMalloc(&e->d_outlier_ch, sizeof(int32_t));
    int32_t ol_val = 2094;
    cudaMemcpy(e->d_outlier_ch, &ol_val, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMalloc(&e->d_router_done, sizeof(uint32_t));
    cudaMemset(e->d_router_done, 0, sizeof(uint32_t));
    const char *pf_fmt_env = getenv("ERGO_PREFILL_COMM_FMT");
    e->prefill_nvfp4 = (pf_fmt_env && strcmp(pf_fmt_env, "fp8") == 0) ? 0 : 1;
    /* 200 MiB reusable BF16 weight scratch (holds L0 128 MiB OR DSpark fc 160 MiB + fused_kv 40 MiB) */
    cudaMalloc(&e->d_w_bf16, (2048ULL * 40960 + 2560ULL * 8192) * 2);
    cudaMalloc(&e->d_sample_cfg, sizeof(SampleCfg));
    cudaMemset(e->d_sample_cfg, 0, sizeof(SampleCfg));

    e->local_slots = 16384; /* 1024 pages x 16 (power-of-2 bitmask!) > window(512) + PREFILL_CHUNK(10240) */
    e->global_slots = (int)(cfg->kv_cache_tokens ? cfg->kv_cache_tokens : 524288);
    e->use_kv5 = (getenv("ERGO_KV5") && atoi(getenv("ERGO_KV5")) == 1) ? 1 : 0;
    const size_t local_per_kv = (size_t)e->local_slots * 2 * 128;
    const size_t global_per_kv = e->use_kv5
        ? ((size_t)e->global_slots * 2 * ergo_kv5::Q5_HEAD_BYTES)
        : ((size_t)e->global_slots * 2 * 128);
    const size_t global_per_sc = e->use_kv5 ? ((size_t)e->global_slots * 2 * sizeof(float)) : 0;
    e->kv_bytes = 48ULL * 2 * local_per_kv + 16ULL * 2 * (global_per_kv + global_per_sc);
    if (cudaMalloc(&e->kv_slab, 48ULL * 2 * local_per_kv + 16ULL * 2 * global_per_kv) != cudaSuccess) {
        snprintf(err_buf, err_cap, "cudaMalloc(KV %.2f GiB) failed", e->kv_bytes / (1024.0 * 1024.0 * 1024.0));
        ergo_destroy(e);
        return -1;
    }
    if (e->use_kv5) {
        if (cudaMalloc(&e->kv_scale_slab, 16ULL * 2 * global_per_sc) != cudaSuccess) {
            snprintf(err_buf, err_cap, "cudaMalloc(KV5 scales) failed");
            ergo_destroy(e);
            return -1;
        }
        e->pf_kv_scratch_slots = e->global_slots;
        cudaMalloc(&e->d_pf_kv_scratch_k, (size_t)e->pf_kv_scratch_slots * 2 * 128);
        cudaMalloc(&e->d_pf_kv_scratch_v, (size_t)e->pf_kv_scratch_slots * 2 * 128);
    }
    e->stats.kv_cache_bytes = e->kv_bytes;
    uint8_t *kp = (uint8_t *)e->kv_slab;
    uint8_t *sp = (uint8_t *)e->kv_scale_slab;
    for (int L = 0; L < ERGO_NUM_LAYERS; L++) {
        bool is_loc = ((L + 1) % 4 != 0);
        size_t sz = is_loc ? local_per_kv : global_per_kv;
        e->k_cache[L] = (__nv_fp8_e4m3 *)kp; kp += sz;
        e->v_cache[L] = (__nv_fp8_e4m3 *)kp; kp += sz;
        if (!is_loc && e->use_kv5) {
            e->k_scale_q5[L] = (float *)sp; sp += global_per_sc;
            e->v_scale_q5[L] = (float *)sp; sp += global_per_sc;
        } else {
            e->k_scale_q5[L] = NULL;
            e->v_scale_q5[L] = NULL;
        }
    }
    if (e->use_kv5 && cfg->rank == 0) {
        fprintf(stderr, "[ergo-fast] ERGO_KV5=1 active: 5-bit Hadamard KV on 16 global layers (KV=%.2f GiB vs %.2f GiB FP8, -34.4%% global KV!)\n",
                e->kv_bytes / (1024.0 * 1024.0 * 1024.0),
                (48.0 * 2 * local_per_kv + 16.0 * 2 * (double)e->global_slots * 2 * 128) / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
    }

    cudaMalloc(&e->d_token_ids, M * sizeof(int32_t));
    cudaMalloc(&e->d_positions, M * sizeof(int32_t));
    cudaMalloc(&e->d_slots_local, M * sizeof(int32_t));
    cudaMalloc(&e->d_slots_global, M * sizeof(int32_t));
    cudaMalloc(&e->d_seq_len, sizeof(int32_t));
    cudaMalloc(&e->d_residual, (size_t)M * 8192 * sizeof(float));
    cudaMalloc(&e->d_norm_in, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_norm_sh, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_qkv, (size_t)M * 2560 * 2);
    cudaMalloc(&e->d_q, (size_t)M * 2048 * 2);
    cudaMalloc(&e->d_attn_out, (size_t)M * 2048 * 2);
    cudaMalloc(&e->d_wo_local, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_wo_red, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_l0_up, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_router_logits, (size_t)M * 256 * sizeof(float));
    cudaMalloc(&e->d_topk_ids, (size_t)M * 8 * sizeof(int32_t));
    cudaMalloc(&e->d_topk_w, (size_t)M * 8 * sizeof(float));
    cudaMalloc(&e->d_sh_up, (size_t)M * 2048 * 2);
    cudaMalloc(&e->d_sh_dn, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_routes9, 64ULL * 9 * 8192 * 2);
    cudaMalloc(&e->d_routes9_r, 1024ULL * 9 * 8192 * 2); /* fallback for FP8B128 mode (NVFP4 uses Direct-UMA!) */
    cudaMalloc(&e->d_sh_red, (size_t)M * 8192 * 2);
    cudaMalloc(&e->d_exp8_red, 64ULL * 8 * 8192 * 2);
    cudaMalloc(&e->d_moe_out, (size_t)M * 8192 * 2);
    int wwords = e->fn_moe_work_words ? e->fn_moe_work_words() : 8192;
    if (e->fn_hs_work_words) {
        int hs_ww = e->fn_hs_work_words();
        if (hs_ww > wwords) wwords = hs_ww;
    }
    cudaMalloc(&e->d_moe_work, (size_t)wwords * sizeof(int));
    cudaMalloc(&e->d_moe_rot, 64ULL * 8 * 8192 * 2); /* [slots=64*top_k, 8192] FP16 for decode_moe_v4 */
    cudaMalloc(&e->d_moe_act, 64ULL * 8 * 1024 * 2);
    cudaMalloc(&e->d_attn_scratch_o, 64ULL * 16 * 24 * 128 * sizeof(float));
    cudaMalloc(&e->d_attn_scratch_lse, 64ULL * 16 * 24 * 2 * sizeof(float));
    cudaMalloc(&e->d_logits, 16ULL * 65536 * sizeof(float)); /* M<=16 for OPT-Tree verify; prefill uses M=1 last row */
    cudaMalloc(&e->d_argmax_loc, 16ULL * sizeof(ArgmaxShard));
    cudaMalloc(&e->d_argmax_all, 4ULL * 16 * sizeof(ArgmaxShard));
    cudaMalloc(&e->d_top4_loc, 16ULL * sizeof(TargetTop4Shard));
    cudaMalloc(&e->d_top4_all, 4ULL * 16 * sizeof(TargetTop4Shard));
    cudaMalloc(&e->d_aux_5x8192, (size_t)M * 5 * 8192 * 2);
    cudaMalloc(&e->d_aux_sh, 4ULL * 5 * 8192 * 2);

    cudaMalloc(&e->d_base_pos, sizeof(int32_t));
    cudaMalloc(&e->d_tree_mask, 16 * sizeof(uint32_t));
    cudaMalloc(&e->d_tree_depths, 16 * sizeof(int32_t));
    cudaMalloc(&e->d_path_idx, 16 * sizeof(int32_t));
    cudaHostAlloc((void **)&e->h_v_toks,    16 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_pos,     16 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_sloc,    16 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_sglo,    16 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_mask,    16 * sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_depths,  16 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_scalars, 2 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_top4,    64 * sizeof(TargetTop4Shard), cudaHostAllocDefault);
    cudaHostAlloc((void **)&e->h_v_argmax,  64 * sizeof(ArgmaxShard), cudaHostAllocDefault);
    cudaMalloc(&e->d_k_caches_dev, ERGO_NUM_LAYERS * sizeof(__nv_fp8_e4m3 *));
    cudaMalloc(&e->d_v_caches_dev, ERGO_NUM_LAYERS * sizeof(__nv_fp8_e4m3 *));
    cudaMemcpy(e->d_k_caches_dev, e->k_cache, ERGO_NUM_LAYERS * sizeof(__nv_fp8_e4m3 *), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_v_caches_dev, e->v_cache, ERGO_NUM_LAYERS * sizeof(__nv_fp8_e4m3 *), cudaMemcpyHostToDevice);
    if (e->use_kv5) {
        cudaMalloc(&e->d_k_scales_q5_dev, ERGO_NUM_LAYERS * sizeof(float *));
        cudaMalloc(&e->d_v_scales_q5_dev, ERGO_NUM_LAYERS * sizeof(float *));
        cudaMemcpy(e->d_k_scales_q5_dev, e->k_scale_q5, ERGO_NUM_LAYERS * sizeof(float *), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_v_scales_q5_dev, e->v_scale_q5, ERGO_NUM_LAYERS * sizeof(float *), cudaMemcpyHostToDevice);
    }

    /* Allocate fast SM121 prefill workspace (grouped_prefill_fp8_v6/v7/hstripe + flash_prefill_fp8_sm121) */
    if (((e->fn_gp_v4 && e->fn_gp_ws_bytes) || (e->fn_hs_pf_up && e->fn_hs_pf_ws_bytes)) && e->fn_flash_prefill) {
        /* 100% lossless FP8-MMA flags: SHARED(1) | EVICT(2) | FINE_M(16) | DOWN_N512(128) = 147, max_rows=128 */
        const int max_mc = e->prefill_3mc ? 5472 : (e->prefill_2mc ? 5120 : M);
        e->gp_flags = (getenv("ERGO_GP_FLAGS") && atoi(getenv("ERGO_GP_FLAGS")) > 0) ? atoi(getenv("ERGO_GP_FLAGS")) : 2195;
        if (e->weights->is_exl3_v2_hstripe && e->fn_hs_pf_ws_bytes) {
            e->gp_ws_bytes = e->fn_hs_pf_ws_bytes(max_mc, 8, 256, 8192, 128, e->gp_flags);
            const int64_t max_xd_bytes = e->fn_hs_pf_xd_bytes(max_mc, 8, 1024);
            const int max_m_loc = (max_mc + 3) / 4;
            cudaMalloc(&e->d_hs_sum_sq,       (size_t)M * 9 * sizeof(float));
            cudaMalloc(&e->d_hs_sum_sq_4rank, 4ULL * max_mc * 9 * sizeof(float));
            cudaMalloc(&e->d_hs_xd_gathered,  4ULL * (size_t)max_xd_bytes);
            cudaMalloc(&e->d_hs_xs_fp8_4,     4ULL * max_mc * 2048);
            cudaMalloc(&e->d_hs_xs_sc_4,      4ULL * max_mc * sizeof(float));
            cudaMalloc(&e->d_hs_xs_fp8,       (size_t)max_mc * 8192);
            cudaMalloc(&e->d_hs_xs_sc,        (size_t)max_mc * sizeof(float));
            cudaMalloc(&e->d_hs_y_r,          (size_t)max_mc * 8 * 2048 * 2);
            cudaMalloc(&e->d_hs_sh_dn_r,      (size_t)max_mc * 2048 * 2);
            cudaMalloc(&e->d_hs_topk_w_all,   4ULL * max_m_loc * 8 * sizeof(float));
        } else {
            const int gp_flags_init = e->weights->is_exl3_v2 ? (e->gp_flags & ~1) : e->gp_flags;
            e->gp_ws_bytes = e->fn_gp_ws_bytes(max_mc, 8, 256, 8192, 1024, 128, gp_flags_init);
        }
        cudaMalloc(&e->d_gp_ws, (size_t)e->gp_ws_bytes);
        cudaMalloc(&e->d_rot_scales, (size_t)M * sizeof(float));
        cudaMalloc(&e->d_rope_cos_sin, (size_t)M * 64 * sizeof(float2));
        e->d_routes9_fp8 = (uint8_t *)ergo_rdma_big_tx_ptr(e->rdma); /* ZERO-COPY directly into RDMA Big TX MR! */
        cudaMalloc(&e->d_q_fp8, (size_t)M * 2048);
        cudaMalloc(&e->d_q_amax_bits, sizeof(uint32_t));
        cudaMalloc(&e->d_q_scale, sizeof(float));
        for (int i = 0; i < ERGO_MAX_MICROCHUNKS; i++) {
            cudaMalloc(&e->d_q_amax_bits_mc[i], sizeof(uint32_t));
            cudaMalloc(&e->d_q_scale_mc[i], sizeof(float));
            cudaMalloc(&e->d_mc_seq_len[i], sizeof(int32_t));
            cudaMalloc(&e->d_mc_qsl[i], 2 * sizeof(int32_t));
        }
        cudaMalloc(&e->d_kv_scale_one, sizeof(float));
        float one_f = 1.0f;
        cudaMemcpy(e->d_kv_scale_one, &one_f, sizeof(float), cudaMemcpyHostToDevice);
        e->lt_cache.init(e->cublas_lt, e->d_lt_ws, 32ULL * 1024 * 1024, e->d_kv_scale_one);
        cudaMalloc(&e->d_qsl, 2 * sizeof(int32_t));
        int max_pages = (e->global_slots + 15) / 16;
        if (max_pages < 32768) max_pages = 32768;
        std::vector<int32_t> h_bt_g(max_pages), h_bt_l(max_pages);
        int local_pages = e->local_slots / 16; /* 1024 */
        for (int b = 0; b < max_pages; b++) {
            h_bt_g[b] = b;
            h_bt_l[b] = b % local_pages;
        }
        cudaMalloc(&e->d_bt_global, (size_t)max_pages * sizeof(int32_t));
        cudaMalloc(&e->d_bt_local, (size_t)max_pages * sizeof(int32_t));
        cudaMemcpy(e->d_bt_global, h_bt_g.data(), (size_t)max_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_bt_local, h_bt_l.data(), (size_t)max_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        int max_qb = max_mc / 8 + 1;
        cudaMalloc(&e->d_flash_part_o, (size_t)max_qb * 2 * 4 * 64 * 128 * sizeof(float));
        cudaMalloc(&e->d_flash_part_lse, (size_t)max_qb * 2 * 4 * 64 * sizeof(float));
        cudaMalloc(&e->d_flash_counters, (size_t)max_qb * 2 * sizeof(int32_t));
        /* Warm up cublas_comm router GEMM once at init so first prefill chunk pays 0 ms lazy init */
        if (e->weights->layers[1].gate_kernel) {
            float alpha = 1.0f, beta = 0.0f;
            cudaMemsetAsync(e->d_norm_sh, 0, 16ULL * 8192 * 2, e->mc_sync.comm_stream);
            cublasGemmEx(e->cublas_comm, CUBLAS_OP_T, CUBLAS_OP_N, 256, 16, 8192,
                         &alpha, e->weights->layers[1].gate_kernel, CUDA_R_16BF, 8192,
                         e->d_norm_sh, CUDA_R_16BF, 8192,
                         &beta, e->d_router_logits, CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cudaStreamSynchronize(e->mc_sync.comm_stream);
        }
        if (cfg->rank == 0) {
            fprintf(stderr, "[ergo-fast] SM121 fast prefill READY (CHUNK=%d, gp=%s, flags=%d, fused_wht=%d, gp_ws=%.1f MiB, flash=ON, shared_overlap=%d)\n",
                    M, e->use_gp_v7 ? "v7-MXFP8-BM256" : (e->use_gp_v6 ? "v6-MXFP8-0SPILL" : (e->use_gp_v5 ? "v5-MXFP8" : "v4-FP8")), e->gp_flags, e->use_fused_wht, e->gp_ws_bytes / (1024.0 * 1024.0), e->shared_overlap);
            fflush(stderr);
        }
    }

    e->fixed_k = (getenv("ERGO_FIXED_K") && atoi(getenv("ERGO_FIXED_K")) > 0) ? atoi(getenv("ERGO_FIXED_K")) : 0;
    e->use_sam = (getenv("ERGO_USE_SAM") && atoi(getenv("ERGO_USE_SAM")) == 0) ? 0 : 1;
    if (e->fixed_k > DSPARK_MAX_K) e->fixed_k = DSPARK_MAX_K;
    e->use_tree = (getenv("ERGO_USE_TREE") && atoi(getenv("ERGO_USE_TREE")) == 1) ? 1 : 0;
    e->use_fasttree = (getenv("ERGO_USE_FASTTREE") && atoi(getenv("ERGO_USE_FASTTREE")) == 0) ? 0 : 1;
    e->use_fused_int8_lm = (getenv("ERGO_FUSED_INT8_LM") && atoi(getenv("ERGO_FUSED_INT8_LM")) == 0) ? 0 : 1;
    /* ERGO_TREE_NODES: 0 = adaptive M* in [2..8] (default!), -12 = adaptive [2..12], or fixed 8/12/16 */
    e->tree_nodes = getenv("ERGO_TREE_NODES") ? atoi(getenv("ERGO_TREE_NODES")) : 0;
    if (e->tree_nodes > 16) e->tree_nodes = 16;
    if (e->tree_nodes < -16) e->tree_nodes = -16;
    e->decode_comp_rdma = (getenv("ERGO_DECODE_COMP_RDMA") && atoi(getenv("ERGO_DECODE_COMP_RDMA")) == 1) ? 1 : 0;
    e->decode_r9_fmt = 1; /* FP8B128H when comp_rdma=1 */
    if (const char *r9_env = getenv("ERGO_DECODE_R9_FMT")) {
        if (strcmp(r9_env, "nvfp4") == 0)     e->decode_r9_fmt = 0;
        else if (strcmp(r9_env, "bf16") == 0) e->decode_r9_fmt = 2;
        else                                  e->decode_r9_fmt = 1;
    }
    e->use_fp8_tc = (getenv("ERGO_USE_FP8_TC") && atoi(getenv("ERGO_USE_FP8_TC")) == 1) ? 1 : 0;
    e->use_fp8_fast = (getenv("ERGO_FP8_FAST") && atoi(getenv("ERGO_FP8_FAST")) == 0) ? 0 : 1;
    e->use_fast_resnorm = (getenv("ERGO_FAST_RESNORM") && atoi(getenv("ERGO_FAST_RESNORM")) == 0) ? 0 : 1;
    e->use_direct_uma = (getenv("ERGO_DECODE_DIRECT_UMA") && atoi(getenv("ERGO_DECODE_DIRECT_UMA")) == 0) ? 0 : 1;
    e->use_direct_tx = (getenv("ERGO_DECODE_DIRECT_TX") && atoi(getenv("ERGO_DECODE_DIRECT_TX")) == 0) ? 0 : 1;
    e->use_mma_router = (getenv("ERGO_MMA_ROUTER") && atoi(getenv("ERGO_MMA_ROUTER")) == 0) ? 0 : 1;
    e->use_pf_zc_ag = (getenv("ERGO_PREFILL_ZC_AG") && atoi(getenv("ERGO_PREFILL_ZC_AG")) == 0) ? 0 : 1;
    ergo_rdma_fill_decode_uma_desc(e->rdma, &e->decode_uma);
    e->sharded_res = (getenv("ERGO_SHARDED_RES") && atoi(getenv("ERGO_SHARDED_RES")) == 1) ? 1 : 0;
    e->use_sam_graft = (getenv("ERGO_SAM_GRAFT") && atoi(getenv("ERGO_SAM_GRAFT")) == 0) ? 0 : 1;
    e->spec_stats = (getenv("ERGO_SPEC_STATS") && atoi(getenv("ERGO_SPEC_STATS")) == 1) ? 1 : 0;
    const char *e3_nodes_env = getenv("ERGO_EAGLE3_NODES");
    e->eagle3_nodes = e3_nodes_env ? atoi(e3_nodes_env) : 8;
    if (e->eagle3_nodes > 16) e->eagle3_nodes = 16;
    if (e->eagle3_nodes < -12) e->eagle3_nodes = -12;
    if (e->eagle3_nodes == 1) e->eagle3_nodes = 2;
    e->use_cert_lm = (getenv("ERGO_CERT_LM_HEAD") && atoi(getenv("ERGO_CERT_LM_HEAD")) == 1) ? 1 : 0;
    if (e->use_cert_lm) {
        cudaError_t ce = e->cert_lm.init(
            e->weights->lm_head_int8, e->weights->lm_head_scale, 65536, 8192, e->main_stream);
        cudaStreamSynchronize(e->main_stream);
        if (ce != cudaSuccess) {
            if (cfg->rank == 0) {
                fprintf(stderr, "[ergo-fast] CERT=2 LM-head init failed (%s), falling back to full INT8\n",
                        cudaGetErrorString(ce));
            }
            e->use_cert_lm = 0;
        }
    }

    /* Initialize 1-layer AR EAGLE-3 drafter if --eagle3 or ERGO_EAGLE3_PACK is set
     * (skips DSpark init to save 591 MiB VRAM); otherwise initialize DSpark if dspark_path provided. */
    const char *eagle3_path = (cfg->eagle3_pack_path && *cfg->eagle3_pack_path)
        ? cfg->eagle3_pack_path
        : getenv("ERGO_EAGLE3_PACK");
    if (eagle3_path && !*eagle3_path) eagle3_path = NULL;

    if (eagle3_path) {
        if (eagle3_init(
                eagle3_path, cfg->rank, e->rdma,
                e->use_fp8_fast ? (dspark_fp8_gemv_fn_t)ergo_fp8_gemv_fast_sm121 : (dspark_fp8_gemv_fn_t)e->fn_fp8_gemv,
                e->weights->tok_embeddings,
                e->weights->lm_head_int8,
                e->weights->lm_head_scale,
                &e->eagle3, err_buf, err_cap) != 0) {
            ergo_destroy(e);
            return -1;
        }
        dspark_set_target_profile(e->dspark, e->weights->is_exl3_v2, e->use_kv5);
        e->sam = new SamDrafter();
        if (cfg->rank == 0) {
            fprintf(stderr, "[ergo-fast] EAGLE-3 1L AR drafter READY (pack=%s, nodes=%d, dspark=SKIPPED)\n",
                    eagle3_path, e->eagle3_nodes);
            fflush(stderr);
        }
    } else if (cfg->dspark_path && *cfg->dspark_path) {
        const int8_t *ds_lm_i8 = e->weights->lm_head_int8;
        const float *ds_lm_sc  = e->weights->lm_head_scale;
        if (e->weights->is_exl3_v2 && !ds_lm_i8 && e->weights->lm_head_v2.trellis) {
            cudaMalloc(&e->d_v2_lm_int8, 65536ULL * 8192);
            cudaMalloc(&e->d_v2_lm_scale, 65536ULL * sizeof(float));
            ergo_exl3_6bit_to_int8_rowwise(
                e->weights->lm_head_v2.trellis, e->weights->lm_head_v2.suh, e->weights->lm_head_v2.svh, 1.0f,
                e->d_v2_lm_int8, e->d_v2_lm_scale, 65536, 8192, e->main_stream);
            cudaStreamSynchronize(e->main_stream);
            ds_lm_i8 = e->d_v2_lm_int8;
            ds_lm_sc = e->d_v2_lm_scale;
        }
        int ds_causal = (getenv("ERGO_DSPARK_CAUSAL") && atoi(getenv("ERGO_DSPARK_CAUSAL")) == 0) ? 0 : 1;
        if (dspark_init(
                cfg->dspark_path, cfg->rank, e->rdma,
                e->use_fp8_fast ? (dspark_fp8_gemv_fn_t)ergo_fp8_gemv_fast_sm121 : (dspark_fp8_gemv_fn_t)e->fn_fp8_gemv,
                (dspark_fp8_gemv_fn_t)e->fn_fp8_gemv_fp32,
                (dspark_fp8_gemv_fn_t)e->fn_int8_gemv_fp32,
                e->weights->tok_embeddings,
                ds_lm_i8,
                ds_lm_sc,
                ds_causal, &e->dspark, err_buf, err_cap) != 0) {
            ergo_destroy(e);
            return -1;
        }
        dspark_set_target_profile(e->dspark, e->weights->is_exl3_v2, e->use_kv5);
        e->sam = new SamDrafter();
    }
    e->rr_tracker.reset();
    e->conf_cal.reset();
    e->last_anchor_prev = -1;

    /* Optional Startup Persistent FP8 Dense Weight Cache (4.34 GiB/rank, opt-in via ERGO_V2_FP8_CACHE=1; default OFF to preserve +4.34 GiB RAM) */
    if (e->weights->is_exl3_v2 && (getenv("ERGO_V2_FP8_CACHE") && atoi(getenv("ERGO_V2_FP8_CACHE")) == 1)) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t fp8_bytes = 64ULL * (2560ULL * 8192ULL + 8192ULL * 2048ULL)
                               + 2ULL  * (8192ULL * 8192ULL)
                               + 63ULL * (2048ULL * 8192ULL + 8192ULL * 2048ULL);
        const size_t sc_floats = 64ULL * (2560ULL + 8192ULL)
                               + 2ULL  * 8192ULL
                               + 63ULL * (2048ULL + 8192ULL);
        if (free_b > fp8_bytes + 8ULL * 1024 * 1024 * 1024) {
            if (cudaMalloc(&e->d_v2_pf_fp8_slab, fp8_bytes) == cudaSuccess &&
                cudaMalloc(&e->d_v2_pf_sc_slab, sc_floats * sizeof(float)) == cudaSuccess) {
                __nv_fp8_e4m3 *fp = e->d_v2_pf_fp8_slab;
                float *sp = e->d_v2_pf_sc_slab;
                for (int L = 0; L < ERGO_NUM_LAYERS; ++L) {
                    ErgoLayerWeights &lw = e->weights->layers[L];
                    lw.wqkv_fp8 = fp; lw.wqkv_scale = sp;
                    ergo_exl3_5bit_to_fp8_rowwise(lw.wqkv_v2.trellis, lw.wqkv_v2.suh, lw.wqkv_v2.svh, 1.0f, fp, sp, 2560, 8192, e->main_stream);
                    fp += 2560ULL * 8192ULL; sp += 2560ULL;

                    lw.wo_fp8 = fp; lw.wo_scale = sp;
                    ergo_exl3_5bit_to_fp8_rowwise(lw.wo_v2.trellis, lw.wo_v2.suh, lw.wo_v2.svh, 1.0f, fp, sp, 8192, 2048, e->main_stream);
                    fp += 8192ULL * 2048ULL; sp += 8192ULL;

                    if (L == 0) {
                        lw.l0_up_fp8 = fp; lw.l0_up_scale = sp;
                        ergo_exl3_5bit_to_fp8_rowwise(lw.l0_up_v2.trellis, lw.l0_up_v2.suh, lw.l0_up_v2.svh, 1.0f, fp, sp, 8192, 8192, e->main_stream);
                        fp += 8192ULL * 8192ULL; sp += 8192ULL;

                        lw.l0_down_fp8 = fp; lw.l0_down_scale = sp;
                        ergo_exl3_5bit_to_fp8_rowwise(lw.l0_down_v2.trellis, lw.l0_down_v2.suh, lw.l0_down_v2.svh, 1.0f, fp, sp, 8192, 8192, e->main_stream);
                        fp += 8192ULL * 8192ULL; sp += 8192ULL;
                    } else {
                        const int sh_dn_N = e->weights->is_exl3_v2_hstripe ? 2048 : 8192;
                        const int sh_dn_K = e->weights->is_exl3_v2_hstripe ? 8192 : 2048;
                        lw.shared_up_fp8 = fp; lw.shared_up_scale = sp;
                        ergo_exl3_5bit_to_fp8_rowwise(lw.shared_up_v2.trellis, lw.shared_up_v2.suh, lw.shared_up_v2.svh, 1.0f, fp, sp, 2048, 8192, e->main_stream);
                        fp += 2048ULL * 8192ULL; sp += 2048ULL;

                        lw.shared_down_fp8 = fp; lw.shared_down_scale = sp;
                        ergo_exl3_5bit_to_fp8_rowwise(lw.shared_down_v2.trellis, lw.shared_down_v2.suh, lw.shared_down_v2.svh, 1.0f, fp, sp, sh_dn_N, sh_dn_K, e->main_stream);
                        fp += (size_t)sh_dn_N * (size_t)sh_dn_K; sp += (size_t)sh_dn_N;
                    }
                }
                cudaStreamSynchronize(e->main_stream);
                e->v2_pf_fp8_cached = 1;
                if (cfg->rank == 0) {
                    fprintf(stderr, "[ergo-fast] EXL3-v2 startup FP8 dense prefill cache READY (%.2f GiB, 256 matrices)\n",
                            fp8_bytes / (1024.0 * 1024.0 * 1024.0));
                    fflush(stderr);
                }
            } else {
                if (e->d_v2_pf_fp8_slab) { cudaFree(e->d_v2_pf_fp8_slab); e->d_v2_pf_fp8_slab = NULL; }
                if (e->d_v2_pf_sc_slab)  { cudaFree(e->d_v2_pf_sc_slab);  e->d_v2_pf_sc_slab  = NULL; }
            }
        }
    }

    /* Capture full 64-layer CUDA Graphs for M=1..16 linear (native K=8 + SAM K<=15) + FastTree/OPT-Tree! */
    if (e->use_graphs) {
        int max_cap_m = (e->dspark != NULL) ? 9 : ((e->eagle3 != NULL) ? 8 : 1);
        if ((e->dspark != NULL || e->eagle3 != NULL) && e->use_sam) max_cap_m = 16;
        for (int m = 1; m <= max_cap_m; m++) {
            e->graphs[m] = capture_graph_for_m(e, m, 0);
        }
        if (e->eagle3 != NULL) {
            int e3_cfg = e->eagle3_nodes;
            if (e3_cfg <= 0) {
                int max_tm = (e3_cfg == 0) ? 8 : -e3_cfg;
                if (max_tm > 12) max_tm = 12;
                for (int tm = 2; tm <= max_tm; tm++) {
                    e->graphs_tree[tm] = capture_graph_for_m(e, tm, 1);
                }
            } else {
                int low_max = (e3_cfg < 8) ? e3_cfg : 8;
                for (int tm = 2; tm <= low_max; tm++) {
                    e->graphs_tree[tm] = capture_graph_for_m(e, tm, 1);
                }
                if (e3_cfg > 8 && e3_cfg <= 16) {
                    if (e3_cfg >= 12 && !e->graphs_tree[12]) {
                        e->graphs_tree[12] = capture_graph_for_m(e, 12, 1);
                    }
                    if (!e->graphs_tree[e3_cfg]) {
                        e->graphs_tree[e3_cfg] = capture_graph_for_m(e, e3_cfg, 1);
                    }
                }
            }
        } else if (e->dspark != NULL && e->use_fasttree && !e->use_tree) {
            /* Wave 5A-2: Single-Graph Hybrid Spine-First FastTree graphs M=3..10 */
            for (int tm = 3; tm <= 10; tm++) {
                e->graphs_tree[tm] = capture_graph_for_m(e, tm, 1);
            }
        } else if (e->dspark != NULL && e->use_tree) {
            int max_tm = (e->tree_nodes == 0) ? 8 : (e->tree_nodes < 0 ? -e->tree_nodes : e->tree_nodes);
            if (max_tm > 16) max_tm = 16;
            if (e->tree_nodes <= 0) {
                for (int tm = 2; tm <= max_tm; tm++) {
                    e->graphs_tree[tm] = capture_graph_for_m(e, tm, 1);
                }
            } else {
                const int tree_ms[3] = {8, 12, 16};
                for (int ti = 0; ti < 3; ti++) {
                    int tm = tree_ms[ti];
                    if (tm <= max_tm) e->graphs_tree[tm] = capture_graph_for_m(e, tm, 1);
                }
            }
        }
        if (cfg->rank == 0) {
            printf("[ergo-fast] Wave5A READY: drafter=%s graphs M1=%s M9=%s M16=%s | FastTree=%d OPT-Tree(cfg=%d): T4=%s T8=%s T10=%s | fused_lm=%d 3mc=%d fp8_fast=%d cert_lm=%d\n",
                   e->eagle3 ? "EAGLE3" : (e->dspark ? "DSpark" : "OFF"),
                   e->graphs[1] ? "ON" : "OFF", e->graphs[9] ? "ON" : "OFF", e->graphs[16] ? "ON" : "OFF",
                   e->use_fasttree, e->eagle3 ? e->eagle3_nodes : e->tree_nodes,
                   e->graphs_tree[4] ? "ON" : "OFF", e->graphs_tree[8] ? "ON" : "OFF",
                   e->graphs_tree[10] ? "ON" : "OFF",
                   e->use_fused_int8_lm, e->prefill_3mc, e->use_fp8_fast, e->use_cert_lm);
            fflush(stdout);
        }
    }

    /* Optional ETAP v2 prefill tap + Top-16 logit dumper (ZERO extra VRAM when ERGO_TAP_DUMP_DIR is unset!) */
    const char *tap_dir_env = getenv("ERGO_TAP_DUMP_DIR");
    if (tap_dir_env && *tap_dir_env) {
        e->tap_dump_enabled = 1;
        snprintf(e->tap_dump_dir, sizeof(e->tap_dump_dir), "%s", tap_dir_env);
        size_t dlen = strlen(e->tap_dump_dir);
        while (dlen > 1 && e->tap_dump_dir[dlen - 1] == '/') e->tap_dump_dir[--dlen] = '\0';
        const char *min_tok_env = getenv("ERGO_TAP_MIN_TOKENS");
        e->tap_min_tokens = (min_tok_env && atoi(min_tok_env) > 0) ? atoi(min_tok_env) : 64;

        cudaError_t te = cudaSuccess;
        if (te == cudaSuccess) te = cudaMalloc(&e->d_tap_logits, 64ULL * 65536 * sizeof(float));
        if (te == cudaSuccess) te = cudaMalloc(&e->d_tap_loc, (size_t)ETAP_SLICE_MAX * sizeof(EtapTop16Shard));
        if (te == cudaSuccess) te = cudaMalloc(&e->d_tap_vals_f32, (size_t)ETAP_SLICE_MAX * 16 * sizeof(float));
        if (te == cudaSuccess) te = cudaMalloc(&e->d_tap_all, 4ULL * ETAP_SLICE_MAX * sizeof(EtapTop16Shard));
        if (cfg->rank == 0) {
            if (te == cudaSuccess) te = cudaHostAlloc(&e->h_tap_shards_pin, 4ULL * ETAP_SLICE_MAX * sizeof(EtapTop16Shard), cudaHostAllocDefault);
            if (te == cudaSuccess) te = cudaHostAlloc(&e->h_tap_aux_pin, (size_t)ETAP_AUX_PIN_M * 5 * 8192 * sizeof(uint16_t), cudaHostAllocDefault);
        }
        if (te != cudaSuccess) {
            snprintf(err_buf, err_cap, "ETAP v2 tap scratch alloc failed: %s", cudaGetErrorString(te));
            ergo_destroy(e);
            return -1;
        }
        if (cfg->rank == 0) {
            if (etap_mkdir_p(e->tap_dump_dir) != 0) {
                snprintf(err_buf, err_cap, "ETAP v2 mkdir(%s) failed: %s", e->tap_dump_dir, strerror(errno));
                ergo_destroy(e);
                return -1;
            }
            e->tap_next_seq_id = etap_scan_next_seq_id(e->tap_dump_dir);
            fprintf(stderr,
                    "[ergo-fast] ETAP v2 tap dump ENABLED: dir=%s min_tokens=%d next_seq_id=%llu (extra alloc: 16.15 MiB dev + 5.11 MiB pinned host)\n",
                    e->tap_dump_dir, e->tap_min_tokens, (unsigned long long)e->tap_next_seq_id);
            fflush(stderr);
        }
    }

    *out_engine = e;
    return 0;
}

static int forward_tokens_tp4(
    ergo_engine_t *e, const int32_t *h_tokens, int M, int start_pos,
    int compute_lm_head, int need_dspark_taps, int32_t *out_tokens, int need_full_hidden = 0,
    int32_t (*out_top4_ids)[4] = NULL, float (*out_top4_vals)[4] = NULL, int *out_has_top4 = NULL
) {
    cudaStream_t st = e->main_stream;
    int32_t h_pos[16384], h_sloc[16384], h_sglo[16384];
    int32_t seq_len = start_pos + M;
    for (int m = 0; m < M; m++) {
        h_pos[m] = start_pos + m;
        h_sloc[m] = (start_pos + m) % e->local_slots;
        h_sglo[m] = start_pos + m;
    }
    cudaMemcpyAsync(e->d_token_ids, h_tokens, M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_positions, h_pos, M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_slots_local, h_sloc, M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_slots_global, h_sglo, M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_seq_len, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice, st);

    if (compute_lm_head == 1 && M >= 1 && M <= 16 && e->graphs[M]) {
        cudaGraphLaunch(e->graphs[M], st);
    } else if (M >= 32 && (M % 16 == 0) && (e->fn_gp_v4 || e->fn_hs_pf_up) && e->fn_flash_prefill) {
        emit_prefill_64L(e, M, seq_len, compute_lm_head == 2 ? 1 : 0, need_dspark_taps, need_full_hidden, st);
    } else {
        emit_forward_64L(e, M, compute_lm_head, 0, st);
    }

    if (compute_lm_head == 0) {
        if (out_has_top4) *out_has_top4 = 0;
        return 0;
    }

    int lm_m = (compute_lm_head == 2) ? 1 : M;
    if (e->use_fused_int8_lm && !e->use_cert_lm && lm_m <= 16 && e->d_top4_all) {
        TargetTop4Shard h_t4[4 * 16];
        cudaMemcpyAsync(h_t4, e->d_top4_all, (size_t)4 * lm_m * sizeof(TargetTop4Shard), cudaMemcpyDeviceToHost, st);
        cudaError_t cerr = cudaStreamSynchronize(st);
        if (cerr != cudaSuccess) {
            fprintf(stderr, "[ergo-fast rank %d] CUDA sync error (M=%d): %s\n", e->cfg.rank, M, cudaGetErrorString(cerr));
            fflush(stderr);
        }
        ergo_int8_lm_reduce_tp4_top4_host(
            h_t4, lm_m, 4, out_tokens,
            out_top4_ids ? &out_top4_ids[0][0] : NULL,
            out_top4_vals ? &out_top4_vals[0][0] : NULL);
        if (out_has_top4) *out_has_top4 = 1;
        return 0;
    }

    ArgmaxShard h_all[4 * 16];
    cudaMemcpyAsync(h_all, e->d_argmax_all, (size_t)4 * lm_m * sizeof(ArgmaxShard), cudaMemcpyDeviceToHost, st);
    cudaError_t cerr = cudaStreamSynchronize(st);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "[ergo-fast rank %d] CUDA sync error (M=%d): %s\n", e->cfg.rank, M, cudaGetErrorString(cerr));
        fflush(stderr);
    }

    if (out_tokens) {
        for (int m = 0; m < lm_m; m++) {
            int best_r = 0;
            float best_v = h_all[0 * lm_m + m].val;
            for (int r = 1; r < 4; r++) {
                float v = h_all[r * lm_m + m].val;
                if (v > best_v) { best_v = v; best_r = r; }
            }
            out_tokens[m] = h_all[best_r * lm_m + m].id;
        }
    }
    if (out_has_top4) *out_has_top4 = 0;
    return 0;
}

static int forward_tree_tp4(
    ergo_engine_t *e, const DsTreeOut *tree, int base_pos, int32_t *out_tokens,
    int32_t (*out_top4_ids)[4] = NULL, float (*out_top4_vals)[4] = NULL, int *out_has_top4 = NULL
) {
    cudaStream_t st = e->main_stream;
    const int M = tree->num_nodes;
    e->h_v_scalars[0] = base_pos + M;
    e->h_v_scalars[1] = base_pos;
    for (int m = 0; m < M; m++) {
        e->h_v_toks[m]   = tree->tokens[m];
        e->h_v_pos[m]    = base_pos + tree->depth[m];  /* exact logical RoPE + Gumbel-Max position! */
        e->h_v_sloc[m]   = (base_pos + m) % e->local_slots;
        e->h_v_sglo[m]   = base_pos + m;
        e->h_v_mask[m]   = tree->ancestor_mask[m];
        e->h_v_depths[m] = tree->depth[m];
    }
    cudaMemcpyAsync(e->d_token_ids,    e->h_v_toks,       M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_positions,    e->h_v_pos,        M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_slots_local,  e->h_v_sloc,       M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_slots_global, e->h_v_sglo,       M * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_seq_len,      &e->h_v_scalars[0], sizeof(int32_t),    cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_base_pos,     &e->h_v_scalars[1], sizeof(int32_t),    cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_tree_mask,    e->h_v_mask,       M * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_tree_depths,  e->h_v_depths,     M * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    if (M >= 1 && M <= 16 && e->graphs_tree[M]) {
        cudaGraphLaunch(e->graphs_tree[M], st);
    } else {
        emit_forward_64L(e, M, 1, 1, st);
    }

    if (e->use_fused_int8_lm && !e->use_cert_lm && M <= 16 && e->d_top4_all) {
        cudaMemcpyAsync(e->h_v_top4, e->d_top4_all, (size_t)4 * M * sizeof(TargetTop4Shard), cudaMemcpyDeviceToHost, st);
        cudaError_t cerr = cudaStreamSynchronize(st);
        if (cerr != cudaSuccess) {
            fprintf(stderr, "[ergo-fast rank %d] CUDA tree sync error (M=%d): %s\n", e->cfg.rank, M, cudaGetErrorString(cerr));
            fflush(stderr);
        }
        ergo_int8_lm_reduce_tp4_top4_host(
            e->h_v_top4, M, 4, out_tokens,
            out_top4_ids ? &out_top4_ids[0][0] : NULL,
            out_top4_vals ? &out_top4_vals[0][0] : NULL);
        if (out_has_top4) *out_has_top4 = 1;
        return 0;
    }

    cudaMemcpyAsync(e->h_v_argmax, e->d_argmax_all, (size_t)4 * M * sizeof(ArgmaxShard), cudaMemcpyDeviceToHost, st);
    cudaError_t cerr = cudaStreamSynchronize(st);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "[ergo-fast rank %d] CUDA tree sync error (M=%d): %s\n", e->cfg.rank, M, cudaGetErrorString(cerr));
        fflush(stderr);
    }

    if (out_tokens) {
        for (int m = 0; m < M; m++) {
            int best_r = 0;
            float best_v = e->h_v_argmax[0 * M + m].val;
            for (int r = 1; r < 4; r++) {
                float v = e->h_v_argmax[r * M + m].val;
                if (v > best_v) { best_v = v; best_r = r; }
            }
            out_tokens[m] = e->h_v_argmax[best_r * M + m].id;
        }
    }
    if (out_has_top4) *out_has_top4 = 0;
    return 0;
}

static void profile_forward_64L(ergo_engine_t *e, int M) {
    cudaStream_t st = e->main_stream;
    const float eps = 1e-12f, rope_theta = 1000000.0f, routing_scale = 2.8284271247461903f;
    const int sp = (e->sp_enable && M >= 4 && (M % 4 == 0)) ? 1 : 0;
    const int M_loc = sp ? (M / 4) : M;
    const int tok_off = sp ? (e->cfg.rank * M_loc) : 0;
    const int v_start = e->cfg.rank * 65536;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    auto tic = [&]() { cudaEventRecord(ev0, st); };
    auto toc = [&](double &acc) {
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        acc += ms;
    };

    double t_emb = 0, t_wqkv = 0, t_attn = 0, t_wo = 0, t_rdma_a = 0, t_res_a = 0;
    double t_sh_rt = 0, t_moe = 0, t_rdma_m = 0, t_post_m = 0, t_lm = 0;

    tic();
    k_embed_tp4<<<M, 512, 0, st>>>(e->d_token_ids, e->weights->tok_embeddings, e->d_wo_local, v_start, 65536, 8192);
    ergo_rdma_allreduce_bf16(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, st);
    k_bf16_to_fp32<<<((size_t)M * 8192 + 255) / 256, 256, 0, st>>>(e->d_wo_red, e->d_residual, (size_t)M * 8192);
    ergo_rmsnorm_bf16(e->d_wo_red, e->weights->layers[0].attn_norm, e->d_norm_in, M, 8192, eps, st);
    toc(t_emb);

    for (int L = 0; L < ERGO_NUM_LAYERS; L++) {
        const ErgoLayerWeights &lw = e->weights->layers[L];
        const int is_local = ((L + 1) % 4 != 0) ? 1 : 0;
        const int window = is_local ? 512 : 0;
        const int max_sl = is_local ? e->local_slots : e->global_slots;
        const int32_t *d_slots = is_local ? e->d_slots_local : e->d_slots_global;
        const int attn_splits = is_local ? 1 : 24;

        tic();
        e->fn_fp8_gemv(e->d_norm_in, lw.wqkv_fp8, lw.wqkv_scale, NULL, e->d_qkv, M, 2560, 8192, st);
        if (!is_local && e->use_kv5) {
            ergo_kv5::ergo_qk_norm_kv_q5(e->d_qkv, NULL, NULL, lw.q_norm, lw.k_norm, d_slots,
                e->d_q, (uint8_t *)e->k_cache[L], (uint8_t *)e->v_cache[L],
                e->k_scale_q5[L], e->v_scale_q5[L], M, 16, 2, eps, st);
        } else {
            ergo_qk_norm_rope_kv_fp8(e->d_qkv, lw.q_norm, lw.k_norm, e->d_positions, d_slots,
                e->d_q, e->k_cache[L], e->v_cache[L], M, 16, 2, 128, is_local, rope_theta, eps, st);
        }
        toc(t_wqkv);

        tic();
        if (!is_local && e->use_kv5) {
            ergo_kv5::ergo_decode_attn_q5(e->d_q, (const uint8_t *)e->k_cache[L], (const uint8_t *)e->v_cache[L],
                e->k_scale_q5[L], e->v_scale_q5[L], e->d_seq_len, M, 16, 2,
                e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
        } else {
            ergo_decode_attn_fp8(e->d_q, e->k_cache[L], e->v_cache[L], e->d_seq_len, window,
                M, 16, 2, max_sl, e->d_attn_scratch_o, e->d_attn_scratch_lse, attn_splits, e->d_attn_out, st);
        }
        toc(t_attn);

        tic();
        e->fn_fp8_gemv(e->d_attn_out, lw.wo_fp8, lw.wo_scale, NULL, e->d_wo_local, M, 8192, 2048, st);
        toc(t_wo);

        tic();
        ergo_rdma_allreduce_bf16(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, st);
        toc(t_rdma_a);

        tic();
        ergo_residual_norm_fp32(e->d_residual, e->d_wo_red, NULL, NULL,
            lw.post_attn_norm, lw.post_attn_branch_coef, lw.post_attn_res_coef,
            lw.ffn_norm, e->d_norm_in, M, 8192, eps, st);
        toc(t_res_a);

        const float *next_norm_w = (L + 1 < ERGO_NUM_LAYERS) ? e->weights->layers[L + 1].attn_norm
                                                             : e->weights->final_norm;
        if (L == 0) {
            tic();
            e->fn_fp8_gemv(e->d_norm_in, lw.l0_up_fp8, lw.l0_up_scale, NULL, e->d_l0_up, M, 8192, 8192, st);
            ergo_relu2_bf16(e->d_l0_up, (size_t)M * 8192, st);
            e->fn_fp8_gemv(e->d_l0_up, lw.l0_down_fp8, lw.l0_down_scale, NULL, e->d_wo_local, M, 8192, 8192, st);
            ergo_rdma_allreduce_bf16(e->rdma, e->d_wo_local, e->d_wo_red, (size_t)M * 8192, st);
            ergo_residual_norm_fp32(e->d_residual, e->d_wo_red, NULL, NULL,
                lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                next_norm_w, e->d_norm_in, M, 8192, eps, st);
            toc(t_emb);
        } else {
            tic();
            launch_router_gemv(e->d_norm_in, lw.gate_kernel, e->d_router_logits, M, st);
            ergo_router_sigmoid_topk8(e->d_router_logits, lw.router_bias, e->d_topk_ids, e->d_topk_w, M, 256, routing_scale, st);
            e->fn_fp8_gemv(e->d_norm_in, lw.shared_up_fp8, lw.shared_up_scale, NULL, e->d_sh_up, M, 2048, 8192, st);
            ergo_relu2_bf16(e->d_sh_up, (size_t)M * 2048, st);
            e->fn_fp8_gemv(e->d_sh_up, lw.shared_down_fp8, lw.shared_down_scale, NULL, e->d_sh_dn, M, 8192, 2048, st);
            toc(t_sh_rt);

            tic();
            e->fn_moe_v4(
                e->d_norm_in, e->d_topk_ids, M, 8, 256, 8192, 1024,
                lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_up_bits,
                lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, lw.d_down_bits,
                lw.d_inv_scale_sq, e->d_moe_work, e->d_moe_rot, e->d_moe_act,
                e->d_routes9, e->d_sh_dn, 1, 1, 1, 1, 0, 0, st);
            toc(t_moe);

            tic();
            if (sp) ergo_rdma_reducescatter_bf16(e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M * 9 * 8192, st);
            else ergo_rdma_allreduce_bf16(e->rdma, e->d_routes9, e->d_routes9_r, (size_t)M * 9 * 8192, st);
            toc(t_rdma_m);

            tic();
            if (sp) {
                ergo_moe_routes9_combine_bf16(
                    e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                    e->d_topk_ids + (size_t)tok_off * 8, e->d_topk_w + (size_t)tok_off * 8,
                    e->d_norm_sh, M_loc, 8192, eps, st);
                ergo_rdma_allgather_bytes(e->rdma, e->d_norm_sh, e->d_moe_out, (size_t)M_loc * 8192 * 2, st);
                ergo_residual_norm_fp32(e->d_residual, e->d_moe_out, NULL, NULL,
                    lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                    next_norm_w, e->d_norm_in, M, 8192, eps, st);
            } else {
                ergo_moe_routes9_combine_bf16(
                    e->d_routes9_r, lw.shared_out_norm, lw.expert_out_norm,
                    e->d_topk_ids, e->d_topk_w, e->d_moe_out, M, 8192, eps, st);
                ergo_residual_norm_fp32(e->d_residual, e->d_moe_out, NULL, NULL,
                    lw.post_ffn_norm, lw.post_ffn_branch_coef, lw.post_ffn_res_coef,
                    next_norm_w, e->d_norm_in, M, 8192, eps, st);
            }
            toc(t_post_m);
        }
    }

    tic();
    if (e->fn_int8_gemv_fp32)
        e->fn_int8_gemv_fp32(e->d_norm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, NULL, e->d_logits, M, 65536, 8192, st);
    else
        ergo_int8_lm_head_gemv(e->d_norm_in, e->weights->lm_head_int8, e->weights->lm_head_scale, e->d_logits, M, 65536, 8192, st);
    k_local_argmax_batch<<<M, 256, 0, st>>>(e->d_logits, 65536, v_start, e->d_sample_cfg, e->d_positions, e->d_argmax_loc);
    ergo_rdma_allgather_bytes(e->rdma, e->d_argmax_loc, e->d_argmax_all, (size_t)M * sizeof(ArgmaxShard), st);
    toc(t_lm);

    if (e->cfg.rank == 0) {
        double tot = t_emb + t_wqkv + t_attn + t_wo + t_rdma_a + t_res_a + t_sh_rt + t_moe + t_rdma_m + t_post_m + t_lm;
        fprintf(stderr,
            "[PROFILE M=%d sp=%d] TOTAL=%.2f ms | emb+L0=%.2f wqkv=%.2f attn=%.2f wo=%.2f rdma_a=%.2f res_a(+AG)=%.2f sh+rt=%.2f moe_v4=%.2f rdma_m=%.2f post_m(+AG)=%.2f lm_head=%.2f\n",
            M, sp, tot, t_emb, t_wqkv, t_attn, t_wo, t_rdma_a, t_res_a, t_sh_rt, t_moe, t_rdma_m, t_post_m, t_lm);
        fflush(stderr);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

/* Exposed verify-step benchmark helper for C1 M=8 (K=7 verify) timing! */
extern "C" int ergo_bench_verify_m8(ergo_engine_t *engine, int32_t seq_id, const int32_t *tokens8, int32_t *out8, float *step_ms_out) {
    static int profiled = 0;
    double t0 = now_ms();
    int pos = engine->seq_pos[seq_id];
    forward_tokens_tp4(engine, tokens8, 8, pos, 1, 1, out8);
    if (step_ms_out) *step_ms_out = (float)(now_ms() - t0);
    if (!profiled && getenv("ERGO_PROFILE") && atoi(getenv("ERGO_PROFILE")) == 1) {
        profiled = 1;
        profile_forward_64L(engine, 8);
    }
    return 0;
}

/* Choose optimal lossless verify depth k* in [2..7] using DSpark confidence_head probabilities
 * and calibrated GB10 verify step times (M = 3..8).
 */
static int pick_adaptive_k(const float *conf_probs, float draft_ms, int max_k) {
    /* Calibrated GB10 2.2GHz Wave 3B+3C target verify ms for M = 0..8 (fp8_fast + 32-SM resnorm + non-uniform BF16 RS). */
    static const float verify_ms[9] = {0.0f, 42.5f, 48.0f, 53.5f, 59.0f, 64.5f, 70.0f, 75.5f, 81.0f};
    int best_k = 0;
    float best_tps = 1.0f / (draft_ms + verify_ms[1]);
    float cum_p = 1.0f;
    float exp_tok = 1.0f; /* bonus token always emitted */
    for (int k = 1; k <= max_k; k++) {
        cum_p *= conf_probs[k - 1];
        exp_tok += cum_p;
        float tps = exp_tok / (draft_ms + verify_ms[k + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

static void etap_seq_begin(ergo_engine_t *e, EtapSeqWriter *w, const int32_t *token_ids, int num_tokens) {
    w->active = 0;
    w->fd = -1;
    w->io_err = 0;
    if (!e->tap_dump_enabled || e->cfg.rank != 0 || num_tokens <= 0) return;

    const uint32_t T = (uint32_t)num_tokens;
    w->seq_id        = e->tap_next_seq_id;
    w->num_tokens    = T;
    w->aux_offset    = etap_align64(64ULL + 8ULL * (uint64_t)T);
    w->logits_offset = etap_align64(w->aux_offset + (uint64_t)T * 40960ULL * 2ULL);
    snprintf(w->fname, sizeof(w->fname), "etap_%06llu.etap", (unsigned long long)w->seq_id);
    snprintf(w->tmp_path, sizeof(w->tmp_path), "%s/%s.tmp", e->tap_dump_dir, w->fname);
    snprintf(w->final_path, sizeof(w->final_path), "%s/%s", e->tap_dump_dir, w->fname);

    w->fd = open(w->tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (w->fd < 0) {
        fprintf(stderr, "[ergo-fast] ETAP v2 open(%s) failed: %s\n", w->tmp_path, strerror(errno));
        fflush(stderr);
        w->io_err = 1;
        return;
    }

    EtapHeaderV2 hdr = {};
    hdr.magic         = ETAP_V2_MAGIC;
    hdr.version       = ETAP_V2_VERSION;
    hdr.num_tokens    = T;
    hdr.prompt_tokens = 0u;
    hdr.hidden_dim    = 8192u;
    hdr.num_taps      = 5u;
    hdr.topk          = 16u;
    hdr.category_id   = 0u;
    hdr.flags         = (1u << 0) | (1u << 1); /* has_topk | vals_are_fp16 */
    hdr.aux_offset    = w->aux_offset;
    hdr.logits_offset = w->logits_offset;
    hdr.reserved      = 0ULL;

    if (etap_pwrite_all(w->fd, &hdr, sizeof(hdr), 0) != 0 ||
        etap_pwrite_all(w->fd, token_ids, (size_t)T * sizeof(int32_t), 64) != 0) {
        fprintf(stderr, "[ergo-fast] ETAP v2 header write failed (%s): %s\n", w->tmp_path, strerror(errno));
        fflush(stderr);
        close(w->fd);
        unlink(w->tmp_path);
        w->fd = -1;
        w->io_err = 1;
        return;
    }

    w->target_next_ids.assign(T, 0);
    w->top16_ids.assign((size_t)T * 16ULL, 0);
    w->top16_vals_u16.assign((size_t)T * 16ULL, 0);
    w->lse.assign(T, 0.0f);
    w->active = 1;
}

/* Exact 4-rank TP4 Top-16 + LSE merge on Rank 0 (guarantees exact F32 argmax at k=0 and monotonic FP16 top-16). */
static inline void etap_merge_4ranks_token(
    const EtapTop16Shard *shards_4x_sc, /* [4, sc] */
    int sc,
    int t_local,
    int32_t *out_target_next_id,
    int32_t *out_top16_ids,
    uint16_t *out_top16_vals_u16,
    float *out_lse
) {
    /* 1. Exact global logsumexp across all 262,144 vocab entries */
    float M = shards_4x_sc[0 * sc + t_local].max_v;
    for (int r = 1; r < 4; r++) {
        float mr = shards_4x_sc[r * sc + t_local].max_v;
        if (mr > M) M = mr;
    }
    double sum_e = 0.0;
    for (int r = 0; r < 4; r++) {
        const EtapTop16Shard &sr = shards_4x_sc[r * sc + t_local];
        if (sr.sum_exp > 0.0f) {
            sum_e += (double)sr.sum_exp * exp((double)sr.max_v - (double)M);
        }
    }
    *out_lse = (float)((double)M + log(sum_e > 1e-30 ? sum_e : 1e-30));

    /* 2. Exact 4-way merge of 4 sorted descending 16-element lists (exact F32 max_v tie-break at k=0!) */
    int ptr[4] = {0, 0, 0, 0};
    for (int k = 0; k < 16; k++) {
        int best_r = -1;
        float best_v = -INFINITY;
        int32_t best_id = 0x7fffffff;
        uint16_t best_hbits = 0;
        for (int r = 0; r < 4; r++) {
            if (ptr[r] < 16) {
                const EtapTop16Shard &sr = shards_4x_sc[r * sc + t_local];
                float v = (k == 0) ? sr.max_v : __half2float(sr.vals[ptr[r]]);
                int32_t id = sr.ids[ptr[r]];
                if (best_r < 0 || v > best_v || (v == best_v && id < best_id)) {
                    best_r = r;
                    best_v = v;
                    best_id = id;
                    memcpy(&best_hbits, &sr.vals[ptr[r]], sizeof(uint16_t));
                }
            }
        }
        out_top16_ids[k]      = best_id;
        out_top16_vals_u16[k] = best_hbits;
        ptr[best_r]++;
    }
    *out_target_next_id = out_top16_ids[0];
}

/* Dump exact Top-16 logits + exact LSE + 5-layer BF16 aux taps for a completed prefill chunk [0..m).
 * Must be called IMMEDIATELY after forward_tokens_tp4 (while e->d_norm_in & e->d_aux_5x8192 are intact!)
 * and BEFORE dspark_ingest_context_fast (which reuses e->d_norm_in as scratch). */
static void etap_dump_prefill_chunk(
    ergo_engine_t *e,
    EtapSeqWriter *w,
    int m,
    int chunk_start_pos,
    cudaStream_t st
) {
    const int v_start = e->cfg.rank * 65536;
    const int8_t *w_int8 = e->weights->lm_head_int8;
    const float *w_scale = e->weights->lm_head_scale;
    const float alpha = 1.0f, beta = 0.0f;

    for (int s0 = 0; s0 < m; s0 += ETAP_SLICE_MAX) {
        const int sc = (m - s0 < ETAP_SLICE_MAX) ? (m - s0) : ETAP_SLICE_MAX;
        const __nv_bfloat16 *h_in = e->d_norm_in + (size_t)s0 * 8192;

        if (sc <= 32) {
            /* Fast exact INT8 GEMV in <=16-row sub-batches (or <=8 fallback) for small slices */
            int step = e->fn_int8_gemv_fp32 ? 16 : 8;
            for (int sub = 0; sub < sc; sub += step) {
                int cnt = (sc - sub < step) ? (sc - sub) : step;
                const __nv_bfloat16 *x_sub = h_in + (size_t)sub * 8192;
                float *out_sub = e->d_tap_logits + (size_t)sub * 65536;
                if (e->fn_int8_gemv_fp32) {
                    e->fn_int8_gemv_fp32(x_sub, w_int8, w_scale, NULL, out_sub, cnt, 65536, 8192, st);
                } else {
                    ergo_int8_lm_head_gemv(x_sub, w_int8, w_scale, out_sub, cnt, 65536, 8192, st);
                }
            }
            k_tap_local_top16_lse_tile<<<sc, 256, 0, st>>>(
                e->d_tap_logits, NULL, 65536, v_start, 0, e->d_tap_loc, e->d_tap_vals_f32);
        } else {
            /* High-throughput Tensor Core tiled INT8->BF16 (lossless!) GEMM: 8 tiles x N=8192 (~0.045 ms/tok!) */
            cublasSetStream(e->cublas, st);
            for (int ti = 0; ti < 8; ti++) {
                const int n0 = ti * ETAP_LM_NTILE;
                k_dequant_int8_to_bf16_raw<<<1024, 256, 0, st>>>(
                    w_int8 + (size_t)n0 * 8192, e->d_w_bf16, (size_t)ETAP_LM_NTILE * 8192ULL);
                cublasGemmEx(
                    e->cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    ETAP_LM_NTILE, sc, 8192,
                    &alpha,
                    e->d_w_bf16, CUDA_R_16BF, 8192,
                    h_in,        CUDA_R_16BF, 8192,
                    &beta,
                    e->d_tap_logits, CUDA_R_32F, ETAP_LM_NTILE,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_tap_local_top16_lse_tile<<<sc, 256, 0, st>>>(
                    e->d_tap_logits, w_scale + n0, ETAP_LM_NTILE, v_start + n0,
                    (ti > 0) ? 1 : 0, e->d_tap_loc, e->d_tap_vals_f32);
            }
        }

        /* Single 1-hop RDMA AllGather of [sc] EtapTop16Shard (<= 28 KiB/rank -> ~20 us!) */
        ergo_rdma_allgather_bytes(
            e->rdma, e->d_tap_loc, e->d_tap_all, (size_t)sc * sizeof(EtapTop16Shard), st);

        if (e->cfg.rank == 0 && w->active && !w->io_err) {
            cudaMemcpyAsync(
                e->h_tap_shards_pin, e->d_tap_all,
                (size_t)4 * sc * sizeof(EtapTop16Shard), cudaMemcpyDeviceToHost, st);
            cudaError_t cerr = cudaStreamSynchronize(st);
            if (cerr != cudaSuccess) {
                fprintf(stderr, "[ergo-fast] ETAP v2 CUDA sync error: %s\n", cudaGetErrorString(cerr));
                fflush(stderr);
                w->io_err = 1;
                continue;
            }
            for (int t = 0; t < sc; t++) {
                const size_t gpos = (size_t)chunk_start_pos + (size_t)s0 + (size_t)t;
                etap_merge_4ranks_token(
                    e->h_tap_shards_pin, sc, t,
                    &w->target_next_ids[gpos],
                    &w->top16_ids[gpos * 16ULL],
                    &w->top16_vals_u16[gpos * 16ULL],
                    &w->lse[gpos]);
            }
            /* Stream aux_5x8192 [sc, 40960] BF16 -> pinned 5 MiB host buffer -> disk */
            for (int a0 = 0; a0 < sc; a0 += ETAP_AUX_PIN_M) {
                const int ac = (sc - a0 < ETAP_AUX_PIN_M) ? (sc - a0) : ETAP_AUX_PIN_M;
                const size_t nbytes = (size_t)ac * 40960ULL * sizeof(uint16_t);
                cudaMemcpyAsync(
                    e->h_tap_aux_pin,
                    e->d_aux_5x8192 + (size_t)(s0 + a0) * 40960ULL,
                    nbytes, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                const off_t foff = (off_t)(w->aux_offset + ((uint64_t)chunk_start_pos + (uint64_t)(s0 + a0)) * 81920ULL);
                if (etap_pwrite_all(w->fd, e->h_tap_aux_pin, nbytes, foff) != 0) {
                    fprintf(stderr, "[ergo-fast] ETAP v2 aux write failed: %s\n", strerror(errno));
                    fflush(stderr);
                    w->io_err = 1;
                    break;
                }
            }
        }
    }
}

static void etap_seq_finish(ergo_engine_t *e, EtapSeqWriter *w) {
    if (!w->active) return;
    w->active = 0;
    const uint64_t T = (uint64_t)w->num_tokens;
    int ok = !w->io_err;

    if (ok) {
        const uint64_t tgt_off = 64ULL + 4ULL * T;
        if (etap_pwrite_all(w->fd, w->target_next_ids.data(), (size_t)(4ULL * T), (off_t)tgt_off) != 0) ok = 0;
    }
    if (ok) {
        const uint64_t pad_start = 64ULL + 8ULL * T;
        if (w->aux_offset > pad_start) {
            uint8_t zeros[64] = {};
            if (etap_pwrite_all(w->fd, zeros, (size_t)(w->aux_offset - pad_start), (off_t)pad_start) != 0) ok = 0;
        }
    }
    if (ok) {
        const uint64_t aux_end = w->aux_offset + 81920ULL * T;
        if (w->logits_offset > aux_end) {
            uint8_t zeros[64] = {};
            if (etap_pwrite_all(w->fd, zeros, (size_t)(w->logits_offset - aux_end), (off_t)aux_end) != 0) ok = 0;
        }
    }
    if (ok) {
        const uint64_t ids_bytes  = 64ULL * T;
        const uint64_t vals_bytes = 32ULL * T;
        const uint64_t lse_bytes  = 4ULL * T;
        if (etap_pwrite_all(w->fd, w->top16_ids.data(),      (size_t)ids_bytes,  (off_t)w->logits_offset) != 0 ||
            etap_pwrite_all(w->fd, w->top16_vals_u16.data(), (size_t)vals_bytes, (off_t)(w->logits_offset + ids_bytes)) != 0 ||
            etap_pwrite_all(w->fd, w->lse.data(),            (size_t)lse_bytes,  (off_t)(w->logits_offset + ids_bytes + vals_bytes)) != 0) {
            ok = 0;
        }
    }

    if (close(w->fd) != 0) ok = 0;
    w->fd = -1;

    if (!ok) {
        unlink(w->tmp_path);
        fprintf(stderr, "[ergo-fast] ETAP v2 sequence %llu aborted on write error\n", (unsigned long long)w->seq_id);
        fflush(stderr);
        return;
    }

    if (rename(w->tmp_path, w->final_path) != 0) {
        fprintf(stderr, "[ergo-fast] ETAP v2 rename(%s -> %s) failed: %s\n", w->tmp_path, w->final_path, strerror(errno));
        fflush(stderr);
        unlink(w->tmp_path);
        return;
    }

    /* Append JSON record to manifest.jsonl only AFTER atomic rename succeeds */
    char mpath[600];
    snprintf(mpath, sizeof(mpath), "%s/manifest.jsonl", e->tap_dump_dir);
    FILE *mf = fopen(mpath, "a");
    if (mf) {
        const char *split = ((w->seq_id % 10ULL) == 9ULL) ? "val" : "train";
        fprintf(mf,
                "{\"file\":\"%s\",\"seq_id\":%llu,\"num_tokens\":%u,\"prompt_tokens\":0,\"category_id\":0,\"split\":\"%s\"}\n",
                w->fname, (unsigned long long)w->seq_id, w->num_tokens, split);
        fclose(mf);
    } else {
        fprintf(stderr, "[ergo-fast] ETAP v2 manifest append(%s) failed: %s\n", mpath, strerror(errno));
        fflush(stderr);
    }

    e->tap_next_seq_id = w->seq_id + 1ULL;
    e->tap_total_seqs += 1ULL;
    e->tap_total_tokens += T;
    if (e->tap_total_seqs == 1ULL || (e->tap_total_seqs % 10ULL) == 0ULL) {
        fprintf(stderr, "[ergo-fast] ETAP v2 dumped %s (T=%u) | total_seqs=%llu total_tokens=%llu\n",
                w->fname, w->num_tokens, (unsigned long long)e->tap_total_seqs, (unsigned long long)e->tap_total_tokens);
        fflush(stderr);
    }
}

int ergo_prefill(ergo_engine_t *engine, const ergo_prefill_req_t *req, int32_t *first_token_out, float *prefill_ms_out) {
    if (engine->use_rpc && engine->cfg.rank == 0) {
        ErgoRpcMsg msg = {};
        msg.cmd = RPC_CMD_PREFILL;
        msg.seq_id = req->seq_id;
        msg.pos_offset = req->pos_offset;
        msg.num_tokens = req->num_tokens;
        ergo_rpc_bcast(&engine->rpc, &msg, req->token_ids, (size_t)req->num_tokens * sizeof(int32_t));
    }

    double t0 = now_ms();
    SampleCfg zcfg = {0.0f, 0, 0ULL};
    cudaMemcpyAsync(engine->d_sample_cfg, &zcfg, sizeof(SampleCfg), cudaMemcpyHostToDevice, engine->main_stream);

    const int do_tap_dump = (engine->tap_dump_enabled && req->num_tokens >= engine->tap_min_tokens) ? 1 : 0;
    int pos = do_tap_dump ? 0 : req->pos_offset;
    int rem = req->num_tokens - pos;
    int32_t first_tok = 0;
    int default_chunk = 64;
    if (engine->fn_gp_v4 && engine->fn_flash_prefill) {
        if (engine->prefill_nvfp4) {
            default_chunk = engine->prefill_3mc ? 16384 : (engine->prefill_2mc ? 10240 : 5120);
        } else {
            default_chunk = engine->prefill_3mc ? 9216  : (engine->prefill_2mc ? 4096  : 2048);
        }
    }
    const int env_chunk = (getenv("ERGO_PREFILL_CHUNK") && atoi(getenv("ERGO_PREFILL_CHUNK")) >= 32)
        ? atoi(getenv("ERGO_PREFILL_CHUNK")) : default_chunk;
    const int CHUNK = (env_chunk > engine->max_m) ? engine->max_m : env_chunk;
    const int pf_prof = (getenv("ERGO_PREFILL_PROFILE") && atoi(getenv("ERGO_PREFILL_PROFILE")) >= 1) ? 1 : 0;
    if (engine->sam && pos == 0) engine->sam->reset();
    if (pos == 0) {
        engine->rr_tracker.reset();
        engine->conf_cal.reset();
        engine->last_anchor_prev = -1;
    }
    /* Ensure any in-flight async EAGLE-3 decode ingest finishes reading h_ingest_pos before prefill ingests! */
    if (engine->eagle3) cudaStreamSynchronize(engine->main_stream);

    EtapSeqWriter tap_seq = {};
    if (do_tap_dump) {
        etap_seq_begin(engine, &tap_seq, req->token_ids, req->num_tokens);
    }

    while (rem > 0) {
        /* Wave 5A-3: Zero-tail 16-aligned chunking (e.g. 32768 -> 16384+16384; 18432 -> 9216+9216)! */
        int m = ergo_choose_prefill_chunk(rem, CHUNK, engine->prefill_3mc, engine->prefill_2mc);
        int is_last = (rem == m) ? 1 : 0;
        int use_graph_tail = (m >= 1 && m <= 16 && engine->graphs[m]) ? 1 : 0;
        int need_dspark = (engine->dspark && (pos + m > req->num_tokens - DSPARK_SW_SLOTS)) ? 1 : 0;
        int need_eagle3 = (engine->eagle3 && (pos + m > req->num_tokens - EAGLE3_SW_SLOTS)) ? 1 : 0;
        int need_taps = (need_dspark || need_eagle3 || do_tap_dump) ? 1 : 0;
        double tc0 = pf_prof ? now_ms() : 0.0;
        int32_t tail_out[16];
        if (use_graph_tail) {
            forward_tokens_tp4(engine, req->token_ids + pos, m, pos, 1, need_taps, tail_out, do_tap_dump);
            if (is_last) first_tok = tail_out[m - 1];
        } else {
            forward_tokens_tp4(engine, req->token_ids + pos, m, pos, is_last ? 2 : 0, need_taps, is_last ? &first_tok : NULL, do_tap_dump);
        }
        if (do_tap_dump) {
            etap_dump_prefill_chunk(engine, &tap_seq, m, pos, engine->main_stream);
        }
        if (pf_prof) cudaStreamSynchronize(engine->main_stream);
        double tc1 = pf_prof ? now_ms() : 0.0;
        /* Only ingest DSpark / EAGLE-3 context KV for tokens inside the 32,768-token sliding window! */
        if (need_dspark) {
            int sw_start = req->num_tokens - DSPARK_SW_SLOTS;
            if (sw_start < 0) sw_start = 0;
            int skip = (pos < sw_start) ? (sw_start - pos) : 0;
            int ingest_rows = m - skip;
            int ingest_start_pos = pos + skip;
            dspark_ingest_context_fast(
                engine->dspark,
                engine->cublas_lt,
                engine->d_lt_ws,
                32ULL * 1024 * 1024,
                (__nv_fp8_e4m3 *)engine->d_w_bf16,
                engine->d_x_scale,
                engine->d_wo_local,
                engine->d_norm_in,
                engine->d_x_fp8,
                engine->d_sh_scale,
                engine->d_aux_5x8192 + (size_t)skip * 40960ULL,
                ingest_rows, ingest_start_pos, engine->main_stream);
            /* Wave 8D: fast path (>64 rows) passes start_pos by value -> zero host sync!
             * Flush first_tok immediately while DSpark KV ingest completes asynchronously on main_stream. */
            if (ingest_rows <= 64 || pf_prof) {
                cudaStreamSynchronize(engine->main_stream);
            }
        } else if (need_eagle3) {
            int sw_start = req->num_tokens - EAGLE3_SW_SLOTS;
            if (sw_start < 0) sw_start = 0;
            int skip = (pos < sw_start) ? (sw_start - pos) : 0;
            int ingest_rows = m - skip;
            int ingest_start_pos = pos + skip;
            eagle3_ingest_context(
                engine->eagle3,
                engine->d_aux_5x8192 + (size_t)skip * 40960ULL,
                ingest_rows,
                ingest_start_pos,
                engine->main_stream);
            cudaStreamSynchronize(engine->main_stream);
        }
        double tc2 = pf_prof ? now_ms() : 0.0;
        if (pf_prof && engine->cfg.rank == 0 && m >= 1024) {
            fprintf(stderr, "[PF_CHUNK m=%d pos=%d] fwd=%.1fms (%.0f tok/s) dspark=%.1fms tot=%.1fms (%.0f tok/s)\n",
                    m, pos, tc1 - tc0, m * 1000.0 / (tc1 - tc0), tc2 - tc1, tc2 - tc0, m * 1000.0 / (tc2 - tc0));
            fflush(stderr);
        }
        if (engine->sam) engine->sam->push_batch(req->token_ids + pos, m);
        pos += m;
        rem -= m;
    }
    if (do_tap_dump) {
        etap_seq_finish(engine, &tap_seq);
    }
    if (req->num_tokens >= 1) engine->last_anchor_prev = req->token_ids[req->num_tokens - 1];
    engine->seq_pos[req->seq_id] = pos;
    engine->stats.total_prefill_tokens += (uint64_t)(req->num_tokens - req->pos_offset);
    if (first_token_out) *first_token_out = first_tok;
    if (prefill_ms_out) *prefill_ms_out = (float)(now_ms() - t0);
    return 0;
}

static void log_eagle3_spec_stats(const ergo_engine_t *e, const char *tag) {
    if (!e || !e->spec_stats || e->cfg.rank != 0 || e->e3_steps == 0) return;
    double n = (double)e->e3_steps;
    fprintf(stderr,
            "[ergo-fast][EAGLE-3 %s] steps=%llu | eagle3_draft_ms=%.2f ms | avg_accepted=%.2f (emit=%.2f tok/step) | "
            "spine_hit_rate=%.1f%% | tree_bonus_rate=%.1f%% (+%llu bonus tok, zero_compact=%.1f%%) | sam_hits=%llu\n",
            tag,
            (unsigned long long)e->e3_steps,
            e->e3_draft_ms_sum / n,
            (double)e->e3_acc_sum / n,
            (double)e->e3_emit_sum / n,
            100.0 * (double)e->e3_spine_hit_steps / n,
            100.0 * (double)e->e3_tree_bonus_steps / n,
            (unsigned long long)e->e3_tree_bonus_toks,
            100.0 * (double)e->e3_zero_compact_steps / n,
            (unsigned long long)e->e3_sam_steps);
    fflush(stderr);
}

int ergo_decode_step(ergo_engine_t *engine, const ergo_decode_req_t *req, ergo_decode_out_t *out) {
    if (engine->use_rpc && engine->cfg.rank == 0) {
        ErgoRpcMsg msg = {};
        msg.cmd = RPC_CMD_DECODE;
        msg.seq_id = req->seq_id;
        msg.last_token_id = req->last_token_id;
        msg.temperature = req->temperature;
        msg.top_p = req->top_p;
        msg.rng_seed = req->rng_seed;
        ergo_rpc_bcast(&engine->rpc, &msg, NULL, 0);
    }

    double t0 = now_ms();
    int pos = engine->seq_pos[req->seq_id];
    int32_t anchor = req->last_token_id;

    SampleCfg scfg;
    scfg.inv_temp = (req->temperature > 0.01f) ? (1.0f / req->temperature) : 0.0f;
    scfg.base_pos = pos;
    scfg.seed = req->rng_seed;
    cudaMemcpyAsync(engine->d_sample_cfg, &scfg, sizeof(SampleCfg), cudaMemcpyHostToDevice, engine->main_stream);

    if ((!engine->dspark && !engine->eagle3) || engine->cfg.spec_k == 0) {
        int32_t next_tok = 0;
        forward_tokens_tp4(engine, &anchor, 1, pos, 1, 1, &next_tok);
        engine->seq_pos[req->seq_id] = pos + 1;
        engine->stats.total_decode_tokens += 1;
        out->num_accepted = 1;
        out->tokens[0] = next_tok;
        out->step_ms = (float)(now_ms() - t0);
        out->rdma_ms = 0.0f;
        return 0;
    }

    /* Push anchor token into SAM (exact lockstep across all 4 ranks!) */
    if (engine->sam) engine->sam->push(anchor);

    int max_k = (int)engine->cfg.spec_k;
    if (max_k >= 7 && engine->dspark && engine->fixed_k == 0) max_k = DSPARK_MAX_K; /* unlock DSpark native block_size=8! */
    if (max_k > DSPARK_MAX_K) max_k = DSPARK_MAX_K;

    int32_t draft_toks[16] = {0};
    float conf_probs[8] = {0};
    float draft_ms = 0.0f;
    int k_use = 0;
    int is_sam_hit = 0;

    /* 1. Try zero-cost CPU Suffix Automaton strong copy-draft first (extended K <= 15, 0.0 ms GPU draft!) */
    if (engine->sam && engine->use_sam) {
        int sam_cap = (engine->graphs[16] != NULL) ? 15 : ((max_k > 7) ? 7 : max_k);
        k_use = engine->sam->propose(draft_toks, sam_cap, 5);
        if (k_use > 0) is_sam_hit = 1;
    }

    /* 1B. Standalone 1-Layer Autoregressive EAGLE-3 Spine-First OPT-Tree (100% lossless on Target!) */
    if (k_use == 0 && engine->eagle3 != NULL) {
        int32_t graft_toks[4] = {0};
        int num_graft = 0;
        if (engine->sam && engine->use_sam_graft) {
            DsSamGraft gv4 = engine->sam->propose_graft_v4(-1, -1);
            num_graft = gv4.num_toks;
            for (int gi = 0; gi < num_graft && gi < 4; gi++) graft_toks[gi] = gv4.toks[gi];
        }

        DsTreeOut tree = {};
        eagle3_propose_tree(
            engine->eagle3, anchor, pos, engine->eagle3_nodes,
            num_graft > 0 ? graft_toks : NULL, num_graft,
            &tree, &draft_ms, engine->main_stream);

        int32_t verify_out[16] = {0};
        int32_t top4_ids[16][4];
        float   top4_vals[16][4];
        int     has_top4 = 0;
        forward_tree_tp4(engine, &tree, pos, verify_out, top4_ids, top4_vals, &has_top4);

        /* Zero-cost Target-Logit Token Recycling on ALL M verified tree nodes (accepted + rejected!) */
        if (engine->sam && has_top4) {
            for (int m = 0; m < tree.num_nodes; m++) {
                int prev_t = (m == 0) ? engine->last_anchor_prev : tree.tokens[tree.parent[m]];
                engine->sam->observe_target_top4(prev_t, tree.tokens[m], top4_ids[m], top4_vals[m], 4);
            }
        }

        /* Exact 100% lossless greedy / Gumbel-Max coupled tree walk from root node 0!
         * Note: forward_tree_tp4 computes exact target draws at logical position base_pos + depth[m],
         * so matching verify_out[cur] == tree.tokens[j] is 100% mathematically lossless for BOTH T=0 and T>0! */
        int32_t path_idx[16];
        path_idx[0] = 0;
        int cur = 0;
        int acc = 0;
        int32_t pred = verify_out[0];
        while (acc < 15) {
            int match = -1;
            for (int j = cur + 1; j < tree.num_nodes; j++) {
                if (tree.parent[j] == cur && tree.tokens[j] == pred) {
                    match = j;
                    break;
                }
            }
            if (match < 0) break;
            out->tokens[acc++] = pred;
            path_idx[acc] = match;
            cur = match;
            pred = verify_out[cur];
        }
        out->tokens[acc] = pred;
        int n_emit = acc + 1;

        static int e3_dbg = -1;
        if (e3_dbg < 0) e3_dbg = (getenv("ERGO_E3_DEBUG") && atoi(getenv("ERGO_E3_DEBUG")) > 0) ? atoi(getenv("ERGO_E3_DEBUG")) : 0;
        if (e3_dbg > 0 && engine->cfg.rank == 0 && engine->e3_steps < (uint64_t)e3_dbg) {
            fprintf(stderr, "[E3DBG step=%llu pos=%d anc=%d ver0=%d acc=%d M=%d] ",
                    (unsigned long long)engine->e3_steps, pos, anchor, verify_out[0], acc, tree.num_nodes);
            for (int m = 1; m < tree.num_nodes && m < 8; m++) {
                fprintf(stderr, "n%d(p%d,d%d)=%d:%.2f ", m, tree.parent[m], tree.depth[m], tree.tokens[m], tree.node_prob[m]);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }

        bool need_compact = false;
        int bonus_toks = 0;
        for (int i = 0; i < n_emit; i++) {
            if (path_idx[i] != i) {
                need_compact = true;
                bonus_toks++;
            }
        }
        if (need_compact) {
            cudaMemcpyAsync(engine->d_path_idx, path_idx, (size_t)n_emit * sizeof(int32_t),
                            cudaMemcpyHostToDevice, engine->main_stream);
            if (engine->use_kv5) {
                ergo_kv5::ergo_kv_compact_accepted_64L_q5(
                    (void *const *)engine->d_k_caches_dev, (void *const *)engine->d_v_caches_dev,
                    engine->d_k_scales_q5_dev, engine->d_v_scales_q5_dev, engine->d_path_idx,
                    n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
            } else {
                ergo_kv_compact_accepted_64L(
                    engine->d_k_caches_dev, engine->d_v_caches_dev, engine->d_path_idx,
                    n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
            }
            ergo_aux_compact_accepted(engine->d_aux_5x8192, engine->d_path_idx, n_emit, engine->main_stream);
        }

        eagle3_ingest_context(engine->eagle3, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
        if (engine->sam && acc > 0) engine->sam->push_batch(out->tokens, acc);
        engine->last_anchor_prev = (acc > 0) ? out->tokens[acc - 1] : anchor;

        engine->seq_pos[req->seq_id] = pos + n_emit;
        engine->stats.total_decode_tokens += (uint64_t)n_emit;
        engine->stats.total_spec_drafted += (uint64_t)(tree.num_nodes - 1);
        engine->stats.total_spec_accepted += (uint64_t)acc;

        engine->e3_steps += 1ULL;
        engine->e3_acc_sum += (uint64_t)acc;
        engine->e3_emit_sum += (uint64_t)n_emit;
        engine->e3_draft_ms_sum += (double)draft_ms;
        if (!need_compact) {
            engine->e3_zero_compact_steps += 1ULL;
            if (acc > 0) engine->e3_spine_hit_steps += 1ULL;
        } else {
            engine->e3_tree_bonus_steps += 1ULL;
            engine->e3_tree_bonus_toks += (uint64_t)bonus_toks;
        }
        if (engine->spec_stats && (engine->e3_steps % 32ULL) == 0ULL) {
            log_eagle3_spec_stats(engine, "live");
        }

        out->num_accepted = n_emit;
        out->step_ms = (float)(now_ms() - t0);
        out->rdma_ms = draft_ms;
        return 0;
    }

    /* 2A. Wave 5A-2: Single-CUDA-Graph Hybrid Spine-First FastTree + Target-Logit Token Recycling! */
    if (k_use == 0 && engine->dspark != NULL && engine->use_fasttree && !engine->use_tree && engine->fixed_k == 0) {
        DsSamGraft graft = {};
        if (engine->sam && engine->use_sam_graft) {
            graft = engine->sam->propose_graft_v4(-1, -1);
        }
        DsHybridPlan plan = {};
        dspark_propose_fasttree(
            engine->dspark, anchor, pos, max_k,
            (graft.num_toks > 0) ? &graft : NULL,
            pos, &engine->rr_tracker, engine->conf_cal.scale(),
            &plan, engine->main_stream);
        draft_ms = plan.draft_ms;

        int32_t verify_out[16] = {0};
        int32_t top4_ids[16][4];
        float   top4_vals[16][4];
        int     has_top4 = 0;

        if (!plan.use_tree) {
            const int M = plan.linear_k + 1;
            forward_tokens_tp4(engine, plan.tokens, M, pos, 1, 1, verify_out, 0, top4_ids, top4_vals, &has_top4);

            if (engine->sam && has_top4) {
                for (int m = 0; m < M; m++) {
                    int prev_t = (m == 0) ? engine->last_anchor_prev : plan.tokens[m - 1];
                    engine->sam->observe_target_top4(prev_t, plan.tokens[m], top4_ids[m], top4_vals[m], 4);
                }
            }

            int acc = 0;
            for (int i = 0; i < plan.linear_k; i++) {
                if (verify_out[i] == plan.tokens[i + 1]) { out->tokens[i] = plan.tokens[i + 1]; acc++; }
                else break;
            }
            out->tokens[acc] = verify_out[acc];
            const int n_emit = acc + 1;

            dspark_ingest_context(engine->dspark, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
            if (engine->sam && acc > 0) engine->sam->push_batch(out->tokens, acc);
            engine->last_anchor_prev = (acc > 0) ? out->tokens[acc - 1] : anchor;
            if (plan.linear_k >= 1) engine->conf_cal.observe(acc > 0 ? 1 : 0, plan.pred_conf0);
            engine->rr_tracker.observe(n_emit, M, pos, false, 2.5f);

            engine->seq_pos[req->seq_id] = pos + n_emit;
            engine->stats.total_decode_tokens += (uint64_t)n_emit;
            engine->stats.total_spec_drafted  += (uint64_t)plan.linear_k;
            engine->stats.total_spec_accepted += (uint64_t)acc;
            out->num_accepted = n_emit;
            out->step_ms = (float)(now_ms() - t0);
            out->rdma_ms = draft_ms;
            return 0;
        } else {
            DsTreeOut tree = {};
            tree.num_nodes = plan.num_nodes;
            memcpy(tree.tokens,        plan.tokens,        sizeof(tree.tokens));
            memcpy(tree.parent,        plan.parent,        sizeof(tree.parent));
            memcpy(tree.depth,         plan.depth,         sizeof(tree.depth));
            memcpy(tree.ancestor_mask, plan.ancestor_mask, sizeof(tree.ancestor_mask));
            memcpy(tree.node_prob,     plan.node_prob,     sizeof(tree.node_prob));

            forward_tree_tp4(engine, &tree, pos, verify_out, top4_ids, top4_vals, &has_top4);

            if (engine->sam && has_top4) {
                for (int m = 0; m < tree.num_nodes; m++) {
                    int prev_t = (m == 0) ? engine->last_anchor_prev : tree.tokens[tree.parent[m]];
                    engine->sam->observe_target_top4(prev_t, tree.tokens[m], top4_ids[m], top4_vals[m], 4);
                }
            }

            int32_t path_idx[16];
            path_idx[0] = 0;
            int cur = 0, acc = 0;
            int32_t pred = verify_out[0];
            while (acc < max_k) {
                int match = -1;
                for (int j = cur + 1; j < tree.num_nodes; j++) {
                    if (tree.parent[j] == cur && tree.tokens[j] == pred) { match = j; break; }
                }
                if (match < 0) break;
                out->tokens[acc++] = pred;
                path_idx[acc] = match;
                cur = match;
                pred = verify_out[cur];
            }
            out->tokens[acc] = pred;
            const int n_emit = acc + 1;

            bool need_compact = false;
            for (int i = 0; i < n_emit; i++) {
                if (path_idx[i] != i) { need_compact = true; break; }
            }
            if (need_compact) {
                cudaMemcpyAsync(engine->d_path_idx, path_idx, (size_t)n_emit * sizeof(int32_t),
                                cudaMemcpyHostToDevice, engine->main_stream);
                if (engine->use_kv5) {
                    ergo_kv5::ergo_kv_compact_accepted_64L_q5(
                        (void *const *)engine->d_k_caches_dev, (void *const *)engine->d_v_caches_dev,
                        engine->d_k_scales_q5_dev, engine->d_v_scales_q5_dev, engine->d_path_idx,
                        n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
                } else {
                    ergo_kv_compact_accepted_64L(
                        engine->d_k_caches_dev, engine->d_v_caches_dev, engine->d_path_idx,
                        n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
                }
                ergo_aux_compact_accepted(engine->d_aux_5x8192, engine->d_path_idx, n_emit, engine->main_stream);
            }

            dspark_ingest_context(engine->dspark, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
            if (engine->sam && acc > 0) engine->sam->push_batch(out->tokens, acc);
            engine->last_anchor_prev = (acc > 0) ? out->tokens[acc - 1] : anchor;
            engine->conf_cal.observe((verify_out[0] == tree.tokens[1]) ? 1 : 0, plan.pred_conf0);
            engine->rr_tracker.observe(n_emit, tree.num_nodes, pos, true, 1.5f,
                                   dspark_predict_verify_ms(engine->dspark, tree.num_nodes, pos));

            engine->seq_pos[req->seq_id] = pos + n_emit;
            engine->stats.total_decode_tokens += (uint64_t)n_emit;
            engine->stats.total_spec_drafted  += (uint64_t)(tree.num_nodes - 1);
            engine->stats.total_spec_accepted += (uint64_t)acc;
            out->num_accepted = n_emit;
            out->step_ms = (float)(now_ms() - t0);
            out->rdma_ms = draft_ms;
            return 0;
        }
    }

    /* 2. Wave 2A / Wave 10 Stage 1: Zero-Training Adaptive / Fixed Markov OPT-Tree + 1-Sync GPU Frontier + RLS + rotS8 KV + 5 emit fixes! */
    if (k_use == 0 && engine->use_tree) {
        static int use_w10_ds = -1;
        if (use_w10_ds < 0) use_w10_ds = (getenv("ERGO_W10_DSPARK") && atoi(getenv("ERGO_W10_DSPARK")) == 0) ? 0 : 1;

        DsTreeOut tree = {};
        if (use_w10_ds) {
            DsSamGraftExt gext = {};
            if (engine->sam && engine->use_sam_graft) {
                gext.num_toks = engine->sam->propose_graft_v10(
                    gext.toks, gext.priors, 8, &gext.is_chain, &gext.source, &gext.prior_p, -1, -1);
            }
            dspark_propose_tree_v10(
                engine->dspark, anchor, pos, engine->tree_nodes,
                NULL,
                (engine->cfg.rank == 0) ? engine->last_verify_ms : 0.0f,
                engine->last_verify_m,
                engine->last_verify_pos,
                &engine->conf_cal,
                &engine->rr_tracker,
                &tree, &draft_ms, engine->main_stream,
                (engine->sam && engine->use_sam_graft) ? SamDrafterV4::depth23_trampoline : NULL,
                engine->sam,
                (gext.num_toks > 0) ? &gext : NULL);
        } else {
            int32_t graft_toks[4] = {0};
            int num_graft = 0;
            if (engine->sam && engine->use_sam_graft) {
                DsSamGraft gv4 = engine->sam->propose_graft_v4(-1, -1);
                num_graft = gv4.num_toks;
                for (int gi = 0; gi < num_graft && gi < 4; gi++) graft_toks[gi] = gv4.toks[gi];
            }
            dspark_propose_tree(
                engine->dspark, anchor, pos, engine->tree_nodes,
                num_graft > 0 ? graft_toks : NULL, num_graft,
                &tree, &draft_ms, engine->main_stream);
        }

        int32_t verify_out[16] = {0};
        int32_t top4_ids[16][4];
        float   top4_vals[16][4];
        int     has_top4 = 0;
        double tv0 = now_ms();
        forward_tree_tp4(engine, &tree, pos, verify_out, top4_ids, top4_vals, &has_top4);
        float verify_ms = (float)(now_ms() - tv0);

        /* Zero-cost Target-Logit Token Recycling on ALL M verified tree nodes! */
        if (engine->sam && has_top4) {
            for (int m = 0; m < tree.num_nodes; m++) {
                int prev_t = (m == 0) ? engine->last_anchor_prev : tree.tokens[tree.parent[m]];
                engine->sam->observe_target_top4(prev_t, tree.tokens[m], top4_ids[m], top4_vals[m], 4);
            }
        }

        /* Exact 100% lossless greedy / Gumbel-Max tree walk from root node 0! */
        int32_t path_idx[16];
        path_idx[0] = 0;
        int cur = 0;
        int acc = 0;
        int32_t pred = verify_out[0];
        while (acc < 15) {
            int match = -1;
            for (int j = cur + 1; j < tree.num_nodes; j++) {
                if (tree.parent[j] == cur && tree.tokens[j] == pred) {
                    match = j;
                    break;
                }
            }
            if (match < 0) break;
            out->tokens[acc++] = pred;
            path_idx[acc] = match;
            cur = match;
            pred = verify_out[cur];
        }
        out->tokens[acc] = pred;
        int n_emit = acc + 1;

        static int e3_dbg = -1;
        if (e3_dbg < 0) e3_dbg = (getenv("ERGO_E3_DEBUG") && atoi(getenv("ERGO_E3_DEBUG")) > 0) ? atoi(getenv("ERGO_E3_DEBUG")) : 0;
        if (e3_dbg > 0 && engine->cfg.rank == 0 && engine->e3_steps < (uint64_t)e3_dbg) {
            fprintf(stderr, "[E3DBG step=%llu pos=%d anc=%d ver0=%d acc=%d M=%d] ",
                    (unsigned long long)engine->e3_steps, pos, anchor, verify_out[0], acc, tree.num_nodes);
            for (int m = 1; m < tree.num_nodes && m < 8; m++) {
                fprintf(stderr, "n%d(p%d,d%d)=%d:%.2f ", m, tree.parent[m], tree.depth[m], tree.tokens[m], tree.node_prob[m]);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }

        /* Single-launch 64L KV compaction (4.1 us) + Aux compaction (4.1 us) only if path is non-contiguous! */
        bool need_compact = false;
        for (int i = 0; i < n_emit; i++) {
            if (path_idx[i] != i) { need_compact = true; break; }
        }
        if (need_compact) {
            cudaMemcpyAsync(engine->d_path_idx, path_idx, (size_t)n_emit * sizeof(int32_t),
                            cudaMemcpyHostToDevice, engine->main_stream);
            if (engine->use_kv5) {
                ergo_kv5::ergo_kv_compact_accepted_64L_q5(
                    (void *const *)engine->d_k_caches_dev, (void *const *)engine->d_v_caches_dev,
                    engine->d_k_scales_q5_dev, engine->d_v_scales_q5_dev, engine->d_path_idx,
                    n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
            } else {
                ergo_kv_compact_accepted_64L(
                    engine->d_k_caches_dev, engine->d_v_caches_dev, engine->d_path_idx,
                    n_emit, pos, engine->local_slots, engine->global_slots, engine->main_stream);
            }
            ergo_aux_compact_accepted(engine->d_aux_5x8192, engine->d_path_idx, n_emit, engine->main_stream);
        }

        dspark_ingest_context(engine->dspark, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
        if (engine->sam && acc > 0) engine->sam->push_batch(out->tokens, acc);
        engine->last_anchor_prev = (acc > 0) ? out->tokens[acc - 1] : anchor;
        engine->conf_cal.observe((acc > 0 && path_idx[1] == 1) ? 1 : 0, dspark_last_raw_conf0(engine->dspark));
        engine->rr_tracker.observe(n_emit, tree.num_nodes, pos, true, 1.5f,
                                   dspark_predict_verify_ms(engine->dspark, tree.num_nodes, pos));
        engine->last_verify_ms  = verify_ms;
        engine->last_verify_m   = tree.num_nodes;
        engine->last_verify_pos = pos;

        engine->seq_pos[req->seq_id] = pos + n_emit;
        engine->stats.total_decode_tokens += (uint64_t)n_emit;
        engine->stats.total_spec_drafted += (uint64_t)(tree.num_nodes - 1);
        engine->stats.total_spec_accepted += (uint64_t)acc;

        out->num_accepted = n_emit;
        out->step_ms = (float)(now_ms() - t0);
        out->rdma_ms = draft_ms;
        return 0;
    }

    /* 3. Otherwise run 5-layer DSpark linear CUDA Graph (native K=8) + adaptive confidence_head depth! */
    if (k_use == 0) {
        dspark_propose_k(engine->dspark, anchor, pos, max_k, draft_toks, conf_probs, &draft_ms, engine->main_stream);
        if (engine->fixed_k > 0) {
            k_use = engine->fixed_k;
        } else {
            static const float k_draft_ms = (getenv("ERGO_ADAPTIVE_DRAFT_MS") && atof(getenv("ERGO_ADAPTIVE_DRAFT_MS")) > 0.0)
                ? (float)atof(getenv("ERGO_ADAPTIVE_DRAFT_MS")) : 2.5f;
            static const int k_use_rr = (getenv("ERGO_RENEWAL_K") && atoi(getenv("ERGO_RENEWAL_K")) == 0) ? 0 : 1;
            float cal_probs[8];
            const float cs = engine->conf_cal.scale();
            for (int i = 0; i < max_k && i < 8; i++) {
                float p = conf_probs[i] * cs;
                cal_probs[i] = (p > 0.999f) ? 0.999f : ((p < 0.001f) ? 0.001f : p);
            }
            k_use = k_use_rr
                ? dspark_v4::pick_adaptive_k_v4(cal_probs, pos, k_draft_ms, max_k, engine->rr_tracker.lambda())
                : pick_adaptive_k(cal_probs, k_draft_ms, max_k);
        }
    }

    /* 3. Single target verify pass on [anchor, draft_0 .. draft_{k_use-1}] using graph_m[k_use+1] (M=1..16)! */
    int32_t verify_in[16];
    int32_t verify_out[16] = {0};
    int32_t top4_ids[16][4];
    float   top4_vals[16][4];
    int     has_top4 = 0;
    verify_in[0] = anchor;
    for (int i = 0; i < k_use; i++) verify_in[i + 1] = draft_toks[i];
    forward_tokens_tp4(engine, verify_in, k_use + 1, pos, 1, 1, verify_out, 0, top4_ids, top4_vals, &has_top4);

    if (engine->sam && has_top4) {
        for (int m = 0; m <= k_use; m++) {
            int prev_t = (m == 0) ? engine->last_anchor_prev : verify_in[m - 1];
            engine->sam->observe_target_top4(prev_t, verify_in[m], top4_ids[m], top4_vals[m], 4);
        }
    }

    /* 4. 100% lossless exact greedy / Gumbel-Max coupled verification (zero quality loss!) */
    int acc = 0;
    for (int i = 0; i < k_use; i++) {
        if (verify_out[i] == draft_toks[i]) {
            out->tokens[i] = draft_toks[i];
            acc++;
        } else {
            break;
        }
    }
    /* Bonus / correction token from exact target distribution */
    out->tokens[acc] = verify_out[acc];
    int n_emit = acc + 1;

    /* 5. Feed accepted rows [0..n_emit-1] of target aux_5x8192 into drafter context KV asynchronously */
    if (engine->eagle3) {
        eagle3_ingest_context(engine->eagle3, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
        engine->e3_sam_steps += 1ULL;
    } else {
        dspark_ingest_context(engine->dspark, engine->d_aux_5x8192, n_emit, pos, engine->main_stream);
    }

    /* Push accepted draft tokens (not the last bonus token yet; it becomes next anchor!) into SAM */
    if (engine->sam && acc > 0) engine->sam->push_batch(out->tokens, acc);
    engine->last_anchor_prev = (acc > 0) ? out->tokens[acc - 1] : anchor;
    if (!is_sam_hit && k_use >= 1) engine->conf_cal.observe(acc > 0 ? 1 : 0, conf_probs[0]);
    if (engine->dspark) engine->rr_tracker.observe(n_emit, k_use + 1, pos, false, is_sam_hit ? 0.0f : 2.5f);

    engine->seq_pos[req->seq_id] = pos + n_emit;
    engine->stats.total_decode_tokens += (uint64_t)n_emit;
    engine->stats.total_spec_drafted += (uint64_t)k_use;
    engine->stats.total_spec_accepted += (uint64_t)acc;

    out->num_accepted = n_emit;
    out->step_ms = (float)(now_ms() - t0);
    out->rdma_ms = draft_ms; /* report draft_ms in rdma_ms field for telemetry */
    return 0;
}

int ergo_seq_free(ergo_engine_t *engine, int32_t seq_id) {
    if (engine->use_rpc && engine->cfg.rank == 0) {
        ErgoRpcMsg msg = {};
        msg.cmd = RPC_CMD_SEQ_FREE;
        msg.seq_id = seq_id;
        ergo_rpc_bcast(&engine->rpc, &msg, NULL, 0);
    }
    if (seq_id >= 0 && seq_id < 16) engine->seq_pos[seq_id] = 0;
    if (engine->sam) engine->sam->reset();
    engine->rr_tracker.reset();
    engine->conf_cal.reset();
    engine->last_anchor_prev = -1;
    return 0;
}

int ergo_worker_loop(ergo_engine_t *engine) {
    if (!engine || !engine->use_rpc || engine->cfg.rank == 0) return 0;
    std::vector<int32_t> tok_buf;
    ErgoRpcMsg msg;
    while (ergo_rpc_recv(&engine->rpc, &msg) == 0) {
        if (msg.cmd == RPC_CMD_PREFILL) {
            if (msg.num_tokens < 0 || msg.num_tokens > 1048576) break;
            tok_buf.resize((size_t)msg.num_tokens);
            if (msg.num_tokens > 0 &&
                rpc_recv_all(engine->rpc.peer_fds[0], tok_buf.data(), (size_t)msg.num_tokens * sizeof(int32_t)) != 0) {
                break;
            }
            ergo_prefill_req_t req = {};
            req.num_tokens = msg.num_tokens;
            req.token_ids = tok_buf.data();
            req.seq_id = msg.seq_id;
            req.pos_offset = msg.pos_offset;
            ergo_prefill(engine, &req, NULL, NULL);
        } else if (msg.cmd == RPC_CMD_DECODE) {
            ergo_decode_req_t req = {};
            req.seq_id = msg.seq_id;
            req.last_token_id = msg.last_token_id;
            req.temperature = msg.temperature;
            req.top_p = msg.top_p;
            req.rng_seed = msg.rng_seed;
            ergo_decode_out_t out = {};
            ergo_decode_step(engine, &req, &out);
        } else if (msg.cmd == RPC_CMD_SEQ_FREE) {
            ergo_seq_free(engine, msg.seq_id);
        } else if (msg.cmd == RPC_CMD_SHUTDOWN) {
            break;
        }
    }
    return 0;
}

int ergo_get_stats(ergo_engine_t *engine, ergo_stats_t *out_stats) {
    if (!engine || !out_stats) return -1;
    ergo_rdma_read_hw_errors(engine->rdma, &engine->stats.roce_oos_errors, &engine->stats.roce_seq_errors);
    *out_stats = engine->stats;
    return 0;
}

void ergo_destroy(ergo_engine_t *e) {
    if (!e) return;
    if (e->use_rpc) {
        if (e->cfg.rank == 0) {
            ErgoRpcMsg msg = {};
            msg.cmd = RPC_CMD_SHUTDOWN;
            ergo_rpc_bcast(&e->rpc, &msg, NULL, 0);
        }
        ergo_rpc_destroy(&e->rpc);
    }
    for (int m = 1; m <= 16; m++) {
        if (e->graphs[m]) cudaGraphExecDestroy(e->graphs[m]);
    }
    for (int m = 1; m <= 16; m++) {
        if (e->graphs_tree[m]) cudaGraphExecDestroy(e->graphs_tree[m]);
    }
    if (e->d_base_pos) cudaFree(e->d_base_pos);
    if (e->d_tree_mask) cudaFree(e->d_tree_mask);
    if (e->d_tree_depths) cudaFree(e->d_tree_depths);
    if (e->d_path_idx) cudaFree(e->d_path_idx);
    if (e->d_k_caches_dev) cudaFree(e->d_k_caches_dev);
    if (e->d_v_caches_dev) cudaFree(e->d_v_caches_dev);
    if (e->d_k_scales_q5_dev) cudaFree(e->d_k_scales_q5_dev);
    if (e->d_v_scales_q5_dev) cudaFree(e->d_v_scales_q5_dev);
    if (e->d_pf_kv_scratch_k) cudaFree(e->d_pf_kv_scratch_k);
    if (e->d_pf_kv_scratch_v) cudaFree(e->d_pf_kv_scratch_v);
    if (e->kv_scale_slab) cudaFree(e->kv_scale_slab);
    e->lt_cache.destroy();
    e->mc_sync.destroy();
    if (e->cublas) cublasDestroy(e->cublas);
    if (e->cublas_comm) cublasDestroy(e->cublas_comm);
    if (e->cublas_lt) cublasLtDestroy(e->cublas_lt);
    if (e->d_lt_ws) cudaFree(e->d_lt_ws);
    if (e->d_x_fp8) cudaFree(e->d_x_fp8);
    if (e->d_x_amax_bits) cudaFree(e->d_x_amax_bits);
    if (e->d_x_scale) cudaFree(e->d_x_scale);
    if (e->d_sh_fp8) cudaFree(e->d_sh_fp8);
    if (e->d_sh_scale) cudaFree(e->d_sh_scale);
    if (e->d_norm_sh_fp8) cudaFree(e->d_norm_sh_fp8);
    if (e->d_norm_sh_scale) cudaFree(e->d_norm_sh_scale);
    if (e->d_tap_sh) cudaFree(e->d_tap_sh);
    if (e->d_tap_sh_scale) cudaFree(e->d_tap_sh_scale);
    if (e->d_tap_full_scale) cudaFree(e->d_tap_full_scale);
    if (e->d_top4_loc) cudaFree(e->d_top4_loc);
    if (e->d_top4_all) cudaFree(e->d_top4_all);
    if (e->d_topk_ids_sh) cudaFree(e->d_topk_ids_sh);
    if (e->d_outlier_ch) cudaFree(e->d_outlier_ch);
    if (e->d_router_done) cudaFree(e->d_router_done);
    if (e->d_w_bf16) cudaFree(e->d_w_bf16);
    if (e->d_sample_cfg) cudaFree(e->d_sample_cfg);
    if (e->eagle3) {
        log_eagle3_spec_stats(e, "final");
        eagle3_destroy(e->eagle3);
    }
    if (e->dspark) dspark_destroy(e->dspark);
    e->cert_lm.destroy();
    if (e->sam) delete e->sam;
    if (e->d_aux_5x8192) cudaFree(e->d_aux_5x8192);
    if (e->d_aux_sh) cudaFree(e->d_aux_sh);
    if (e->d_tap_logits) cudaFree(e->d_tap_logits);
    if (e->d_tap_loc) cudaFree(e->d_tap_loc);
    if (e->d_tap_vals_f32) cudaFree(e->d_tap_vals_f32);
    if (e->d_tap_all) cudaFree(e->d_tap_all);
    if (e->h_tap_shards_pin) cudaFreeHost(e->h_tap_shards_pin);
    if (e->h_tap_aux_pin) cudaFreeHost(e->h_tap_aux_pin);
    if (e->h_v_toks) cudaFreeHost(e->h_v_toks);
    if (e->h_v_pos) cudaFreeHost(e->h_v_pos);
    if (e->h_v_sloc) cudaFreeHost(e->h_v_sloc);
    if (e->h_v_sglo) cudaFreeHost(e->h_v_sglo);
    if (e->h_v_mask) cudaFreeHost(e->h_v_mask);
    if (e->h_v_depths) cudaFreeHost(e->h_v_depths);
    if (e->h_v_scalars) cudaFreeHost(e->h_v_scalars);
    if (e->h_v_top4) cudaFreeHost(e->h_v_top4);
    if (e->h_v_argmax) cudaFreeHost(e->h_v_argmax);
    if (e->wo_adapter) cudaFree(e->wo_adapter);
    if (e->wo_z) cudaFree(e->wo_z);
    if (e->d_v2_scratch) cudaFree(e->d_v2_scratch);
    if (e->d_v2_sh_scratch) cudaFree(e->d_v2_sh_scratch);
    if (e->d_v2_wqkv_fp8) cudaFree(e->d_v2_wqkv_fp8);
    if (e->d_v2_wqkv_sc) cudaFree(e->d_v2_wqkv_sc);
    if (e->d_v2_wo_fp8) cudaFree(e->d_v2_wo_fp8);
    if (e->d_v2_wo_sc) cudaFree(e->d_v2_wo_sc);
    if (e->d_v2_sh_up_fp8) cudaFree(e->d_v2_sh_up_fp8);
    if (e->d_v2_sh_up_sc) cudaFree(e->d_v2_sh_up_sc);
    if (e->d_v2_sh_dn_fp8) cudaFree(e->d_v2_sh_dn_fp8);
    if (e->d_v2_sh_dn_sc) cudaFree(e->d_v2_sh_dn_sc);
    if (e->d_v2_l0_fp8) cudaFree(e->d_v2_l0_fp8);
    if (e->d_v2_l0_sc) cudaFree(e->d_v2_l0_sc);
    if (e->d_v2_lm_int8) cudaFree(e->d_v2_lm_int8);
    if (e->d_v2_lm_scale) cudaFree(e->d_v2_lm_scale);
    if (e->d_v2_pf_fp8_slab) cudaFree(e->d_v2_pf_fp8_slab);
    if (e->d_v2_pf_sc_slab) cudaFree(e->d_v2_pf_sc_slab);
    if (e->d_hs_sum_sq) cudaFree(e->d_hs_sum_sq);
    if (e->d_hs_sum_sq_4rank) cudaFree(e->d_hs_sum_sq_4rank);
    if (e->d_hs_xd_gathered) cudaFree(e->d_hs_xd_gathered);
    if (e->d_hs_xs_fp8_4) cudaFree(e->d_hs_xs_fp8_4);
    if (e->d_hs_xs_sc_4) cudaFree(e->d_hs_xs_sc_4);
    if (e->d_hs_xs_fp8) cudaFree(e->d_hs_xs_fp8);
    if (e->d_hs_xs_sc) cudaFree(e->d_hs_xs_sc);
    if (e->d_hs_y_r) cudaFree(e->d_hs_y_r);
    if (e->d_hs_sh_dn_r) cudaFree(e->d_hs_sh_dn_r);
    if (e->d_hs_topk_w_all) cudaFree(e->d_hs_topk_w_all);
    if (e->kv_slab) cudaFree(e->kv_slab);
    if (e->rdma) ergo_rdma_destroy(e->rdma);
    if (e->weights) ergo_weights_free(e->weights);
    if (e->d_gp_ws) cudaFree(e->d_gp_ws);
    if (e->d_rot_scales) cudaFree(e->d_rot_scales);
    if (e->d_rope_cos_sin) cudaFree(e->d_rope_cos_sin);
    if (e->d_q_fp8) cudaFree(e->d_q_fp8);
    if (e->d_q_amax_bits) cudaFree(e->d_q_amax_bits);
    if (e->d_q_scale) cudaFree(e->d_q_scale);
    for (int i = 0; i < ERGO_MAX_MICROCHUNKS; i++) {
        if (e->d_q_amax_bits_mc[i]) cudaFree(e->d_q_amax_bits_mc[i]);
        if (e->d_q_scale_mc[i]) cudaFree(e->d_q_scale_mc[i]);
        if (e->d_mc_seq_len[i]) cudaFree(e->d_mc_seq_len[i]);
        if (e->d_mc_qsl[i]) cudaFree(e->d_mc_qsl[i]);
        if (e->ev_sh_pf_done[i]) cudaEventDestroy(e->ev_sh_pf_done[i]);
        if (e->ev_hs_ag1_done[i]) cudaEventDestroy(e->ev_hs_ag1_done[i]);
    }
    if (e->ev_moe_ready) cudaEventDestroy(e->ev_moe_ready);
    if (e->ev_shared_done) cudaEventDestroy(e->ev_shared_done);
    if (e->d_kv_scale_one) cudaFree(e->d_kv_scale_one);
    if (e->d_qsl) cudaFree(e->d_qsl);
    if (e->d_bt_global) cudaFree(e->d_bt_global);
    if (e->d_bt_local) cudaFree(e->d_bt_local);
    if (e->d_flash_part_o) cudaFree(e->d_flash_part_o);
    if (e->d_flash_part_lse) cudaFree(e->d_flash_part_lse);
    if (e->d_flash_counters) cudaFree(e->d_flash_counters);
    if (e->lib_hs_moe) dlclose(e->lib_hs_moe);
    if (e->lib_hs_pf) dlclose(e->lib_hs_pf);
    if (e->lib_moe) dlclose(e->lib_moe);
    if (e->lib_gemv) dlclose(e->lib_gemv);
    if (e->lib_gp) dlclose(e->lib_gp);
    if (e->lib_flash) dlclose(e->lib_flash);
    free(e);
}
