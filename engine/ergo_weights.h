#pragma once
/*
 * ergo_weights.h — Single-slab O_DIRECT / pread weight loader for `rank{r}.ergo`.
 * Loads all ~86.6 GiB into coherent UMA memory with zero PyTorch / Python overhead
 * and builds device pointer tables for `spark_ergo_decode_moe_sm121_v4`.
 */
#include "../pack/ergo_pack_format.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_NUM_LAYERS  64
#define ERGO_NUM_EXPERTS 256

struct ErgoExl3Linear {
    const uint16_t *trellis;               /* [K/16, N/16, 16*bpw] uint16 */
    const __half *suh;                     /* [K] FP16 */
    const __half *svh;                     /* [N] FP16 */
};

struct ErgoLayerWeights {
    /* Attention (all 64 layers) */
    const float *attn_norm;                /* [8192] F32 */
    const __nv_fp8_e4m3 *wqkv_fp8;         /* [2560, 8192] FP8 E4M3 */
    const float *wqkv_scale;               /* [2560] F32 */
    const float *q_norm;                   /* [128] F32 */
    const float *k_norm;                   /* [128] F32 */
    const __nv_fp8_e4m3 *wo_fp8;           /* [8192, 2048] FP8 E4M3 */
    const float *wo_scale;                 /* [8192] F32 */
    const float *post_attn_norm;           /* [8192] F32 */
    const float *post_attn_branch_coef;    /* [8192] F32 = sigmoid(scale) */
    const float *post_attn_res_coef;       /* [8192] F32 = sqrt(1 - sigmoid^2) */

    /* FFN norm & post-FFN */
    const float *ffn_norm;                 /* [8192] F32 */
    const float *post_ffn_norm;            /* [8192] F32 */
    const float *post_ffn_branch_coef;     /* [8192] F32 */
    const float *post_ffn_res_coef;        /* [8192] F32 */

    /* Layer 0 dense FFN (NULL for layers 1..63) */
    const __nv_fp8_e4m3 *l0_up_fp8;        /* [8192, 8192] FP8 E4M3 */
    const float *l0_up_scale;              /* [8192] F32 */
    const __nv_fp8_e4m3 *l0_down_fp8;      /* [8192, 8192] FP8 E4M3 */
    const float *l0_down_scale;            /* [8192] F32 */

    /* Layers 1..63 MoE (NULL for layer 0) */
    const __nv_bfloat16 *gate_kernel;      /* [256, 8192] BF16 (row-major transposed) */
    const float *router_bias;              /* [256] F32 */
    const __nv_fp8_e4m3 *shared_up_fp8;    /* [2048, 8192] FP8 E4M3 */
    const float *shared_up_scale;          /* [2048] F32 */
    const __nv_fp8_e4m3 *shared_down_fp8;  /* [8192, 2048] FP8 E4M3 */
    const float *shared_down_scale;        /* [8192] F32 */
    const float *shared_out_norm;          /* [8192] F32 (v1/v2) or [2048] F32 (v2-hstripe) */
    const float *expert_out_norm;          /* [256, 8192] F32 (v1/v2) or [256, 2048] F32 (v2-hstripe) */

    /* Device pointer arrays [256] for spark_ergo_decode_moe_sm121_v4 / v2 / v2-hstripe */
    const __half *up_suh0;                 /* [8192] FP16 shared up_suh (expert 0) for fused WHT */
    const uint16_t *const *d_up_trellis;
    const __half *const *d_up_suh;
    const __half *const *d_up_svh;
    const int *d_up_bits;
    const uint16_t *const *d_down_trellis; /* [64, 512, 40/48] (v1/v2) or [256, 128, 40] (v2-hstripe) */
    const __half *const *d_down_suh;       /* [1024] FP16 local slice */
    const __half *const *d_down_svh;       /* [8192] FP16 (v1/v2) or [2048] FP16 (v2-hstripe) */
    const int *d_down_bits;
    const float *d_inv_scale_sq;           /* [256] F32 = 1.0f (v1) or 2^(2k) (v2 / global v2-hstripe) */

    /* EXL3-v2 5.0-bpw mul1 dense linears (non-NULL only when is_exl3_v2 == 1) */
    ErgoExl3Linear wqkv_v2;                /* [512, 160, 80] */
    ErgoExl3Linear wo_v2;                  /* [128, 512, 80] */
    ErgoExl3Linear l0_up_v2;               /* [512, 512, 80] */
    ErgoExl3Linear l0_down_v2;             /* [512, 512, 80] */
    ErgoExl3Linear shared_up_v2;           /* [512, 128, 80] */
    ErgoExl3Linear shared_down_v2;         /* [128, 512, 80] (v2) or [512, 128, 80] (v2-hstripe) */
};

struct ErgoModelWeights {
    ErgoPackHeader hdr;
    int is_exl3_v2;                        /* 1 for ERGO_PACK_VERSION_V2 or ERGO_PACK_VERSION_V2_HSTRIPE */
    int is_exl3_v2_hstripe;                /* 1 for ERGO_PACK_VERSION_V2_HSTRIPE (v3 hidden-striped MoE down) */
    uint8_t *slab_dev;                     /* Single contiguous UMA device slab */
    uint8_t *slab_host;                    /* Mapped host pointer (or NULL if cudaMalloc) */
    size_t slab_bytes;

    const __nv_bfloat16 *tok_embeddings;   /* [65536, 8192] BF16 (TP4 vocab shard) */
    const float *final_norm;               /* [8192] F32 */
    const int8_t *lm_head_int8;            /* [65536, 8192] INT8 (v1, or optional DSpark bridge in v2) */
    const float *lm_head_scale;            /* [65536] F32 */
    ErgoExl3Linear lm_head_v2;             /* [512, 4096, 96] 6.0-bpw EXL3 mul1 (v2) */

    ErgoLayerWeights layers[ERGO_NUM_LAYERS];

    /* Backing device allocation for expert pointer tables */
    void *ptr_tables_dev;
};

int ergo_weights_load(const char *pack_path, ErgoModelWeights **out, char *err, size_t err_cap);
void ergo_weights_free(ErgoModelWeights *w);

#ifdef __cplusplus
}
#endif
