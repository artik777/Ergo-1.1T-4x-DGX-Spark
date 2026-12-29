#pragma once
/*
 * ergo_pack_format.h — Zero-copy 64-byte-aligned binary weight pack format (`rank{r}.ergo`)
 * for Ergo-1.1T TP4 on 4x NVIDIA DGX Spark (GB10 UMA).
 *
 * Versions:
 *   - ERGO_PACK_VERSION            (1u): FP8 dense + INT8 lm_head + 2b/3b EXL3 mcg MoE (~86.6 GiB/rank)
 *   - ERGO_PACK_VERSION_V2         (2u): 5b EXL3 mul1 dense + 6b lm_head + 2.5b/2.5b mul1 MoE (~84.16 GiB/rank)
 *   - ERGO_PACK_VERSION_V2_HSTRIPE (3u): v2 hidden-striped MoE down (K=4096, N=2048/rank) + global safe
 *       up_svh/inv_scale_sq + sliced exp_dn_svh/expert_out_norm/shared_down.svh/shared_out_norm (~83.60 GiB/rank)
 */
#include <stdint.h>

#define ERGO_PACK_MAGIC              0x505431314F475245ULL /* "ERGO11TP" */
#define ERGO_PACK_VERSION            1u
#define ERGO_PACK_VERSION_V2         2u
#define ERGO_PACK_VERSION_V2_HSTRIPE 3u
#define ERGO_PACK_ALIGN              4096u

enum ErgoDtype : uint32_t {
    ERGO_DTYPE_F32    = 0,
    ERGO_DTYPE_BF16   = 1,
    ERGO_DTYPE_F16    = 2,
    ERGO_DTYPE_FP8E4M3= 3,
    ERGO_DTYPE_INT8   = 4,
    ERGO_DTYPE_INT16  = 5,
    ERGO_DTYPE_INT32  = 6,
};

struct ErgoPackHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_layers;         /* 64 */
    uint32_t hidden_size;        /* 8192 */
    uint32_t num_heads_local;    /* 16 (64 / 4) */
    uint32_t num_kv_heads_local; /* 2  (8 / 4) */
    uint32_t head_dim;           /* 128 */
    uint32_t num_experts;        /* 256 */
    uint32_t moe_inter_local;    /* 1024 (4096 / 4) */
    uint32_t shared_inter_local; /* 2048 (8192 / 4) */
    uint32_t vocab_local;        /* 65536 (262144 / 4) */
    uint32_t num_tensors;
    uint32_t reserved0;
    uint64_t data_offset;        /* 4096-aligned start of raw weight slab */
    uint64_t total_bytes;        /* Full file size */
};

struct ErgoTensorDesc {
    char     name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;             /* Byte offset relative to header.data_offset (64-byte aligned) */
    uint64_t nbytes;
};
