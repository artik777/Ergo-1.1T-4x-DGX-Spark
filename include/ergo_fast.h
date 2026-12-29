#pragma once
/*
 * ergo_fast.h — Standalone C11 ABI v1 between Rust `ergo-serve` and `libergo_fast.so`.
 * Zero PyTorch, zero Python, fail-closed ABI negotiation.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_FAST_ABI_VERSION 1u

typedef struct ergo_engine ergo_engine_t;

typedef struct {
    uint32_t abi_version;        /* Must equal ERGO_FAST_ABI_VERSION */
    int32_t  rank;               /* 0..3 */
    int32_t  world_size;         /* 4 */
    const char *pack_path;       /* Path to rank{r}.ergo pre-packed weights */
    const char *dspark_path;     /* Path to dspark-exl3-4bit safetensors (or NULL) */
    const char *peer_addrs;      /* Comma-separated IPv4:port for ranks 0..3 */
    const char *roce_hcas;       /* e.g. "rocep1s0f1,roceP2p1s0f1" */
    uint8_t  roce_tc;            /* 106 = DSCP 26 + ECT(0) (lossless PFC prio 3) */
    uint8_t  roce_sl;            /* 3 = PFC priority 3 */
    uint16_t reserved0;
    uint32_t max_model_len;      /* e.g. 524288 or 1048576 */
    uint32_t kv_cache_tokens;    /* Total logical FP8 KV tokens across pool */
    uint32_t max_batch_size;     /* e.g. 8 or 16 */
    uint32_t spec_k;             /* 0 (off) or 1..7 (DSpark Block-8) */
    uint32_t spec_tree_width;    /* 1 (chain) or >1 (lossless SpecTree) */
    uint32_t flags;              /* Bit 0: use CUDA graphs; Bit 1: greedy draft */
    const char *eagle3_pack_path;/* Path to eagle3_rank{r}.ergo 1L AR drafter (or NULL) */
} ergo_config_t;

typedef struct {
    int32_t  num_tokens;         /* Input prompt length */
    const int32_t *token_ids;    /* Host pointer to input token IDs */
    int32_t  seq_id;             /* KV sequence slot 0..max_batch_size-1 */
    int32_t  pos_offset;         /* Prefix cache hit length (skip already-cached prefix) */
} ergo_prefill_req_t;

typedef struct {
    int32_t  seq_id;
    int32_t  last_token_id;
    float    temperature;        /* 0.0f = greedy */
    float    top_p;              /* 1.0f = disabled */
    uint64_t rng_seed;
} ergo_decode_req_t;

typedef struct {
    int32_t  num_accepted;       /* 1..spec_k+1 */
    int32_t  tokens[16];         /* Accepted output tokens (lossless target dist) */
    float    step_ms;            /* Wall time of this step in ms */
    float    rdma_ms;            /* Collective portion of step in ms */
} ergo_decode_out_t;

typedef struct {
    uint64_t weights_bytes;
    uint64_t kv_cache_bytes;
    uint32_t kv_blocks_total;
    uint32_t kv_blocks_used;
    uint64_t total_prefill_tokens;
    uint64_t total_decode_tokens;
    uint64_t total_spec_drafted;
    uint64_t total_spec_accepted;
    uint64_t roce_oos_errors;
    uint64_t roce_seq_errors;
} ergo_stats_t;

/* Lifecycle */
int ergo_init(const ergo_config_t *cfg, ergo_engine_t **out_engine, char *err_buf, size_t err_cap);
void ergo_destroy(ergo_engine_t *engine);

/* Execution (rank 0 drives; ranks 1..3 block inside ergo_worker_loop) */
int ergo_worker_loop(ergo_engine_t *engine);
int ergo_prefill(ergo_engine_t *engine, const ergo_prefill_req_t *req, int32_t *first_token_out, float *prefill_ms_out);
int ergo_decode_step(ergo_engine_t *engine, const ergo_decode_req_t *req, ergo_decode_out_t *out);
int ergo_bench_verify_m8(ergo_engine_t *engine, int32_t seq_id, const int32_t *tokens8, int32_t *out8, float *step_ms_out);
int ergo_seq_free(ergo_engine_t *engine, int32_t seq_id);

/* Telemetry (for Rust Prometheus /metrics -> SparkDash) */
int ergo_get_stats(ergo_engine_t *engine, ergo_stats_t *out_stats);

#ifdef __cplusplus
}
#endif
