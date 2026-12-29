#pragma once
/*
 * rdma_fabric.h — Standalone 1-hop dual-rail 200G switched RoCEv2 collective engine
 * for 4x NVIDIA DGX Spark (GB10 UMA).
 *
 * Uses raw libibverbs with DSCP 26 / ECT(0) (traffic_class=106, SL=3 -> PFC prio 3)
 * and pinned coherent UMA memory so GPU kernels and ConnectX-7 NICs share buffers
 * directly without GPUDirect peermem or NCCL.
 */
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_MAX_WORLD  4
#define ERGO_MAX_RAILS  2
#define ERGO_BIG_TX_BANKS 3
#define ERGO_RDMA_BIG_TX_BANK_STRIDE    (224ULL * 1024 * 1024)
#define ERGO_RDMA_BIG_TX_TOTAL_BYTES    (ERGO_BIG_TX_BANKS * ERGO_RDMA_BIG_TX_BANK_STRIDE)
#define ERGO_RDMA_BIG_RX_STRIDE         (56ULL * 1024 * 1024)
#define ERGO_RDMA_BIG_RX_TOTAL_BYTES    (2ULL * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE)
#define ERGO_RDMA_BIG_AG_TX_BANKS       ERGO_BIG_TX_BANKS
#define ERGO_RDMA_BIG_AG_TX_BANK_STRIDE (16ULL * 1024 * 1024)
#define ERGO_RDMA_BIG_AG_TX_OFFSET      (ERGO_RDMA_BIG_TX_TOTAL_BYTES + ERGO_RDMA_BIG_RX_TOTAL_BYTES)
#define ERGO_RDMA_BIG_AG_TX_TOTAL_BYTES (ERGO_RDMA_BIG_AG_TX_BANKS * ERGO_RDMA_BIG_AG_TX_BANK_STRIDE)
#define ERGO_MAX_OUTLIERS 8
#define ERGO_NVFP4B16E8_BASE_ROW_BYTES     4672
#define ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES 4704
#define ERGO_RDMA_FP8B128H_ROW_BYTES       8320
#define ERGO_RDMA_BF16_ROW_BYTES           (8192 * 2)
#define ERGO_RDMA_MIN_TX_SLOT_BYTES        (16ULL * 9ULL * ERGO_RDMA_BF16_ROW_BYTES) /* 2.25 MiB: fits M=16 x 9 BF16 */

typedef struct ergo_rdma ergo_rdma_t;

typedef struct {
    int rank;                          /* 0..world_size-1 */
    int world_size;                    /* 4 */
    const char *peer_ips[ERGO_MAX_WORLD]; /* Management TCP IPs for QP bootstrap */
    int tcp_port;                      /* e.g. 29600 (rank 0 listens) */
    int num_rails;                     /* 1 or 2 */
    const char *hca_names[ERGO_MAX_RAILS];   /* e.g. "rocep1s0f1", "roceP2p1s0f1" */
    const char *rail_subnets[ERGO_MAX_RAILS];/* e.g. "10.0.0.", "10.0.1." */
    size_t max_bytes;                  /* Staging slot capacity, e.g. 4 MiB */
    uint8_t traffic_class;             /* 106 = (26 << 2) | 2 (DSCP 26 + ECT(0)) */
    uint8_t sl;                        /* 3 = PFC priority 3 */
    int timeout_ms;                    /* e.g. 10000 */
} ergo_rdma_cfg_t;

int ergo_rdma_init(const ergo_rdma_cfg_t *cfg, ergo_rdma_t **out, char *err, size_t err_cap);
void ergo_rdma_destroy(ergo_rdma_t *r);

/*
 * CUDA-graph-safe 1-hop AllReduce on BF16 tensor [n_elems] (n_elems % 8 == 0).
 * In-place on `d_buf` (or out-of-place `d_in` -> `d_out`).
 * Sum accumulated in FP32 in deterministic rank order (0, 1, 2, 3) for bit-reproducibility.
 */
int ergo_rdma_allreduce_bf16(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t n_elems,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 100% bit-exact BF16 1-hop AllReduce on [n_elems] (n_elems % 8 == 0),
 * with optional paced L2 weight prefetch (`prefetch_ptr`, `prefetch_bytes`) on follower CTAs
 * during the RDMA wait. Sum accumulated in FP32 in deterministic rank order (((r0+r1)+r2)+r3).
 */
int ergo_rdma_allreduce_bf16_pf(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t n_elems,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
);

/* Dual-region paced L2 prefetch variant (e.g., gate_kernel + shared_up during wo AR). */
int ergo_rdma_allreduce_bf16_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t n_elems,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 1-hop ReduceScatter along dim 0 on BF16 tensor [n_elems]
 * (n_elems % (world_size * 8) == 0). Writes rank's slice [n_elems / world_size] to `d_out`.
 */
int ergo_rdma_reducescatter_bf16(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t n_elems,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 100% bit-exact BF16 Non-Uniform 1-hop Decode ReduceScatter:
 *   - Input:  `d_in_bf16`  [total_toks * slots_per_tok, 8192] BF16 (16384 B/row)
 *   - Output: `d_out_bf16` [tok_cnt(rank) * slots_per_tok, 8192] BF16 (writes 0 bytes if tok_cnt==0)
 *   - Zero padding overhead for non-multiples of 4 (e.g. M = 3, 5, 6, 7) and zero quantization loss.
 *   - Supports total_toks up to 16 at slots_per_tok=9 (2.25 MiB TX / 576 KiB max RX) and
 *     slots_per_tok=1 (e.g. wo), with optional paced L2 weight prefetch during RDMA wait.
 *   - Deterministic rank-order FP32 accumulation (((r0+r1)+r2)+r3) -> BF16 (rn).
 */
int ergo_rdma_reducescatter_bf16_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
);

/* Dual-region paced L2 prefetch variant of non-uniform BF16 ReduceScatter. */
int ergo_rdma_reducescatter_bf16_nonuniform_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
);

/* ---- Direct-UMA 48-SM Decode Descriptor & Split-Ring Begin Helpers ----
 * Fill a caller-owned `ErgoDecodeUmaDesc` (kernels/decode_fused_sharded_ops.cuh, 56 bytes:
 * ctrl_dev, d_gpu_sync, uma_tx_dev, uma_rx_dev, tx_slot_stride, rx_slot_stride, rank, pf_sleep_ns).
 */
void ergo_rdma_fill_decode_uma_desc(ergo_rdma_t *r, void *desc_out);

/*
 * CUDA-graph-safe split-ring BF16 AllReduce begin: copies d_in_bf16 -> UMA TX slot and rings
 * OP_ALLREDUCE doorbell (advancing d_gpu_sync[1]) without launching the wait/reduce kernel.
 * Pair with `ergo_decode_wait_reduce_resnorm_48sm` (self_tx_byte_off = 0).
 */
int ergo_rdma_allreduce_bf16_begin(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    size_t n_elems,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 1-CTA ring-only BF16 AllReduce doorbell:
 * For direct-UMA producer kernels (e.g. wo / L0_down) that already wrote [count_bf16] BF16
 * into the next UMA TX slot (`slot = (d_gpu_sync[1] + 1) & 1`). Launches 1 CTA x 32 threads
 * issuing a single __threadfence_system(), advancing d_gpu_sync[1], and ringing OP_ALLREDUCE
 * without any copy or multi-CTA C2C fence storm.
 * Pair with `ergo_decode_wait_reduce_resnorm_48sm` (self_tx_byte_off = 0).
 */
int ergo_rdma_allreduce_bf16_ring_only(
    ergo_rdma_t *r,
    size_t count_bf16,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe split-ring Non-Uniform BF16 ReduceScatter begin: copies
 * [total_toks * slots_per_tok, 8192] BF16 -> UMA TX slot and rings OP_REDUCESCATTER_NU doorbell
 * (advancing d_gpu_sync[1]) without launching the wait/reduce kernel.
 * Pair with `ergo_decode_wait_reduce_r9_combine_ring_ag_48sm` (slots_per_tok=9) or
 * `ergo_decode_wait_reduce_resnorm_48sm` (slots_per_tok=1).
 */
int ergo_rdma_reducescatter_bf16_nonuniform_begin(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 1-CTA ring-only Non-Uniform BF16 ReduceScatter doorbell:
 * For direct-UMA producer kernels that already wrote [total_toks * slots_per_tok, 8192] BF16
 * into the next UMA TX slot (`slot = (d_gpu_sync[1] + 1) & 1`). Launches 1 CTA x 32 threads
 * issuing a single __threadfence_system(), advancing d_gpu_sync[1], and ringing OP_REDUCESCATTER_NU
 * without any copy or multi-CTA C2C fence storm.
 */
int ergo_rdma_reducescatter_bf16_nonuniform_ring_only(
    ergo_rdma_t *r,
    size_t total_toks,
    size_t slots_per_tok,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe split-ring AllGather begin: copies [shard_bytes] from `d_in` -> next UMA TX slot
 * (`slot = (d_gpu_sync[1] + 1) & 1`) and rings OP_ALLGATHER doorbell (advancing d_gpu_sync[1])
 * without launching the wait/gather kernel. Supports any shard_bytes in [1, max_bytes]
 * (fast uint4 path when 16B-aligned; 1-CTA uint32/byte path for small/non-16B-aligned payloads
 * such as hstripe `sum_sq [M, 9]` F32 = 36..576 B, using IBV_SEND_INLINE when <= max_inline_data).
 */
int ergo_rdma_allgather_bytes_begin(
    ergo_rdma_t *r,
    const void *d_in,
    size_t shard_bytes,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 1-CTA ring-only AllGather doorbell:
 * For direct-UMA producer kernels (e.g. hstripe UP writing xd[M, 8, 1024] FP16 + xs[M, 2048] BF16,
 * or hstripe combine writing moe_out[M, 2048] BF16) that already wrote [shard_bytes] into the
 * next UMA TX slot (`slot = (d_gpu_sync[1] + 1) & 1`). Launches 1 CTA x 32 threads issuing a
 * single __threadfence_system(), advancing d_gpu_sync[1], and ringing OP_ALLGATHER without any
 * copy or multi-CTA C2C fence storm. Supports any shard_bytes in [1, max_bytes].
 */
int ergo_rdma_allgather_bytes_ring_only(
    ergo_rdma_t *r,
    size_t shard_bytes,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe compressed 1-hop Decode AllReduce using FP8B128H (8320 B/row = 8192 FP8 E4M3 +
 * 64 x FP16 scales, 2.0x smaller wire than BF16). Fuses BF16->FP8B128H pack into UMA TX slot +
 * proxy doorbell, optional paced L2 prefetch on follower CTAs during RDMA wait, and deterministic
 * rank-order (0,1,2,3) FP32 accumulation -> BF16.
 */
int ergo_rdma_allreduce_fp8b128h_bf16(
    ergo_rdma_t *r,
    const void *d_in_bf16,      /* [M, 8192] BF16 */
    void *d_out_bf16,           /* [M, 8192] BF16 */
    size_t M,
    const void *prefetch_ptr,   /* optional L2 prefetch ptr during RDMA wait, may be NULL */
    size_t prefetch_bytes,
    cudaStream_t stream
);

/* Dual-region paced L2 prefetch variant of FP8B128H Decode AllReduce. */
int ergo_rdma_allreduce_fp8b128h_bf16_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t M,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
);

/*
 * Exact non-uniform token split across 4 ranks for decode ReduceScatter:
 *   tok_cnt(p) = M / 4 + (p < (M % 4) ? 1 : 0)
 *   tok_off(p) = (M / 4) * p + min(p, M % 4)
 */
void ergo_rdma_nonuniform_slice(int rank, int M, int *out_tok_off, int *out_tok_cnt);

/*
 * CUDA-graph-safe compressed Non-Uniform Decode ReduceScatter using NVFP4B16E8
 * (4672 B/row base or 4704 B/row with FP32 outlier sideband, 3.48x smaller wire than BF16).
 * Bit-exact with engine/prefill_fast_ops.cuh (E2M1 + UE4M3/16 + UE8M0/128 + FP32 outlier sideband).
 * `d_outlier_ch` is a device pointer to outlier channel indices (e.g. {2094}); may be NULL if n_outliers==0.
 */
int ergo_rdma_reducescatter_nvfp4b16e8_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,      /* [M * slots_per_tok, 8192] BF16 */
    void *d_out_bf16,           /* [tok_cnt(rank) * slots_per_tok, 8192] BF16 */
    size_t M,
    size_t slots_per_tok,
    const int32_t *d_outlier_ch,
    int n_outliers,
    const void *prefetch_ptr,   /* optional L2 prefetch ptr during RDMA wait, may be NULL */
    size_t prefetch_bytes,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe compressed Non-Uniform Decode ReduceScatter using FP8B128H
 * (8320 B/row = 8192 FP8 E4M3 + 64 x FP16 scales, 2.0x smaller wire than BF16).
 */
int ergo_rdma_reducescatter_fp8b128h_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,      /* [M * slots_per_tok, 8192] BF16 */
    void *d_out_bf16,           /* [tok_cnt(rank) * slots_per_tok, 8192] BF16 */
    size_t M,
    size_t slots_per_tok,
    const void *prefetch_ptr,   /* optional L2 prefetch ptr during RDMA wait, may be NULL */
    size_t prefetch_bytes,
    cudaStream_t stream
);

/*
 * Fast prefill 1-hop ReduceScatter on FP8B128 rows [total_rows, 8448 bytes] (8192 FP8 + 64 F32 scales).
 * Cuts prefill MoE RDMA traffic ~2x vs BF16, reduces 4 peers in FP32, writes [total_rows/4, 8192] BF16.
 */
int ergo_rdma_reducescatter_fp8b128_to_bf16(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out_bf16,
    size_t total_rows,
    cudaStream_t stream
);

/* Dedicated zero-copy Big-Buffer prefill collectives (up to 2048 tokens in ONE RDMA call!)
 * All Big-MR prefill collectives use a zero-incast 3-phase 1-to-1 permutation schedule
 * across both rails (TC=106 / SL=3), eliminating 3-to-1 switch incast & PFC pause storms. */
void *ergo_rdma_big_tx_ptr(ergo_rdma_t *r);

/* Multi-bank RS TX pointer (bank = 0..ERGO_BIG_TX_BANKS-1, each 224 MiB, pinned UMA mapped & RDMA-registered).
 * Bank 0 == ergo_rdma_big_tx_ptr(r). Use banks 0/1/2 to overlap micro-chunk RDMA with compute! */
void *ergo_rdma_big_tx_bank_ptr(ergo_rdma_t *r, int bank);

/* Disjoint AG-TX bank pointer (bank = 0..ERGO_RDMA_BIG_AG_TX_BANKS-1, each 16 MiB, pinned UMA mapped &
 * RDMA-registered in big_mr at ERGO_RDMA_BIG_AG_TX_OFFSET after Big RX). 100% disjoint from RS TX banks
 * so SM kernels reading RS tx_bank[c] can write AG TX data directly with zero aliasing! */
void *ergo_rdma_big_ag_tx_bank_ptr(ergo_rdma_t *r, int bank);

/* 16-byte alignment helper for piggyback Big-AG shard offsets:
 *   off0 = 0
 *   off1 = ergo_rdma_big_piggyback_align16(bytes0)
 *   off2 = off1 + ergo_rdma_big_piggyback_align16(bytes1)
 *   total_bytes = ergo_rdma_big_piggyback_align16(off2 + bytes2) */
static inline size_t ergo_rdma_big_piggyback_align16(size_t x) {
    return (x + 15ULL) & ~15ULL;
}

/* Exact wire row size for NVFP4B16E8 (hidden=8192): 4672 B (n_outliers==0) or 4704 B (1..8 outliers). */
size_t ergo_rdma_nvfp4b16e8_row_bytes(int n_outliers);

/* Pack [M, 8192] BF16 (e.g. shared expert output) into slot 0 of [M, 9, row_bytes] NVFP4B16E8 TX buffer
 * (bit-exact with grouped_prefill_fp8_v4.cu out_fmt=4 & prefill_comm_kernels_v3.cu NVFP4B16E8). */
int ergo_rdma_pack_bf16_to_nvfp4b16e8_slot0(
    const void *d_in_bf16,
    void *d_routes9_nvfp4,
    size_t M,
    const int32_t *outlier_ch,
    int n_outliers,
    cudaStream_t stream
);

int ergo_rdma_big_allreduce_bf16(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t n_elems,
    cudaStream_t stream
);

int ergo_rdma_big_rs_bf16(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t n_elems,
    cudaStream_t stream
);

int ergo_rdma_big_rs_fp8b128_zerocopy(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    cudaStream_t stream
);

int ergo_rdma_big_rs_nvfp4b16e8_zerocopy(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    cudaStream_t stream
);

int ergo_rdma_big_allgather_bytes(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    cudaStream_t stream
);

/* ---- Explicit-Bank Zero-Incast Big Collectives (for comm_stream / 2-microchunk overlap) ---- */

int ergo_rdma_big_rs_bf16_bank(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t n_elems,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_rs_fp8b128_zerocopy_bank(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_rs_nvfp4b16e8_zerocopy_bank(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_allgather_bytes_bank(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
);

/* Packs up to 3 contiguous device shards (p0, p1, p2; aligned to 16B) into ONE Big-MR TX bank,
 * runs ONE 0-SM zero-incast Big-AG, and unpacks all 4 ranks' shards into d_out0/d_out1/d_out2!
 * Automatically skips the Step 1 TX copy for any shard whose d_in pointer already points to
 * `tx_bank_dev + off` (either RS TX bank or disjoint AG-TX bank). */
int ergo_rdma_big_allgather_piggyback_bank(
    ergo_rdma_t *r,
    const void *d_in0, void *d_out0, size_t bytes0,
    const void *d_in1, void *d_out1, size_t bytes1,
    const void *d_in2, void *d_out2, size_t bytes2,
    int bank,
    cudaStream_t stream
);

/* Zero-copy piggyback Big-AG using disjoint AG-TX bank `bank` (`ergo_rdma_big_ag_tx_bank_ptr(r, bank)`).
 * Caller's SM kernels have already written the packed TX shards at off0=0,
 * off1=ergo_rdma_big_piggyback_align16(bytes0), off2=off1+ergo_rdma_big_piggyback_align16(bytes1).
 * Skips Step 1 TX copy completely; when `self_already_written != 0`, also skips Step 2B self-copy
 * and ONLY executes big_ring_doorbell + big_wait_doorbell + 3 remote-peer RX unpacks! */
int ergo_rdma_big_allgather_piggyback_zerocopy_bank(
    ergo_rdma_t *r,
    void *d_out0, size_t bytes0,
    void *d_out1, size_t bytes1,
    void *d_out2, size_t bytes2,
    int bank,
    int self_already_written,
    cudaStream_t stream
);

/* ---- Non-Blocking Split Async Big Collectives (Begin + Finish) ----
 * Enables overlapping 0-SM zero-incast RDMA wire transfer with GPU compute on the SAME or SEPARATE stream:
 *   1. *_begin(...) copies d_in -> TX bank (if d_in != NULL) and rings proxy doorbell, returning immediately!
 *   2. Caller runs GPU compute (e.g. gp_v4 of next micro-chunk into bank `1 - bank`).
 *   3. *_finish(...) waits for proxy ack_seq (ld.acquire.sys) and runs the coherent (__ldcv) reduce/gather kernel.
 * Note: Only one Big collective may be in-flight on the proxy at a time; call *_finish before next *_begin.
 */

int ergo_rdma_big_rs_begin(
    ergo_rdma_t *r,
    const void *d_in_or_null,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_rs_bf16_finish(
    ergo_rdma_t *r,
    void *d_out,
    size_t n_elems,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_rs_fp8b128_finish(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_rs_nvfp4b16e8_finish(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_allgather_begin(
    ergo_rdma_t *r,
    const void *d_in_or_null,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
);

int ergo_rdma_big_allgather_finish(
    ergo_rdma_t *r,
    void *d_out,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
);

/* Launch k_big_wait_only<<<1,32>>> and return device pointers (d_slot, big_dev) so fused GPU kernels
 * in prefill_fast_ops.cuh can read all 4 peers directly from Big UMA TX/RX without intermediate BF16 buffers!
 * Peer p's shard pointer for bank b and slot s = *d_slot is:
 *   (p == rank) ? (big_dev + (b&1)*ERGO_RDMA_BIG_TX_BANK_STRIDE + rank * shard_bytes)
 *               : (big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (s * 4 + p) * ERGO_RDMA_BIG_RX_STRIDE)
 */
int ergo_rdma_big_wait_only_ptrs(
    ergo_rdma_t *r,
    const uint32_t **out_d_slot,
    const uint8_t **out_big_dev,
    cudaStream_t stream
);

/*
 * CUDA-graph-safe 1-hop AllGather on raw bytes [shard_bytes] per rank -> [world_size * shard_bytes],
 * with optional paced L2 weight prefetch on up to 16 follower CTAs during the RDMA wait.
 */
int ergo_rdma_allgather_bytes_pf2(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
);

int ergo_rdma_allgather_bytes_pf(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    const void *pf_ptr,
    size_t pf_bytes,
    cudaStream_t stream
);

int ergo_rdma_allgather_bytes(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    cudaStream_t stream
);

/* Read hardware RoCE drop counters across opened rails (sum of out_of_sequence & packet_seq_err) */
void ergo_rdma_read_hw_errors(const ergo_rdma_t *r, uint64_t *oos_out, uint64_t *seq_err_out);

#ifdef __cplusplus
}
#endif
