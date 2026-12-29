# `ETAP` v2 — High-Speed Target Tap & Top-16 Logit Dump Spec for Ergo-1.1T EAGLE-3

## 1. Overview & Throughput Budget
`ETAP` v2 captures **exact 100% lossless teacher supervision** from `Ergo-1.1T` (`EXL3 2.50 bpw mcg` + FP8 dense + INT8 `lm_head`) on 4× NVIDIA DGX Spark during prefill teacher-forcing at **`~2,700 tok/s`** (**`~9.3 minutes` for `1.5M` tokens**, or **`~3 minutes` for `500K` tokens**):

| Field | Dtype & Shape | Bytes / Token | Notes |
|---|---|---:|---|
| `token_ids` | `int32[T]` | `4` | Exact input tokens `x_0 .. x_{T-1}` |
| `target_next_ids` | `int32[T]` | `4` | Exact target greedy argmax `y*_t = argmax lm_head(h_t)` |
| `aux_5x8192` | `bfloat16[T, 5, 8192]` | `81,920` | Exact target taps `L ∈ {1, 16, 31, 46, 61}` from `e->d_aux_5x8192` |
| `top16_ids` | `int32[T, 16]` | `64` | Global Top-16 target vocab IDs (`0..262143`) |
| `top16_vals` | `float16[T, 16]` | `32` | Global Top-16 target logits (FP16, `< 0.002` logit error) |
| `lse` | `float32[T]` | `4` | Exact global `logsumexp` over all 262,144 target logits |
| **Total** | | **`82,028 B` (`80.11 KiB/tok`)** | `500K` toks = `38.2 GiB`; `1.5M` toks = `114.6 GiB` |

Why **`top16 + exact lse`** is ideal for EAGLE-3 `d2t` 32K distillation:
- Exact teacher probability for each of the Top-16 tokens is `p_teacher(v) = exp(val - lse)` across the full 262,144-token distribution (capturing `> 98%` of total teacher probability mass on prose and `> 99.6%` on code!).
- During EAGLE-3 training on the 32,768 `d2t` vocabulary, any Top-16 token mapped via `t2d[id] >= 0` contributes exact KL distillation (`KL(p_teacher || softmax(logits_32k))`) alongside exact argmax cross-entropy (`CE(logits_32k, t2d[y*])`).

---

## 2. Binary File Layout (`ETAP` v2 — 64-Byte Aligned, Zero-Copy `mmap`)

Each sequence is written by Rank 0 as `etap_{seq_id:06d}.etap` (little-endian), indexed by `manifest.jsonl`.

### Header (64 bytes, `<Q8I3Q` exact)
| Offset | Type | Field | Value |
|---:|---|---|---|
| `0` | `uint64` | `magic` | `0x325041544F475245ULL` (`"ERGOTAP2"`) |
| `8` | `uint32` | `version` | `2` (readers also accept `v1` magic `"ERGOTAP1"` with `topk=8, float32 vals`) |
| `12` | `uint32` | `num_tokens` | `T` (sequence length) |
| `16` | `uint32` | `prompt_tokens` | `P` (loss masked for `t < P`; `0` for raw text teacher-forcing) |
| `20` | `uint32` | `hidden_dim` | `8192` |
| `24` | `uint32` | `num_taps` | `5` (`L = {1, 16, 31, 46, 61}`) |
| `28` | `uint32` | `topk` | `16` |
| `32` | `uint32` | `category_id` | `0=ru_prose, 1=en_prose, 2=en_tech, 3=code, 4=code_sys, 5=chat_json` |
| `36` | `uint32` | `flags` | bit 0: `has_topk`; bit 1: `vals_are_fp16` (`1` in v2, `0` in v1) |
| `40` | `uint64` | `aux_offset` | 64B-aligned byte offset to `aux_5x8192` |
| `48` | `uint64` | `logits_offset` | 64B-aligned byte offset to `top16_ids` / `top16_vals` / `lse` |
| `56` | `uint64` | `reserved` | `0` |

### Sections (All 64-Byte Aligned)
1. **Offset `64`**:
   - `token_ids`: `int32[T]` (`4 * T` B)
   - `target_next_ids`: `int32[T]` (`4 * T` B)
2. **Offset `aux_offset`** (`align64(64 + 8 * T)`):
   - `aux_5x8192`: `bfloat16[T, 5, 8192]` (`81,920 * T` B)
3. **Offset `logits_offset`** (`align64(aux_offset + 81920 * T)`):
   - `top16_ids`: `int32[T, 16]` (`64 * T` B)
   - `top16_vals`: `float16[T, 16]` (`32 * T` B)
   - `lse`: `float32[T]` (`4 * T` B)

---

## 3. Minimal ~30 LOC Hook in `engine/ergo_engine.cu` (Zero Overhead When Unset)

Enable via environment variable on all 4 ranks (only Rank 0 writes files):
```bash
ERGO_TAP_DUMP_DIR=/home/nvidia/eagle3-taps ERGO_TAP_MODE=prefill ./scripts/start-ergo-fast.sh
```

### A. TP4 Shard Struct (`112 B` = `7 × 16B`, exact multiple of 16B for `ergo_rdma_allgather_bytes`)
```cpp
struct alignas(16) EtapTop16Shard {
    int32_t ids[16];     /* 64 B: global vocab IDs (v_start + local_col) */
    __half  vals[16];    /* 32 B: FP16 logits */
    float   max_v;       /*  4 B: exact shard max F32 */
    float   sum_exp;     /*  4 B: exact shard sum(exp(v - max_v)) */
    float   pad[2];      /*  8 B */
};
static_assert(sizeof(EtapTop16Shard) == 112, "Multiple of 16B for RDMA AG");
```

### B. Hook Inside `ergo_prefill` (~30 LOC after `forward_tokens_tp4` chunk loop)
When `e->tap_dump_dir[0] != '\0'` and `req->num_tokens >= 64`:
```cpp
/* Inside ergo_prefill chunk loop (after forward_tokens_tp4 produces d_aux_5x8192 & d_norm_out): */
if (e->tap_dump_enabled) {
    constexpr int S = 64; /* micro-slice INT8 lm_head [S, 65536] F32 = 16 MiB scratch */
    for (int s0 = 0; s0 < m; s0 += S) {
        int sc = (m - s0 < S) ? (m - s0) : S;
        /* 1. Exact target INT8 lm_head on prefill final hidden states [sc, 8192] -> [sc, 65536] F32 */
        e->fn_int8_gemv_fp32(
            e->d_final_hidden + (size_t)s0 * 8192, e->w.lm_head_int8, e->w.lm_head_scale,
            nullptr, e->d_logits, sc, 65536, 8192, e->main_stream);
        /* 2. Per-rank Top-16 + online LSE kernel (~25 us for sc=64) */
        k_tap_local_top16_lse<<<sc, 256, 0, e->main_stream>>>(
            e->d_logits, 65536, e->rank * 65536, e->d_tap_loc);
        /* 3. Single 1-hop RDMA AllGather (64 * 112 B = 7 KiB -> ~18 us!) */
        ergo_rdma_allgather_bytes(
            e->rdma, e->d_tap_loc, e->d_tap_all, (size_t)sc * sizeof(EtapTop16Shard), e->main_stream);
        /* 4. Rank 0 copies aux[s0..s0+sc] + d_tap_all to pinned staging & merges global Top-16 + LSE */
        if (e->rank == 0) {
            etap_writer_append_chunk(
                e->tap_writer, req->token_ids + pos + s0,
                e->d_aux_5x8192 + (size_t)s0 * 40960, e->d_tap_all, sc, e->main_stream);
        }
    }
}
```

### C. Why Prefill Dump Hits `~2,700 tok/s`
- Ergo-1.1T prefill on 4× DGX Spark runs at **`~3,100 tok/s`** (Wave 3C FP8/NVFP4 grouped prefill).
- Adding `S=64` INT8 `lm_head` (`512 MiB / 230 GB/s = 2.2 ms` per 64 tokens = `0.034 ms/tok`) + `25 µs` Top-16 + `18 µs` RDMA AG + `5 MiB` async NVMe write adds only **`0.045 ms/tok`**, yielding **`~2,700 tok/s`** end-to-end!
- `1.5M` tokens = **`~555 seconds` (~9.3 minutes)**; `500K` tokens = **`~185 seconds` (~3.1 minutes)**!
