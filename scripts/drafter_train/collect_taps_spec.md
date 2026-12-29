# `ergo-fast` Target Hidden-Tap & Top-K Logit Collection Spec (`ETAP` v1)

## 1. Objective & Design Constraints
Collect **exact on-policy self-distillation training data** from `Ergo-1.1T` (`EXL3 2.50 bpw mcg` + FP8 dense + INT8 `lm_head`) on 4× NVIDIA DGX Spark with:
- **Zero target weight changes** (100% lossless).
- **Zero overhead when disabled** (`ERGO_TAP_DUMP_DIR` unset -> branch never taken, identical CUDA graphs).
- **`< 1%` wall-clock overhead when enabled** during generation, or **`~2,200–2,400 tok/s`** in offline prefill teacher-forcing mode (dumping **200,000 tokens in ~85 seconds**!).
- **Exact parity with `engine/dspark.cu`**: taps are captured from the exact `d_aux_5x8192` buffer at the end of target layers `L ∈ {1, 16, 31, 46, 61}` (already computed by `k_tap_aux_fp32_to_bf16` in `engine/ergo_engine.cu:1147-1157`) and exact TP4 INT8 `lm_head` logits (`e->d_logits` `[M, 65536]` F32 per rank).

---

## 2. Two Collection Modes (Recommended: Mode B for Bulk + Mode A for Online Telemetry)

### Mode A: Live Decode Hook (During `ergo_decode_step`)
- Hooks right after `forward_tokens_tp4` / `forward_tree_tp4` verification + `ergo_aux_compact_accepted` (lines `2645` and `2695` of `engine/ergo_engine.cu`), **before** `dspark_ingest_context`.
- Captures the `n_emit` accepted rows (`[0..n_emit-1]`):
  - `token_ids[0..n_emit-1]` (anchor + accepted draft tokens; next token `y*` is `out->tokens[i]`).
  - `aux_5x8192[0..n_emit-1]` (`[n_emit, 40960]` BF16 = `80 KiB/tok`).
  - Exact global **Top-8 target logits** `(top8_ids[8], top8_vals[8])` + exact `logsumexp` scalar `lse` (`float32`, 4 B/tok) for exact KL divergence without storing 262,144 floats/token!
- **Overhead**:
  - Local per-rank Top-8 + LSE reduction on `e->d_logits` (`[M, 65536]` F32): **~22 µs** (1 CTA/row, 256 threads).
  - 4-rank RDMA AllGather of `TapTop8Shard` (`80 bytes/row` × `M <= 8` = `640 B`): **~19 µs**.
  - Async D2H copy of `n_emit × 80 KiB` (avg `~240 KiB`) into double-buffered pinned host ring (`64 MiB`) + dedicated background writer thread (`pwrite` / `O_APPEND`): **~15 µs** GPU-side.
  - **Total decode overhead**: `~56 µs` per `~68 ms` step = **`0.08%` overhead**!

### Mode B: High-Speed Prefill Teacher-Forcing Dump (Recommended for 50K–500K Tokens!)
Inspired by our proven `pico-keys-loop` 2-stage pipeline (`gen_corpus.py` -> `dump_features.py`):
1. **Stage 1 (`gen_ru_en_code_corpus.py`)**: Query live production `ergo-serve` (`http://127.0.0.1:8000/v1/chat/completions`) at `temperature=0.0` (greedy on-policy completions!) across 400–800 diverse RU Prose, EN Prose, Technical Writing, and Python/CUDA/Rust Code prompts. Saves `corpus.jsonl` (~150K–300K completion tokens, ~35–60 min at `~50 tok/s` or parallelized overnight).
2. **Stage 2 (Prefill Dump)**: Restart `ergo-serve` briefly with `ERGO_TAP_DUMP_DIR=/home/nvidia/dspark-train/taps` and `ERGO_TAP_MODE=prefill`, then replay each `[user, assistant]` conversation with `max_tokens=1`.
   - `emit_prefill_64L` ALREADY computes `d_aux_5x8192` (`[M, 40960]` BF16) whenever `need_dspark_taps=1`!
   - When `ERGO_TAP_MODE=prefill` is active, we simply run the target INT8 `lm_head` + `k_tap_top8_lse` in micro-slices of `S=64` rows over the completion token span `[prompt_len - 1 .. seq_len - 1]` (skipping prompt tokens where loss is masked anyway!).
   - **Throughput**: `~1,800–2,200 tok/s` (`200K` completion tokens dumped in **< 2 minutes**!).
   - **Storage**: `81,988 bytes/token`:
     - `50K` tokens = **`3.82 GiB`**
     - `200K` tokens = **`15.27 GiB`** (less than `0.8%` of `spark`'s `1.9 TiB` free NVMe!).

---

## 3. Exact C-ABI & Runtime Environment Hook (Zero ABI Break)

No breaking change to `ERGO_FAST_ABI_VERSION = 1`. Controlled strictly via environment variables on all 4 ranks (only Rank 0 writes files to NVMe; ranks 1..3 participate in the `80 B/row` Top-8 RDMA AllGather in lockstep):

| Env Var | Default | Meaning |
|---|---|---|
| `ERGO_TAP_DUMP_DIR` | *(unset)* | Directory for `etap_seq{id:06d}.bin` shards (Rank 0 creates if missing). Unset = 100% disabled. |
| `ERGO_TAP_MODE` | `decode` | `decode`: capture accepted decode tokens per step; `prefill`: capture full completion span during `ergo_prefill` when `seq_len >= 64`. |
| `ERGO_TAP_PROMPT_SKIP` | `0` | Optional number of prefix tokens to skip `lm_head` Top-8 extraction on (still writes `aux_5x8192` for context!). |
| `ERGO_TAP_TOPK` | `8` | Number of top target logits saved per token (fixed at `8` in `ETAP` v1). |
| `ERGO_TAP_MAX_SEQS` | `0` | Stop dumping cleanly after N sequences (`0` = unlimited). |

Optional HTTP request extension in `front/src/main.rs` (additive JSON field, ignored when `ERGO_TAP_DUMP_DIR` is unset):
```json
{
  "model": "amazon-ergo-tp4-ring-exl3-250",
  "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "max_tokens": 1,
  "temperature": 0.0,
  "ergo_tap_meta": {
    "seq_tag": "ru_prose_0042",
    "category": "ru_prose",
    "prompt_tokens": 96
  }
}
```
And optional C-API helper (purely additive, does not touch existing structs):
```c
/* Set per-request metadata tag & prompt_len boundary for next prefill/decode sequence (rank 0 only) */
int ergo_tap_begin_seq(ergo_engine_t *engine, uint32_t seq_tag_id, uint32_t category_id, uint32_t prompt_tokens);
int ergo_tap_end_seq(ergo_engine_t *engine);
```

---

## 4. Exact GPU Kernel for Global Top-8 + Exact `logsumexp` (TP4 Lockstep)

In `engine/ergo_engine.cu`, right after `e->d_logits` (`[M, 65536]` F32 local vocab shard) is produced:

```cpp
struct alignas(16) TapTop8Shard {
    int32_t ids[8];   /* 32 B: global vocab IDs (vocab_start + local_col) */
    float   vals[8];  /* 32 B: exact F32 logits */
    float   max_v;    /*  4 B: shard max logit across all 65,536 cols */
    float   sum_exp;  /*  4 B: sum_{c=0}^{65535} exp(logit[c] - max_v) */
    float   pad0;     /*  4 B */
    float   pad1;     /*  4 B */
};
static_assert(sizeof(TapTop8Shard) == 80, "80 bytes = 5 x 16B for ergo_rdma_allgather_bytes");
```

1. **Kernel `k_tap_local_top8_lse<<<M, 256, 0, st>>>(d_logits, 65536, v_start, d_tap_loc)`**:
   - Pass 1 (register-only, coalesced `float4` loads): each thread maintains its thread-local Top-8 + running online `(m_max, l_sum)` across `65536 / 256 = 256` logits.
   - Pass 2 (warp + block reduction in shared memory): exact merge of 256 threads' Top-8 and online `(max_v, sum_exp)` into `TapTop8Shard d_tap_loc[m]`.
   - Runtime for `M=8`: `8 × 65536 × 4 B = 2 MiB` read at `230 GB/s` -> **`~9 µs`** compute + **`~13 µs`** reduction = **`22 µs`**!
2. **TP4 AllGather**:
   - `ergo_rdma_allgather_bytes(e->rdma, d_tap_loc, d_tap_all, M * sizeof(TapTop8Shard), st);`
   - Rank 0 merges the `4 × 8 = 32` candidates on CPU into exact **Global Top-8** `(top8_ids[8], top8_vals[8])` and exact **Global `logsumexp`**:
     ```cpp
     double gmax = max_r(sh[r].max_v);
     double gsum = sum_r(sh[r].sum_exp * exp(sh[r].max_v - gmax));
     float  lse  = (float)(gmax + log(gsum));
     ```
   - **Why `lse` is a game-changer**: With `(top8_ids, top8_vals, lse)`, the exact probability of each Top-8 teacher token is `p_teacher(v) = exp(top8_vals[k] - lse)` — **exact normalized teacher probabilities across all 262,144 tokens in just 68 bytes/token!** (The tail mass `1 - sum_{k<8} p_k` is typically `< 0.03` on code and `< 0.12` on prose.)

---

## 5. Exact Binary Shard Format (`ETAP` v1 — Zero-Copy `mmap` for PyTorch)

Each sequence is written as one self-contained `.etap` binary file (64-byte aligned, little-endian), plus an append-only `manifest.jsonl` index in `ERGO_TAP_DUMP_DIR`.

### Header (64 bytes)
| Offset | Type | Field | Value |
|---:|---|---|---|
| `0` | `uint64` | `magic` | `0x315041544F475245ULL` (`"ERGOTAP1"`) |
| `8` | `uint32` | `version` | `1` |
| `12` | `uint32` | `num_tokens` | `T` (total sequence length in tokens) |
| `16` | `uint32` | `prompt_tokens` | `P` (completion starts at index `P`; context uses `[0..T-1]`, loss masks `< P`) |
| `20` | `uint32` | `hidden_dim` | `8192` |
| `24` | `uint32` | `num_taps` | `5` (`L = {1, 16, 31, 46, 61}`) |
| `28` | `uint32` | `topk` | `8` |
| `32` | `uint32` | `category_id` | `0=ru_prose, 1=en_prose, 2=en_tech, 3=code_py, 4=code_sys, 5=math_json` |
| `36` | `uint32` | `flags` | bit 0: `1 = has_top8_logits`; bit 1: `1 = greedy_on_policy` |
| `40` | `uint64` | `aux_offset` | byte offset to `aux_5x8192` section (64B aligned) |
| `48` | `uint64` | `logits_offset` | byte offset to `top8` section (64B aligned) |
| `56` | `uint64` | `reserved` | `0` |

### Sections (Strictly 64-Byte Aligned)
1. **Token IDs** (at offset `64`):
   - `token_ids`: `int32[T]` (`4 * T` bytes) — exact input token IDs `x_0 .. x_{T-1}`.
   - `target_next_ids`: `int32[T]` (`4 * T` bytes) — exact target greedy token `y*_t` predicted at position `t` (for on-policy completion tokens `t >= P`, `y*_t == token_ids[t+1]`).
2. **Target Aux Hidden Taps** (at `aux_offset`):
   - `aux_5x8192`: `bfloat16[T, 40960]` (`81,920 * T` bytes) — exact row-major copy of `d_aux_5x8192` from layers `{1, 16, 31, 46, 61}`.
3. **Target Global Top-8 Logits + Exact LSE** (at `logits_offset`, when `flags & 1`):
   - `top8_ids`: `int32[T, 8]` (`32 * T` bytes).
   - `top8_vals`: `float32[T, 8]` (`32 * T` bytes).
   - `lse`: `float32[T]` (`4 * T` bytes).

### Bytes & Bandwidth Budget
- Total per token: `4 + 4 + 81,920 + 32 + 32 + 4 = 81,996 bytes` (**`~80.07 KiB/tok`**).
- At `2,000 tok/s` prefill dump rate: `160 MB/s` sequential write (NVMe sustains `> 3,500 MB/s` -> **zero I/O bottleneck**).
- Async double-buffered pinned host ring (`2 × 32 MiB`) + 1 background `std::thread` ensures `ergo_prefill` / `ergo_decode_step` never stalls on `write()`.

---

## 6. Verification Checklist Before Training
1. **Parity check**: Run `train_dspark_lora.py --eval-only` on 10 dumped `.etap` sequences with **untouched** `Amazon-FMR/Ergo-dspark` BF16 weights and verify:
   - Step-0 top-1 draft acceptance matches live `ergo-serve` acceptance (`~70–75%` at offset `k=0` on RU prose, `~82–86%` on Python code).
   - `aux_5x8192` RMS magnitude matches `fc` input scale (`std ~ 1.0–4.0`, zero NaNs/Infs).
   - `top8_ids[:, 0] == target_next_ids` for `100.0%` of greedy positions.
2. **Leakage check**: Ensure `manifest.jsonl` splits `90% train / 10% val` by sequence ID with **zero prompt overlap** against the live scoreboard eval prompts (`spark-ergo eval`, `bench_endpoint`, RU prose / Python code scoreboard prompts).
