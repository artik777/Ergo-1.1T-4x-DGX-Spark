# Ergo-1.1T (`ergo-fast`) — 12-Wave Optimization & Negative-Results Chronology

All measurements were collected on **4× NVIDIA DGX Spark (GB10 `sm_121a`, 512 GiB UMA)** over switched dual-rail 200GbE ConnectX-7 RoCEv2 (`TC=106 / SL=3`, lossless PFC, `+0 / +0 / +0` drops) with clocks strictly capped at **GPU `2,200 MHz` / CPU `1,800 MHz`**. All target optimizations are **100% lossless** (exact greedy / Gumbel-Max target verification, no expert pruning, no relaxed acceptance).

---

## 1. Chronology of Verified Wins (Sprint A → Wave 12)

| Stage | Key Engineering Changes | Verified Outcome (2.2 GHz Cap) |
| :--- | :--- | :--- |
| **Baseline (`vLLM`)** | `spark-ergo` vLLM TP4 baseline | Cold boot `240 s`, `9.0 GiB` free RAM, EN `~32 tok/s`, 32K prefill `2,115 tok/s` |
| **Sprint A–C (`v1.0`)** | Standalone C++/CUDA `sm_121a` engine, `18.0 µs` 1-hop raw `libibverbs` dual-rail RoCEv2, 8-thread `pread` `cudaMalloc` loader, 64-layer TP4 CUDA Graphs, 5-layer DSpark + SAM, zero-dependency Rust `ergo-serve` | Cold boot **`11.3–12.8 s`**, `21–22 GiB` free RAM, `6/6` eval, `100%` tools, `det_diffs=0`, `+0/+0` RoCE |
| **Sprint D (`v1.1`)** | Zero-incast 3-phase dual-rail Ring RDMA (`22.5 GB/s`, `97.4%` line rate), 0-SM `cuStreamBatchMemOp` doorbells, `512`-thread 0-stack `NVFP4B16E8` Combine + post-FFN norm (`397.6 → 72.4 ms`, `5.5×`), warp top-8 router (`143 → 0.5 ms`) | Cold 32K prefill **`2,110 tok/s`**, true Compute ∥ RDMA overlap |
| **Wave 1 (`v1.2`)** | Exact global Top-1024/shard DSpark prefilter (replacing fixed 128-token buckets), Stage-C per-microchunk Flash Prefill, Tier-1 SWA-safe prefix cache | RU Prose `+6.76 tok/s` (`29.7 → 36.5`), 32K/100K prefill **`2,234 / 2,223 tok/s`** (passes vLLM) |
| **Wave 2 (`v1.3`)** | MXFP8 `MoE v5` + direct FP8→WHT, 2-stage FP4→INT8 DSpark `lm_head` (`100.0000%` recall, `-224 MiB` VRAM, `-1.1 ms/step`), exact BF16 non-uniform ReduceScatter (`0` bit diffs), confidence-calibrated `OPT-Tree` + 4.1 µs KV compaction | 32K prefill **`2,469 tok/s`**, Python **`41.8 tok/s`** |
| **Wave 3 (`v1.4`)** | `Prefill v6` zero-spill `BK=128` MXFP8 MoE (`107.1 TFLOP/s`), native 4-bit EXL3 `mul1` DSpark (`591 MiB`/Spark, `-330 MiB`, `1.85×` faster), shape-specialized SM121 FP8 GEMV (`24/24` cells faster) | 32K/100K prefill **`2,699 / 2,635 tok/s`**, `bench_endpoint` C1 **`55.45 tok/s`** |
| **Wave 4 (`v1.5`)** | Fused SM121 TMA `BK=128` FP8 Dense GEMM (`0 B` spills, `cos_sim=1.00000000`), Renewal-Reward adaptive depth + `SamDrafterV4` | 8K prefill **`2,489 tok/s`**, 100K **`2,660 tok/s` (`<30 s`)**, EN **`40.37`**, Python **`42.60`** |
| **Wave 5–6.5 (`v1.6`)** | M-batched KV-shared `m16n8k16` MMA decode attention (`8×` less KV traffic), persistent 192-CTA fused `decode_up → decode_down` MoE megakernel, Direct-UMA 48-SM RDMA Combine/ResNorm (`6 → 3` kernels/layer), 3-MC cross-layer wavefront prefill (`CHUNK=16384`) + zero-copy disjoint AG-TX, idle proxy backoff | V1 (`mcg`): EN/RU **`42.0`**, Python **`56.7–60.0`**, 57K decode **`58.6 tok/s` (`+39.2%`)**, 16K/32K cold prefill **`3,120 / 3,109 tok/s`** (`3,128` pure chunk) |
| **Wave 7–10 (EXL3-v2)** | Full `EXL3-v2` pack/engine integration (`5-bit` dense `TileBuf5x2` + fused Had128, `6-bit` target LM head, `2.50 bpw mul1` MoE), `v7_v2` persistent cooperative L2-ring prefill (`~12 MiB` L2 ring vs full rot buffer), 1-sync GPU `OPT-Tree`, `rotS8` DSpark KV, `IBV_SEND_INLINE`, opt-in `ERGO_KV5=1` 5-bit Hadamard global KV | V2 (`mul1`) online with `19–22 GiB` free RAM and zero RoCE drops |
| **Wave 11 (`d33de98`)** | Fused `FULL16` M=9..16 dense, adaptive `split-K` + narrow DOWN for small active expert counts, pre-captured ingest graphs `1..16`, RLS verify latency model, SAM spine extension + EV-gated Pass-2 | Pure target `M=1`: **`30.48 tok/s` (`32.80 ms`, `-4.05 ms`)**; EN **`47.80`**, RU **`45.26`**, Python **`62.02`**, JSON **`76.17`**, 20-lang avg **`64.36`**, 16K/32K decode **`45.15 / 51.36`** |
| **Wave 12 (`dbe64a6`..`26ac9e4`)** | 32-bit Gumbel survival-probability fix (`kernels/gumbel.cuh`, ported from Pico Wave 12 `7630149`) eliminating `+INF` upper-tail rounding across `2³²` inputs (`6/6` HTTP regression PASS); optional `v2-ablit` rank-2 WO LoRA sidecar (`468/468` tensors verified); TP4 thermal/clock sweep | **Zero `+INF`/NaN Gumbel corruptions**; `v2-ablit` verified (`62.54` 20-lang avg, `90.22` 115t JSON, `2,808 / 2,795` 16K/32K cold prefill) |

---

## 2. Documented Negative Results (Tested & Rejected)

- **`packed-v2-hstripe` (horizontal stripe resharding):** Added extra RDMA synchronization hops — regressed `M=1` `32.80 → 38.51 ms`, EN `47.80 → 38.38 tok/s`, JSON `76.17 → 67.73 tok/s`, and 16K prefill `2,805 → 1,805 tok/s`. Kept only as reference code; disabled by default.
- **Descending worklist sort in Decode MoE (`M=12..16`):** Bit-identical output, but `3–5%` slower (`1,105 → 1,162 µs` at `M=12`). Reverted.
- **Single-pass `32K` prefill chunk:** Implemented, benchmarked, and reverted in favor of 3-microchunk `CHUNK=16384` (which handles 32K+ contexts via two 16K passes with lower peak RAM and better thermal profile).
- **ROT+UP `r+8` L2 prefetch & constant-bound FP8 8192 variants (`26ac9e4`):** Verified bit-exact SHA-256 across 231 MB outputs via paired ABBA (`tests/compare_gp_v7_v2.py`), but no consistent speedup on realistic skewed expert routing (`-1.13%` uniform / `+1.34%` skew). Not promoted.
- **Disabling `shared_overlap` (`ERGO_SHARED_OVERLAP=0`):** Gained only `+2.9%` on single-token prefill (`2,814 → 2,894 tok/s`); kept `shared_overlap=1` as default.
