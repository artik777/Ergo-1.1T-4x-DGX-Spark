# Amazon Ergo-1.1T on 4× NVIDIA DGX Spark (`ergo-fast` · Pure C++/CUDA `sm_121a` + 400G RoCEv2 + Pure Rust)

> **Verified Production Release (`v1.0.0` · Wave 11–12 EXL3-v2 + EXL3-v1, 100% Lossless, GPU strictly locked at `2,200 MHz` / CPU `1,800 MHz`, `+0 / +0 / +0` RoCEv2 drops):**
> - ⚡ **Zero PyTorch · Zero vLLM · Zero Python runtime · Zero external Rust crates** — standalone C++/CUDA (`sm_121a`) + raw `libibverbs` dual-rail 400G RoCEv2 + `697 KB` pure-Rust OpenAI HTTP/SSE server (`ergo-serve`)
> - 🚀 **Cold Boot in `13–15 s` E2E** *(vs `240 s` on vLLM — **16× faster**)* with **`19.4–22.0 GiB` free RAM per Spark** *(**2.2× more** headroom than vLLM's `9.0 GiB`)*
> - 🎯 **100% Lossless Target Verification (`det_diffs=0`, `7/7` quality gate, `0` Gumbel `±∞`/NaN across `2³²`)** with native 4-bit EXL3 `DSpark` + 1-sync GPU `OPT-Tree` + `SamDrafterV4`
> - 🔥 **Pure Target `M=1` (no drafter): `30.48 tok/s` (`32.80 ms/step`)** · **C1 Decode (EXL3-v2 `mul1`, 2.2 GHz):** **`47.8 tok/s` EN Prose** · **`45.3 tok/s` RU Prose** · **`62.0 tok/s` Python** · **`64.4 tok/s` 20-language code avg** · **`76.2 tok/s` Strict JSON** · **`51.4–58.6 tok/s` Long-Context (32K–57K)**
> - 🔥 **Cold Prefill (16K / 32K, 2.2 GHz):** **`3,120 / 3,109 tok/s` on V1 (`mcg`, `+47%` vs vLLM)** and **`2,831 / 2,805 tok/s` on V2 (`mul1`, `+33%` vs vLLM)** with `ZULU-4862` 16K/32K retrieval PASS

This is a **complete, self-contained, reproducible source recipe** for serving **Amazon Ergo-1.1T** (`EXL3 2.50 bpw`, 64 layers, 256 routed experts, top-8, `512K` FP8 KV cache + `DSpark` 4-bit EXL3 drafter) on a switched **4× NVIDIA DGX Spark (`GB10 sm_121a`)** TP=4 cluster over dual-rail 400G RoCEv2.

> **Upstream Lineage & Licensing:** Standalone engine code licensed under **MIT** ([`LICENSE`](LICENSE)). Built to serve Amazon's **Ergo-1.1T** and **Ergo-dspark** weights using the **EXL3** quantization format ([`turboderp/exllamav3`](https://github.com/turboderp/exllamav3)), **MiaAI-Lab** TP4 EXL3 packs, **HawkBearPig** 4-bit EXL3 DSpark drafter, and the 32-bit Gumbel survival-probability fix (`kernels/gumbel.cuh`) ported from **Bonelli Systems / Pico v2** Wave 12 (`7630149`). See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (4× DGX Spark · Strict `2.2 GHz` GPU / `1.8 GHz` CPU Cap)

All measurements below were taken on the same 4× NVIDIA DGX Spark TP=4 cluster over switched dual-rail 200GbE ConnectX-7 RoCEv2 (`TC=106 / SL=3`, lossless PFC, `+0 / +0 / +0` hardware drops):

| Metric | `spark-ergo` (vLLM baseline) | `ergo-fast` V1 (`EXL3 mcg`) | **`ergo-fast` V2 (`EXL3-v2 mul1`, Wave 11–12)** |
| :--- | :---: | :---: | :---: |
| **Cold Boot (E2E)** | `240 s` | `14–15 s` | **`13–15 s` (`16×` faster)** |
| **Free RAM / Spark (`512K` KV)** | `9.0 GiB` | `19.4–21.0 GiB` | **`19.1–22.0 GiB` (`2.2×` more)** |
| **Quality & Determinism** | `6/6` | `7/7 PASS`, `det_diffs=0` | **`7/7 PASS`, `6/6` Gumbel HTTP, `16K/32K` NIAH PASS** |
| **Pure Target `M=1` (no drafter)** | — | — | **`30.48 tok/s` (`32.80 ms/step`)** |
| **C1 EN Prose (`T=0`)** | `~32 tok/s` | `41.8–42.1 tok/s` | **`47.80 tok/s` (`+49%` vs vLLM)** |
| **C1 RU Prose (`T=0`)** | — | `42.0 tok/s` | **`45.26 tok/s`** |
| **C1 Python Code (`T=0`)** | — | `56.7–60.0 tok/s` | **`62.02 tok/s`** |
| **C1 20-Language Code Matrix Avg** | — | `58.93 tok/s` | **`64.36 tok/s` (V2 leads `16/20` languages)** |
| **C1 Strict JSON (`T=0`)** | — | `55.2–58.5 tok/s` | **`76.17 tok/s`** *(V2 Ablit: `90.22` on 115t)* |
| **C1 Long-Context Decode (16K–57K)** | — | `45.8–58.6 tok/s` *(57K)* | **`45.15 / 51.36 tok/s` *(16K / 32K)*** |
| **Cold Prefill 16K (E2E TTFT)** | `~2,100 tok/s` | **`3,119.8 tok/s`** *(`+48%`)* | **`2,830.9 tok/s`** *(`+35%` vs vLLM)* |
| **Cold Prefill 32K (E2E TTFT)** | `2,115 tok/s` | **`3,108.5 tok/s`** *(`+47%`)* | **`2,804.5 tok/s`** *(`+33%` vs vLLM)* |
| **Cold Prefill 100K (E2E TTFT)** | `2,079 tok/s` (`38.1 s`) | `2,660.1 tok/s` (`29.8 s`) | `2,800+ tok/s` *(2×16K chunks)* |
| **RoCEv2 HW Drops (`OOS/SEQ/CNP`)** | `+0 / +0` | `+0 / +0 / +0` | **`+0 / +0 / +0` (all 4 Sparks)** |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
| :--- | :--- |
| **Target Model** | Amazon `Ergo-1.1T` (`64` layers: `L0` dense + `63` MoE layers, `256` experts, `top-8`, `hidden=8192`, `262,144` vocab) |
| **Quantization Packs Supported** | **V1 (`mcg`)**: `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks` (`2.50 bpw mcg`) · **V2 (`mul1`)**: `5-bit` dense, `6-bit` target LM head, `2.50 bpw mul1` routed MoE · Optional V2 WO rank-2 LoRA sidecar (`ERGO_PROFILE=v2-ablit`) |
| **Drafter** | `HawkBearPig/Ergo-dspark-EXL3-4bit` (`5-layer` Qwen3 DSpark packed directly in compressed 4-bit EXL3, `591 MiB/Spark`, `rotS8` 32K drafter KV, 2-stage FP4→INT8 drafter `lm_head`, 1-sync GPU `OPT-Tree` up to `M=16`, `SamDrafterV4` + target top-4 recycling) — **100% lossless target verification** |
| **KV Cache** | `--kv-tokens 524288` (`512K`): local SWA-512 ring (`16,384` slots) + global FP8 KV (optional `ERGO_KV5=1` 5-bit Hadamard global KV saves `34.4%` KV RAM, disabled by default) |
| **Hardware & Fabric** | 4× NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB UMA each), switched dual-rail 200GbE ConnectX-7 RoCEv2 (`TC=106, SL=3`), strictly capped at `GPU 2,200 MHz` / `CPU 1,800 MHz` |
| **Precision Guarantees** | **100% lossless target verification** (no relaxed draft acceptance, no expert pruning). `NVFP4B16E8` + exact `ch=2094` outlier sideband is used for prefill routed-output wire transport; Decode runs full BF16 non-uniform ReduceScatter (`0` bit diffs across 16.9M elements). 32-bit Gumbel survival sampling (`kernels/gumbel.cuh`) fixes FP32 `+INF` upper-tail rounding across all `2³²` hash buckets. |

---

## Architecture Overview

- **`comm/rdma_fabric.{h,cu}`**: Raw `libibverbs` dual-rail switched RoCEv2 (`TC=106, SL=3`), zero-incast 3-phase permutation ring (`22.5 GB/s`, `97.4%` of 200G QSFP line rate, `18.0 µs` 16 KB AllReduce), 0-SM GPU Command Processor `cuStreamBatchMemOp` doorbells for true Compute ∥ RDMA overlap, `IBV_SEND_INLINE`, and adaptive idle proxy backoff (0% idle CPU burn).
- **`engine/ergo_weights.{h,cu}`**: 8-thread `pread` direct-to-GPU loader (`~10 s` cold load for `75–86 GiB`/rank).
- **`engine/ergo_engine.cu` + `engine/prefill_fast_ops.cuh`**: Full 64-layer TP4 CUDA Graphs (`M=1..16`), 3-microchunk cross-layer wavefront prefill (`CHUNK=16384`), sequence-parallel FP32 residual, Direct-UMA 48-SM fused Combine + ResNorm, pinned verify I/O, and lockstep TCP RPC.
- **`kernels/`**: Hand-tuned Blackwell `sm_121a` CUDA kernels (`0 B` spills):
  - `decode_moe_v2_25bpw_sm121.cu` & `decode_moe_sm121_v4.cu` — persistent dynamic worklist EXL3 MoE megakernels with adaptive split-K and Direct-TX.
  - `grouped_prefill_fp8_v7_v2.cu` & `grouped_prefill_fp8_v6.cu` — persistent cooperative ROT+UP / DOWN MXFP8 prefill MoE (`107.1 TFLOP/s` on GB10).
  - `exl3_v2_dense_sm121.cuh` & `dense_fp8_fused_sm121.cuh` — 5-bit `mul1` `TileBuf5x2` fused Had128 decode GEMV + TMA `BK=128` fused prefill dense GEMMs.
  - `decode_attn_fp8.cu` — M-batched KV-shared `m16n8k16` MMA tree & linear decode attention (`8×` less KV traffic).
  - `router_mma_sm121.cuh`, `int8_lm_head_fused_sm121.cuh`, `dspark_2stage_lm.cuh`, `dspark_exl3_4bit_sm121.cuh`, `gumbel.cuh`, `wo_lora.cuh`.
- **`front/` (`ergo-serve`)**: `697 KB` zero-dependency pure Rust OpenAI HTTP/SSE server (`/health`, `/v1/models`, `/metrics`, `/v1/chat/completions`, `/v1/completions`) with HF-parity BPE tokenizer, Ergo `chat_template`, `<ctrl1>/<ctrl2>` reasoning, `<ctrl3>/<ctrl4>` tool calling, and SWA-safe Tier-1 prefix cache.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the complete technical breakdown and 12-wave engineering chronology (including negative results).

---

## Quick Start

### 1. Build (on all 4 Sparks, CUDA 13+ `sm_121a` + Rust)
```bash
./scripts/build.sh
```
This compiles `build/libergo_fast.so`, all `sm_121a` MoE/Prefill kernel libraries under `lib/`, unit test binaries, and the zero-dependency Rust server `build/ergo-serve`.

### 2. Pack Model & Drafter Weights (per rank)
```bash
# EXL3-v2 (recommended, 5b dense / 6b head / 2.5bpw mul1 MoE):
python3 pack/ergo_pack_v2.py --help

# EXL3-v1 (2.5bpw mcg):
python3 pack/ergo_pack.py --help

# Native 4-bit EXL3 DSpark drafter (591 MiB/Spark):
python3 pack/dspark_pack_exl3.py --help
```

### 3. Configure Cluster & Launch
```bash
cp launch/fleet.env.example launch/fleet.env
# Edit launch/fleet.env with your 4 Spark SSH hosts, head IP/port, and tokenizer.json path

# Preflight check without stopping running services:
ERGO_PROFILE=v2-stock ./scripts/start-ergo-fast.sh --check-files

# Launch all 4 ranks (OpenAI API on http://<HEAD_HOST>:<PORT>/v1):
ERGO_PROFILE=v2-stock ./scripts/start-ergo-fast.sh

# Stop cleanly across all 4 Sparks:
./scripts/stop-ergo-fast.sh
```

Available profiles via `ERGO_PROFILE`: `v2-stock` *(default recommended)*, `v1-stock`, `v1-ablit`, `v2-ablit` *(optional WO rank-2 LoRA sidecar)*.

---

## Verification & Regression Tests
- `tests/test_gumbel.py` — exhaustive `2³²` GB10 GPU sweep verifying `0` `±∞` / `NaN` Gumbel scores (`3/3` boundary tests).
- `tests/check_gumbel_http.py` — live HTTP regression test for the 3 historical `T=0.1` / `T=1.0` Gumbel `+INF` trigger seeds (`6/6 PASS`).
- `tests/bench_decode_matrix.py` — 20-language + EN/RU prose + strict JSON C1 SSE decode benchmark harness.
- `tests/test_rdma_1hop.cu`, `tests/test_ops_unit.cu`, `tests/check_wo_fused.cu`, `tests/compare_gp_v7_v2.py` — RDMA, fused kernel parity, and paired ABBA kernel microbenchmarks.

---

## License

Released under the [MIT License](LICENSE). See [`CREDITS.md`](CREDITS.md) for full upstream attributions.
