# ergo-fast — Standalone C++/CUDA + Raw RDMA + Rust Engine for Ergo-1.1T (4× DGX Spark)

Zero-PyTorch, zero-vLLM, zero-Python inference engine purpose-built for **Amazon Ergo-1.1T (`EXL3 2.50 bpw mcg`) + DSpark (`4-bit EXL3`)** on **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** connected via a **switched dual-rail 200 GbE RoCEv2 fabric (`DSCP 26 / TC=106 / PFC prio 3`)**.

## Strict Engineering Invariants
1. **100% Lossless Quality Contract:** No expert pruning, no relaxed draft acceptance, no lossy FP4 MMA approximations. Every optimization must pass exact logit cosine parity (`cos >= 0.9999`) against the verified `spark-ergo` reference and `6/6` functional + `100%` tool-calling / strict JSON eval.
2. **Zero RoCE Packet Drops:** Every RDMA QP (decode collectives AND prefill ring) sets `grh.traffic_class = 106` (`(26 << 2) | 2`, DSCP 26 + ECT(0)) and `sl = 3`, routing strictly through hardware lossless PFC priority 3 on both 200G rails (`rocep1s0f1`, `roceP2p1s0f1`).
3. **Thermal Compliance:** Tuned for `GPU 2.2 GHz / CPU 1.8 GHz` caps across all 4 Sparks (`<= 112 GiB` total RSS per rank, zero swap).
4. **Full Preservation:** Completely isolated from `~/spark-ergo`, `~/ergo`, and `~/pico-keys-trial` (`DeepSeek`).

## Memory Budget per DGX Spark (125 GiB UMA)
| Component | `spark-ergo` (vLLM + PyTorch) | `ergo-fast` (C++/CUDA + Rust) |
|---|---:|---:|
| Routed EXL3 Experts (63L × 256, TP4) | `79.3 GiB` | `79.3 GiB` |
| Dense FP8 (`wqkv/wo/shared/L0`) + norms | `~5.8 GiB` | `~5.8 GiB` |
| `tok_embeddings` (TP4-sharded BF16) | `2.0 GiB` | `1.0 GiB` |
| Shared INT8 `lm_head` (TP4) + DSpark 4-bit | `2.3 GiB` | `2.3 GiB` |
| Runtime + CUDA Graphs + Scratch | `~18.5 GiB` (PyTorch/vLLM) | **`~2.5 GiB`** |
| **Hybrid FP8 KV Cache Pool** | `8.0 GiB` (`711K` tok / `512K` ctx) | **`24.0 GiB` (`~2.1M` tok / `1M` ctx!)** |
| **OS Headroom** | `9.0 GiB` free | **`~10.0 GiB` free** |

## Target Performance (`GPU 2.2 GHz / CPU 1.8 GHz`, 100% Lossless)
- **Cluster cold boot:** `~20–25 s` (O_DIRECT pre-packed `rank{r}.ergo` vs `~240 s` vLLM)
- **Decode `C1` step (`K=7`):** `~80–85 ms/step` (vs `97 ms` `spark-ergo`) via zero Python host gap (`-4 ms`), CUDA-graph-captured 1-hop raw `libibverbs` dual-rail `TC=106` collectives (`-6..8 ms`), and overlapped `shared || MoE || comm`.
- **Decode `C1` prose / code:** `35–42` / `58–65 tok/s` with lossless DSpark **SpecTree** (branching draft verification) + FP64 Gumbel-Max rejection sampling.
- **Cold Prefill (`32K/100K`):** `2,150–2,350 tok/s` with `+0 / +0` RoCE drops.

## Milestones
- **M1 — Raw RDMA Fabric (`comm/`):** Standalone 4-Spark 1-hop dual-rail `libibverbs` (`TC=106 / SL=3`) AllReduce / ReduceScatter / AllGather + microbenchmark (`tests/test_rdma_1hop.cu`).
- **M2 — Weight Packer & Layer-0/1 Parity (`pack/`, `engine/`):** `ergo-pack` converts `rank-{0..3}` safetensors → `rank{r}.ergo` (`~87 GiB`, 64-byte aligned, O_DIRECT load in `<20s`); standalone C++/CUDA 1-layer & 2-layer forward verified against `spark-ergo` (`cos >= 0.99995`).
- **M3 — Full 64-Layer TP4 Decode + Hybrid KV + CUDA Graphs (`engine/`, `kernels/`):** Reuses verified SM121 CUDA kernels (`decode_moe_sm121`, `fp8_gemv_sm121`, `flash_prefill_fp8_sm121`, `grouped_prefill_fp8_v4`), adds zero-overhead C++ Hybrid SWA(512)/Global FP8 KV (`24 GiB` / `1M` ctx) + full CUDA Graph capture.
- **M4 — DSpark Block-8 + Lossless SpecTree + Rust `ergo-serve` (`front/`):** Standalone Rust OpenAI HTTP/SSE server (`tokio` + `hyper 1.x` + SentencePiece/fastokens + Ergo reasoning/tool parsers + Prometheus `/metrics` for SparkDash) dynamically loading `libergo_fast.so`.
