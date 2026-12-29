# super-ergo Scoreboard (4× NVIDIA DGX Spark, GB10 `sm_121a`, 2×200G Switched RoCEv2)

Hardware invariants: `GPU cap 2.2 GHz` / `CPU cap 1.8 GHz` across all 4 Sparks (`spark1` Head + `spark2..spark4` workers), switched dual-rail `200 GbE` RoCEv2 (`rocep1s0f1` `10.0.0.0/24`, `roceP2p1s0f1` `10.0.1.0/24`) with lossless PFC on `DSCP 26` (`traffic_class = 106`, `SL = 3`). Official `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks` (2.50 bpw `mcg`) + `HawkBearPig/Ergo-dspark-EXL3-4bit` (`block_size=8`). **100% lossless only.**

## 1. `spark-ergo` (vLLM + Custom SM121) — Batch 1 & Batch 2 Lossless Tuning

| ID | Profile | Prose RU/EN | Code Py | C1 (step) | C2 | C4 (step) | C8 (step) | PF 8K/32K/100K | RoCE OOS/SEQ | Eval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ring4` | Stock `oneshot-ring4` | — | — | `51.6` (`98.5ms`) | `51.2` | `92.8` (`166.0ms`) | `136.0` (`222.1ms`) | `2052/2087/2068` | lossy | `6/6 100%` |
| `S0` | `switched TC=106`, `K=7` | `27.0/28.7` | `50.4` | `48.1` (`97.9ms`) | `54.2` | `81.7` (`186.1ms`) | `127.0` (`235.8ms`) | `2079/2116/2071` | `+2055/+2532` | `6/6 100%` |
| `S1` | `libprefill_rdma_ring_tc106` + `NCCL_CH=4` | `20.3/22.2` | `45.4` | `43.1` (`98.1ms`) | `68.5` | `87.0` (`179.4ms`) | `122.1` (`230.1ms`) | `1950/2047/1994` | **`+0/+0`** | `6/6 100%` |
| `S2` | `RAW_CUBLAS_WQKV + SHARED` | `24.5/28.1` | `45.2` | `48.4` (`97.2ms`) | `52.2` | `76.4` (`196.5ms`) | `138.7` (`217.8ms`) | **`2134/2162/2121`** | `+3518/+3116` | `6/6 100%` |
| `S3` | `batch-shard` + `FP8_GEMV_MAX_M=16` | `22.2/25.5` | `45.9` | `51.4` (`98.8ms`) | `58.4` | `68.5` (`206.8ms`) | `138.3` (`217.1ms`) | `2021/2113/2081` | `+2887/+2088` | `6/6 100%` |
| `S4` | `DSpark K=5` | `21.7/23.7` | `43.4` | `51.6` (`91.3ms`) | `56.1` | `87.4` (`153.5ms`) | `133.1` (`211.5ms`) | `2049/2117/2080` | `+2502/+2710` | `6/6 100%` |
| `S5` | `greedy` + `BLK16` (+ `TC106`) | `24.0/28.0` | `45.8` | `48.5` (`97.1ms`) | `51.1` | `83.8` (`189.3ms`) | `138.3` (`215.9ms`) | `1948/2064/1997` | **`+0/+0`** | `6/6 100% d2` |
| `B2-0` | Warm baseline (`S0 + TC106`) | `22.9/24.5` | `45.5` | `51.6` (`98.4ms`) | `50.9` | `85.9` (`183.6ms`) | `120.4` (`230.9ms`) | `1958/2064/1997` | **`+0/+0`** | `6/6 100%` |
| `B2-1` | Core Combo `K=7` | `24.6/26.3` | **`50.2`** | `50.8` (`100.0ms`) | **`69.2`** | **`88.1`** (`184.8ms`) | `129.8` (`240.3ms`) | `2038/2047/2021` | **`+0/+0`** | `6/6 100%` |
| `B2-2` | `B2-1` + `SLICE=128` + `V4_STAGES=4` | `21.8/22.2` | `45.7` | `51.9` (`98.0ms`) | `54.7` | `76.4` (`182.9ms`) | `125.1` (`233.6ms`) | `1846/1892/1880` | **`+0/+0`** | `6/6 100%` |
| **`B2-3`** | **WINNER (`B2-1` + `DSpark K=6`)** | **`25.1/26.2`** | `45.7` | **`53.9` (`94.4ms`)** | `55.6` | `75.1` (`201.0ms`) | **`137.3` (`211.3ms`)** | **`2095/2092/2022`** | **`+0/+0`** | **`6/6 100%`** |
| `B2-4` | `B2-1` + `DSpark K=5` | `23.1/24.6` | `43.9` | `53.0` (**`88.9ms`**) | `56.9` | `78.2` (`178.2ms`) | `131.4` (`212.9ms`) | `1992/2055/2021` | **`+0/+0`** | `6/6 100%` |

## 2. `ergo-fast` (Standalone C++/CUDA + Raw `libibverbs` + Rust) Milestones
- **M1 (`comm/rdma_fabric.cu` + `kernels/ergo_ops.cu`):**
  - `test_ops_unit`: `rmsnorm + int8_lm_head_gemv(M=8,N=1024,K=8192)` → `max_abs_err = 0.000000 PASS`
  - `test_rdma_1hop` (4 Sparks, raw `libibverbs`, `TC=106/SL=3`): `16 KB` `AR=58.3µs / RS=49.4µs`, `128 KB` `AR=171.9µs / RS=104.7µs`, `512 KB` `AR=325.3µs / RS=158.3µs` (BF16 `0.5 ULP`).
- **M2 (`pack/ergo_pack.py` + `engine/ergo_weights.cu` + `engine/ergo_engine.cu`):**
  - Complete zero-PyTorch `libergo_fast.so` (`348 KB`) compiled cleanly on `sm_121a`, `ldd` verified (`libibverbs` + `libcudart` only).
