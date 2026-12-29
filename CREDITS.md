# Credits & Upstream Attribution

This repository contains a standalone C++/CUDA (`sm_121a`) + raw `libibverbs` RoCEv2 + pure-Rust inference engine for **Amazon Ergo-1.1T** on 4× NVIDIA DGX Spark (GB10).

We gratefully acknowledge the upstream models, quantization tools, and open-source engineering that made this possible:

- **Amazon (`Amazon-FMR`)** — creators of **Ergo-1.1T** and the **Ergo-dspark** speculative drafter weights.
- **turboderp (`ExLlamaV3`)** — creator of the **EXL3** (`mcg` / `mul1`) quantization format and Hadamard rotation scheme used in the packed checkpoints.
- **MiaAI-Lab** — `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks` EXL3 2.50 bpw checkpoints and TP4 reference sharding work.
- **HawkBearPig** — `HawkBearPig/Ergo-dspark-EXL3-4bit` compressed 4-bit EXL3 DSpark drafter weights.
- **Bonelli Systems & Pico v2 (`dsgb10`)** — 32-bit Gumbel survival-probability fix (`-logf(-log1pf(-v))`, ported in `kernels/gumbel.cuh` from Pico Wave 12 commit `7630149`) eliminating FP32 `+INF` upper-tail rounding across `2³²` hash buckets.
- **mrfakename** — rank-2 WO LoRA adapter coefficients supported by the optional `v2-ablit` sidecar profile.
