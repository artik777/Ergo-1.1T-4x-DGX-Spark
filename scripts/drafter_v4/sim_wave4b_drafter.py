#!/usr/bin/env python3
"""
sim_wave4b_drafter.py — Calibrated 4x NVIDIA DGX Spark (GB10 @ 2.2 GHz, TP4 EXL3 2.50 bpw)
Speculative Decoding Throughput Simulator & Wave 4B Renewal-Reward Verification.

Calibrated directly against live `ergo-fast v1.4` measurements:
  - M=1 raw decode (K=0): ~44.5 ms verify
  - EN_Prose (mean_k=2.53, M=3.53): 68.7 ms decode-only step (34.65 tok/s E2E, 2.49 tok/step)
  - RU_Prose (mean_k=2.89, M=3.89): 73.8 ms decode-only step (34.28 tok/s E2E, 2.63 tok/step)
  - Py_Code  (mean_k=3.20, M=4.20): 77.0 ms decode-only step (37.51 tok/s E2E, 3.00 tok/step)
  - Bench_C1 (mean_k=4.54, M=5.54): 82.4 ms decode-only step (55.45 tok/s, 4.57 tok/step)
  - M=8 full accept (8 tok/step):   ~89.5 ms verify (~93.5 ms step -> ~85.5 tok/s)

Compares:
  1. Baseline v1.4 (per-step exp_tok / T with stale linear verify_ms[1..8], ctx-blind)
  2. Wave 4B-1: Exact Renewal-Reward (max emit - lambda * T) + concave E_u(M) + ctx_len
  3. Wave 4B-2: Renewal-Reward Hybrid Spine-First FastTree (Single CUDA Graph, Depth-0 Top-2 + SAM/trigram)
  4. Wave 4B-3: + L=61 fc_fp8 overlap (-0.38 ms) + Top-512/shard sparse LM (-0.20 ms)
  5. Track C Training Options: C1A (Markov-only), C1B (DSpark LoRA+fc+Markov), C2 (1L EAGLE-3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

NUM_EXPERTS = 256
TOP_K = 8

# Live-calibrated Wave 3B+3C GB10 2.2 GHz TP4 verify_ms(M) at ctx=0 (concave E_u(M) with routing skew).
# Anchored to live v1.4 points: M=1 (44.4), M=4 (68.0), M=5.54 (78.0), M=8 (89.5), M=12 (105.0), M=16 (117.5).
CAL_VERIFY_MS = [
    0.0,
    44.44, 53.00, 60.80, 68.00, 74.30, 79.90, 84.90, 89.50,
    93.80, 97.80, 101.50, 105.00, 108.30, 111.40, 114.50, 117.50,
]
OLD_VERIFY_MS = [0.0, 44.0, 50.0, 55.5, 61.0, 66.5, 72.0, 77.5, 83.0]


def true_verify_ms(m: int, ctx_len: int = 256, is_tree: bool = False) -> float:
    ctx_ms = (ctx_len / 1000.0) * 0.163  # 16 global FP8 KV layers (shared across M via GQA-8)
    tree_extra = 0.65 if is_tree else 0.0
    return CAL_VERIFY_MS[m] + ctx_ms + tree_extra


def pick_k_old(conf: Sequence[float], draft_ms: float = 4.0, max_k: int = 7) -> int:
    best_k = 0
    best_tps = 1.0 / (draft_ms + OLD_VERIFY_MS[1])
    cum_p = 1.0
    exp_tok = 1.0
    for k in range(1, max_k + 1):
        cum_p *= conf[k - 1]
        exp_tok += cum_p
        tps = exp_tok / (draft_ms + OLD_VERIFY_MS[k + 1])
        if tps > best_tps:
            best_tps = tps
            best_k = k
    return best_k


def pick_k_renewal(conf: Sequence[float], ctx_len: int, lam: float, draft_ms: float = 4.3, max_k: int = 7) -> int:
    """Exact Renewal-Reward optimal linear k*: maximizes E[emit] - lambda * T(k+1)."""
    best_k = 0
    best_obj = 1.0 - lam * (draft_ms + true_verify_ms(1, ctx_len, False))
    cum_p = 1.0
    exp_tok = 1.0
    for k in range(1, max_k + 1):
        cum_p *= conf[k - 1]
        exp_tok += cum_p
        obj = exp_tok - lam * (draft_ms + true_verify_ms(k + 1, ctx_len, False))
        if obj > best_obj:
            best_obj = obj
            best_k = k
    return best_k


@dataclass
class StepSample:
    weight: float
    p_spine: Tuple[float, ...]
    p_alt0: float
    p_alt1_given_alt0: float
    p_graft0: float = 0.0
    p_graft1_given_g0: float = 0.0


def build_workloads() -> Dict[str, List[StepSample]]:
    return {
        "EN_Prose": [
            StepSample(0.36, (0.42, 0.58, 0.55, 0.52, 0.48, 0.45, 0.42), p_alt0=0.28, p_alt1_given_alt0=0.48, p_graft0=0.05, p_graft1_given_g0=0.55),
            StepSample(0.42, (0.72, 0.65, 0.58, 0.52, 0.46, 0.42, 0.38), p_alt0=0.14, p_alt1_given_alt0=0.40, p_graft0=0.03, p_graft1_given_g0=0.50),
            StepSample(0.22, (0.93, 0.87, 0.81, 0.74, 0.68, 0.62, 0.56), p_alt0=0.03, p_alt1_given_alt0=0.35),
        ],
        "RU_Prose": [
            StepSample(0.38, (0.44, 0.60, 0.58, 0.54, 0.50, 0.46, 0.42), p_alt0=0.27, p_alt1_given_alt0=0.48, p_graft0=0.05, p_graft1_given_g0=0.55),
            StepSample(0.38, (0.76, 0.70, 0.62, 0.55, 0.48, 0.42, 0.38), p_alt0=0.12, p_alt1_given_alt0=0.42, p_graft0=0.03, p_graft1_given_g0=0.50),
            StepSample(0.24, (0.94, 0.88, 0.82, 0.75, 0.68, 0.62, 0.56), p_alt0=0.03, p_alt1_given_alt0=0.35),
        ],
        "Py_Code": [
            StepSample(0.22, (0.50, 0.68, 0.65, 0.62, 0.58, 0.55, 0.50), p_alt0=0.26, p_alt1_given_alt0=0.52, p_graft0=0.06, p_graft1_given_g0=0.65),
            StepSample(0.40, (0.84, 0.78, 0.74, 0.68, 0.64, 0.60, 0.55), p_alt0=0.09, p_alt1_given_alt0=0.48, p_graft0=0.04, p_graft1_given_g0=0.60),
            StepSample(0.38, (0.96, 0.93, 0.90, 0.87, 0.84, 0.80, 0.76), p_alt0=0.02, p_alt1_given_alt0=0.40),
        ],
        "Bench_C1": [
            StepSample(0.18, (0.55, 0.68, 0.66, 0.62, 0.58, 0.54, 0.50), p_alt0=0.24, p_alt1_given_alt0=0.48),
            StepSample(0.42, (0.86, 0.82, 0.76, 0.72, 0.66, 0.62, 0.58), p_alt0=0.08, p_alt1_given_alt0=0.45),
            StepSample(0.40, (0.97, 0.94, 0.91, 0.88, 0.84, 0.80, 0.76), p_alt0=0.02, p_alt1_given_alt0=0.40),
        ],
    }


def eval_old(steps: List[StepSample], ctx_len: int, draft_ms: float = 4.3) -> Tuple[float, float, float]:
    tot_tok = tot_ms = tot_k = 0.0
    for s in steps:
        k = pick_k_old(s.p_spine, 4.0)
        cum = 1.0
        em = 1.0
        for i in range(k):
            cum *= s.p_spine[i]
            em += cum
        ms = draft_ms + true_verify_ms(k + 1, ctx_len, False)
        tot_tok += s.weight * em
        tot_ms += s.weight * ms
        tot_k += s.weight * k
    return tot_tok / tot_ms * 1000.0, tot_tok, tot_k


def eval_renewal_linear(steps: List[StepSample], ctx_len: int, draft_ms: float = 4.3) -> Tuple[float, float, float]:
    # Fixed-point iteration for global renewal rate lambda* = E[emit] / E[T] (converges in 3 iters!)
    lam = 0.035
    for _ in range(6):
        tot_tok = tot_ms = tot_k = 0.0
        for s in steps:
            k = pick_k_renewal(s.p_spine, ctx_len, lam, draft_ms)
            cum = 1.0
            em = 1.0
            for i in range(k):
                cum *= s.p_spine[i]
                em += cum
            ms = draft_ms + true_verify_ms(k + 1, ctx_len, False)
            tot_tok += s.weight * em
            tot_ms += s.weight * ms
            tot_k += s.weight * k
        lam = tot_tok / tot_ms
    return lam * 1000.0, tot_tok, tot_k


def eval_renewal_hybrid_fasttree(
    steps: List[StepSample], ctx_len: int, draft_ms: float = 4.35, max_m: int = 8, use_graft: bool = True
) -> Tuple[float, float, float, float]:
    """Exact Renewal-Reward Hybrid Linear / Spine-First FastTree (provably >= Linear!)."""
    lam = 0.035
    tree_frac = 0.0
    for _ in range(6):
        tot_tok = tot_ms = tot_m = tree_frac = 0.0
        for s in steps:
            # 1. Optimal Linear under renewal objective
            best_obj = 1.0 - lam * (draft_ms + true_verify_ms(1, ctx_len, False))
            best_em = 1.0
            best_ms = draft_ms + true_verify_ms(1, ctx_len, False)
            best_m = 1
            best_is_tree = False

            spine_cum = []
            c = 1.0
            em = 1.0
            for k in range(1, min(7, max_m - 1) + 1):
                c *= s.p_spine[k - 1]
                spine_cum.append(c)
                em += c
                ms = draft_ms + true_verify_ms(k + 1, ctx_len, False)
                obj = em - lam * ms
                if obj > best_obj:
                    best_obj = obj
                    best_em = em
                    best_ms = ms
                    best_m = k + 1
                    best_is_tree = False

            # 2. Candidate Spine-First Trees under exact same renewal objective (0.01 tok hysteresis)
            p_alt1 = s.p_alt0 * s.p_alt1_given_alt0
            p_g0 = s.p_graft0 if use_graft else 0.0
            bundles = [(1, s.p_alt0), (2, s.p_alt0 + p_alt1)]
            if use_graft and p_g0 > 0.0:
                bundles.append((2, s.p_alt0 + p_g0))
                bundles.append((3, s.p_alt0 + p_alt1 + p_g0))

            for L in range(1, len(spine_cum) + 1):
                base_em = 1.0 + sum(spine_cum[:L])
                for extra_n, extra_em in bundles:
                    M = 1 + L + extra_n
                    if M > max_m:
                        continue
                    em_tr = base_em + extra_em
                    ms_tr = draft_ms + true_verify_ms(M, ctx_len, True) + 0.05 * (s.p_alt0 + p_g0)
                    obj_tr = em_tr - lam * ms_tr
                    if obj_tr > best_obj + 0.01:
                        best_obj = obj_tr
                        best_em = em_tr
                        best_ms = ms_tr
                        best_m = M
                        best_is_tree = True

            tot_tok += s.weight * best_em
            tot_ms += s.weight * best_ms
            tot_m += s.weight * best_m
            if best_is_tree:
                tree_frac += s.weight
        lam = tot_tok / tot_ms
    return lam * 1000.0, tot_tok, tot_m, tree_frac


def main() -> None:
    print("=== 1. Calibrated Wave 3B+3C GB10 Verify Curve (M = 1..12, concave E_u(M)) ===")
    print("   M | Old_ms | True_256 | dT(M-1->M) | True_64K | True_256K")
    for m in range(1, 13):
        t256 = true_verify_ms(m, 256)
        t64k = true_verify_ms(m, 65536)
        t256k = true_verify_ms(m, 262144)
        old = f"{OLD_VERIFY_MS[m]:6.1f}" if m <= 8 else "   N/A"
        dt = f"{CAL_VERIFY_MS[m] - CAL_VERIFY_MS[m-1]:+6.2f}" if m > 1 else "   ---"
        print(f"  {m:2d} | {old} | {t256:8.2f} | {dt:10s} | {t64k:8.2f} | {t256k:9.2f}")

    workloads = build_workloads()
    for ctx_label, ctx_len in [("Short ctx (256)", 256), ("Long ctx (64K)", 65536), ("Ultra ctx (256K)", 262144)]:
        print(f"\n=== 2. Zero-Training Wave 4B Renewal-Reward Comparison — {ctx_label} ===")
        print(f"{'Workload':10s} | {'v1.4 Old':>9s} | {'W4B-1 RR':>9s} | {'W4B-2 Hyb':>9s} | {'W4B-3+Ovl':>9s} | {'Gain':>7s} | {'k_old->k_rr':>11s} | {'Tree%':>5s}")
        for name, steps in workloads.items():
            t0, em0, k0 = eval_old(steps, ctx_len, draft_ms=4.3)
            t1, em1, k1 = eval_renewal_linear(steps, ctx_len, draft_ms=4.3)
            t2, em2, m2, tf = eval_renewal_hybrid_fasttree(steps, ctx_len, draft_ms=4.35, max_m=8, use_graft=True)
            t3, em3, m3, tf3 = eval_renewal_hybrid_fasttree(steps, ctx_len, draft_ms=3.77, max_m=8, use_graft=True)
            gain = 100.0 * (t3 - t0) / t0
            print(f"{name:10s} | {t0:6.2f} t/s | {t1:6.2f} t/s | {t2:6.2f} t/s | {t3:6.2f} t/s | {gain:+6.2f}% | {k0:4.2f}->{k1:4.2f} | {100*tf3:4.0f}%")

    print("\n=== 3. Track C Training ROI Projections (Short ctx = 256, 4x GB10 @ 2.2 GHz) ===")
    scenarios = [
        ("v1.4 Live Baseline (EXL3 4b DSpark)",    4.3, 2.50, 2.63, 3.95, 4, 4, 6, False),
        ("Wave 4B Zero-Training (RR+Hyb+Ovl)",    3.8, 2.72, 2.86, 4.30, 4, 4, 7, True),
        ("C1A: Markov-Only (134M, ~15m 1xSpark)", 3.8, 2.95, 3.15, 4.55, 5, 5, 7, False),
        ("C1B: DSpark LoRA r64+fc+Markov (~2.5h)",4.9, 3.50, 3.75, 5.20, 6, 6, 8, False),
        ("C2: 1L EAGLE-3 (32K head, M=8 Tree)",   3.4, 4.70, 4.90, 6.50, 8, 8, 8, True),
        ("C2: 1L EAGLE-3 (32K head, M=12 Tree)",  3.4, 5.45, 5.65, 7.70, 12, 12, 12, True),
    ]
    print(f"{'Option':40s} | {'EN Prose':>10s} | {'RU Prose':>10s} | {'Py Code':>10s}")
    for label, d_ms, en_em, ru_em, co_em, m_en, m_ru, m_co, is_tr in scenarios:
        en_tps = en_em / (d_ms + true_verify_ms(m_en, 256, is_tr)) * 1000.0
        ru_tps = ru_em / (d_ms + true_verify_ms(m_ru, 256, is_tr)) * 1000.0
        co_tps = co_em / (d_ms + true_verify_ms(m_co, 256, is_tr)) * 1000.0
        print(f"{label:40s} | {en_tps:7.1f} t/s | {ru_tps:7.1f} t/s | {co_tps:7.1f} t/s")


if __name__ == "__main__":
    main()
