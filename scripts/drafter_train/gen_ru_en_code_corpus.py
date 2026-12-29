#!/usr/bin/env python3
"""
gen_ru_en_code_corpus.py — Zero-dependency on-policy corpus generator for Ergo-1.1T DSpark self-distillation.

Queries live `ergo-serve` (http://127.0.0.1:8000/v1/chat/completions) at temperature=0.0
across benchmark-clean Russian prose, English prose, English technical writing, and
Python/CUDA/Rust systems code prompts, writing `corpus.jsonl` ready for fast `ETAP` v1 prefill dumping.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from typing import Dict, List, Tuple

RU_PROSE_TOPICS = [
    "история создания Транссибирской магистрали и её инженерные вызовы в вечной мерзлоте",
    "как устроена навигация перелётных птиц по магнитному полю Земли и звёздам",
    "почему старинные скрипки Страдивари и Гварнери сохраняют уникальную акустику",
    "принцип работы механического анкерного спуска в швейцарских хронометрах",
    "экология глубоководных гидротермальных источников и хемосинтетические экосистемы",
    "как работают подводные оптические магистрали и эрбиевые усилители на дне океана",
    "эволюция книгопечатания от деревянных досок Восточной Азии до станка Гутенберга",
    "физика полёта самолёта вверх колёсами несмотря на несимметричный профиль крыла",
    "история двойной бухгалтерии в Венеции эпохи Возрождения и её влияние на торговлю",
    "геология вулканических рифтов Исландии и устройство геотермальных электростанций",
    "биохимия заквасочного хлебопечения и роль молочнокислых бактерий в ферментации",
    "как современные телескопы с адаптивной оптикой компенсируют турбулентность атмосферы",
    "конструкция вантовых мостов и борьба с аэродинамическим флаттером при сильном ветре",
    "логистика снабжения антарктических станций в условиях полярной зимы",
    "почему римский морской бетон укрепляется в солёной воде спустя две тысячи лет",
    "механизмы криптобиоза у тихоходок и их устойчивость к космической радиации",
    "как центральные банки управляют инфляцией с помощью процентного коридора",
    "устройство высокоскоростных токоприёмников и натяжения контактной сети железных дорог",
    "микоризные грибные сети и обмен питательными веществами между деревьями в лесу",
    "как спутниковая навигация ГЛОНАСС и GPS учитывает поправки теории относительности",
]

EN_PROSE_TOPICS = [
    "the history of submarine telegraph cables and how they reshaped nineteenth-century finance",
    "how suspension bridges suppress wind-induced flutter and manage thermal expansion",
    "the craft of restoring nineteenth-century pipe organs and tuning wooden reed pipes",
    "how ancient Polynesian navigators read ocean swell interference patterns across thousands of miles",
    "the logistics and metallurgy behind modern standardized intermodal shipping containers",
    "how honeybees integrate polarized skylight and the waggle dance to map forage patches",
    "the history of cartographic projections from Mercator to Equal Earth and their trade-offs",
    "how alpine glaciers carve U-shaped valleys and regulate downstream river hydrology",
    "the architectural mechanics of Gothic flying buttresses and ribbed groin vaults",
    "how deep-sea hydrothermal vents sustain chemosynthetic ecosystems without sunlight",
    "the economics of specialty coffee supply chains from smallholder farms to micro-roasters",
    "how human circadian clocks synchronize to morning light through retinal melanopsin",
]

EN_TECH_TOPICS = [
    "RoCEv2 lossless Ethernet with Priority Flow Control (PFC), ECN marking, and DCQCN congestion control",
    "how modern NVMe SSD controllers coordinate FTL mapping tables, wear leveling, and write amplification",
    "lock-free ring buffers and acquire-release memory ordering on ARMv9 vs x86-64 architectures",
    "how Linux io_uring eliminates syscall overhead via shared submission and completion queues",
    "the mechanics of MVCC snapshot isolation and write-ahead logging in PostgreSQL",
    "how GPU warp schedulers hide global memory latency with register file partitioning and occupancy",
    "BPE vs Unigram subword tokenization and byte-fallback UTF-8 handling in multilingual LLMs",
    "how Raft consensus prevents split-brain elections using term numbers and log matching invariants",
    "cache coherence protocols (MESI/MOESI) and false sharing pathologies in multithreaded C++",
    "how FlashAttention tiles Q/K/V in SRAM using online softmax rescaling to avoid HBM materialization",
    "QUIC transport protocol multiplexing, 0-RTT handshakes, and connection migration over UDP",
    "the tradeoffs between B-trees and LSM-trees under write-heavy vs range-scan workloads",
]

CODE_PROMPTS = [
    ("code_py", "Write a clean, well-documented Python module implementing an async token-bucket rate limiter with per-key burst limits, monotonic clock tracking, and a comprehensive pytest suite."),
    ("code_py", "Implement an exact Suffix Automaton (SAM) in Python supporting incremental token insertion, longest-match lookup, and occurrence counting, plus randomized brute-force verification tests."),
    ("code_py", "Write a Python library for streaming JSONL parsing and reservoir sampling with bounded memory, gzip support, and deterministic seeded reproducibility."),
    ("code_py", "Implement a Python topological scheduler for a DAG of tasks with bounded concurrency, retry backoff, cancellation propagation, and structured progress logging."),
    ("code_py", "Write a pure-NumPy implementation of grouped-query attention with NeoX rotary position embeddings and KV caching, verified against a reference attention calculation."),
    ("code_sys", "Write a self-contained CUDA C++ kernel implementing warp-specialized row-wise RMSNorm fused with per-token FP8 E4M3 quantization and power-of-two scaling, with host launch wrapper."),
    ("code_sys", "Write a standalone Rust library implementing a zero-copy lock-free SPSC ring buffer with cache-line padding, explicit Acquire/Release atomics, and multi-threaded stress tests."),
    ("code_sys", "Write a clean C++20 memory-mapped binary tensor archive reader/writer with 64-byte alignment, CRC32 checksum verification, and zero-copy span views."),
    ("code_sys", "Write a CUDA C++ kernel performing block-level online softmax + Top-8 reduction over 65,536 FP32 logits per row using warp shuffles and vectorized float4 loads."),
    ("code_sys", "Write a zero-dependency Rust HTTP/1.1 SSE streaming server parser handling chunked transfer encoding, keep-alive timeouts, and graceful shutdown."),
]

RU_STYLES = [
    "Напиши подробное, связное научно-популярное эссе (5–6 абзацев) на тему: {topic}. Пиши живым литературным русским языком без маркированных списков.",
    "Объясни доступно и глубоко, с конкретными физическими или историческими деталями: {topic}. Оформи текст как цельную журнальную статью на 4–5 абзацев.",
]

EN_STYLES = [
    "Write a clear, engaging 5-paragraph essay explaining {topic}. Use vivid, natural prose without bullet lists.",
    "Give a thorough, well-structured explanation of {topic}, weaving concrete mechanisms and historical context into flowing paragraphs.",
]

TECH_STYLES = [
    "Write a rigorous systems-engineering deep dive on {topic}. Cover invariants, failure modes, and quantitative performance tradeoffs.",
    "Explain {topic} at a principal-engineer level, tracing the data path step by step and highlighting subtle edge cases.",
]


def build_prompt_pool(target_count: int, seed: int) -> List[Tuple[str, int, str]]:
    """Returns list of (category_name, category_id, user_prompt)."""
    pool: List[Tuple[str, int, str]] = []
    for t in RU_PROSE_TOPICS:
        for s in RU_STYLES:
            pool.append(("ru_prose", 0, s.format(topic=t)))
    for t in EN_PROSE_TOPICS:
        for s in EN_STYLES:
            pool.append(("en_prose", 1, s.format(topic=t)))
    for t in EN_TECH_TOPICS:
        for s in TECH_STYLES:
            pool.append(("en_tech", 2, s.format(topic=t)))
    for cat, p in CODE_PROMPTS:
        cid = 3 if cat == "code_py" else 4
        pool.append((cat, cid, p))
        pool.append((cat, cid, p + " Include edge-case handling and benchmark timing."))
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:target_count] if target_count > 0 else pool


def post_chat(url: str, model: str, prompt: str, max_tokens: int, api_key: str) -> Dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate on-policy RU/EN/Code corpus from live ergo-serve")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="amazon-ergo-tp4-ring-exl3-250")
    ap.add_argument("--out", default=os.path.expanduser("~/dspark-train/corpus.jsonl"))
    ap.add_argument("--count", type=int, default=100, help="Number of prompts (0 = all built-in prompts)")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    prompts = build_prompt_pool(args.count, args.seed)
    print(f"[corpus] generating {len(prompts)} on-policy sequences from {args.url} -> {args.out}", flush=True)

    tot_tok = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as wf:
        for i, (cat, cid, prompt) in enumerate(prompts):
            try:
                resp = post_chat(args.url, args.model, prompt, args.max_tokens, args.api_key)
                msg = resp["choices"][0]["message"]
                usage = resp.get("usage", {})
                comp_tok = int(usage.get("completion_tokens", 0))
                rec = {
                    "id": i,
                    "category": cat,
                    "category_id": cid,
                    "prompt": prompt,
                    "content": msg.get("content", ""),
                    "reasoning_content": msg.get("reasoning_content", ""),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": comp_tok,
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                wf.flush()
                tot_tok += comp_tok
                if (i + 1) % 5 == 0 or (i + 1) == len(prompts):
                    el = max(1e-3, time.time() - t0)
                    print(
                        f"[{i+1:3d}/{len(prompts)}] cat={cat:8s} comp_tok={comp_tok:4d} "
                        f"total_comp={tot_tok:7d} avg_rate={tot_tok/el:.1f} tok/s",
                        flush=True,
                    )
            except Exception as e:
                print(f"[WARN] seq {i} ({cat}) failed: {e}", flush=True)

    print(f"[corpus] DONE: {tot_tok:,} completion tokens in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
