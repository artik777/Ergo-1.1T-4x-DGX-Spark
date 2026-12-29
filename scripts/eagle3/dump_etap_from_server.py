#!/usr/bin/env python3
"""
dump_etap_from_server.py — Client driver for high-speed `ETAP` v2 prefill teacher-forcing dumps
from live `ergo-serve` (with `ERGO_TAP_DUMP_DIR` enabled), PLUS synthetic `ETAP` v2 generator
for end-to-end training/packing smoke tests!

Usage (Real 2,700 tok/s prefill dump against `ergo-serve`):
  python3 scripts/eagle3/dump_etap_from_server.py \
      --corpus ~/eagle3-data/corpus_eagle3.jsonl \
      --url http://127.0.0.1:8000/v1/chat/completions \
      --model amazon-ergo-tp4-ring-exl3-250 \
      --max-tokens-total 1500000 \
      --chunk-chars 6000

Usage (Synthetic ETAP v2 shards for instant trainer/packer verification):
  python3 scripts/eagle3/dump_etap_from_server.py \
      --generate-synthetic /tmp/etap_synth \
      --d2t /tmp/d2t_32k.bin \
      --num-seqs 16 --seq-len 256
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np

ETAP_V2_MAGIC = 0x325041544F475245  # "ERGOTAP2"
ETAP_V2_VERSION = 2
ETAP_HDR_FMT = "<Q8I3Q"
ETAP_HDR_SIZE = 64  # struct.calcsize("<Q8I3Q") == 64 bytes exact


def align64(x: int) -> int:
    return (x + 63) & ~63


def write_etap_v2(
    path: str,
    token_ids: np.ndarray,        # int32[T]
    target_next_ids: np.ndarray,  # int32[T]
    aux_5x8192_u16: np.ndarray,   # uint16[T, 40960] (raw BF16 bits)
    top16_ids: np.ndarray,        # int32[T, 16]
    top16_vals_f16: np.ndarray,   # float16[T, 16]
    lse_f32: np.ndarray,          # float32[T]
    prompt_tokens: int = 0,
    category_id: int = 0,
) -> int:
    """Write a 64-byte-aligned `ETAP` v2 binary shard and return total bytes written."""
    T = int(token_ids.shape[0])
    assert target_next_ids.shape == (T,)
    assert aux_5x8192_u16.shape == (T, 40960) and aux_5x8192_u16.dtype == np.uint16
    assert top16_ids.shape == (T, 16)
    assert top16_vals_f16.shape == (T, 16)
    assert lse_f32.shape == (T,)

    aux_offset = align64(ETAP_HDR_SIZE + 8 * T)
    logits_offset = align64(aux_offset + T * 40960 * 2)
    flags = (1 << 0) | (1 << 1)  # bit0=has_topk, bit1=vals_are_fp16

    hdr = struct.pack(
        ETAP_HDR_FMT,
        ETAP_V2_MAGIC,
        ETAP_V2_VERSION,
        T,
        int(prompt_tokens),
        8192,
        5,
        16,
        int(category_id),
        flags,
        aux_offset,
        logits_offset,
        0,
    )
    hdr_padded = hdr + b"\x00" * (ETAP_HDR_SIZE - len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as wf:
        wf.write(hdr_padded)
        wf.write(np.ascontiguousarray(token_ids, dtype="<i4").tobytes())
        wf.write(np.ascontiguousarray(target_next_ids, dtype="<i4").tobytes())
        cur = wf.tell()
        if cur < aux_offset:
            wf.write(b"\x00" * (aux_offset - cur))
        wf.write(np.ascontiguousarray(aux_5x8192_u16, dtype="<u2").tobytes())
        cur = wf.tell()
        if cur < logits_offset:
            wf.write(b"\x00" * (logits_offset - cur))
        wf.write(np.ascontiguousarray(top16_ids, dtype="<i4").tobytes())
        wf.write(np.ascontiguousarray(top16_vals_f16, dtype="<f2").tobytes())
        wf.write(np.ascontiguousarray(lse_f32, dtype="<f4").tobytes())
        return wf.tell()


def generate_synthetic_etap_dataset(
    out_dir: str,
    d2t_path: Optional[str],
    num_seqs: int,
    seq_len: int,
    seed: int = 123,
) -> None:
    """Create realistic synthetic ETAP v2 shards + manifest.jsonl for trainer/packer smoke tests."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    if d2t_path and os.path.isfile(d2t_path):
        d2t = np.fromfile(d2t_path, dtype="<i4")
    else:
        d2t = np.arange(32768, dtype="<i4")

    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    t0 = time.time()
    total_bytes = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for s in range(num_seqs):
            # Sample token sequences mostly within d2t (99% in-vocab, 1% rare OOV)
            draft_idx = rng.integers(0, min(4096, len(d2t)), size=seq_len + 1, dtype=np.int32)
            seq_full = d2t[draft_idx]
            # Inject 1% rare OOV tokens to exercise OOV masking in trainer
            oov_mask = rng.random(seq_len + 1) < 0.01
            seq_full[oov_mask] = rng.integers(200000, 262144, size=int(oov_mask.sum()), dtype=np.int32)

            token_ids = seq_full[:-1].astype(np.int32)
            target_next_ids = seq_full[1:].astype(np.int32)

            # Synthetic BF16 aux_5x8192 with realistic ~1.5 RMS scale
            aux_f32 = rng.standard_normal((seq_len, 40960), dtype=np.float32) * 0.8
            aux_u16 = (aux_f32.view(np.uint32) >> 16).astype(np.uint16)

            # Synthetic Top-16 logits where rank 0 == target_next_ids
            top16_ids = d2t[rng.integers(0, min(4096, len(d2t)), size=(seq_len, 16), dtype=np.int32)]
            top16_ids[:, 0] = target_next_ids
            base_logits = np.linspace(12.0, 2.0, 16, dtype=np.float32)[None, :] + rng.normal(
                0.0, 0.3, size=(seq_len, 16)
            ).astype(np.float32)
            base_logits = np.sort(base_logits, axis=1)[:, ::-1].astype(np.float32)
            # Exact logsumexp of top16 + small tail
            m = base_logits[:, :1]
            lse = (m[:, 0] + np.log(np.exp(base_logits - m).sum(axis=1) + 0.05)).astype(np.float32)
            top16_vals_f16 = base_logits.astype(np.float16)

            fn = f"etap_{s:06d}.etap"
            fp = os.path.join(out_dir, fn)
            nbytes = write_etap_v2(
                fp,
                token_ids=token_ids,
                target_next_ids=target_next_ids,
                aux_5x8192_u16=aux_u16,
                top16_ids=top16_ids,
                top16_vals_f16=top16_vals_f16,
                lse_f32=lse,
                prompt_tokens=min(16, seq_len // 4),
                category_id=s % 6,
            )
            total_bytes += nbytes
            rec = {
                "file": fn,
                "seq_id": s,
                "num_tokens": seq_len,
                "prompt_tokens": min(16, seq_len // 4),
                "category_id": s % 6,
                "split": "val" if (s % 10 == 9) else "train",
            }
            mf.write(json.dumps(rec) + "\n")

    print(
        f"[etap-synth] wrote {num_seqs} shards ({num_seqs * seq_len:,} tokens, "
        f"{total_bytes / (1024**2):.1f} MiB) in {time.time() - t0:.2f}s -> {out_dir}",
        flush=True,
    )


def post_prefill_dump(
    url: str,
    model: str,
    messages: List[Dict[str, str]],
    meta: Dict,
    api_key: str,
    timeout_s: int = 300,
) -> Dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "ergo_tap_meta": meta,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def split_text_chunks(text: str, max_chars: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            nl = text.rfind("\n", start + max_chars // 2, end)
            if nl > start:
                end = nl + 1
        chunk = text[start:end].strip()
        if len(chunk) >= 80:
            chunks.append(chunk)
        start = end
    return chunks


def run_server_dump(args) -> None:
    if not os.path.isfile(args.corpus):
        raise FileNotFoundError(f"Corpus JSONL not found: {args.corpus}")

    state_path = args.resume_state
    done_ids = set()
    if state_path and os.path.isfile(state_path):
        with open(state_path, "r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if line:
                    done_ids.add(line)
        print(f"[etap-dump] resuming: {len(done_ids)} sequences already dumped", flush=True)

    t0 = time.time()
    total_prompt_toks = 0
    sent = 0
    failed = 0

    state_f = open(state_path, "a", encoding="utf-8") if state_path else None
    # Optional packing buffer: pack short documents into ~pack_chars (~3K-4K token) Assistant-turn
    # sequences so 4x Spark runs at peak ~2,000+ tok/s AND trains on exact Assistant decode distribution!
    pack_chars = int(getattr(args, "pack_chars", 0) or 0)
    asst_turn = bool(getattr(args, "assistant_turn", False))
    pack_buf: List[str] = []
    pack_len = 0
    pack_cat = "en_prose"
    pack_cid = 1
    pack_idx = 0

    def flush_item(tag: str, msgs: List[Dict[str, str]], cat: str, cid: int, p_toks: int) -> None:
        nonlocal total_prompt_toks, sent, failed
        if tag in done_ids or total_prompt_toks >= args.max_tokens_total:
            return
        meta = {
            "seq_tag": tag,
            "category": cat,
            "category_id": cid,
            "prompt_tokens": p_toks,
        }
        try:
            resp = post_prefill_dump(args.url, args.model, msgs, meta, args.api_key)
            usage = resp.get("usage", {})
            pt = int(usage.get("prompt_tokens", 0))
            total_prompt_toks += pt
            sent += 1
            if state_f:
                state_f.write(tag + "\n")
                state_f.flush()
            if sent % 10 == 0 or sent <= 3:
                el = max(1e-3, time.time() - t0)
                rate = total_prompt_toks / el
                eta_s = max(0.0, (args.max_tokens_total - total_prompt_toks) / max(rate, 1.0))
                print(
                    f"[etap-dump] seqs={sent:5d} toks={total_prompt_toks:9,d}/{args.max_tokens_total:,d} "
                    f"rate={rate:6.0f} tok/s ETA={eta_s/60:.1f}m failed={failed}",
                    flush=True,
                )
        except Exception as e:
            failed += 1
            print(f"[WARN] tag={tag} failed: {e}", flush=True)

    def flush_pack() -> None:
        nonlocal pack_buf, pack_len, pack_idx
        if not pack_buf:
            return
        joined = "\n\n---\n\n".join(pack_buf)
        tag = f"pack_{pack_idx:06d}"
        pack_idx += 1
        pack_buf = []
        pack_len = 0
        if asst_turn:
            msgs = [
                {"role": "user", "content": "Provide a thorough, detailed technical explanation and examples."},
                {"role": "assistant", "content": joined},
            ]
        else:
            msgs = [{"role": "user", "content": joined}]
        flush_item(tag, msgs, pack_cat, pack_cid, 0)

    try:
        with open(args.corpus, "r", encoding="utf-8") as cf:
            for line_idx, line in enumerate(cf):
                if total_prompt_toks >= args.max_tokens_total:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cat = str(rec.get("category", "en_prose"))
                cid = int(rec.get("category_id", 1))
                rec_id = rec.get("id", line_idx)

                # Support both chat format (prompt+content) and raw text format (text)
                if "prompt" in rec and ("content" in rec or "reasoning_content" in rec):
                    flush_pack()
                    asst = ""
                    if rec.get("reasoning_content"):
                        asst += rec["reasoning_content"] + "\n"
                    asst += rec.get("content", "")
                    flush_item(
                        f"{rec_id}_0",
                        [
                            {"role": "user", "content": rec["prompt"]},
                            {"role": "assistant", "content": asst},
                        ],
                        cat,
                        cid,
                        int(rec.get("prompt_tokens", 0)),
                    )
                else:
                    txt = str(rec.get("text", "")).strip()
                    chunks = split_text_chunks(txt, args.chunk_chars)
                    for ci, ch in enumerate(chunks):
                        if total_prompt_toks >= args.max_tokens_total:
                            break
                        if pack_chars > 0:
                            if pack_buf and (pack_len + len(ch) > pack_chars):
                                flush_pack()
                            pack_buf.append(ch)
                            pack_len += len(ch)
                            pack_cat = cat
                            pack_cid = cid
                            if pack_len >= pack_chars:
                                flush_pack()
                        else:
                            msgs = (
                                [
                                    {"role": "user", "content": "Provide a thorough, detailed technical explanation and examples."},
                                    {"role": "assistant", "content": ch},
                                ]
                                if asst_turn
                                else [{"role": "user", "content": ch}]
                            )
                            flush_item(f"{rec_id}_{ci}", msgs, cat, cid, 0)
            flush_pack()
    finally:
        if state_f:
            state_f.close()

    el = max(1e-3, time.time() - t0)
    print(
        f"[etap-dump] DONE: {sent} seqs, {total_prompt_toks:,d} tokens in {el:.1f}s "
        f"({total_prompt_toks/el:.0f} tok/s), failed={failed}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ETAP v2 prefill teacher-forcing dumper & synthetic generator")
    ap.add_argument("--corpus", default="", help="Path to corpus_eagle3.jsonl or corpus.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="amazon-ergo-tp4-ring-exl3-250")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-tokens-total", type=int, default=1_500_000)
    ap.add_argument("--chunk-chars", type=int, default=6000, help="Max characters per prefill request (~1.5K-2K toks)")
    ap.add_argument("--pack-chars", type=int, default=0, help="If >0, pack consecutive short docs up to this char budget (~3K-4K toks/req for 2x dump speed)")
    ap.add_argument("--assistant-turn", action="store_true", help="Wrap packed text inside Assistant turn to match exact decode distribution")
    ap.add_argument("--resume-state", default="", help="Optional file tracking dumped seq tags for resume")

    # Synthetic test dataset mode
    ap.add_argument("--generate-synthetic", default="", help="Generate synthetic ETAP v2 shards into this dir")
    ap.add_argument("--d2t", default="", help="Optional d2t_32k.bin for realistic synthetic token IDs")
    ap.add_argument("--num-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    args = ap.parse_args()

    if args.generate_synthetic:
        generate_synthetic_etap_dataset(args.generate_synthetic, args.d2t, args.num_seqs, args.seq_len)
        return

    if not args.corpus:
        ap.error("Specify either --corpus <path> or --generate-synthetic <out_dir>.")
    run_server_dump(args)


if __name__ == "__main__":
    main()
