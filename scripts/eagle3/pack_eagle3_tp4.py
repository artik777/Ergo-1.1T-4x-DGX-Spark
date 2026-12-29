#!/usr/bin/env python3
"""
pack_eagle3_tp4.py — Offline TP4 Packer & Target Table Extractor for Wave 4C 1-Layer EAGLE-3.

Writes standard `ErgoPackHeader` (`pack/ergo_pack_format.h`) files `eagle3_rank{0..3}.ergo`
(< 300 MiB/rank!) ready for zero-copy load by `engine/eagle3.cu` on 4x NVIDIA DGX Spark (SM121):
  - `fc.fp8` [2048, 40960] + `fc.scale` [2048]          (80.0 MiB)
  - `ar_fc.fp8` [2048, 16384] + `ar_fc.scale` [2048]    (32.0 MiB)
  - `L0.qkv.fp8` [2560, 8192] + `L0.qkv.scale` [2560]   (20.0 MiB)
  - `L0.ctx_kv.fp8` [512, 8192] + `L0.ctx_kv.scale`     ( 4.0 MiB)
  - `L0.o.fp8` [8192, 2048] + `L0.o.scale` [8192]       (16.0 MiB)
  - `L0.gate_up.fp8` [8192, 8192] + `L0.gate_up.scale`  (64.0 MiB)
  - `L0.down.fp8` [8192, 4096] + `L0.down.scale`        (32.0 MiB)
  - `d2t` [32768] INT32 + all F32 RMSNorms              ( 0.3 MiB)
  - `lm_head_d2t` [8192, 8192] per rank:
      * `--lm-head-dtype fp4_g32` (default): packed E2M1 G32 (36.0 MiB) -> **284.3 MiB/rank (< 300 MiB!)**
      * `--lm-head-dtype none`: omitted (248.3 MiB/rank; gathered at init from target lm_head!)
      * `--lm-head-dtype fp8`: FP8 E4M3 (64.0 MiB -> 312.3 MiB/rank)

Also provides `--extract-target-tables` to extract `tok_embeddings_bf16.safetensors` (4.0 GiB)
and `lm_head_d2t_bf16.safetensors` (0.54 GiB) directly from `rank{0..3}.ergo` for fast `p620` transfer!
"""

from __future__ import annotations

import argparse
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file
except ImportError:
    st_load_file = None
    st_save_file = None

# Exact `pack/ergo_pack_format.h` constants
ERGO_PACK_MAGIC = 0x505431314F475245  # "ERGO11TP"
ERGO_PACK_VERSION = 1
PACK_ALIGN = 64

ERGO_DTYPE_F32 = 0
ERGO_DTYPE_BF16 = 1
ERGO_DTYPE_F16 = 2
ERGO_DTYPE_FP8E4M3 = 3
ERGO_DTYPE_INT8 = 4
ERGO_DTYPE_INT16 = 5
ERGO_DTYPE_INT32 = 6

HDR_FMT = "<Q14I2Q"
DESC_FMT = "<96s6I2Q"

# Exact FP4 E2M1 representable positive magnitudes & nibble table
# Nibble encoding: bit3=sign, bits2..0 -> {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
_E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def align_up(x: int, a: int = PACK_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def quant_fp8_per_channel(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric FP8 E4M3 quantization matching `engine/dspark.cu` & `eagle3.cu`."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).squeeze(-1).contiguous()  # [N] F32
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q.cpu(), scale.cpu()


def quant_fp4_e2m1_g32_rowmajor(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Continuous-BF16-scaled FP4 E2M1 Group-32 row-major quantization (exact match to `engine/eagle3.cu`):
      Input : w [N, K] (K % 32 == 0)
      Output:
        - q_bytes [N, K//2] uint8  (low nibble = even col 2i, high nibble = odd col 2i+1)
        - s_bf16  [N, K//32] bf16  (per-group continuous BF16 scale: amax_g / 6.0)
        - rscale  [N] float32      (per-row outer scale = 1.0; kept for uniform DsFp4Mat API)
    """
    N, K = w.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    wf = w.float()
    # Normalize per row first so group scales stay well within BF16 normal range
    row_amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)  # [N, 1]
    rscale = row_amax.squeeze(-1).contiguous()  # [N] F32
    wn = (wf / row_amax).view(N, K // 32, 32)   # in [-1, 1]

    g_amax = wn.abs().amax(dim=-1, keepdim=True)  # [N, K//32, 1]
    g_scale = (g_amax / 6.0).to(torch.bfloat16)
    g_scale_f = g_scale.float().clamp(min=1e-12)
    s_bf16 = g_scale.squeeze(-1).contiguous()  # [N, K//32] BF16

    u = wn / g_scale_f  # in [-6, 6]
    sign = (u < 0).to(torch.uint8) << 3
    au = u.abs()
    mids = _E2M1_MIDS.to(au.device)
    mag_code = torch.bucketize(au, mids).to(torch.uint8)  # 0..7
    nib = (sign | mag_code).view(N, K // 2, 2)
    q_bytes = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()  # [N, K//2] uint8
    return q_bytes.cpu(), s_bf16.cpu(), rscale.cpu()


def read_ergo_pack_tensors(pack_path: str) -> Tuple[dict, Dict[str, Tuple[int, List[int], int, int]]]:
    """Parse `ErgoPackHeader` and tensor directory from a `rank{r}.ergo` pack file."""
    with open(pack_path, "rb") as rf:
        hdr_bytes = rf.read(struct.calcsize(HDR_FMT))
        vals = struct.unpack(HDR_FMT, hdr_bytes)
        magic = vals[0]
        if magic != ERGO_PACK_MAGIC:
            raise ValueError(f"Bad ERGO_PACK_MAGIC in {pack_path}: 0x{magic:x}")
        hdr = {
            "rank": vals[2],
            "world_size": vals[3],
            "num_layers": vals[4],
            "hidden_size": vals[5],
            "vocab_local": vals[12],
            "num_tensors": vals[13],
            "data_offset": vals[15],
            "total_bytes": vals[16],
        }
        descs = {}
        desc_sz = struct.calcsize(DESC_FMT)
        for _ in range(hdr["num_tensors"]):
            db = rf.read(desc_sz)
            name_b, dt, ndim, s0, s1, s2, s3, off, nbytes = struct.unpack(DESC_FMT, db)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            descs[name] = (dt, [s0, s1, s2, s3][:ndim], off, nbytes)
    return hdr, descs


def extract_target_tables(target_pack_dir: str, d2t_path: str, out_dir: str) -> None:
    """
    Extract frozen target `tok_embeddings_bf16.safetensors` ([262144, 8192] BF16, 4.0 GiB)
    and `lm_head_d2t_bf16.safetensors` ([draft_vocab, 8192] BF16) from `rank{0..3}.ergo`!
    """
    os.makedirs(out_dir, exist_ok=True)
    d2t = np.fromfile(d2t_path, dtype="<i4")
    draft_vocab = int(d2t.shape[0])
    assert draft_vocab % 128 == 0 and 1024 <= draft_vocab <= 262144, f"Bad d2t len {draft_vocab}"

    t0 = time.time()
    emb_shards = []
    lm_d2t = torch.empty((draft_vocab, 8192), dtype=torch.bfloat16)

    for r in range(4):
        p = os.path.join(target_pack_dir, f"rank{r}.ergo")
        hdr, descs = read_ergo_pack_tensors(p)
        data_off = hdr["data_offset"]
        v_start = r * 65536
        v_end = v_start + 65536

        with open(p, "rb") as rf:
            # 1. tok_embeddings [65536, 8192] BF16
            emb_key = next((k for k in descs if "tok_emb" in k or "embed_tokens" in k), None)
            if emb_key is None:
                raise KeyError(f"Could not find tok_embeddings tensor in {p} (keys sample: {list(descs)[:10]})")
            dt, shape, off, nbytes = descs[emb_key]
            rf.seek(data_off + off)
            raw_emb = np.frombuffer(rf.read(nbytes), dtype=np.uint16).reshape(shape).copy()
            emb_shards.append(torch.from_numpy(raw_emb).view(torch.bfloat16))

            # 2. lm_head INT8 [65536, 8192] + scale [65536] F32 -> gather only rows in d2t!
            lm_key = next((k for k in descs if k in ("lm_head.int8", "output.weight", "lm_head.weight")), None)
            sc_key = next((k for k in descs if k in ("lm_head.scale", "output.scale", "lm_head.weight_scale")), None)
            if lm_key is None or sc_key is None:
                raise KeyError(f"Could not find lm_head int8/scale in {p}")
            _, _, sc_off, sc_nb = descs[sc_key]
            rf.seek(data_off + sc_off)
            scales = np.frombuffer(rf.read(sc_nb), dtype="<f4").copy()

            _, _, lm_off, _ = descs[lm_key]
            # Gather matching d2t rows directly via targeted seeks (zero full 512 MiB dequant!)
            mask = (d2t >= v_start) & (d2t < v_end)
            idxs = np.nonzero(mask)[0]
            for di in idxs:
                loc_row = int(d2t[di]) - v_start
                rf.seek(data_off + lm_off + loc_row * 8192)
                row_i8 = np.frombuffer(rf.read(8192), dtype=np.int8)
                row_f = row_i8.astype(np.float32) * float(scales[loc_row])
                lm_d2t[di] = torch.from_numpy(row_f).to(torch.bfloat16)

        print(f"[extract] rank {r}/3 processed ({len(idxs)} d2t rows gathered)", flush=True)

    tok_emb_full = torch.cat(emb_shards, dim=0).contiguous()  # [262144, 8192] BF16
    emb_out = os.path.join(out_dir, "tok_embeddings_bf16.safetensors")
    lm_out = os.path.join(out_dir, "lm_head_d2t_bf16.safetensors")
    if st_save_file is not None:
        st_save_file({"tok_embeddings": tok_emb_full}, emb_out)
        st_save_file({"lm_head_d2t": lm_d2t}, lm_out)
    else:
        emb_out = os.path.join(out_dir, "tok_embeddings_bf16.pt")
        lm_out = os.path.join(out_dir, "lm_head_d2t_bf16.pt")
        torch.save({"tok_embeddings": tok_emb_full}, emb_out)
        torch.save({"lm_head_d2t": lm_d2t}, lm_out)

    print(
        f"[extract] DONE in {time.time() - t0:.1f}s:\n"
        f"  {emb_out} ({os.path.getsize(emb_out) / (1024**3):.2f} GiB)\n"
        f"  {lm_out} ({os.path.getsize(lm_out) / (1024**2):.1f} MiB)",
        flush=True,
    )


def load_state_dict_any(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        if st_load_file is None:
            raise RuntimeError("`safetensors` package required to load .safetensors checkpoint")
        return st_load_file(path, device="cpu")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


def pack_tp4(
    ckpt_path: str,
    d2t_path: str,
    lm_head_d2t_path: Optional[str],
    out_dir: str,
    lm_head_dtype: str = "fp4_g32",
    lm_lora_alpha: float = 32.0,
) -> List[str]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    sd = load_state_dict_any(ckpt_path)

    if d2t_path and os.path.isfile(d2t_path):
        d2t_np = np.fromfile(d2t_path, dtype="<i4")
    else:
        d2t_np = np.arange(32768, dtype="<i4")
    draft_vocab = int(d2t_np.shape[0])
    assert draft_vocab % 128 == 0 and 1024 <= draft_vocab <= 65536, (
        f"d2t length ({draft_vocab}) must be a multiple of 128 in [1024, 65536]"
    )
    vocab_local = draft_vocab // 4
    d2t_t = torch.from_numpy(d2t_np.copy())

    # Required tensors from train_eagle3.py checkpoint
    fc_w = sd["ctx_proj.fc.weight"]                 # [8192, 40960]
    hidden_norm = sd["ctx_proj.hidden_norm.weight"].float()  # [8192]
    emb_norm = sd["ar_fuse.emb_norm.weight"].float()         # [8192]
    state_norm = sd["ar_fuse.state_norm.weight"].float()     # [8192]
    ar_fc_w = sd["ar_fuse.ar_fc.weight"]            # [8192, 16384]

    in_norm = sd["layer.in_norm.weight"].float()    # [8192]
    post_norm = sd["layer.post_norm.weight"].float()# [8192]
    q_norm = sd["layer.q_norm.weight"].float()      # [128]
    k_norm = sd["layer.k_norm.weight"].float()      # [128]
    final_norm = sd["final_norm.weight"].float()    # [8192]

    qkv_w = sd["layer.qkv_proj.weight"]             # [10240, 8192]
    o_w = sd["layer.o_proj.weight"]                 # [8192, 8192]
    gu_w = sd["layer.gate_up_proj.weight"]          # [32768, 8192]
    down_w = sd["layer.down_proj.weight"]           # [8192, 16384]

    H = int(fc_w.shape[0])
    assert H == 8192, f"Expected H=8192 for TP4 pack, got {H}"

    # Optional lm_head_d2t [32768, 8192] + merge optional trained LoRA residual
    lm_head_w: Optional[torch.Tensor] = None
    if lm_head_dtype != "none":
        if lm_head_d2t_path and os.path.isfile(lm_head_d2t_path):
            lm_sd = load_state_dict_any(lm_head_d2t_path)
            lm_head_w = lm_sd["lm_head_d2t"] if "lm_head_d2t" in lm_sd else next(iter(lm_sd.values()))
        elif "lm_head_d2t_weight" in sd:
            lm_head_w = sd["lm_head_d2t_weight"]
        if lm_head_w is not None and "lm_lora_A" in sd and "lm_lora_B" in sd:
            la = sd["lm_lora_A"].float()
            lb = sd["lm_lora_B"].float()
            scale = lm_lora_alpha / float(la.shape[0])
            lm_head_w = (lm_head_w.float() + (lb @ la) * scale).to(torch.bfloat16)

    out_paths: List[str] = []
    for r in range(4):
        tensors: List[Tuple[str, int, List[int], bytes]] = []

        def add_tensor(name: str, t: torch.Tensor, dt_code: int) -> None:
            t_c = t.contiguous().cpu()
            raw = memoryview(t_c.view(torch.uint8).reshape(-1).numpy()).cast("B")
            tensors.append((name, dt_code, list(t_c.shape), bytes(raw)))

        # Norms + d2t map (replicated across all 4 ranks)
        add_tensor("d2t", d2t_t, ERGO_DTYPE_INT32)
        add_tensor("hidden_norm", hidden_norm, ERGO_DTYPE_F32)
        add_tensor("emb_norm", emb_norm, ERGO_DTYPE_F32)
        add_tensor("state_norm", state_norm, ERGO_DTYPE_F32)
        add_tensor("final_norm", final_norm, ERGO_DTYPE_F32)
        add_tensor("L0.in_norm", in_norm, ERGO_DTYPE_F32)
        add_tensor("L0.post_norm", post_norm, ERGO_DTYPE_F32)
        add_tensor("L0.q_norm", q_norm, ERGO_DTYPE_F32)
        add_tensor("L0.k_norm", k_norm, ERGO_DTYPE_F32)

        # TP4 column-sharded fc: [2048, 40960]
        fc_q, fc_s = quant_fp8_per_channel(fc_w[r * 2048 : (r + 1) * 2048])
        add_tensor("fc.fp8", fc_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("fc.scale", fc_s, ERGO_DTYPE_F32)

        # TP4 column-sharded ar_fc: [2048, 16384]
        ar_q, ar_s = quant_fp8_per_channel(ar_fc_w[r * 2048 : (r + 1) * 2048])
        add_tensor("ar_fc.fp8", ar_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("ar_fc.scale", ar_s, ERGO_DTYPE_F32)

        # TP4 QKV: [Q(2048), K(256), V(256)] = [2560, 8192] + contiguous ctx_kv [512, 8192]
        q_sl = qkv_w[r * 2048 : (r + 1) * 2048]
        k_sl = qkv_w[8192 + r * 256 : 8192 + (r + 1) * 256]
        v_sl = qkv_w[9216 + r * 256 : 9216 + (r + 1) * 256]
        qkv_q, qkv_s = quant_fp8_per_channel(torch.cat([q_sl, k_sl, v_sl], dim=0))
        add_tensor("L0.qkv.fp8", qkv_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("L0.qkv.scale", qkv_s, ERGO_DTYPE_F32)

        ckv_q, ckv_s = quant_fp8_per_channel(torch.cat([k_sl, v_sl], dim=0))
        add_tensor("L0.ctx_kv.fp8", ckv_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("L0.ctx_kv.scale", ckv_s, ERGO_DTYPE_F32)

        # TP4 row-parallel O: [8192, 2048]
        o_q, o_s = quant_fp8_per_channel(o_w[:, r * 2048 : (r + 1) * 2048])
        add_tensor("L0.o.fp8", o_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("L0.o.scale", o_s, ERGO_DTYPE_F32)

        # TP4 column-sharded Gate+Up: [gate(4096), up(4096)] = [8192, 8192]
        g_sl = gu_w[r * 4096 : (r + 1) * 4096]
        u_sl = gu_w[16384 + r * 4096 : 16384 + (r + 1) * 4096]
        gu_q, gu_s = quant_fp8_per_channel(torch.cat([g_sl, u_sl], dim=0))
        add_tensor("L0.gate_up.fp8", gu_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("L0.gate_up.scale", gu_s, ERGO_DTYPE_F32)

        # TP4 row-parallel Down: [8192, 4096]
        dn_q, dn_s = quant_fp8_per_channel(down_w[:, r * 4096 : (r + 1) * 4096])
        add_tensor("L0.down.fp8", dn_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("L0.down.scale", dn_s, ERGO_DTYPE_F32)

        # TP4 vocab-sharded draft lm_head: [vocab_local, 8192] per rank (8192 for 32K, 12288 for 49K, 16384 for 65K)
        if lm_head_w is not None and lm_head_dtype != "none":
            lm_sl = lm_head_w[r * vocab_local : (r + 1) * vocab_local]
            if lm_head_dtype == "fp4_g32":
                lq, ls, lrs = quant_fp4_e2m1_g32_rowmajor(lm_sl)
                add_tensor("lm_head_d2t.fp4_q", lq, ERGO_DTYPE_INT8)
                add_tensor("lm_head_d2t.fp4_s", ls, ERGO_DTYPE_BF16)
                add_tensor("lm_head_d2t.rscale", lrs, ERGO_DTYPE_F32)
            elif lm_head_dtype == "fp8":
                lq, ls = quant_fp8_per_channel(lm_sl)
                add_tensor("lm_head_d2t.fp8", lq, ERGO_DTYPE_FP8E4M3)
                add_tensor("lm_head_d2t.scale", ls, ERGO_DTYPE_F32)

        # Serialize standard `ErgoPackHeader` pack file
        hdr_size = struct.calcsize(HDR_FMT)
        desc_size = struct.calcsize(DESC_FMT)
        data_offset = align_up(hdr_size + len(tensors) * desc_size, 4096)

        cur_off = 0
        descs = []
        for name, dt_code, shape, raw in tensors:
            nbytes = len(raw)
            cur_off = align_up(cur_off, PACK_ALIGN)
            s4 = (shape + [1, 1, 1, 1])[:4]
            name_b = name.encode("utf-8")[:95].ljust(96, b"\x00")
            descs.append(
                struct.pack(DESC_FMT, name_b, dt_code, len(shape), s4[0], s4[1], s4[2], s4[3], cur_off, nbytes)
            )
            cur_off += nbytes

        total_bytes = data_offset + align_up(cur_off, PACK_ALIGN)
        hdr = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC,
            ERGO_PACK_VERSION,
            r,
            4,
            1,           # num_layers = 1
            8192,        # hidden_size
            16,          # num_heads_local (64 / 4)
            2,           # num_kv_heads_local (8 / 4)
            128,         # head_dim
            0,           # num_experts
            0,           # moe_inter_local
            4096,        # shared_inter_local (16384 / 4)
            vocab_local, # draft_vocab / 4 (8192 for 32K, 12288 for 49K, 16384 for 65K)
            len(tensors),
            0,
            data_offset,
            total_bytes,
        )

        out_path = os.path.join(out_dir, f"eagle3_rank{r}.ergo")
        with open(out_path, "wb") as wf:
            wf.write(hdr)
            for db in descs:
                wf.write(db)
            wf.seek(data_offset)
            written = 0
            for _, _, _, raw in tensors:
                pad = align_up(written, PACK_ALIGN) - written
                if pad:
                    wf.write(b"\x00" * pad)
                    written += pad
                wf.write(raw)
                written += len(raw)
            pad_end = align_up(written, PACK_ALIGN) - written
            if pad_end:
                wf.write(b"\x00" * pad_end)

        out_paths.append(out_path)
        print(
            f"[eagle3-pack] wrote {out_path} ({total_bytes / (1024**2):.1f} MiB, {len(tensors)} tensors)",
            flush=True,
        )

    print(f"[eagle3-pack] ALL 4 TP4 RANKS PACKED in {time.time() - t0:.1f}s!", flush=True)
    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="TP4 Packer & Target Table Extractor for Ergo-1.1T EAGLE-3")
    ap.add_argument("--extract-target-tables", action="store_true", help="Extract tok_embeddings & lm_head_d2t from rank{0..3}.ergo")
    ap.add_argument("--target-pack-dir", default=os.path.expanduser("~/ergo-fast/packed"))

    ap.add_argument("--ckpt", default="", help="Trained EAGLE-3 checkpoint (.safetensors or .pt)")
    ap.add_argument("--d2t", default="", help="Path to d2t_32k.bin (int32[32768])")
    ap.add_argument("--lm-head-d2t", default="", help="Path to lm_head_d2t_bf16.safetensors ([32768, 8192])")
    ap.add_argument("--out-dir", required=True, help="Output directory for eagle3_rank{0..3}.ergo or extracted tables")
    ap.add_argument(
        "--lm-head-dtype",
        choices=["fp4_g32", "fp8", "none"],
        default="fp4_g32",
        help="Format for packed 32K draft lm_head (default fp4_g32 -> 284.3 MiB/rank < 300 MiB!)",
    )
    ap.add_argument("--lm-lora-alpha", type=float, default=32.0)
    args = ap.parse_args()

    if args.extract_target_tables:
        if not args.d2t:
            ap.error("--extract-target-tables requires --d2t <d2t_32k.bin>")
        extract_target_tables(args.target_pack_dir, args.d2t, args.out_dir)
        return

    if not args.ckpt:
        ap.error("--ckpt is required when packing TP4 eagle3_rank{0..3}.ergo")
    pack_tp4(
        ckpt_path=args.ckpt,
        d2t_path=args.d2t,
        lm_head_d2t_path=args.lm_head_d2t or None,
        out_dir=args.out_dir,
        lm_head_dtype=args.lm_head_dtype,
        lm_lora_alpha=args.lm_lora_alpha,
    )


if __name__ == "__main__":
    main()
