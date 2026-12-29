#!/usr/bin/env python3
"""
ergo_pack.py — Streaming offline weight packer for ergo-fast (`rank-{r}` safetensors -> `rank{r}.ergo`).

Streams layers, but the embedding and output stages load full tensors before slicing.
TP4-shards all dense projections and embeddings,
quantizes dense linears to row-major FP8 E4M3 + F32 per-row scales (matching fp8_gemv_sm121.cu),
quantizes lm_head to symmetric per-channel INT8 + F32 scales, and packs all 63 layers of
EXL3 mcg routed experts into contiguous 4096-byte-aligned slabs for ~15s single-slab UMA load.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch

ERGO_PACK_MAGIC = 0x505431314F475245  # "ERGO11TP"
ERGO_PACK_VERSION = 1
ERGO_PACK_ALIGN = 4096

DTYPE_MAP = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float8_e4m3fn: 3,
    torch.int8: 4,
    torch.int16: 5,
    torch.int32: 6,
}


def align_up(v: int, a: int = 64) -> int:
    return (v + a - 1) & ~(a - 1)


def read_safetensors_index(rank_dir: Path) -> dict[str, tuple[Path, str, list[int], int, int]]:
    """Map tensor_name -> (file_path, dtype_str, shape, abs_data_offset, nbytes)."""
    idx = {}
    for sf in sorted(rank_dir.glob("*.safetensors")):
        with open(sf, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len))
            base = 8 + hdr_len
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = v["data_offsets"]
                idx[k] = (sf, v["dtype"], v["shape"], base + off0, off1 - off0)
    return idx


ST_DTYPE = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "I16": torch.int16,
    "I32": torch.int32,
    "I8": torch.int8,
}


def load_tensor(idx, name: str) -> torch.Tensor:
    sf, dt_s, shape, abs_off, nbytes = idx[name]
    dt = ST_DTYPE[dt_s]
    with open(sf, "rb") as fp:
        fp.seek(abs_off)
        raw = bytearray(fp.read(nbytes))
    return torch.frombuffer(raw, dtype=dt).reshape(shape)


def quantize_fp8_rowwise(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 -> ([N, K] FP8 E4M3, [N] F32 scale = amax / 448)."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (wf / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def quantize_int8_rowwise(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 -> ([N, K] INT8, [N] F32 scale = amax / 127)."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / 127.0).to(torch.float32)
    q = (wf / scale.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def ergo_residual_coefs(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ErgoResidual: branch_coef = sigmoid(s), res_coef = sqrt(1 - sigmoid(s)^2)."""
    s = scale.float()
    sig = torch.sigmoid(s)
    res = torch.where(
        s < 1.0,
        torch.sqrt((1.0 - sig * sig).clamp(min=0.0)),
        sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
    )
    return sig.contiguous(), res.contiguous()


def prepare_safe_up_svh(up_svh: torch.Tensor, down_suh: torch.Tensor, up_svh_max: float = 8.0, up2_down_max: float = 16.0):
    """Power-of-2 downscale outlier expert up_svh rows so FP16 ReLU^2 cannot overflow."""
    u = up_svh.float()
    d = down_suh.float()
    u_max = u.abs().amax(dim=1)
    ud_max = (u * u * d.abs()).amax(dim=1)
    need_u = torch.ceil(torch.log2((u_max / up_svh_max).clamp(min=1.0)))
    need_ud = torch.ceil(0.5 * torch.log2((ud_max / up2_down_max).clamp(min=1.0)))
    k = torch.maximum(need_u, need_ud).clamp(min=0.0)
    scale = torch.pow(2.0, -k)
    inv_scale_sq = torch.pow(2.0, 2.0 * k).to(torch.float32).contiguous()
    safe_up_svh = (u * scale.unsqueeze(1)).to(torch.float16).contiguous()
    return safe_up_svh, inv_scale_sq


def tensor_bytes(t: torch.Tensor) -> memoryview:
    return memoryview(t.contiguous().view(torch.uint8).reshape(-1).numpy()).cast("B")


def check_pack_memory():
    # Admission only, not a reservation. Allow 24 GiB for full tensors and
    # temporaries plus 8 GiB headroom on the shared CPU/GPU memory pool.
    if sys.platform != 'linux':
        return
    mem = Path('/proc/meminfo').read_text().splitlines()
    available = next((int(s.split()[1]) * 1024 for s in mem if s.startswith('MemAvailable:')), 0)
    cg = Path('/sys/fs/cgroup')
    if (cg / 'memory.max').exists():
        limit = (cg / 'memory.max').read_text().strip()
        if limit != 'max':
            available = min(available, int(limit) - int((cg / 'memory.current').read_text()))
    if available < 32 * 1024**3:
        raise SystemExit(f'Packing blocked: only {available / 1024**3:.2f} GiB available; '
                         '32 GiB required by the safety policy. No weights written.')


def pack_rank(rank_dir: Path, out_path: Path, rank: int, world: int = 4):
    check_pack_memory()
    t0 = time.time()
    idx = read_safetensors_index(rank_dir)
    print(f"[rank {rank}] indexed {len(idx)} tensors in {rank_dir}", flush=True)

    # Pre-reserve header + descriptor table space (max 4096 descriptors)
    MAX_DESCS = 4096
    HDR_FMT = "<Q14I2Q"
    DESC_FMT = "<96s2I4I2Q"
    hdr_size = struct.calcsize(HDR_FMT)
    desc_size = struct.calcsize(DESC_FMT)
    data_offset = align_up(hdr_size + MAX_DESCS * desc_size, ERGO_PACK_ALIGN)

    descs = []
    cur_off = 0

    check_pack_memory()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "xb") as fout:
        fout.seek(data_offset)

        def write_tensor(name: str, t: torch.Tensor):
            nonlocal cur_off
            pad = align_up(cur_off, 64) - cur_off
            if pad:
                fout.write(b"\x00" * pad)
                cur_off += pad
            raw = tensor_bytes(t)
            nbytes = len(raw)
            fout.write(raw)
            shape = list(t.shape) + [0] * (4 - t.ndim)
            descs.append((name.encode("ascii"), DTYPE_MAP[t.dtype], t.ndim, shape[:4], cur_off, nbytes))
            cur_off += nbytes

        def write_raw_concat(name: str, dtype_code: int, shape: list[int], src_names: list[str]):
            """Zero-copy stream-concat multiple safetensors entries directly into pack file."""
            nonlocal cur_off
            pad = align_up(cur_off, 64) - cur_off
            if pad:
                fout.write(b"\x00" * pad)
                cur_off += pad
            start_off = cur_off
            total_nb = 0
            # Group by file to keep one open handle per file
            cur_file = None
            cur_fp = None
            try:
                for sn in src_names:
                    sf, _, _, abs_off, nbytes = idx[sn]
                    if sf != cur_file:
                        if cur_fp is not None:
                            cur_fp.close()
                        cur_fp = open(sf, "rb")
                        cur_file = sf
                    cur_fp.seek(abs_off)
                    buf = cur_fp.read(nbytes)
                    fout.write(buf)
                    total_nb += nbytes
            finally:
                if cur_fp is not None:
                    cur_fp.close()
            sh = list(shape) + [0] * (4 - len(shape))
            descs.append((name.encode("ascii"), dtype_code, len(shape), sh[:4], start_off, total_nb))
            cur_off += total_nb

        # 1. Top-level weights (TP4-sharded vocab: [65536, 8192])
        v_per = 262144 // world
        v0, v1 = rank * v_per, (rank + 1) * v_per
        emb = load_tensor(idx, "tok_embeddings.weight")[v0:v1].to(torch.bfloat16)
        write_tensor("tok_embeddings", emb)
        del emb

        write_tensor("norm.weight", load_tensor(idx, "norm.weight").to(torch.float32))

        lm_bf16 = load_tensor(idx, "output.weight")[v0:v1]
        lm_q, lm_s = quantize_int8_rowwise(lm_bf16)
        write_tensor("lm_head.int8", lm_q)
        write_tensor("lm_head.scale", lm_s)
        del lm_bf16, lm_q, lm_s
        print(f"[rank {rank}] packed top weights ({cur_off / 1024**3:.2f} GiB)", flush=True)

        # 2. All 64 layers
        for L in range(64):
            p = f"L{L}."
            lp = f"layers.{L}."
            write_tensor(p + "attn_norm", load_tensor(idx, lp + "attention_norm.weight").float())
            write_tensor(p + "q_norm", load_tensor(idx, lp + "attention.q_norm.weight").float())
            write_tensor(p + "k_norm", load_tensor(idx, lp + "attention.k_norm.weight").float())
            write_tensor(p + "post_attn_norm", load_tensor(idx, lp + "post_attention_norm.weight").float())
            ab, ar = ergo_residual_coefs(load_tensor(idx, lp + "post_attention_residual.scale"))
            write_tensor(p + "post_attn_branch_coef", ab)
            write_tensor(p + "post_attn_res_coef", ar)
            write_tensor(p + "ffn_norm", load_tensor(idx, lp + "ffn_norm.weight").float())
            write_tensor(p + "post_ffn_norm", load_tensor(idx, lp + "post_ffn_norm.weight").float())
            fb, fr = ergo_residual_coefs(load_tensor(idx, lp + "post_ffn_residual.scale"))
            write_tensor(p + "post_ffn_branch_coef", fb)
            write_tensor(p + "post_ffn_res_coef", fr)

            # wqkv [10240, 8192] -> TP4 [2560, 8192] = Q(2048) + K(256) + V(256)
            wqkv_full = load_tensor(idx, lp + "attention.wqkv.weight")
            q_s = wqkv_full[rank * 2048 : (rank + 1) * 2048]
            k_s = wqkv_full[8192 + rank * 256 : 8192 + (rank + 1) * 256]
            v_s = wqkv_full[9216 + rank * 256 : 9216 + (rank + 1) * 256]
            wqkv_q, wqkv_sc = quantize_fp8_rowwise(torch.cat([q_s, k_s, v_s], dim=0))
            write_tensor(p + "wqkv.fp8", wqkv_q)
            write_tensor(p + "wqkv.scale", wqkv_sc)
            del wqkv_full, q_s, k_s, v_s, wqkv_q, wqkv_sc

            # wo [8192, 8192] -> column-sharded TP4 [8192, 2048]
            wo_s = load_tensor(idx, lp + "attention.wo.weight")[:, rank * 2048 : (rank + 1) * 2048]
            wo_q, wo_sc = quantize_fp8_rowwise(wo_s)
            write_tensor(p + "wo.fp8", wo_q)
            write_tensor(p + "wo.scale", wo_sc)
            del wo_s, wo_q, wo_sc

            if L == 0:
                up_s = load_tensor(idx, lp + "feed_forward.up.weight")[rank * 8192 : (rank + 1) * 8192]
                up_q, up_sc = quantize_fp8_rowwise(up_s)
                write_tensor("L0.up.fp8", up_q)
                write_tensor("L0.up.scale", up_sc)
                dn_s = load_tensor(idx, lp + "feed_forward.down.weight")[:, rank * 8192 : (rank + 1) * 8192]
                dn_q, dn_sc = quantize_fp8_rowwise(dn_s)
                write_tensor("L0.down.fp8", dn_q)
                write_tensor("L0.down.scale", dn_sc)
                del up_s, up_q, up_sc, dn_s, dn_q, dn_sc
            else:
                gk = load_tensor(idx, lp + "feed_forward.gate_kernel").to(torch.bfloat16)
                if gk.shape == (8192, 256):
                    gk = gk.t().contiguous()
                write_tensor(p + "gate_kernel", gk)
                del gk
                write_tensor(p + "router_bias", load_tensor(idx, lp + "feed_forward.router_bias").float())
                write_tensor(p + "shared_out_norm", load_tensor(idx, lp + "feed_forward.shared_expert_output_norm.scale").float())
                write_tensor(p + "expert_out_norm", load_tensor(idx, lp + "feed_forward.expert_output_norm.scale").float())

                # shared_up_proj and shared_down_proj are stored [in, out] in Ergo checkpoint!
                su_s = load_tensor(idx, lp + "feed_forward.shared_up_proj").t()[rank * 2048 : (rank + 1) * 2048]
                su_q, su_sc = quantize_fp8_rowwise(su_s)
                write_tensor(p + "shared_up.fp8", su_q)
                write_tensor(p + "shared_up.scale", su_sc)

                sd_s = load_tensor(idx, lp + "feed_forward.shared_down_proj").t()[:, rank * 2048 : (rank + 1) * 2048]
                sd_q, sd_sc = quantize_fp8_rowwise(sd_s)
                write_tensor(p + "shared_down.fp8", sd_q)
                write_tensor(p + "shared_down.scale", sd_sc)
                del su_s, su_q, su_sc, sd_s, sd_q, sd_sc

                # Stream-concat 256 TP4-sharded EXL3 routed experts + power-of-2 safe up_svh scaling!
                ep = f"model.layers.{L}.mlp.experts"
                write_raw_concat(p + "exp_up_trellis", 5, [256, 512, 64, 32], [f"{ep}.{e}.up_proj.trellis" for e in range(256)])
                write_raw_concat(p + "exp_up_suh",     2, [256, 8192],        [f"{ep}.{e}.up_proj.suh"     for e in range(256)])
                up_svh_all = torch.stack([load_tensor(idx, f"{ep}.{e}.up_proj.svh") for e in range(256)], dim=0)
                dn_suh_all = torch.stack([load_tensor(idx, f"{ep}.{e}.down_proj.suh") for e in range(256)], dim=0)
                safe_up_svh, inv_scale_sq = prepare_safe_up_svh(up_svh_all, dn_suh_all)
                write_tensor(p + "exp_up_svh", safe_up_svh)
                write_tensor(p + "exp_inv_scale_sq", inv_scale_sq)
                write_tensor(p + "exp_dn_suh", dn_suh_all.to(torch.float16).contiguous())
                del up_svh_all, dn_suh_all, safe_up_svh, inv_scale_sq
                write_raw_concat(p + "exp_dn_trellis", 5, [256, 64, 512, 48], [f"{ep}.{e}.down_proj.trellis" for e in range(256)])
                write_raw_concat(p + "exp_dn_svh",     2, [256, 8192],        [f"{ep}.{e}.down_proj.svh"     for e in range(256)])

            if L in (0, 15, 31, 47, 63):
                print(f"[rank {rank}] packed L{L:02d}/63 ({cur_off / 1024**3:.2f} GiB, {time.time()-t0:.1f}s)", flush=True)

        total_bytes = data_offset + cur_off
        assert len(descs) <= MAX_DESCS, f"too many descs: {len(descs)}"

        # Write header + descriptor table at offset 0
        fout.seek(0)
        hdr_bytes = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, ERGO_PACK_VERSION, rank, world,
            64, 8192, 16, 2, 128, 256, 1024, 2048, 65536,
            len(descs), 0, data_offset, total_bytes,
        )
        fout.write(hdr_bytes)
        for name_b, dt_c, ndim, sh, off, nb in descs:
            name_pad = name_b[:95].ljust(96, b"\x00")
            fout.write(struct.pack(DESC_FMT, name_pad, dt_c, ndim, sh[0], sh[1], sh[2], sh[3], off, nb))

    print(f"[rank {rank}] DONE -> {out_path} ({total_bytes / 1024**3:.2f} GiB, {len(descs)} tensors, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", required=True, type=int)
    ap.add_argument("--world", default=4, type=int)
    args = ap.parse_args()
    pack_rank(args.rank_dir, args.out, args.rank, args.world)
