#!/usr/bin/env python3
"""
ergo_pack_v2.py — Streaming offline TP4 packer for Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (`source_tp_size=1`).

Zero-loss Had128-block TP4 sharding directly from source safetensors -> `rank{r}.ergo` (ERGO_PACK_VERSION = 2):
  - tok_embeddings: [65536, 8192] BF16 (row-sharded)
  - lm_head (output): 6.0 bpw EXL3 mul1 (trellis [512, 4096, 96] I16, suh [8192] F16, svh [65536] F16) — 384 MiB/rank!
  - Dense projections (wqkv, wo, L0 up/down, shared_up, shared_down): 5.0 bpw EXL3 mul1 (80 I16/tile) — -37.5% DRAM vs FP8!
  - Routed experts (L1..63, 256 experts): 2.5 bpw EXL3 mul1 up ([512, 64, 40]) + 2.5 bpw down ([64, 512, 40]) + safe up_svh!
  - All norms, residual scales, router gate_kernel & bias: byte-exact from source.

Never touches existing `packed-ab-v151/` or any v1 files.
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
ERGO_PACK_VERSION = 2
ERGO_PACK_VERSION_V2_HSTRIPE = 3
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

ST_DTYPE = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "I16": torch.int16,
    "I32": torch.int32,
    "I8": torch.int8,
}


def align_up(v: int, a: int = 64) -> int:
    return (v + a - 1) & ~(a - 1)


def read_safetensors_index(model_dir: Path) -> dict[str, tuple[Path, str, list[int], int, int]]:
    idx = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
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


def load_tensor(idx, name: str) -> torch.Tensor:
    sf, dt_s, shape, abs_off, nbytes = idx[name]
    dt = ST_DTYPE[dt_s]
    with open(sf, "rb") as fp:
        fp.seek(abs_off)
        raw = bytearray(fp.read(nbytes))
        try:
            os.posix_fadvise(fp.fileno(), abs_off, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    return torch.frombuffer(raw, dtype=dt).reshape(shape)


def ergo_residual_coefs(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    if sys.platform != "linux":
        return
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = next((int(s.split()[1]) * 1024 for s in mem if s.startswith("MemAvailable:")), 0)
    if available < 24 * 1024**3:
        raise SystemExit(
            f"Packing blocked: only {available / 1024**3:.2f} GiB available; 24 GiB required."
        )


def pack_rank_v2(model_dir: Path, out_path: Path, rank: int, world: int = 4, hstripe: bool = False):
    assert world == 4 and 0 <= rank < 4
    check_pack_memory()
    t0 = time.time()
    pack_version = ERGO_PACK_VERSION_V2_HSTRIPE if hstripe else ERGO_PACK_VERSION
    tag = "v2-hstripe" if hstripe else "v2"
    idx = read_safetensors_index(model_dir)
    print(f"[{tag} rank {rank}] indexed {len(idx)} tensors in {model_dir}", flush=True)

    MAX_DESCS = 4096
    HDR_FMT = "<Q14I2Q"
    DESC_FMT = "<96s2I4I2Q"
    hdr_size = struct.calcsize(HDR_FMT)
    desc_size = struct.calcsize(DESC_FMT)
    data_offset = align_up(hdr_size + MAX_DESCS * desc_size, ERGO_PACK_ALIGN)

    descs = []
    cur_off = 0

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

        # 1. Top-level weights (TP4-sharded vocab: [65536, 8192])
        v_per = 262144 // world
        v0, v1 = rank * v_per, (rank + 1) * v_per
        emb = load_tensor(idx, "tok_embeddings.weight")[v0:v1].to(torch.bfloat16)
        write_tensor("tok_embeddings", emb)
        del emb

        write_tensor("norm.weight", load_tensor(idx, "norm.weight").to(torch.float32))

        # 6.0 bpw EXL3 mul1 LM-Head: trellis [512, 16384, 96] -> [512, 4096, 96] (384 MiB/rank!)
        nt_per = 16384 // world
        nt0, nt1 = rank * nt_per, (rank + 1) * nt_per
        lm_tr = load_tensor(idx, "output.trellis")[:, nt0:nt1, :].contiguous()
        lm_suh = load_tensor(idx, "output.suh").to(torch.float16).contiguous()
        lm_svh = load_tensor(idx, "output.svh")[v0:v1].to(torch.float16).contiguous()
        write_tensor("lm_head.trellis", lm_tr)
        write_tensor("lm_head.suh", lm_suh)
        write_tensor("lm_head.svh", lm_svh)
        del lm_tr, lm_suh, lm_svh
        print(f"[{tag} rank {rank}] packed top weights ({cur_off / 1024**3:.2f} GiB)", flush=True)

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

            # wqkv 5.0 bpw EXL3 mul1: [512, 640, 80] -> TP4 [512, 160, 80] (Q:128, K:16, V:16 tiles of 16)
            wqkv_tr = load_tensor(idx, lp + "attention.wqkv.trellis")
            q_tr = wqkv_tr[:, rank * 128 : (rank + 1) * 128, :]
            k_tr = wqkv_tr[:, 512 + rank * 16 : 512 + (rank + 1) * 16, :]
            v_tr = wqkv_tr[:, 576 + rank * 16 : 576 + (rank + 1) * 16, :]
            write_tensor(p + "wqkv.trellis", torch.cat([q_tr, k_tr, v_tr], dim=1).contiguous())
            write_tensor(p + "wqkv.suh", load_tensor(idx, lp + "attention.wqkv.suh").to(torch.float16).contiguous())
            wqkv_svh = load_tensor(idx, lp + "attention.wqkv.svh").to(torch.float16)
            q_sv = wqkv_svh[rank * 2048 : (rank + 1) * 2048]
            k_sv = wqkv_svh[8192 + rank * 256 : 8192 + (rank + 1) * 256]
            v_sv = wqkv_svh[9216 + rank * 256 : 9216 + (rank + 1) * 256]
            write_tensor(p + "wqkv.svh", torch.cat([q_sv, k_sv, v_sv], dim=0).contiguous())
            del wqkv_tr, q_tr, k_tr, v_tr, wqkv_svh, q_sv, k_sv, v_sv

            # wo 5.0 bpw EXL3 mul1: [512, 512, 80] -> K-sharded TP4 [128, 512, 80]
            wo_tr = load_tensor(idx, lp + "attention.wo.trellis")[rank * 128 : (rank + 1) * 128, :, :].contiguous()
            wo_suh = load_tensor(idx, lp + "attention.wo.suh")[rank * 2048 : (rank + 1) * 2048].to(torch.float16).contiguous()
            wo_svh = load_tensor(idx, lp + "attention.wo.svh").to(torch.float16).contiguous()
            write_tensor(p + "wo.trellis", wo_tr)
            write_tensor(p + "wo.suh", wo_suh)
            write_tensor(p + "wo.svh", wo_svh)
            del wo_tr, wo_suh, wo_svh

            if L == 0:
                # L0.up [512, 2048, 80] -> N-sharded [512, 512, 80]
                up_tr = load_tensor(idx, lp + "feed_forward.up.trellis")[:, rank * 512 : (rank + 1) * 512, :].contiguous()
                up_suh = load_tensor(idx, lp + "feed_forward.up.suh").to(torch.float16).contiguous()
                up_svh = load_tensor(idx, lp + "feed_forward.up.svh")[rank * 8192 : (rank + 1) * 8192].to(torch.float16).contiguous()
                write_tensor("L0.up.trellis", up_tr)
                write_tensor("L0.up.suh", up_suh)
                write_tensor("L0.up.svh", up_svh)
                # L0.down [2048, 512, 80] -> K-sharded [512, 512, 80]
                dn_tr = load_tensor(idx, lp + "feed_forward.down.trellis")[rank * 512 : (rank + 1) * 512, :, :].contiguous()
                dn_suh = load_tensor(idx, lp + "feed_forward.down.suh")[rank * 8192 : (rank + 1) * 8192].to(torch.float16).contiguous()
                dn_svh = load_tensor(idx, lp + "feed_forward.down.svh").to(torch.float16).contiguous()
                write_tensor("L0.down.trellis", dn_tr)
                write_tensor("L0.down.suh", dn_suh)
                write_tensor("L0.down.svh", dn_svh)
                del up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh
            else:
                gk = load_tensor(idx, lp + "feed_forward.gate_kernel").to(torch.bfloat16)
                if gk.shape == (8192, 256):
                    gk = gk.t().contiguous()
                write_tensor(p + "gate_kernel", gk)
                del gk
                write_tensor(p + "router_bias", load_tensor(idx, lp + "feed_forward.router_bias").float())
                sh_norm = load_tensor(idx, lp + "feed_forward.shared_expert_output_norm.scale").float()
                ex_norm = load_tensor(idx, lp + "feed_forward.expert_output_norm.scale").float()
                if hstripe:
                    sh_norm = sh_norm[rank * 2048 : (rank + 1) * 2048].contiguous()
                    ex_norm = ex_norm[:, rank * 2048 : (rank + 1) * 2048].contiguous()
                write_tensor(p + "shared_out_norm", sh_norm)
                write_tensor(p + "expert_out_norm", ex_norm)
                del sh_norm, ex_norm

                # shared_up 5.0 bpw EXL3 mul1: [512, 512, 80] -> N-sharded [512, 128, 80]
                su_tr = load_tensor(idx, lp + "feed_forward.shared_up_proj.trellis")[:, rank * 128 : (rank + 1) * 128, :].contiguous()
                su_suh = load_tensor(idx, lp + "feed_forward.shared_up_proj.suh").to(torch.float16).contiguous()
                su_svh = load_tensor(idx, lp + "feed_forward.shared_up_proj.svh")[rank * 2048 : (rank + 1) * 2048].to(torch.float16).contiguous()
                write_tensor(p + "shared_up.trellis", su_tr)
                write_tensor(p + "shared_up.suh", su_suh)
                write_tensor(p + "shared_up.svh", su_svh)
                del su_tr, su_suh, su_svh

                # shared_down 5.0 bpw EXL3 mul1:
                #   v2-stock:   [512, 512, 80] -> K-sharded [128, 512, 80], suh [2048], svh [8192]
                #   v2-hstripe: [512, 512, 80] -> N-sharded [512, 128, 80], suh [8192], svh [2048]
                if hstripe:
                    sd_tr = load_tensor(idx, lp + "feed_forward.shared_down_proj.trellis")[:, rank * 128 : (rank + 1) * 128, :].contiguous()
                    sd_suh = load_tensor(idx, lp + "feed_forward.shared_down_proj.suh").to(torch.float16).contiguous()
                    sd_svh = load_tensor(idx, lp + "feed_forward.shared_down_proj.svh")[rank * 2048 : (rank + 1) * 2048].to(torch.float16).contiguous()
                else:
                    sd_tr = load_tensor(idx, lp + "feed_forward.shared_down_proj.trellis")[rank * 128 : (rank + 1) * 128, :, :].contiguous()
                    sd_suh = load_tensor(idx, lp + "feed_forward.shared_down_proj.suh")[rank * 2048 : (rank + 1) * 2048].to(torch.float16).contiguous()
                    sd_svh = load_tensor(idx, lp + "feed_forward.shared_down_proj.svh").to(torch.float16).contiguous()
                write_tensor(p + "shared_down.trellis", sd_tr)
                write_tensor(p + "shared_down.suh", sd_suh)
                write_tensor(p + "shared_down.svh", sd_svh)
                del sd_tr, sd_suh, sd_svh

                # 256 routed experts: 2.5 bpw EXL3 mul1 up ([512, 64, 40]) + 2.5 bpw down:
                #   v2-stock:   down [64, 512, 40], dn_svh [8192], per-rank k_r safe up_svh
                #   v2-hstripe: down [256, 128, 40], dn_svh [2048], global k_global safe up_svh
                ep = f"model.layers.{L}.mlp.experts"
                up_tr_list, up_suh_list, up_svh_list = [], [], []
                dn_tr_list, dn_suh_list, dn_svh_list = [], [], []
                for e in range(256):
                    up_tr_list.append(load_tensor(idx, f"{ep}.{e}.up_proj.trellis")[:, rank * 64 : (rank + 1) * 64, :].contiguous())
                    up_suh_list.append(load_tensor(idx, f"{ep}.{e}.up_proj.suh").to(torch.float16))
                    if hstripe:
                        up_svh_list.append(load_tensor(idx, f"{ep}.{e}.up_proj.svh").to(torch.float16))
                        dn_suh_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.suh").to(torch.float16))
                        dn_tr_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.trellis")[:, rank * 128 : (rank + 1) * 128, :].contiguous())
                        dn_svh_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.svh")[rank * 2048 : (rank + 1) * 2048].to(torch.float16))
                    else:
                        up_svh_list.append(load_tensor(idx, f"{ep}.{e}.up_proj.svh")[rank * 1024 : (rank + 1) * 1024].to(torch.float16))
                        dn_suh_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.suh")[rank * 1024 : (rank + 1) * 1024].to(torch.float16))
                        dn_tr_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.trellis")[rank * 64 : (rank + 1) * 64, :, :].contiguous())
                        dn_svh_list.append(load_tensor(idx, f"{ep}.{e}.down_proj.svh").to(torch.float16))

                write_tensor(p + "exp_up_trellis", torch.stack(up_tr_list, dim=0).contiguous())
                del up_tr_list
                write_tensor(p + "exp_up_suh", torch.stack(up_suh_list, dim=0).contiguous())
                del up_suh_list
                up_svh_all = torch.stack(up_svh_list, dim=0)
                dn_suh_all = torch.stack(dn_suh_list, dim=0)
                del up_svh_list, dn_suh_list
                safe_up_svh, inv_scale_sq = prepare_safe_up_svh(up_svh_all, dn_suh_all)
                if hstripe:
                    safe_up_svh = safe_up_svh[:, rank * 1024 : (rank + 1) * 1024].contiguous()
                    dn_suh_out = dn_suh_all[:, rank * 1024 : (rank + 1) * 1024].to(torch.float16).contiguous()
                else:
                    dn_suh_out = dn_suh_all.to(torch.float16).contiguous()
                write_tensor(p + "exp_up_svh", safe_up_svh)
                write_tensor(p + "exp_inv_scale_sq", inv_scale_sq)
                write_tensor(p + "exp_dn_suh", dn_suh_out)
                del up_svh_all, dn_suh_all, safe_up_svh, inv_scale_sq, dn_suh_out
                write_tensor(p + "exp_dn_trellis", torch.stack(dn_tr_list, dim=0).contiguous())
                del dn_tr_list
                write_tensor(p + "exp_dn_svh", torch.stack(dn_svh_list, dim=0).contiguous())
                del dn_svh_list

            if L in (0, 15, 31, 47, 63):
                fout.flush()
                try:
                    os.posix_fadvise(fout.fileno(), 0, data_offset + cur_off, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                print(f"[{tag} rank {rank}] packed L{L:02d}/63 ({cur_off / 1024**3:.2f} GiB, {time.time()-t0:.1f}s)", flush=True)

        total_bytes = data_offset + cur_off
        assert len(descs) <= MAX_DESCS, f"too many descs: {len(descs)}"

        fout.seek(0)
        hdr_bytes = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, pack_version, rank, world,
            64, 8192, 16, 2, 128, 256, 1024, 2048, 65536,
            len(descs), 0, data_offset, total_bytes,
        )
        fout.write(hdr_bytes)
        for name_b, dt_c, ndim, sh, off, nb in descs:
            name_pad = name_b[:95].ljust(96, b"\x00")
            fout.write(struct.pack(DESC_FMT, name_pad, dt_c, ndim, sh[0], sh[1], sh[2], sh[3], off, nb))

    print(f"[{tag} rank {rank}] DONE -> {out_path} ({total_bytes / 1024**3:.2f} GiB, {len(descs)} tensors, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", required=True, type=int)
    ap.add_argument("--world", default=4, type=int)
    ap.add_argument("--hstripe", action="store_true", help="Pack ERGO_PACK_VERSION_V2_HSTRIPE (v3) hidden-striped MoE down layout")
    args = ap.parse_args()
    pack_rank_v2(args.model_dir, args.out, args.rank, args.world, hstripe=args.hstripe)
