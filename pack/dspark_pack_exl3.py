#!/usr/bin/env python3
"""
dspark_pack_exl3.py — Offline TP4 native 4-bit EXL3 `mul1` pack builder for
HawkBearPig/Ergo-dspark-EXL3-4bit (ZERO double-quantization loss!).

Unlike `dspark_pack.py` (which dequantizes all 5 layers and requantizes to 660 MiB/rank FP8),
this packer TP4-shards `trellis [K/16, N/16, 64]` directly in compressed 4-bit EXL3 space
for all 5 DSpark layers (`qkv`, `o`, `gate`, `up`, `down` -> 330 MiB/rank vs 660 MiB/rank FP8):
  - Column-parallel (`qkv`, `gate`, `up`): shards N-tiles of `trellis` and `svh` along exact
    Hadamard-128 block boundaries, replicates `suh[0:K]`.
    (Note: `gate_proj` and `up_proj` have distinct `suh` vectors in `model.safetensors`, so
    they are stored as separate `L{L}.gate.*` and `L{L}.up.*` EXL3 projections.)
  - Row-parallel (`o`, `down`): shards K-tiles of `trellis` and `suh` along exact
    Hadamard-128 block boundaries, replicates `svh[0:N]`. Since `Had128` and `* svh` are
    linear, summing the 4 rank partials via TP4 AllReduce equals the full projection exactly.
  - Lossless power-of-2 `suh`/`svh` normalization into `[-1, 1]` with `out_scale = s_in * s_out`
    stored in FP32 (shifts only FP16 exponents — 0 mantissa rounding error, handles
    `exl3_input_shift` up to 13 and Layer 4 `down_proj.svh` up to 36,190 cleanly).
  - Keeps `fc` (6-bit EXL3 -> FP8, 80 MiB/rank) and `fused_kv` (K/V-only slice of `qkv` ->
    FP8, 20 MiB/rank) in per-channel FP8 E4M3 for fast big-batch prefill cuBLASLt ingest!
  - Preserves `hidden_norm`, `norm`, `markov_w1`, TP4-sharded `markov_w2`, `conf_w`, `conf_b`,
    and all layer norms cleanly in the standard `ErgoPackHeader` / `ErgoTensorDesc` format.
"""
import argparse
import json
import math
import os
import struct
import time

import torch
from safetensors.torch import safe_open

ERGO_PACK_MAGIC = 0x505431314F475245  # "ERGO11TP"
ERGO_PACK_VERSION = 1
ALIGN = 64

# Exact ErgoDtype enum values matching pack/ergo_pack_format.h
ERGO_DTYPE_F32 = 0
ERGO_DTYPE_BF16 = 1
ERGO_DTYPE_F16 = 2
ERGO_DTYPE_FP8E4M3 = 3
ERGO_DTYPE_INT8 = 4
ERGO_DTYPE_INT16 = 5
ERGO_DTYPE_INT32 = 6

HDR_FMT = "<Q14I2Q"
DESC_FMT = "<96s6I2Q"


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def quant_fp8_per_channel(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric FP8 E4M3 quantization matching fp8_gemv_sm121 / cublasLt."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).squeeze(-1).contiguous()  # [N] F32
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q.cpu(), scale.cpu()


def normalize_suh_svh_pow2(
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lossless power-of-2 normalization of FP16 `suh` & `svh` into `[-1, 1]`.

    Dividing an FP16 vector by an exact power of 2 only adjusts exponents (zero mantissa
    rounding error) while bringing extreme scales (e.g., Layer 4 `down_proj.suh` ~ 2e-3 and
    `svh` ~ 36,190 from `exl3_input_shift = 13`) safely into `[-1, 1]`, folding the exact
    product `s_in * s_out` into an FP32 scalar `out_scale`.
    """
    suh_f = suh.float()
    svh_f = svh.float()
    am_in = float(suh_f.abs().max().item())
    am_out = float(svh_f.abs().max().item())
    s_in = 2.0 ** math.ceil(math.log2(am_in)) if am_in > 0.0 else 1.0
    s_out = 2.0 ** math.ceil(math.log2(am_out)) if am_out > 0.0 else 1.0
    suh_n = (suh_f / s_in).to(torch.float16).contiguous()
    svh_n = (svh_f / s_out).to(torch.float16).contiguous()
    out_scale = torch.tensor([s_in * s_out], dtype=torch.float32)
    return suh_n, svh_n, out_scale


@torch.inference_mode()
def reconstruct_exl3_mul1_dense(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct dense `[out_features, in_features]` BF16 matrix via exllamav3 `exl3_linear_op`.

    Only called for `fc` (6-bit -> FP8) and the K/V-only slice of `qkv` (`fused_kv` -> FP8)
    used during large-batch prefill context ingest. All 5 decode layers stay native 4-bit EXL3.
    """
    from spark_ergo.vllm_plugin.kernels import exl3_linear_op

    trellis_d = trellis.cuda().contiguous()
    suh_n, svh_n, out_scale_t = normalize_suh_svh_pow2(suh, svh)
    out_scale = float(out_scale_t.item())
    suh_d = suh_n.cuda()
    svh_d = svh_n.cuda()

    in_features = int(trellis_d.shape[0]) * 16
    chunk_in = 4096 if in_features % 4096 == 0 else in_features
    eye = torch.eye(chunk_in, dtype=torch.bfloat16, device="cuda")

    parts = []
    for k0 in range(0, in_features, chunk_in):
        x_c = torch.zeros((chunk_in, in_features), dtype=torch.bfloat16, device="cuda")
        x_c[:, k0 : k0 + chunk_in] = eye
        y = exl3_linear_op(
            x_c,
            trellis_d,
            suh_d,
            svh_d,
            mul1=True,
            mcg=False,
            dynamic_fp16_scale=True,
            fp16_input_limit=1.0,
            output_scale=out_scale,
        )
        parts.append(y.cpu())
        del x_c, y

    del eye, trellis_d, suh_d, svh_d
    w = torch.cat(parts, dim=0).t().contiguous()  # [out_features, in_features]
    del parts
    torch.cuda.empty_cache()
    return w


def validate_exl3_4bit(name: str, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, K: int, N: int):
    assert K % 128 == 0 and N % 128 == 0, f"{name}: K={K}, N={N} must be multiples of 128"
    assert tuple(trellis.shape) == (K // 16, N // 16, 64), (
        f"{name}: expected trellis ({K // 16}, {N // 16}, 64), got {tuple(trellis.shape)}"
    )
    assert tuple(suh.shape) == (K,), f"{name}: expected suh ({K},), got {tuple(suh.shape)}"
    assert tuple(svh.shape) == (N,), f"{name}: expected svh ({N},), got {tuple(svh.shape)}"
    assert trellis.dtype == torch.int16, f"{name}: expected int16 trellis, got {trellis.dtype}"


def main():
    ap = argparse.ArgumentParser(description="Pack DSpark into TP4 native 4-bit EXL3 .ergo files.")
    ap.add_argument("--dspark-dir", required=True, help="Directory with model.safetensors & config.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for TP4 pack files")
    ap.add_argument("--prefix", default="dspark_exl3_rank", help="Output filename prefix (default: dspark_exl3_rank)")
    ap.add_argument("--world-size", type=int, default=4, choices=[4], help="TP world size (4)")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg_path = os.path.join(args.dspark_dir, "config.json")
    st_path = os.path.join(args.dspark_dir, "model.safetensors")

    with open(cfg_path, "r") as cf:
        cfg = json.load(cf)
    input_shifts = cfg.get("exl3_input_shift", {})
    print(f"[dspark-pack-exl3] loaded config.json (exl3={cfg.get('exl3')}, {len(input_shifts)} input_shifts)", flush=True)

    with safe_open(st_path, framework="pt", device="cpu") as sf:
        # 1. Reconstruct ONLY `fc` (6-bit EXL3 -> FP8) for fast prefill cuBLASLt ingest
        print("[dspark-pack-exl3] reconstructing fc [8192, 40960] (6-bit EXL3 -> FP8)...", flush=True)
        fc_w = reconstruct_exl3_mul1_dense(
            sf.get_tensor("fc.trellis"),
            sf.get_tensor("fc.suh"),
            sf.get_tensor("fc.svh"),
        )
        assert tuple(fc_w.shape) == (8192, 40960), f"unexpected fc shape {tuple(fc_w.shape)}"

        hidden_norm = sf.get_tensor("hidden_norm.weight").float().contiguous()
        final_norm = sf.get_tensor("norm.weight").float().contiguous()
        markov_w1 = sf.get_tensor("markov_head.markov_w1.weight").to(torch.bfloat16).contiguous()
        markov_w2 = sf.get_tensor("markov_head.markov_w2.weight").to(torch.bfloat16).contiguous()
        conf_w = sf.get_tensor("confidence_head.proj.weight").float().reshape(-1).contiguous()
        conf_b = sf.get_tensor("confidence_head.proj.bias").float().reshape(-1).contiguous()

        # 2. Load 5 layers natively in 4-bit EXL3 + reconstruct ONLY the 20% K/V rows for fused_kv FP8!
        layers = []
        for L in range(5):
            p = f"layers.{L}."
            qkv_t = sf.get_tensor(p + "self_attn.qkv_proj.trellis").contiguous()
            qkv_suh = sf.get_tensor(p + "self_attn.qkv_proj.suh").contiguous()
            qkv_svh = sf.get_tensor(p + "self_attn.qkv_proj.svh").contiguous()
            validate_exl3_4bit(p + "qkv_proj", qkv_t, qkv_suh, qkv_svh, K=8192, N=10240)

            o_t = sf.get_tensor(p + "self_attn.o_proj.trellis").contiguous()
            o_suh = sf.get_tensor(p + "self_attn.o_proj.suh").contiguous()
            o_svh = sf.get_tensor(p + "self_attn.o_proj.svh").contiguous()
            validate_exl3_4bit(p + "o_proj", o_t, o_suh, o_svh, K=8192, N=8192)

            gate_t = sf.get_tensor(p + "mlp.gate_proj.trellis").contiguous()
            gate_suh = sf.get_tensor(p + "mlp.gate_proj.suh").contiguous()
            gate_svh = sf.get_tensor(p + "mlp.gate_proj.svh").contiguous()
            validate_exl3_4bit(p + "gate_proj", gate_t, gate_suh, gate_svh, K=8192, N=16384)

            up_t = sf.get_tensor(p + "mlp.up_proj.trellis").contiguous()
            up_suh = sf.get_tensor(p + "mlp.up_proj.suh").contiguous()
            up_svh = sf.get_tensor(p + "mlp.up_proj.svh").contiguous()
            validate_exl3_4bit(p + "up_proj", up_t, up_suh, up_svh, K=8192, N=16384)

            down_t = sf.get_tensor(p + "mlp.down_proj.trellis").contiguous()
            down_suh = sf.get_tensor(p + "mlp.down_proj.suh").contiguous()
            down_svh = sf.get_tensor(p + "mlp.down_proj.svh").contiguous()
            validate_exl3_4bit(p + "down_proj", down_t, down_suh, down_svh, K=16384, N=8192)

            # Reconstruct ONLY the K/V slice [8192:10240] (tiles 512:640) for fast prefill fused_kv FP8!
            print(f"[dspark-pack-exl3] layer {L}/4: keeping native 4-bit EXL3, reconstructing K/V slice [2048, 8192] for fused_kv...", flush=True)
            kv_dense = reconstruct_exl3_mul1_dense(
                qkv_t[:, 512:640, :].contiguous(),
                qkv_suh,
                qkv_svh[8192:10240].contiguous(),
            )  # [2048, 8192] = [K(1024), V(1024)]

            layers.append({
                "in_norm": sf.get_tensor(p + "input_layernorm.weight").float().contiguous(),
                "post_norm": sf.get_tensor(p + "post_attention_layernorm.weight").float().contiguous(),
                "q_norm": sf.get_tensor(p + "self_attn.q_norm.weight").float().contiguous(),
                "k_norm": sf.get_tensor(p + "self_attn.k_norm.weight").float().contiguous(),
                "qkv": (qkv_t, qkv_suh, qkv_svh),
                "o": (o_t, o_suh, o_svh),
                "gate": (gate_t, gate_suh, gate_svh),
                "up": (up_t, up_suh, up_svh),
                "down": (down_t, down_suh, down_svh),
                "kv_dense": kv_dense,
            })

    # 3. Shard natively in EXL3 compressed space and write TP4 rank0..3 packs
    for r in range(4):
        tensors: list[tuple[str, int, list[int], bytes]] = []
        exl3_layer_bytes = 0

        def add_tensor(name: str, t: torch.Tensor, dt_code: int, is_exl3_layer: bool = False):
            nonlocal exl3_layer_bytes
            t_c = t.contiguous().cpu()
            raw = bytes(memoryview(t_c.view(torch.uint8).reshape(-1).numpy()).cast("B"))
            tensors.append((name, dt_code, list(t_c.shape), raw))
            if is_exl3_layer:
                exl3_layer_bytes += len(raw)

        def add_exl3_proj(prefix: str, trellis_s: torch.Tensor, suh_s: torch.Tensor, svh_s: torch.Tensor, K_loc: int, N_loc: int):
            validate_exl3_4bit(prefix, trellis_s, suh_s, svh_s, K=K_loc, N=N_loc)
            suh_n, svh_n, out_sc = normalize_suh_svh_pow2(suh_s, svh_s)
            add_tensor(prefix + ".trellis", trellis_s, ERGO_DTYPE_INT16, is_exl3_layer=True)
            add_tensor(prefix + ".suh", suh_n, ERGO_DTYPE_F16, is_exl3_layer=True)
            add_tensor(prefix + ".svh", svh_n, ERGO_DTYPE_F16, is_exl3_layer=True)
            add_tensor(prefix + ".out_scale", out_sc, ERGO_DTYPE_F32, is_exl3_layer=True)

        # Top-level weights (TP4 column-sharded fc [2048, 40960] in FP8)
        fc_q, fc_s = quant_fp8_per_channel(fc_w[r * 2048 : (r + 1) * 2048].cuda())
        add_tensor("fc.fp8", fc_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("fc.scale", fc_s, ERGO_DTYPE_F32)
        add_tensor("hidden_norm", hidden_norm, ERGO_DTYPE_F32)
        add_tensor("norm", final_norm, ERGO_DTYPE_F32)
        add_tensor("markov_w1", markov_w1, ERGO_DTYPE_BF16)
        add_tensor("markov_w2", markov_w2[r * 65536 : (r + 1) * 65536], ERGO_DTYPE_BF16)
        add_tensor("conf_w", conf_w, ERGO_DTYPE_F32)
        add_tensor("conf_b", conf_b, ERGO_DTYPE_F32)

        fused_kv_rows = []
        for L in range(5):
            ld = layers[L]
            p = f"L{L}."
            add_tensor(p + "in_norm", ld["in_norm"], ERGO_DTYPE_F32)
            add_tensor(p + "post_norm", ld["post_norm"], ERGO_DTYPE_F32)
            add_tensor(p + "q_norm", ld["q_norm"], ERGO_DTYPE_F32)
            add_tensor(p + "k_norm", ld["k_norm"], ERGO_DTYPE_F32)

            # Column-parallel qkv: [Q(2048), K(256), V(256)] -> N_local = 2560 (160 tiles, 20 Had128 blocks)
            qkv_t, qkv_suh, qkv_svh = ld["qkv"]
            qkv_t_r = torch.cat([
                qkv_t[:, r * 128 : (r + 1) * 128, :],
                qkv_t[:, 512 + r * 16 : 512 + (r + 1) * 16, :],
                qkv_t[:, 576 + r * 16 : 576 + (r + 1) * 16, :],
            ], dim=1).contiguous()
            qkv_svh_r = torch.cat([
                qkv_svh[r * 2048 : (r + 1) * 2048],
                qkv_svh[8192 + r * 256 : 8192 + (r + 1) * 256],
                qkv_svh[9216 + r * 256 : 9216 + (r + 1) * 256],
            ], dim=0).contiguous()
            add_exl3_proj(p + "qkv", qkv_t_r, qkv_suh, qkv_svh_r, K_loc=8192, N_loc=2560)

            # Row-parallel o: K_local = 2048 (128 tiles, 16 Had128 blocks), N = 8192
            o_t, o_suh, o_svh = ld["o"]
            add_exl3_proj(
                p + "o",
                o_t[r * 128 : (r + 1) * 128, :, :].contiguous(),
                o_suh[r * 2048 : (r + 1) * 2048].contiguous(),
                o_svh,
                K_loc=2048,
                N_loc=8192,
            )

            # Column-parallel gate & up: N_local = 4096 (256 tiles, 32 Had128 blocks), K = 8192
            # Kept separate because gate_proj.suh != up_proj.suh in native EXL3 checkpoint!
            g_t, g_suh, g_svh = ld["gate"]
            add_exl3_proj(
                p + "gate",
                g_t[:, r * 256 : (r + 1) * 256, :].contiguous(),
                g_suh,
                g_svh[r * 4096 : (r + 1) * 4096].contiguous(),
                K_loc=8192,
                N_loc=4096,
            )
            u_t, u_suh, u_svh = ld["up"]
            add_exl3_proj(
                p + "up",
                u_t[:, r * 256 : (r + 1) * 256, :].contiguous(),
                u_suh,
                u_svh[r * 4096 : (r + 1) * 4096].contiguous(),
                K_loc=8192,
                N_loc=4096,
            )

            # Row-parallel down: K_local = 4096 (256 tiles, 32 Had128 blocks), N = 8192
            d_t, d_suh, d_svh = ld["down"]
            add_exl3_proj(
                p + "down",
                d_t[r * 256 : (r + 1) * 256, :, :].contiguous(),
                d_suh[r * 4096 : (r + 1) * 4096].contiguous(),
                d_svh,
                K_loc=4096,
                N_loc=8192,
            )

            # Fused context-KV FP8 slice for this rank: [K(256), V(256)]
            kv_d = ld["kv_dense"]
            k_sl = kv_d[r * 256 : (r + 1) * 256]
            v_sl = kv_d[1024 + r * 256 : 1024 + (r + 1) * 256]
            fused_kv_rows.append(torch.cat([k_sl, v_sl], dim=0))

        # Fused 5-layer context KV projection: [2560, 8192] FP8 (20 MiB)
        fkv_q, fkv_s = quant_fp8_per_channel(torch.cat(fused_kv_rows, dim=0).cuda())
        add_tensor("fused_kv.fp8", fkv_q, ERGO_DTYPE_FP8E4M3)
        add_tensor("fused_kv.scale", fkv_s, ERGO_DTYPE_F32)

        # Serialize pack file (64B tensor alignment, 4096B data_offset alignment)
        hdr_size = struct.calcsize(HDR_FMT)
        desc_size = struct.calcsize(DESC_FMT)
        data_offset = align_up(hdr_size + len(tensors) * desc_size, 4096)

        cur_off = 0
        descs = []
        for name, dt_code, shape, raw in tensors:
            nbytes = len(raw)
            cur_off = align_up(cur_off, ALIGN)
            s4 = (shape + [1, 1, 1, 1])[:4]
            name_b = name.encode("utf-8")[:95].ljust(96, b"\x00")
            descs.append(
                struct.pack(DESC_FMT, name_b, dt_code, len(shape), s4[0], s4[1], s4[2], s4[3], cur_off, nbytes)
            )
            cur_off += nbytes

        total_bytes = data_offset + align_up(cur_off, ALIGN)
        hdr = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, ERGO_PACK_VERSION, r, 4,
            5, 8192, 16, 2, 128, 0, 0, 4096, 65536,
            len(tensors), 0, data_offset, total_bytes,
        )

        out_path = os.path.join(args.out_dir, f"{args.prefix}{r}.ergo")
        with open(out_path, "wb") as wf:
            wf.write(hdr)
            for db in descs:
                wf.write(db)
            wf.seek(data_offset)
            written = 0
            for _name, _dt_code, _shape, raw in tensors:
                pad = align_up(written, ALIGN) - written
                if pad:
                    wf.write(b"\x00" * pad)
                    written += pad
                wf.write(raw)
                written += len(raw)
            pad_end = align_up(written, ALIGN) - written
            if pad_end:
                wf.write(b"\x00" * pad_end)

        print(
            f"[dspark-pack-exl3] wrote {out_path} "
            f"(total={total_bytes / (1024**2):.1f} MiB, 5-layer EXL3={exl3_layer_bytes / (1024**2):.1f} MiB, "
            f"{len(tensors)} tensors)",
            flush=True,
        )

    print(f"[dspark-pack-exl3] ALL 4 RANKS PACKED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
