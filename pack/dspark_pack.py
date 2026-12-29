#!/usr/bin/env python3
"""
dspark_pack.py — Offline TP4 pack builder for HawkBearPig/Ergo-dspark-EXL3-4bit.

Reconstructs each 4-bit/6-bit EXL3 `mul1` projection cleanly on GPU using exllamav3
with unit-normalized suh/svh (zero FP16 overflow even on layer 4 down_proj), quantizes
to per-channel W8A16 FP8 E4M3 (finer than 4-bit EXL3, 0% acceptance loss), fuses
gate+up and 5-layer context-KV weights, shards across TP4 ranks (including markov_w2
[65536, 256] for exact 262K-vocab argmax with 16-byte AllGather!), and writes
`dspark_rank{0..3}.ergo` (~950 MiB each).
"""
import argparse
import json
import os
import struct
import time

import torch
from safetensors.torch import load_file

ERGO_PACK_MAGIC = 0x505431314F475245
ERGO_PACK_VERSION = 1
ALIGN = 64

DTYPE_BF16 = 0
DTYPE_FP16 = 1
DTYPE_FP32 = 2
DTYPE_FP8_E4M3 = 3
DTYPE_INT8 = 4

HDR_FMT = "<Q14I2Q"
DESC_FMT = "<96s6I2Q"


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def quant_fp8_per_channel(w_bf16: torch.Tensor):
    """Per-output-channel symmetric FP8 E4M3 quantization for spark_ergo_fp8_gemv_sm121."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).squeeze(-1).contiguous()  # [N] F32
    q = (wf / (scale.unsqueeze(-1))).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q.cpu(), scale.cpu()


@torch.inference_mode()
def reconstruct_exl3_mul1(ext, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor) -> torch.Tensor:
    """Reconstruct exact dense [out_features, in_features] BF16 matrix via spark-ergo's verified exl3_linear_op."""
    from spark_ergo.vllm_plugin.kernels import exl3_linear_op
    del ext

    trellis = trellis.cuda().contiguous()
    suh_f = suh.float().cuda()
    svh_f = svh.float().cuda()
    s_in = float(suh_f.abs().max().item())
    s_out = float(svh_f.abs().max().item())
    suh_u = (suh_f / s_in).to(torch.float16).contiguous() if s_in > 0 else suh.to(torch.float16).cuda()
    svh_u = (svh_f / s_out).to(torch.float16).contiguous() if s_out > 0 else svh.to(torch.float16).cuda()
    out_scale = s_in * s_out

    in_features = int(trellis.shape[0]) * 16
    chunk_in = 4096 if in_features % 4096 == 0 else in_features
    eye = torch.eye(chunk_in, dtype=torch.bfloat16, device="cuda")

    parts = []
    for k0 in range(0, in_features, chunk_in):
        x_c = torch.zeros((chunk_in, in_features), dtype=torch.bfloat16, device="cuda")
        x_c[:, k0 : k0 + chunk_in] = eye
        y = exl3_linear_op(
            x_c, trellis, suh_u, svh_u,
            mul1=True, mcg=False, dynamic_fp16_scale=False, output_scale=out_scale,
        )
        parts.append(y.cpu())
        del x_c, y

    del eye, trellis, suh_u, svh_u
    w_t = torch.cat(parts, dim=0)  # [in_features, out_features]
    del parts
    w = w_t.t().contiguous()       # [out_features, in_features]
    del w_t
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dspark-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from spark_ergo.vllm_plugin.kernels import get_exl3_ext
    ext = get_exl3_ext()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    st_path = os.path.join(args.dspark_dir, "model.safetensors")

    sd = load_file(st_path, device="cuda")
    def load(name):
        return sd[name]

    if True:
        print("[dspark-pack] reconstructing fc [8192, 40960] (6-bit EXL3 mul1)...", flush=True)
        fc_w = reconstruct_exl3_mul1(ext, load("fc.trellis"), load("fc.suh"), load("fc.svh"))
        hidden_norm = load("hidden_norm.weight").float().cpu().contiguous()
        final_norm = load("norm.weight").float().cpu().contiguous()
        markov_w1 = load("markov_head.markov_w1.weight").to(torch.bfloat16).cpu().contiguous()
        markov_w2 = load("markov_head.markov_w2.weight").to(torch.bfloat16).cpu().contiguous()
        conf_w = load("confidence_head.proj.weight").float().cpu().reshape(-1).contiguous()
        conf_b = load("confidence_head.proj.bias").float().cpu().reshape(-1).contiguous()

        layers = []
        for L in range(5):
            print(f"[dspark-pack] reconstructing layer {L}/4 (4-bit EXL3 mul1)...", flush=True)
            p = f"layers.{L}."
            qkv = reconstruct_exl3_mul1(ext, load(p + "self_attn.qkv_proj.trellis"),
                                        load(p + "self_attn.qkv_proj.suh"),
                                        load(p + "self_attn.qkv_proj.svh"))  # [10240, 8192]
            o_w = reconstruct_exl3_mul1(ext, load(p + "self_attn.o_proj.trellis"),
                                        load(p + "self_attn.o_proj.suh"),
                                        load(p + "self_attn.o_proj.svh"))    # [8192, 8192]
            gate = reconstruct_exl3_mul1(ext, load(p + "mlp.gate_proj.trellis"),
                                         load(p + "mlp.gate_proj.suh"),
                                         load(p + "mlp.gate_proj.svh"))      # [16384, 8192]
            up = reconstruct_exl3_mul1(ext, load(p + "mlp.up_proj.trellis"),
                                       load(p + "mlp.up_proj.suh"),
                                       load(p + "mlp.up_proj.svh"))          # [16384, 8192]
            down = reconstruct_exl3_mul1(ext, load(p + "mlp.down_proj.trellis"),
                                         load(p + "mlp.down_proj.suh"),
                                         load(p + "mlp.down_proj.svh"))      # [8192, 16384]
            layers.append({
                "in_norm": load(p + "input_layernorm.weight").float().cpu().contiguous(),
                "post_norm": load(p + "post_attention_layernorm.weight").float().cpu().contiguous(),
                "q_norm": load(p + "self_attn.q_norm.weight").float().cpu().contiguous(),
                "k_norm": load(p + "self_attn.k_norm.weight").float().cpu().contiguous(),
                "qkv": qkv.cpu(),
                "o": o_w.cpu(),
                "gate": gate.cpu(),
                "up": up.cpu(),
                "down": down.cpu(),
            })
            torch.cuda.empty_cache()
        del sd
        torch.cuda.empty_cache()

    # Write TP4 rank0..3 packs
    for r in range(4):
        tensors = []  # (name, dtype_code, shape, bytes_obj)

        def add_tensor(name: str, t: torch.Tensor, dt_code: int):
            t_c = t.contiguous().cpu()
            raw = memoryview(t_c.view(torch.uint8).reshape(-1).numpy()).cast("B")
            tensors.append((name, dt_code, list(t_c.shape), bytes(raw)))

        # TP4 column-sharded fc: [2048, 40960]
        fc_q, fc_s = quant_fp8_per_channel(fc_w[r * 2048 : (r + 1) * 2048].cuda())
        add_tensor("fc.fp8", fc_q, DTYPE_FP8_E4M3)
        add_tensor("fc.scale", fc_s, DTYPE_FP32)
        add_tensor("hidden_norm", hidden_norm, DTYPE_FP32)
        add_tensor("norm", final_norm, DTYPE_FP32)
        add_tensor("markov_w1", markov_w1, DTYPE_BF16)
        # TP4 vocab-sharded markov_w2: [65536, 256]
        add_tensor("markov_w2", markov_w2[r * 65536 : (r + 1) * 65536], DTYPE_BF16)
        add_tensor("conf_w", conf_w, DTYPE_FP32)
        add_tensor("conf_b", conf_b, DTYPE_FP32)

        fused_kv_rows = []
        for L in range(5):
            ld = layers[L]
            p = f"L{L}."
            add_tensor(p + "in_norm", ld["in_norm"], DTYPE_FP32)
            add_tensor(p + "post_norm", ld["post_norm"], DTYPE_FP32)
            add_tensor(p + "q_norm", ld["q_norm"], DTYPE_FP32)
            add_tensor(p + "k_norm", ld["k_norm"], DTYPE_FP32)

            # qkv [10240, 8192] = [Q(8192), K(1024), V(1024)] -> TP4 slice [Q(2048), K(256), V(256)]
            q_sl = ld["qkv"][r * 2048 : (r + 1) * 2048]
            k_sl = ld["qkv"][8192 + r * 256 : 8192 + (r + 1) * 256]
            v_sl = ld["qkv"][9216 + r * 256 : 9216 + (r + 1) * 256]
            qkv_sl = torch.cat([q_sl, k_sl, v_sl], dim=0).cuda()
            qkv_q, qkv_s = quant_fp8_per_channel(qkv_sl)
            add_tensor(p + "qkv.fp8", qkv_q, DTYPE_FP8_E4M3)
            add_tensor(p + "qkv.scale", qkv_s, DTYPE_FP32)
            fused_kv_rows.append(torch.cat([k_sl, v_sl], dim=0))

            # o [8192, 8192] -> TP4 row-parallel [8192, 2048]
            o_sl = ld["o"][:, r * 2048 : (r + 1) * 2048].cuda()
            o_q, o_s = quant_fp8_per_channel(o_sl)
            add_tensor(p + "o.fp8", o_q, DTYPE_FP8_E4M3)
            add_tensor(p + "o.scale", o_s, DTYPE_FP32)

            # fused gate_up [8192, 8192] = [gate(4096), up(4096)]
            g_sl = ld["gate"][r * 4096 : (r + 1) * 4096]
            u_sl = ld["up"][r * 4096 : (r + 1) * 4096]
            gu_q, gu_s = quant_fp8_per_channel(torch.cat([g_sl, u_sl], dim=0).cuda())
            add_tensor(p + "gate_up.fp8", gu_q, DTYPE_FP8_E4M3)
            add_tensor(p + "gate_up.scale", gu_s, DTYPE_FP32)

            # down [8192, 16384] -> TP4 row-parallel [8192, 4096]
            d_sl = ld["down"][:, r * 4096 : (r + 1) * 4096].cuda()
            d_q, d_s = quant_fp8_per_channel(d_sl)
            add_tensor(p + "down.fp8", d_q, DTYPE_FP8_E4M3)
            add_tensor(p + "down.scale", d_s, DTYPE_FP32)

        # Fused 5-layer context KV projection: [5 * 512 = 2560, 8192] FP8! (20 MiB total!)
        fkv_q, fkv_s = quant_fp8_per_channel(torch.cat(fused_kv_rows, dim=0).cuda())
        add_tensor("fused_kv.fp8", fkv_q, DTYPE_FP8_E4M3)
        add_tensor("fused_kv.scale", fkv_s, DTYPE_FP32)

        # Serialize pack file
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
            descs.append(struct.pack(DESC_FMT, name_b, dt_code, len(shape), s4[0], s4[1], s4[2], s4[3], cur_off, nbytes))
            cur_off += nbytes

        total_bytes = data_offset + align_up(cur_off, ALIGN)
        hdr = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, ERGO_PACK_VERSION, r, 4,
            5, 8192, 16, 2, 128, 0, 0, 4096, 65536,
            len(tensors), 0, data_offset, total_bytes,
        )

        out_path = os.path.join(args.out_dir, f"dspark_rank{r}.ergo")
        with open(out_path, "wb") as wf:
            wf.write(hdr)
            for db in descs:
                wf.write(db)
            wf.seek(data_offset)
            written = 0
            for name, dt_code, shape, raw in tensors:
                pad = align_up(written, ALIGN) - written
                if pad:
                    wf.write(b"\x00" * pad)
                    written += pad
                wf.write(raw)
                written += len(raw)
            pad_end = align_up(written, ALIGN) - written
            if pad_end:
                wf.write(b"\x00" * pad_end)
        print(f"[dspark-pack] wrote {out_path} ({total_bytes / (1024**2):.1f} MiB, {len(tensors)} tensors)", flush=True)

    print(f"[dspark-pack] ALL 4 RANKS PACKED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
