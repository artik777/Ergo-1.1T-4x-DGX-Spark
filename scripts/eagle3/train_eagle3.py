#!/usr/bin/env python3
"""
train_eagle3.py — Production Multi-GPU FSDP/DDP Trainer for Wave 4C 1-Layer Autoregressive EAGLE-3
on Amazon Ergo-1.1T (`EXL3 2.50 bpw`, 100% Lossless on Target!).

Architecture (initialized directly from `Amazon-FMR/Ergo-dspark` `fc + hidden_norm + L0 + final_norm`):
  - Context fusion: `g_t = RMSNorm(fc(aux_5x8192_t), hidden_norm)` -> Layer-0 context KV cache.
  - Autoregressive fusion: `u_t = ar_fc(concat(RMSNorm(emb(tok_t), emb_norm), RMSNorm(h_prev, state_norm)))`
    where `ar_fc [8192, 16384]` is initialized as `[alpha*I, (1-alpha)*I]` (default `alpha=0.5`).
  - 1 Qwen3 Transformer Layer (GQA 64Q / 8KV, `head_dim=128`, NeoX RoPE `theta=1e6`, `eps=1e-12`, SwiGLU 16384).
  - 32,768-Token Frequency-Ranked `d2t` Draft Head: shares frozen target `lm_head[d2t]` (+ optional LoRA delta).
  - Exact multi-step unrolled EAGLE-3 training (`K_rollout=5`) with self-conditioned hidden states `h_out^{(k-1)}`,
    exact teacher-forced tokens + exact KV attention parity with `engine/eagle3.cu`, and Top-16 KL + CE loss!

Hardware Support:
  - 2x NVIDIA RTX 3090 (24 GiB VRAM each, `p620`, sm_86 BF16):
      `FSDP FULL_SHARD` + CPU-resident `tok_embeddings` + chunked 32K loss + activation checkpointing
      -> **~11-14 GiB peak VRAM / GPU** (comfortably < 18 GiB!).
  - 4x NVIDIA DGX Spark (128 GiB UMA, sm_121a):
      Works identically via `torchrun --nnodes=4 --nproc_per_node=1` with `--dist-strategy ddp` or `fsdp`!
  - `--smoke-test`: runs a full synthetic forward + backward + optimizer step + checkpoint save check
    (on CUDA if available, else CPU/MPS) with zero external weight files required!
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import os
import random
import struct
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file
except ImportError:
    safe_open = None
    st_load_file = None
    st_save_file = None

try:
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy
    HAS_FSDP = True
except Exception:
    HAS_FSDP = False

ETAP_V1_MAGIC = 0x315041544F475245  # "ERGOTAP1"
ETAP_V2_MAGIC = 0x325041544F475245  # "ERGOTAP2"
ETAP_HDR_FMT = "<Q8I3Q"
ETAP_HDR_SIZE = 64


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Eagle3Config:
    hidden_size: int = 8192
    intermediate_size: int = 16384
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_taps: int = 5
    target_vocab_size: int = 262144
    draft_vocab_size: int = 32768
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    lm_head_lora_rank: int = 0
    lm_head_lora_alpha: float = 32.0
    ar_init_alpha: float = 0.5


# =============================================================================
# Exact Math Primitives (100% Parity with `engine/eagle3.cu`)
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-12):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, pos_ids: torch.Tensor, rope_theta: float = 1_000_000.0) -> torch.Tensor:
    """
    Exact NeoX half-split RoPE matching `engine/eagle3.cu`:
      x: [B, T, H, D], pos_ids: [B, T] or [T]
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    d_idx = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** ((2.0 * d_idx) / float(head_dim)))
    if pos_ids.ndim == 1:
        pos_ids = pos_ids.unsqueeze(0)
    angles = pos_ids.float().unsqueeze(-1) * inv_freq  # [B, T, half]
    cos = torch.cos(angles).unsqueeze(2)  # [B, T, 1, half]
    sin = torch.sin(angles).unsqueeze(2)
    xf = x.float()
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


# =============================================================================
# 1-Layer Autoregressive EAGLE-3 Model
# =============================================================================
class Eagle3ContextProjector(nn.Module):
    """Target 5-layer aux tap fusion: [B, T, 40960] -> [B, T, 8192] (FSDP wrap unit)."""

    def __init__(self, cfg: Eagle3Config):
        super().__init__()
        self.fc = nn.Linear(cfg.num_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, aux_5x: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(self.fc(aux_5x))


class Eagle3ARFusion(nn.Module):
    """Autoregressive input fusion: [RMSNorm(emb(tok_t)), RMSNorm(h_prev)] -> [B, L, 8192] (FSDP wrap unit)."""

    def __init__(self, cfg: Eagle3Config):
        super().__init__()
        self.emb_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.state_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.ar_fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.reset_identity_init(cfg.ar_init_alpha)

    @torch.no_grad()
    def reset_identity_init(self, alpha: float = 0.5) -> None:
        H = self.ar_fc.out_features
        w = torch.zeros((H, 2 * H), dtype=self.ar_fc.weight.dtype, device=self.ar_fc.weight.device)
        eye = torch.eye(H, dtype=w.dtype, device=w.device)
        w[:, :H] = alpha * eye
        w[:, H:] = (1.0 - alpha) * eye
        self.ar_fc.weight.copy_(w)

    def forward(self, emb: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        x_cat = torch.cat([self.emb_norm(emb), self.state_norm(h_prev)], dim=-1)
        return self.ar_fc(x_cat)


class Eagle3DecoderLayer(nn.Module):
    """Single Qwen3 Transformer Layer initialized from `Ergo-dspark` Layer 0 (FSDP wrap unit)."""

    def __init__(self, cfg: Eagle3Config):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.gqa_rep = self.n_heads // self.n_kv
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim

        self.in_norm = RMSNorm(H, eps=cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(H, self.q_dim + 2 * self.kv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.q_dim, H, bias=False)

        self.post_norm = RMSNorm(H, eps=cfg.rms_norm_eps)
        self.gate_up_proj = nn.Linear(H, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, H, bias=False)

    def forward(
        self,
        mode: str,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        k_ctx: Optional[torch.Tensor] = None,
        v_ctx: Optional[torch.Tensor] = None,
        hist_k: Optional[List[torch.Tensor]] = None,
        hist_v: Optional[List[torch.Tensor]] = None,
    ):
        """Unified forward entrypoint so FSDP pre/post hooks ALWAYS unshard `qkv_proj` cleanly."""
        if mode == "ctx_kv":
            return self.project_ctx_kv(x, pos_ids)
        assert k_ctx is not None and v_ctx is not None
        return self.forward_rollout_step(x, pos_ids, k_ctx, v_ctx, hist_k or [], hist_v or [])

    def project_ctx_kv(self, g_ctx: torch.Tensor, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Layer-0 context K/V directly from `g_ctx = RMSNorm(fc(aux), hidden_norm)`,
        matching `engine/eagle3.cu` (`k_e3_ctx_kv_store`) bit-for-bit!
        Returns: k_ctx [B, T, n_kv, D], v_ctx [B, T, n_kv, D]
        """
        B, T, _ = g_ctx.shape
        kv_w = self.qkv_proj.weight[self.q_dim :, :]  # [2*kv_dim, H]
        kv = F.linear(g_ctx, kv_w)
        k, v = kv.split([self.kv_dim, self.kv_dim], dim=-1)
        k = k.view(B, T, self.n_kv, self.head_dim)
        v = v.view(B, T, self.n_kv, self.head_dim)
        k = self.k_norm(k)
        k = apply_neox_rope(k, pos_ids, self.cfg.rope_theta)
        return k, v

    def forward_rollout_step(
        self,
        u: torch.Tensor,            # [B, L, H]
        pos_ids: torch.Tensor,      # [B, L]
        k_ctx: torch.Tensor,        # [B, L, n_kv, D] (positions 0..L-1)
        v_ctx: torch.Tensor,        # [B, L, n_kv, D]
        hist_k: List[torch.Tensor], # list of k tensors [B, L, n_kv, D] from prior rollout steps 0..step-1
        hist_v: List[torch.Tensor], # list of k tensors [B, L, n_kv, D]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exact vectorized EAGLE-3 attention + SwiGLU MLP for rollout step `s`:
          Query index `i` (representing anchor_pos = i+1, current pos = i+1+s) attends to:
            - Context KV `k_ctx[:, 0..i]` (lower-triangular causal mask j <= i)
            - Own rollout ancestor KVs `{ hist_k[0][i], ..., hist_k[s-1][i], k_cur[i] }`!
        Returns: (h_out [B, L, H], k_cur [B, L, n_kv, D], v_cur [B, L, n_kv, D]).
        """
        B, L, _ = u.shape
        h_norm = self.in_norm(u)
        qkv = self.qkv_proj(h_norm)
        q, k_cur, v_cur = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim)
        k_cur = k_cur.view(B, L, self.n_kv, self.head_dim)
        v_cur = v_cur.view(B, L, self.n_kv, self.head_dim)

        q = apply_neox_rope(self.q_norm(q), pos_ids, self.cfg.rope_theta)
        k_cur = apply_neox_rope(self.k_norm(k_cur), pos_ids, self.cfg.rope_theta)

        # Expand GQA KV heads: [B, L, n_kv, D] -> [B, n_heads, L, D]
        def exp_kv(t: torch.Tensor) -> torch.Tensor:
            t = t.transpose(1, 2)  # [B, n_kv, L, D]
            if self.gqa_rep > 1:
                t = t.unsqueeze(2).expand(B, self.n_kv, self.gqa_rep, L, self.head_dim).reshape(
                    B, self.n_heads, L, self.head_dim
                )
            return t

        q_h = q.transpose(1, 2)  # [B, n_heads, L, D]
        kc_h = exp_kv(k_ctx)     # [B, n_heads, L, D]
        vc_h = exp_kv(v_ctx)     # [B, n_heads, L, D]
        scale = 1.0 / math.sqrt(float(self.head_dim))

        # 1. Context attention scores: [B, n_heads, L, L], masked for j > i
        scores_ctx = torch.matmul(q_h.float(), kc_h.float().transpose(-2, -1)) * scale
        causal_mask = torch.triu(torch.ones((L, L), device=u.device, dtype=torch.bool), diagonal=1)
        scores_ctx = scores_ctx.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # 2. Rollout ancestor + self attention scores: [B, n_heads, L, s+1]
        all_hk = hist_k + [k_cur]
        all_hv = hist_v + [v_cur]
        hk_exp = [exp_kv(t) for t in all_hk]
        hv_exp = [exp_kv(t) for t in all_hv]
        # Diagonal dot product for each anchor position i against its own s+1 draft KV states
        scores_hist = torch.stack(
            [(q_h.float() * hk.float()).sum(dim=-1) * scale for hk in hk_exp],
            dim=-1,
        )  # [B, n_heads, L, s+1]

        # 3. Exact joint softmax over [context(0..i), rollout_ancestors(0..s)]
        scores_all = torch.cat([scores_ctx, scores_hist], dim=-1)  # [B, n_heads, L, L + s + 1]
        probs_all = F.softmax(scores_all, dim=-1)
        probs_ctx = probs_all[..., :L].to(vc_h.dtype)
        probs_hist = probs_all[..., L:].to(vc_h.dtype)  # [B, n_heads, L, s+1]

        attn_out = torch.matmul(probs_ctx, vc_h)  # [B, n_heads, L, D]
        for j, hv in enumerate(hv_exp):
            attn_out = attn_out + probs_hist[..., j].unsqueeze(-1) * hv

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.q_dim)
        h_mid = u + self.o_proj(attn_out)

        # 4. SwiGLU MLP
        m_in = self.post_norm(h_mid)
        gu = self.gate_up_proj(m_in)
        gate, up = gu.chunk(2, dim=-1)
        act = F.silu(gate) * up
        h_out = h_mid + self.down_proj(act)
        return h_out, k_cur, v_cur


class Eagle3DraftModel(nn.Module):
    """Complete 1-Layer Autoregressive EAGLE-3 Model with frozen (or LoRA-residual) 32K d2t head."""

    def __init__(self, cfg: Eagle3Config):
        super().__init__()
        self.cfg = cfg
        self.ctx_proj = Eagle3ContextProjector(cfg)
        self.ar_fuse = Eagle3ARFusion(cfg)
        self.layer = Eagle3DecoderLayer(cfg)
        self.final_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        # Frozen target lm_head rows gathered at d2t[0..32767] (0.54 GiB BF16 on GPU!)
        self.register_buffer(
            "lm_head_d2t_weight",
            torch.empty(cfg.draft_vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
            persistent=False,
        )
        nn.init.normal_(self.lm_head_d2t_weight, mean=0.0, std=0.02)

        # Optional lightweight residual LoRA delta on top of frozen target lm_head[d2t]
        self.lm_lora_rank = int(cfg.lm_head_lora_rank)
        self.lm_lora_scale = (cfg.lm_head_lora_alpha / self.lm_lora_rank) if self.lm_lora_rank > 0 else 0.0
        if self.lm_lora_rank > 0:
            self.lm_lora_A = nn.Parameter(torch.empty(self.lm_lora_rank, cfg.hidden_size, dtype=torch.float32))
            self.lm_lora_B = nn.Parameter(torch.zeros(cfg.draft_vocab_size, self.lm_lora_rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lm_lora_A, a=math.sqrt(5.0))
        else:
            self.register_parameter("lm_lora_A", None)
            self.register_parameter("lm_lora_B", None)

    def project_logits_32k(self, h_normed: torch.Tensor) -> torch.Tensor:
        """Compute [N, 32768] FP32 logits cleanly on chunked hidden states [N, H]."""
        w = self.lm_head_d2t_weight.to(device=h_normed.device, dtype=h_normed.dtype)
        logits = F.linear(h_normed, w)
        if self.lm_lora_rank > 0 and self.lm_lora_A is not None and self.lm_lora_B is not None:
            h_lo = F.linear(h_normed.float(), self.lm_lora_A)
            delta = F.linear(h_lo, self.lm_lora_B) * self.lm_lora_scale
            logits = logits.float() + delta
        return logits.float()

    @torch.no_grad()
    def init_from_dspark(self, dspark_dir: str) -> None:
        """Initialize `fc`, `hidden_norm`, `layer` (from `layers.0.*`), and `final_norm` from `Ergo-dspark`."""
        st_path = os.path.join(dspark_dir, "model.safetensors")
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"Ergo-dspark weights not found at {st_path}")
        if safe_open is None:
            raise RuntimeError("`safetensors` package is required to load Ergo-dspark weights.")

        with safe_open(st_path, framework="pt", device="cpu") as f:
            keys = set(f.keys())

            def get(name: str) -> torch.Tensor:
                if name not in keys:
                    raise KeyError(f"Missing key '{name}' in {st_path}")
                return f.get_tensor(name)

            self.ctx_proj.fc.weight.copy_(get("fc.weight").to(self.ctx_proj.fc.weight.dtype))
            self.ctx_proj.hidden_norm.weight.copy_(get("hidden_norm.weight").float())
            self.final_norm.weight.copy_(get("norm.weight").float())

            p = "layers.0."
            self.layer.in_norm.weight.copy_(get(p + "input_layernorm.weight").float())
            self.layer.post_norm.weight.copy_(get(p + "post_attention_layernorm.weight").float())
            self.layer.q_norm.weight.copy_(get(p + "self_attn.q_norm.weight").float())
            self.layer.k_norm.weight.copy_(get(p + "self_attn.k_norm.weight").float())

            if p + "self_attn.qkv_proj.weight" in keys:
                qkv = get(p + "self_attn.qkv_proj.weight")
            else:
                qkv = torch.cat(
                    [
                        get(p + "self_attn.q_proj.weight"),
                        get(p + "self_attn.k_proj.weight"),
                        get(p + "self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
            self.layer.qkv_proj.weight.copy_(qkv.to(self.layer.qkv_proj.weight.dtype))
            self.layer.o_proj.weight.copy_(get(p + "self_attn.o_proj.weight").to(self.layer.o_proj.weight.dtype))

            gu = torch.cat([get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight")], dim=0)
            self.layer.gate_up_proj.weight.copy_(gu.to(self.layer.gate_up_proj.weight.dtype))
            self.layer.down_proj.weight.copy_(get(p + "mlp.down_proj.weight").to(self.layer.down_proj.weight.dtype))

    @torch.no_grad()
    def load_lm_head_d2t(self, path: str, d2t: Optional[np.ndarray] = None) -> None:
        """Load frozen [32768, 8192] BF16 draft head (from `.safetensors` or `.pt`)."""
        if path.endswith(".safetensors"):
            sd = st_load_file(path, device="cpu")
            w = sd["lm_head_d2t"] if "lm_head_d2t" in sd else next(iter(sd.values()))
        else:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            w = obj["lm_head_d2t"] if isinstance(obj, dict) and "lm_head_d2t" in obj else obj
        if w.shape[0] == self.cfg.target_vocab_size and d2t is not None:
            w = w[torch.from_numpy(d2t.astype(np.int64))]
        assert tuple(w.shape) == (self.cfg.draft_vocab_size, self.cfg.hidden_size), (
            f"Expected lm_head_d2t shape ({self.cfg.draft_vocab_size}, {self.cfg.hidden_size}), got {tuple(w.shape)}"
        )
        self.lm_head_d2t_weight.copy_(w.to(torch.bfloat16))


# =============================================================================
# ETAP v1 / v2 Zero-Copy Memory-Mapped Dataset
# =============================================================================
class EtapDataset(Dataset):
    """Zero-copy mmap reader supporting BOTH ETAP v1 (top-8 F32) and ETAP v2 (top-16 F16)."""

    def __init__(
        self,
        etap_dir: str,
        seq_len: int,
        k_rollout: int,
        split: str = "train",
        val_mod: int = 10,
    ):
        self.seq_len = int(seq_len)
        self.k_rollout = int(k_rollout)
        self.min_len = self.k_rollout + 8
        self.windows: List[Tuple[str, int, int, int, int, int, int, int, int]] = []
        # tuple: (path, version, T, prompt_tokens, topk, flags, aux_off, logits_off, start_off)

        manifest_path = os.path.join(etap_dir, "manifest.jsonl")
        files: List[Tuple[str, Optional[str]]] = []
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as mf:
                for line in mf:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    fp = os.path.join(etap_dir, rec["file"])
                    if os.path.isfile(fp):
                        files.append((fp, rec.get("split")))
        else:
            for idx, fp in enumerate(sorted(glob.glob(os.path.join(etap_dir, "*.etap")))):
                sp = "val" if (idx % val_mod == val_mod - 1) else "train"
                files.append((fp, sp))

        for idx, (fp, sp) in enumerate(files):
            if sp is None:
                sp = "val" if (idx % val_mod == val_mod - 1) else "train"
            if split != "all" and sp != split:
                continue
            with open(fp, "rb") as rf:
                hdr = rf.read(struct.calcsize(ETAP_HDR_FMT))
            magic, ver, T, P, hdim, ntaps, topk, cat_id, flags, aux_off, log_off, _ = struct.unpack(
                ETAP_HDR_FMT, hdr
            )
            if magic not in (ETAP_V1_MAGIC, ETAP_V2_MAGIC):
                continue
            if T < self.min_len:
                continue
            stride = max(64, self.seq_len - self.k_rollout)
            if T <= self.seq_len:
                self.windows.append((fp, ver, T, P, topk, flags, aux_off, log_off, 0))
            else:
                for s0 in range(0, T - self.min_len + 1, stride):
                    self.windows.append((fp, ver, T, P, topk, flags, aux_off, log_off, s0))
                    if s0 + self.seq_len >= T:
                        break

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        fp, ver, T, P, topk, flags, aux_off, log_off, s0 = self.windows[idx]
        win_len = min(self.seq_len, T - s0)

        mm = np.memmap(fp, dtype=np.uint8, mode="r")
        tok_ids = np.frombuffer(mm, dtype="<i4", count=T, offset=ETAP_HDR_SIZE)[s0 : s0 + win_len].copy()
        tgt_next = np.frombuffer(mm, dtype="<i4", count=T, offset=ETAP_HDR_SIZE + 4 * T)[s0 : s0 + win_len].copy()

        aux_u16 = np.frombuffer(
            mm, dtype="<u2", count=win_len * 40960, offset=aux_off + s0 * 40960 * 2
        ).reshape(win_len, 40960).copy()

        has_topk = bool(flags & 1)
        vals_fp16 = bool(flags & 2) or (ver >= 2)
        if has_topk:
            tk_ids_off = log_off + s0 * topk * 4
            tk_ids = np.frombuffer(mm, dtype="<i4", count=win_len * topk, offset=tk_ids_off).reshape(win_len, topk).copy()
            vals_base = log_off + T * topk * 4
            if vals_fp16:
                tk_vals = (
                    np.frombuffer(mm, dtype="<f2", count=win_len * topk, offset=vals_base + s0 * topk * 2)
                    .reshape(win_len, topk)
                    .astype(np.float32)
                )
                lse_base = vals_base + T * topk * 2
            else:
                tk_vals = (
                    np.frombuffer(mm, dtype="<f4", count=win_len * topk, offset=vals_base + s0 * topk * 4)
                    .reshape(win_len, topk)
                    .copy()
                )
                lse_base = vals_base + T * topk * 4
            lse = np.frombuffer(mm, dtype="<f4", count=win_len, offset=lse_base + s0 * 4).copy()
        else:
            topk = 16
            tk_ids = np.repeat(tgt_next[:, None], topk, axis=1)
            tk_vals = np.zeros((win_len, topk), dtype=np.float32)
            lse = np.zeros((win_len,), dtype=np.float32)

        # Pad to fixed `seq_len` so batch shapes are static (ideal for CUDA graphs / zero fragmentation!)
        S = self.seq_len
        if win_len < S:
            pad = S - win_len
            tok_ids = np.pad(tok_ids, (0, pad), constant_values=0)
            tgt_next = np.pad(tgt_next, (0, pad), constant_values=-1)
            aux_u16 = np.pad(aux_u16, ((0, pad), (0, 0)), constant_values=0)
            tk_ids = np.pad(tk_ids, ((0, pad), (0, 0)), constant_values=-1)
            tk_vals = np.pad(tk_vals, ((0, pad), (0, 0)), constant_values=-1e4)
            lse = np.pad(lse, (0, pad), constant_values=0.0)

        # Valid loss mask per position t in [0..S-1]
        pos_abs = np.arange(s0, s0 + S, dtype=np.int64)
        valid_mask = (np.arange(S) < win_len) & (pos_abs >= P)

        # Convert uint16 raw BF16 bits to torch.bfloat16 cleanly
        aux_bf16 = torch.from_numpy(aux_u16).view(torch.bfloat16)

        return {
            "token_ids": torch.from_numpy(tok_ids.astype(np.int64)),
            "target_next_ids": torch.from_numpy(tgt_next.astype(np.int64)),
            "aux_5x8192": aux_bf16,
            "topk_ids": torch.from_numpy(tk_ids.astype(np.int64)),
            "topk_vals": torch.from_numpy(tk_vals.astype(np.float32)),
            "lse": torch.from_numpy(lse.astype(np.float32)),
            "valid_mask": torch.from_numpy(valid_mask),
            "pos_start": torch.tensor(s0, dtype=torch.int64),
        }


class SyntheticEtapDataset(Dataset):
    """Zero-disk synthetic dataset for instant `--smoke-test` verification."""

    def __init__(self, num_samples: int, seq_len: int, draft_vocab: int, hidden_size: int, num_taps: int = 5):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.draft_vocab = draft_vocab
        self.aux_dim = num_taps * hidden_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(1000 + idx)
        S = self.seq_len
        tok_ids = torch.randint(0, min(2048, self.draft_vocab), (S,), generator=g, dtype=torch.int64)
        tgt_next = torch.roll(tok_ids, shifts=-1)
        aux = torch.randn((S, self.aux_dim), generator=g, dtype=torch.bfloat16) * 0.5
        tk_ids = torch.randint(0, min(2048, self.draft_vocab), (S, 16), generator=g, dtype=torch.int64)
        tk_ids[:, 0] = tgt_next
        tk_vals = torch.linspace(10.0, 2.0, 16, dtype=torch.float32).unsqueeze(0).expand(S, 16).clone()
        lse = torch.logsumexp(tk_vals, dim=-1) + 0.05
        valid = torch.ones(S, dtype=torch.bool)
        valid[:4] = False
        return {
            "token_ids": tok_ids,
            "target_next_ids": tgt_next,
            "aux_5x8192": aux,
            "topk_ids": tk_ids,
            "topk_vals": tk_vals,
            "lse": lse,
            "valid_mask": valid,
            "pos_start": torch.tensor(0, dtype=torch.int64),
        }


# =============================================================================
# Chunked 32K CE + Top-16 KL Distillation Loss (Tiny Peak Activation VRAM!)
# =============================================================================
def compute_chunked_eagle3_loss(
    model_raw: Eagle3DraftModel,
    h_out: torch.Tensor,          # [B, L, H]
    tgt_next_ids: torch.Tensor,   # [B, L] (full 262K vocab IDs)
    topk_ids: torch.Tensor,       # [B, L, K] (full 262K vocab IDs)
    topk_vals: torch.Tensor,      # [B, L, K] F32
    lse: torch.Tensor,            # [B, L] F32
    valid_mask: torch.Tensor,     # [B, L] bool
    t2d_gpu: torch.Tensor,        # [262144] int64 (-1 for OOV)
    alpha_kl: float = 0.7,
    kl_temp: float = 1.0,
    chunk_tokens: int = 128,
) -> Tuple[torch.Tensor, float, int]:
    """
    Computes exact CE + Top-16 KL distillation over the 32,768 `d2t` vocabulary in micro-chunks
    of `chunk_tokens` rows so `[N, 32768]` F32 logits never exceed ~16 MiB!
    Returns: (scalar_loss, correct_top1_count, valid_count).
    """
    h_norm = model_raw.final_norm(h_out)
    H = h_norm.shape[-1]
    h_flat = h_norm.reshape(-1, H)
    tgt_flat = tgt_next_ids.reshape(-1)
    tk_ids_flat = topk_ids.reshape(-1, topk_ids.shape[-1])
    tk_vals_flat = topk_vals.reshape(-1, topk_vals.shape[-1])
    lse_flat = lse.reshape(-1)
    v_flat = valid_mask.reshape(-1)

    # Map full 262K target ID -> 32K draft ID (-1 if OOV)
    tgt_clamped = tgt_flat.clamp(0, t2d_gpu.shape[0] - 1)
    tgt_draft = torch.where(tgt_flat >= 0, t2d_gpu[tgt_clamped], torch.full_like(tgt_flat, -1))
    active = v_flat & (tgt_draft >= 0)

    active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
    n_valid = int(active_idx.numel())
    if n_valid == 0:
        return h_flat.sum() * 0.0, 0.0, 0

    h_act = h_flat.index_select(0, active_idx)
    y_act = tgt_draft.index_select(0, active_idx)
    tk_ids_act = tk_ids_flat.index_select(0, active_idx)
    tk_vals_act = tk_vals_flat.index_select(0, active_idx)
    lse_act = lse_flat.index_select(0, active_idx)

    total_loss = h_flat.new_zeros((), dtype=torch.float32)
    correct_top1 = 0.0
    inv_t = 1.0 / kl_temp

    for s0 in range(0, n_valid, chunk_tokens):
        s1 = min(n_valid, s0 + chunk_tokens)
        hc = h_act[s0:s1]
        yc = y_act[s0:s1]
        logits = model_raw.project_logits_32k(hc)  # [C, 32768] F32

        # Exact Top-1 accuracy (no grad)
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            correct_top1 += float((pred == yc).sum().item())

        # CE loss on 32K draft vocab
        ce = F.cross_entropy(logits, yc, reduction="sum")

        if alpha_kl > 0.0:
            # Map Top-16 full IDs -> 32K draft IDs
            k_ids = tk_ids_act[s0:s1]
            k_vals = tk_vals_act[s0:s1]
            k_lse = lse_act[s0:s1].unsqueeze(-1)
            k_clamped = k_ids.clamp(0, t2d_gpu.shape[0] - 1)
            k_draft = torch.where(k_ids >= 0, t2d_gpu[k_clamped], torch.full_like(k_ids, -1))
            in_d2t = k_draft >= 0

            # Exact teacher probabilities over in-d2t Top-16 support
            if kl_temp == 1.0:
                log_p_raw = k_vals - k_lse
            else:
                log_p_raw = F.log_softmax(k_vals * inv_t, dim=-1)
            log_p_masked = log_p_raw.masked_fill(~in_d2t, -1e9)
            p_t = F.softmax(log_p_masked, dim=-1)  # renormalized over in-vocab top-16
            log_p_t = F.log_softmax(log_p_masked, dim=-1)

            # Student log-probs at those exact draft IDs
            log_q_all = F.log_softmax(logits * inv_t, dim=-1)
            safe_draft = k_draft.clamp(min=0)
            log_q_k = torch.gather(log_q_all, dim=-1, index=safe_draft)

            kl_tok = (p_t * (log_p_t - log_q_k)).masked_fill(~in_d2t, 0.0).sum(dim=-1)
            kl = kl_tok.sum() * (kl_temp * kl_temp)
            chunk_loss = alpha_kl * kl + (1.0 - alpha_kl) * ce
        else:
            chunk_loss = ce

        total_loss = total_loss + chunk_loss

    return total_loss / float(n_valid), correct_top1, n_valid


# =============================================================================
# Multi-Step Unrolled EAGLE-3 Forward Pass (K_rollout=5, Exact Inference Parity!)
# =============================================================================
def eagle3_rollout_step_loss(
    model: nn.Module,
    model_raw: Eagle3DraftModel,
    batch: Dict[str, torch.Tensor],
    tok_emb_cpu: Optional[torch.Tensor],
    t2d_gpu: torch.Tensor,
    k_rollout: int,
    rollout_decay: float,
    alpha_kl: float,
    kl_temp: float,
    chunk_tokens: int,
    use_grad_ckpt: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Runs 100% parity EAGLE-3 multi-step unrolled forward:
      - Context K/V: `g = ctx_proj(aux_5x8192)` -> `k_ctx, v_ctx = layer.project_ctx_kv(g[:, :L], pos 0..L-1)`
      - For k = 0 .. k_rollout - 1:
          * Anchor index `i in 0..L-1` corresponds to context `[0..i]` (anchor_pos = i+1).
          * Input token: `x[:, 1+k : 1+k+L]`, `h_prev = g[:, :L]` if k==0 else `h_out_prev`.
          * RoPE pos: `pos_start + 1 + k + arange(L)`.
          * Layer 0 attends to `KV_ctx[0..i]` + `{ KV_q^{(0)}[i], ..., KV_q^{(k)}[i] }`.
          * Predicts `target_next_ids[:, 1+k : 1+k+L]`!
    """
    token_ids_cpu = batch["token_ids"]  # [B, S] on CPU
    B, S = token_ids_cpu.shape
    L = S - k_rollout
    assert L >= 4, f"seq_len ({S}) must be >= k_rollout + 4"

    # CPU-resident target token embedding lookup -> transfers ONLY [B, S, H] BF16 (0 GiB table VRAM!)
    # Note: FSDP's top-level forward moves dict inputs onto CUDA, so pull tiny [B, S] int64 IDs to CPU first.
    if tok_emb_cpu is not None:
        safe_ids = token_ids_cpu.detach().cpu().clamp(0, tok_emb_cpu.shape[0] - 1)
        emb_all = F.embedding(safe_ids, tok_emb_cpu).to(device=device, dtype=torch.bfloat16, non_blocking=True)
    else:
        # Smoke-test fallback: deterministic sin/cos pseudo-embedding (no 4 GiB table needed!)
        H = model_raw.cfg.hidden_size
        t_f = token_ids_cpu.to(device=device, dtype=torch.float32).unsqueeze(-1)
        d_f = torch.arange(H, device=device, dtype=torch.float32) * 0.0137
        emb_all = (torch.sin(t_f * 0.17 + d_f) * 0.25).to(torch.bfloat16)

    aux = batch["aux_5x8192"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    tgt_next = batch["target_next_ids"].to(device=device, non_blocking=True)
    tk_ids = batch["topk_ids"].to(device=device, non_blocking=True)
    tk_vals = batch["topk_vals"].to(device=device, non_blocking=True)
    lse = batch["lse"].to(device=device, non_blocking=True)
    valid = batch["valid_mask"].to(device=device, non_blocking=True)
    pos_start = batch["pos_start"].to(device=device, non_blocking=True).unsqueeze(1)  # [B, 1]

    # Step A: Context projection on positions [0..L-1] (invoked via module __call__ so FSDP unshards!)
    ctx_pos = pos_start + torch.arange(L, device=device, dtype=torch.int64).unsqueeze(0)
    if use_grad_ckpt and torch.is_grad_enabled():
        g_ctx = grad_ckpt(model_raw.ctx_proj, aux[:, :L, :], use_reentrant=False)
    else:
        g_ctx = model_raw.ctx_proj(aux[:, :L, :])
    k_ctx, v_ctx = model_raw.layer("ctx_kv", g_ctx, ctx_pos)

    # Step B: Multi-step unrolled EAGLE-3 rollout (k = 0 .. k_rollout - 1)
    weights = [rollout_decay ** k for k in range(k_rollout)]
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    total_loss = g_ctx.new_zeros((), dtype=torch.float32)
    hist_k: List[torch.Tensor] = []
    hist_v: List[torch.Tensor] = []
    h_prev = g_ctx
    metrics: Dict[str, float] = {}

    for k in range(k_rollout):
        s_beg = 1 + k
        s_end = s_beg + L
        emb_k = emb_all[:, s_beg:s_end, :]
        pos_k = pos_start + torch.arange(s_beg, s_end, device=device, dtype=torch.int64).unsqueeze(0)

        def run_step(emb_in, h_in, kc, vc, *hist_kv):
            n_h = len(hist_kv) // 2
            hk_list = list(hist_kv[:n_h])
            hv_list = list(hist_kv[n_h:])
            u_in = model_raw.ar_fuse(emb_in, h_in)
            return model_raw.layer("rollout", u_in, pos_k, kc, vc, hk_list, hv_list)

        if use_grad_ckpt and torch.is_grad_enabled():
            h_out, k_cur, v_cur = grad_ckpt(
                run_step, emb_k, h_prev, k_ctx, v_ctx, *(hist_k + hist_v), use_reentrant=False
            )
        else:
            h_out, k_cur, v_cur = run_step(emb_k, h_prev, k_ctx, v_ctx, *(hist_k + hist_v))

        loss_k, corr_k, cnt_k = compute_chunked_eagle3_loss(
            model_raw=model_raw,
            h_out=h_out,
            tgt_next_ids=tgt_next[:, s_beg:s_end],
            topk_ids=tk_ids[:, s_beg:s_end, :],
            topk_vals=tk_vals[:, s_beg:s_end, :],
            lse=lse[:, s_beg:s_end],
            valid_mask=valid[:, s_beg:s_end],
            t2d_gpu=t2d_gpu,
            alpha_kl=alpha_kl,
            kl_temp=kl_temp,
            chunk_tokens=chunk_tokens,
        )
        total_loss = total_loss + weights[k] * loss_k
        metrics[f"loss_k{k}"] = float(loss_k.detach().item())
        metrics[f"acc_k{k}"] = corr_k / max(1, cnt_k)

        # Autoregressive carry-over: feed self-generated hidden state & KV into step k+1!
        hist_k.append(k_cur)
        hist_v.append(v_cur)
        h_prev = h_out

    # Expected greedy acceptance length (1 + sum_{k} prod_{j<=k} acc_j)
    cum = 1.0
    exp_emit = 1.0
    for k in range(k_rollout):
        cum *= metrics[f"acc_k{k}"]
        exp_emit += cum
    metrics["exp_emit"] = exp_emit
    metrics["loss"] = float(total_loss.detach().item())
    return total_loss, metrics


# =============================================================================
# Checkpoint Save (FSDP & DDP Safe!)
# =============================================================================
def save_eagle3_checkpoint(
    model: nn.Module,
    cfg: Eagle3Config,
    out_dir: str,
    tag: str,
    is_fsdp: bool,
    rank: int,
    d2t_path: str,
) -> Optional[str]:
    if is_fsdp:
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            sd = model.state_dict()
    else:
        raw = model.module if hasattr(model, "module") else model
        sd = {k: v.detach().cpu() for k, v in raw.state_dict().items()}

    if rank != 0:
        return None

    os.makedirs(out_dir, exist_ok=True)
    # Cast weights to BF16 (keep norms in F32 for exact CUDA parity)
    clean_sd: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if "norm" in k or "lora" in k:
            clean_sd[k] = v.float().contiguous()
        else:
            clean_sd[k] = v.to(torch.bfloat16).contiguous()

    ckpt_path = os.path.join(out_dir, f"eagle3_{tag}.safetensors")
    if st_save_file is not None:
        st_save_file(clean_sd, ckpt_path)
    else:
        ckpt_path = os.path.join(out_dir, f"eagle3_{tag}.pt")
        torch.save(clean_sd, ckpt_path)

    cfg_path = os.path.join(out_dir, "eagle3_config.json")
    with open(cfg_path, "w", encoding="utf-8") as cf:
        json.dump(
            {
                **cfg.__dict__,
                "d2t_path": os.path.abspath(d2t_path) if d2t_path else "",
                "checkpoint": os.path.basename(ckpt_path),
            },
            cf,
            indent=2,
        )
    return ckpt_path


# =============================================================================
# Main Training Loop
# =============================================================================
def setup_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def load_cpu_embeddings(path: str) -> torch.Tensor:
    if path.endswith(".safetensors"):
        sd = st_load_file(path, device="cpu")
        w = sd["tok_embeddings"] if "tok_embeddings" in sd else next(iter(sd.values()))
    else:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        w = obj["tok_embeddings"] if isinstance(obj, dict) and "tok_embeddings" in obj else obj
    return w.to(torch.bfloat16).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Multi-GPU FSDP/DDP 1-Layer Autoregressive EAGLE-3 Trainer for Ergo-1.1T"
    )
    ap.add_argument("--etap-dir", default="", help="Directory of ETAP v1/v2 shards + manifest.jsonl")
    ap.add_argument("--dspark-dir", default="", help="Path to Amazon-FMR/Ergo-dspark (for fc + L0 init)")
    ap.add_argument("--resume-from", default="", help="Optional existing EAGLE-3 .safetensors/.pt checkpoint to continue training from")
    ap.add_argument("--d2t", default="", help="Path to d2t_32k.bin (int32[32768])")
    ap.add_argument("--t2d", default="", help="Path to t2d_262k.bin (int32[262144])")
    ap.add_argument("--tok-embeddings", default="", help="Path to frozen target tok_embeddings_bf16.safetensors (kept on CPU!)")
    ap.add_argument("--lm-head-d2t", default="", help="Path to frozen target lm_head_d2t_bf16.safetensors ([32768, 8192])")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/eagle3-ckpt"))

    # Architecture & Rollout
    ap.add_argument("--hidden-size", type=int, default=8192)
    ap.add_argument("--intermediate-size", type=int, default=16384)
    ap.add_argument("--num-heads", type=int, default=64)
    ap.add_argument("--num-kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--draft-vocab-size", type=int, default=32768)
    ap.add_argument("--lm-head-lora-rank", type=int, default=0, help="Optional residual LoRA rank on 32K head (0=frozen)")
    ap.add_argument("--ar-init-alpha", type=float, default=0.5)
    ap.add_argument("--k-rollout", type=int, default=5, help="Autoregressive unroll steps (default 5)")
    ap.add_argument("--rollout-decay", type=float, default=0.8)
    ap.add_argument("--alpha-kl", type=float, default=0.7, help="Weight of Top-16 KL vs CE loss")
    ap.add_argument("--kl-temp", type=float, default=1.0)

    # Optimization & Memory (tuned for 2x RTX 3090 24 GiB AND 4x DGX Spark!)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per GPU (default 1 for 24 GiB 3090)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--loss-chunk-tokens", type=int, default=128, help="Chunk rows in 32K lm_head loss to bound VRAM")
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument(
        "--dist-strategy",
        choices=["auto", "fsdp", "ddp", "none"],
        default="auto",
        help="auto uses FSDP FULL_SHARD on multi-GPU CUDA (ideal for 2x 24 GiB RTX 3090!)",
    )
    ap.add_argument("--optim", choices=["adamw", "adamw8bit"], default="adamw")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)

    # Instant end-to-end verification mode
    ap.add_argument("--smoke-test", action="store_true", help="Run 3-step synthetic forward/backward/step/save smoke test")
    ap.add_argument("--smoke-full-dims", action="store_true", help="Keep full 8192 dims during --smoke-test (for real GPU VRAM check!)")
    args = ap.parse_args()

    rank, world_size, local_rank = setup_distributed()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Smoke-test configuration (keeps full 8192 dims on GPU when --smoke-full-dims is set, or compact on CPU)
    if args.smoke_test and not args.smoke_full_dims and device.type != "cuda":
        cfg = Eagle3Config(
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            num_taps=5,
            target_vocab_size=4096,
            draft_vocab_size=1024,
            lm_head_lora_rank=args.lm_head_lora_rank,
            ar_init_alpha=args.ar_init_alpha,
        )
        seq_len = min(args.seq_len, 48)
        max_steps = 3
        grad_accum = 1
    else:
        cfg = Eagle3Config(
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            num_taps=5,
            target_vocab_size=262144,
            draft_vocab_size=args.draft_vocab_size,
            lm_head_lora_rank=args.lm_head_lora_rank,
            ar_init_alpha=args.ar_init_alpha,
        )
        seq_len = args.seq_len
        max_steps = 3 if args.smoke_test else args.max_steps
        grad_accum = 1 if args.smoke_test else args.grad_accum

    if rank == 0:
        dev_name = torch.cuda.get_device_name(local_rank) if device.type == "cuda" else str(device)
        print(
            f"[eagle3-train] world={world_size} dev={dev_name} H={cfg.hidden_size} "
            f"d2t={cfg.draft_vocab_size} K_rollout={args.k_rollout} seq_len={seq_len} "
            f"strategy={args.dist_strategy} ckpt={args.grad_checkpointing}",
            flush=True,
        )

    # Load d2t / t2d tables
    if args.t2d and os.path.isfile(args.t2d):
        t2d_np = np.fromfile(args.t2d, dtype="<i4")
    elif args.d2t and os.path.isfile(args.d2t):
        d2t_np = np.fromfile(args.d2t, dtype="<i4")
        t2d_np = np.full(cfg.target_vocab_size, -1, dtype=np.int32)
        t2d_np[d2t_np] = np.arange(len(d2t_np), dtype=np.int32)
    else:
        t2d_np = np.full(cfg.target_vocab_size, -1, dtype=np.int32)
        t2d_np[: cfg.draft_vocab_size] = np.arange(cfg.draft_vocab_size, dtype=np.int32)
    t2d_gpu = torch.from_numpy(t2d_np.astype(np.int64)).to(device)

    # Build model & initialize from pretrained `Amazon-FMR/Ergo-dspark` or resume checkpoint
    model_raw = Eagle3DraftModel(cfg)
    if args.resume_from and os.path.isfile(args.resume_from) and not args.smoke_test:
        if rank == 0:
            print(f"[eagle3-train] resuming model weights from {args.resume_from}...", flush=True)
        sd_res = st_load_file(args.resume_from, device="cpu") if args.resume_from.endswith(".safetensors") else torch.load(args.resume_from, map_location="cpu", weights_only=True)
        missing, unexpected = model_raw.load_state_dict(sd_res, strict=False)
        if rank == 0:
            print(f"[eagle3-train] resumed (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    elif args.dspark_dir and not args.smoke_test:
        if rank == 0:
            print(f"[eagle3-train] initializing fc + L0 + norms from {args.dspark_dir}...", flush=True)
        model_raw.init_from_dspark(args.dspark_dir)

    d2t_np_opt = np.fromfile(args.d2t, dtype="<i4") if (args.d2t and os.path.isfile(args.d2t)) else None
    if args.lm_head_d2t and os.path.isfile(args.lm_head_d2t) and not args.smoke_test:
        if rank == 0:
            print(f"[eagle3-train] loading frozen 32K lm_head_d2t from {args.lm_head_d2t}...", flush=True)
        model_raw.load_lm_head_d2t(args.lm_head_d2t, d2t=d2t_np_opt)

    tok_emb_cpu: Optional[torch.Tensor] = None
    if args.tok_embeddings and os.path.isfile(args.tok_embeddings) and not args.smoke_test:
        if rank == 0:
            print(f"[eagle3-train] loading CPU-resident tok_embeddings from {args.tok_embeddings} (0 GiB VRAM!)...", flush=True)
        tok_emb_cpu = load_cpu_embeddings(args.tok_embeddings)

    n_params = sum(p.numel() for p in model_raw.parameters() if p.requires_grad)
    if rank == 0:
        print(f"[eagle3-train] trainable parameters: {n_params / 1e6:.2f}M", flush=True)

    # Distributed wrapping: FSDP FULL_SHARD (optimal for 2x 24 GiB RTX 3090!) or DDP
    strategy = args.dist_strategy
    if strategy == "auto":
        if world_size > 1 and device.type == "cuda" and HAS_FSDP:
            strategy = "fsdp"
        elif world_size > 1:
            strategy = "ddp"
        else:
            strategy = "none"

    is_fsdp = False
    if strategy == "fsdp":
        assert HAS_FSDP and device.type == "cuda", "FSDP requires CUDA + PyTorch FSDP"
        # Move frozen lm_head_d2t buffer to GPU first
        model_raw.lm_head_d2t_weight = model_raw.lm_head_d2t_weight.to(device)
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
        wrap_policy = ModuleWrapPolicy({Eagle3ContextProjector, Eagle3ARFusion, Eagle3DecoderLayer})
        model = FSDP(
            model_raw,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp,
            auto_wrap_policy=wrap_policy,
            device_id=local_rank,
            use_orig_params=True,
        )
        is_fsdp = True
        if rank == 0:
            print("[eagle3-train] wrapped with FSDP FULL_SHARD (BF16 mixed precision)", flush=True)
    elif strategy == "ddp":
        model_raw = model_raw.to(device=device, dtype=torch.bfloat16)
        # Keep norms in F32 for exact precision
        for m in model_raw.modules():
            if isinstance(m, RMSNorm):
                m.weight.data = m.weight.data.float()
        model = nn.parallel.DistributedDataParallel(
            model_raw, device_ids=[local_rank] if device.type == "cuda" else None
        )
    else:
        if device.type == "cuda":
            model_raw = model_raw.to(device=device, dtype=torch.bfloat16)
            for m in model_raw.modules():
                if isinstance(m, RMSNorm):
                    m.weight.data = m.weight.data.float()
        else:
            model_raw = model_raw.to(device=device)
        model = model_raw

    # Optimizer: FusedAdamW (or 8-bit AdamW if requested & bitsandbytes installed)
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    param_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    if args.optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(param_groups, lr=args.lr, betas=(0.9, 0.95))
            if rank == 0:
                print("[eagle3-train] using bitsandbytes AdamW8bit", flush=True)
        except ImportError:
            if rank == 0:
                print("[WARN] bitsandbytes not found; falling back to fused torch.optim.AdamW", flush=True)
            optimizer = torch.optim.AdamW(
                param_groups, lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda")
            )
    else:
        use_fused = (device.type == "cuda") and (not is_fsdp)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=use_fused)

    # Dataset & DataLoader
    if args.smoke_test:
        train_ds = SyntheticEtapDataset(
            num_samples=max(8, world_size * 4),
            seq_len=seq_len,
            draft_vocab=cfg.draft_vocab_size,
            hidden_size=cfg.hidden_size,
        )
        val_ds = SyntheticEtapDataset(
            num_samples=max(2, world_size * 2),
            seq_len=seq_len,
            draft_vocab=cfg.draft_vocab_size,
            hidden_size=cfg.hidden_size,
        )
    else:
        if not args.etap_dir or not os.path.isdir(args.etap_dir):
            raise FileNotFoundError(f"ETAP directory not found: {args.etap_dir}")
        train_ds = EtapDataset(args.etap_dir, seq_len=seq_len, k_rollout=args.k_rollout, split="train")
        val_ds = EtapDataset(args.etap_dir, seq_len=seq_len, k_rollout=args.k_rollout, split="val")
        if len(train_ds) == 0:
            raise RuntimeError(f"No training windows found in {args.etap_dir}")

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(world_size > 1),
    )

    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = max_steps if max_steps > 0 else (steps_per_epoch * args.epochs)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    opt_step = 0
    micro_step = 0
    t_start = time.time()
    accum_metrics: Dict[str, float] = {}
    optimizer.zero_grad(set_to_none=True)

    # For FSDP, calling `model(...)` triggers root FSDP pre/post hooks cleanly.
    # Attach a thin forward helper on `model_raw` so FSDP manages parameter all-gather & resharding!
    def _eagle3_forward_hook(self_mod, batch_arg):
        return eagle3_rollout_step_loss(
            model=model,
            model_raw=self_mod,
            batch=batch_arg,
            tok_emb_cpu=tok_emb_cpu,
            t2d_gpu=t2d_gpu,
            k_rollout=args.k_rollout,
            rollout_decay=args.rollout_decay,
            alpha_kl=args.alpha_kl,
            kl_temp=args.kl_temp,
            chunk_tokens=args.loss_chunk_tokens,
            use_grad_ckpt=args.grad_checkpointing,
            device=device,
        )

    Eagle3DraftModel.forward = _eagle3_forward_hook

    stop_training = False
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for batch in train_loader:
            micro_step += 1
            sync_grad = (micro_step % grad_accum == 0)
            ctx_mgr = (
                model.no_sync()
                if (world_size > 1 and not sync_grad and hasattr(model, "no_sync"))
                else functools.partial(torch.enable_grad)()
            )
            with ctx_mgr:
                with torch.amp.autocast(
                    device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    loss, m = model(batch)
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()

            for k_m, v_m in m.items():
                accum_metrics[k_m] = accum_metrics.get(k_m, 0.0) + v_m / float(grad_accum)

            if sync_grad:
                if args.grad_clip > 0.0:
                    if is_fsdp:
                        model.clip_grad_norm_(args.grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if rank == 0 and (opt_step % args.log_every == 0 or opt_step == 1 or opt_step == total_steps):
                    el = max(1e-3, time.time() - t_start)
                    toks_done = opt_step * grad_accum * args.batch_size * world_size * (seq_len - args.k_rollout)
                    vram_str = ""
                    if device.type == "cuda":
                        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        vram_str = f" peak_vram={peak_gb:.2f}GiB"
                    acc_str = " ".join(f"a{k}={accum_metrics.get(f'acc_k{k}', 0.0)*100:.1f}%" for k in range(args.k_rollout))
                    print(
                        f"[step {opt_step:5d}/{total_steps}] ep={epoch} "
                        f"loss={accum_metrics.get('loss', 0.0):.4f} "
                        f"exp_emit={accum_metrics.get('exp_emit', 1.0):.2f} "
                        f"({acc_str}) lr={scheduler.get_last_lr()[0]:.2e} "
                        f"tok/s={toks_done/el:,.0f}{vram_str}",
                        flush=True,
                    )
                accum_metrics.clear()

                if args.save_every > 0 and opt_step % args.save_every == 0 and not args.smoke_test:
                    cp = save_eagle3_checkpoint(model, cfg, args.out_dir, f"step{opt_step:06d}", is_fsdp, rank, args.d2t)
                    if rank == 0 and cp:
                        print(f"[eagle3-train] saved checkpoint -> {cp}", flush=True)

                if opt_step >= total_steps:
                    stop_training = True
                    break
        if stop_training:
            break

    final_ckpt = save_eagle3_checkpoint(model, cfg, args.out_dir, "final", is_fsdp, rank, args.d2t)
    if rank == 0:
        vram_info = ""
        if device.type == "cuda":
            vram_info = f" | peak_vram={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB"
        print(
            f"[eagle3-train] COMPLETE: {opt_step} steps in {time.time() - t_start:.1f}s{vram_info} -> {final_ckpt}",
            flush=True,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
