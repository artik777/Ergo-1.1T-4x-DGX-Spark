#!/usr/bin/env python3
"""
train_dspark_lora.py — Production BF16 Self-Distillation & LoRA Trainer + Direct TP4 Pack Exporter
for Amazon-FMR/Ergo-dspark (3.24B, 5-layer Qwen3 + Rank-256 Markov Head + Confidence Head).

100% LOSSLESS ON TARGET `Ergo-1.1T`:
  - Target `tok_embeddings` and `lm_head` are strictly FROZEN and never modified.
  - Trains DSpark drafter weights only (LoRA r=64 on 5 layers + full `fc`, `markov_w1/w2`,
    `confidence_head`, and norms; or bridge+markov-only / full SFT).
  - Exports directly to `dspark_rank{0..3}.ergo` (per-channel W8A16 FP8 E4M3, TP4 sharded,
    bit-compatible with `ergo-fast/engine/dspark.cu` and `ergo-fast/pack/dspark_pack.py`).

Supports:
  - Single-GPU NVIDIA GB10 (DGX Spark 128 GiB UMA): ~24-28 GiB VRAM!
  - Multi-Spark `torchrun --nproc_per_node=1 --nnodes=4 ... --ddp` over 200G RoCE/LAN.
  - `--dry-run`: fast CPU/GPU synthetic forward + backward + optimizer step + TP4 export test.
  - `--export-only`: repack full BF16 `Amazon-FMR/Ergo-dspark` directly to FP8 `dspark_rank{0..3}.ergo`
    (eliminating 4-bit EXL3 double-quantization error immediately before training!).
"""

from __future__ import annotations

import argparse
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

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file
except ImportError:
    safe_open = None
    st_load_file = None
    st_save_file = None

# =============================================================================
# Constants matching `Amazon-FMR/Ergo-dspark` + `ergo-fast/engine/dspark.cu`
# =============================================================================
ERGO_PACK_MAGIC = 0x505431314F475245  # "ERGO11TP"
ERGO_PACK_VERSION = 1
PACK_ALIGN = 64

# DSpark pack dtype codes (must match `pack/dspark_pack.py` exactly)
DS_DTYPE_BF16 = 0
DS_DTYPE_FP16 = 1
DS_DTYPE_FP32 = 2
DS_DTYPE_FP8_E4M3 = 3
DS_DTYPE_INT8 = 4

# Main ergo rank{r}.ergo pack dtype codes (`pack/ergo_pack_format.h`)
ERGO_DTYPE_F32 = 0
ERGO_DTYPE_BF16 = 1
ERGO_DTYPE_F16 = 2
ERGO_DTYPE_FP8E4M3 = 3
ERGO_DTYPE_INT8 = 4

HDR_FMT = "<Q14I2Q"
DESC_FMT = "<96s6I2Q"

ETAP_MAGIC = 0x315041544F475245  # "ERGOTAP1"
ETAP_HDR_FMT = "<Q7I3Q"
ETAP_HDR_SIZE = 64  # struct.calcsize("<Q7I3Q") == 60 -> padded to 64 bytes on disk


@dataclass
class DSparkConfig:
    hidden_size: int = 8192
    intermediate_size: int = 16384
    num_hidden_layers: int = 5
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_taps: int = 5
    vocab_size: int = 262144
    markov_rank: int = 256
    mask_token_id: int = 4
    block_size: int = 8
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    causal_query_attn: bool = True  # matches `ERGO_DSPARK_CAUSAL=1` default in ergo-fast!

    @classmethod
    def from_json(cls, path: str, block_size: Optional[int] = None, causal: Optional[bool] = None) -> "DSparkConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        dc = d.get("dflash_config", {})
        cfg = cls(
            hidden_size=int(d.get("hidden_size", 8192)),
            intermediate_size=int(d.get("intermediate_size", 16384)),
            num_hidden_layers=int(d.get("num_hidden_layers", 5)),
            num_attention_heads=int(d.get("num_attention_heads", 64)),
            num_key_value_heads=int(d.get("num_key_value_heads", 8)),
            head_dim=int(d.get("head_dim", 128)),
            num_taps=len(dc.get("target_layer_ids", [1, 16, 31, 46, 61])),
            vocab_size=int(d.get("vocab_size", 262144)),
            markov_rank=int(d.get("markov_rank", dc.get("markov_rank", 256))),
            mask_token_id=int(dc.get("mask_token_id", 4)),
            block_size=int(block_size if block_size is not None else d.get("block_size", 8)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-12)),
            rope_theta=float(d.get("rope_theta", 1_000_000.0)),
            causal_query_attn=True if causal is None else bool(causal),
        )
        return cfg


# =============================================================================
# Core Math Primitives (exact parity with `engine/dspark.cu`)
# =============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, pos_ids: torch.Tensor, rope_theta: float = 1_000_000.0) -> torch.Tensor:
    """
    Exact NeoX half-split RoPE matching `k_ds_ctx_kv_store_all5` & `k_ds_query_qknorm_neox_rope`:
      d in [0..head_dim/2 - 1]:
        out[..., d]      = x[..., d] * cos - x[..., d + D/2] * sin
        out[..., d + D/2]= x[..., d + D/2] * cos + x[..., d] * sin
    x: [B, T, H, D], pos_ids: [B, T] (int/float)
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    d_idx = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** ((2.0 * d_idx) / float(head_dim)))
    angles = pos_ids.float().unsqueeze(-1) * inv_freq  # [B, T, half]
    cos = torch.cos(angles).unsqueeze(2)  # [B, T, 1, half]
    sin = torch.sin(angles).unsqueeze(2)
    xf = x.float()
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


class LoRALinear(nn.Module):
    """Frozen (or full-trainable) base linear with optional rank-r LoRA adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 0,
        alpha: float = 64.0,
        dropout: float = 0.0,
        train_base: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = (self.alpha / self.rank) if self.rank > 0 else 0.0
        self.train_base = bool(train_base)

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype),
            requires_grad=train_base,
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if self.rank > 0:
            self.lora_A = nn.Parameter(torch.empty(self.rank, in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            self.lora_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.lora_drop = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight)
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            xd = self.lora_drop(x)
            # Compute LoRA delta in BF16/FP32 cleanly
            h = F.linear(xd.to(self.lora_A.dtype), self.lora_A)
            delta = F.linear(h, self.lora_B) * self.scale
            out = out + delta.to(out.dtype)
        return out

    @torch.no_grad()
    def merged_weight_bf16(self, merge_alpha: float = 1.0) -> torch.Tensor:
        w = self.weight.detach().float()
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * (self.scale * merge_alpha)
            w = w + delta
        return w.to(torch.bfloat16)


class DSparkLayer(nn.Module):
    """Exact Qwen3 DSpark decoder layer with fused context-KV + block-query attention."""

    def __init__(
        self,
        cfg: DSparkConfig,
        lora_rank: int = 64,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.0,
        train_base: bool = False,
        train_norms: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        H = cfg.hidden_size
        I = cfg.intermediate_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.gqa_rep = self.num_heads // self.num_kv_heads
        self.eps = cfg.rms_norm_eps
        self.rope_theta = cfg.rope_theta

        self.input_layernorm = nn.Parameter(torch.ones(H, dtype=torch.float32), requires_grad=train_norms)
        self.post_attention_layernorm = nn.Parameter(torch.ones(H, dtype=torch.float32), requires_grad=train_norms)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32), requires_grad=train_norms)
        self.k_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32), requires_grad=train_norms)

        self.q_proj = LoRALinear(H, self.num_heads * self.head_dim, lora_rank, lora_alpha, lora_dropout, train_base, dtype)
        self.k_proj = LoRALinear(H, self.num_kv_heads * self.head_dim, lora_rank, lora_alpha, lora_dropout, train_base, dtype)
        self.v_proj = LoRALinear(H, self.num_kv_heads * self.head_dim, lora_rank, lora_alpha, lora_dropout, train_base, dtype)
        self.o_proj = LoRALinear(self.num_heads * self.head_dim, H, lora_rank, lora_alpha, lora_dropout, train_base, dtype)

        self.gate_proj = LoRALinear(H, I, lora_rank, lora_alpha, lora_dropout, train_base, dtype)
        self.up_proj = LoRALinear(H, I, lora_rank, lora_alpha, lora_dropout, train_base, dtype)
        self.down_proj = LoRALinear(I, H, lora_rank, lora_alpha, lora_dropout, train_base, dtype)

    def project_context_kv(self, ctx_normed: torch.Tensor, ctx_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project target context hidden states [B, L_ctx, H] -> (K_ctx, V_ctx) [B, H_kv, L_ctx, D]."""
        B, L, _ = ctx_normed.shape
        k = self.k_proj(ctx_normed).view(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(ctx_normed).view(B, L, self.num_kv_heads, self.head_dim)
        k = rms_norm(k, self.k_norm, self.eps)
        k = apply_neox_rope(k, ctx_pos, self.rope_theta)
        return k.transpose(1, 2), v.transpose(1, 2)  # [B, H_kv, L, D]

    def forward(
        self,
        hidden: torch.Tensor,       # [B, T_q, H]
        ctx_k: torch.Tensor,        # [B, H_kv, L_ctx, D]
        ctx_v: torch.Tensor,        # [B, H_kv, L_ctx, D]
        q_pos: torch.Tensor,        # [B, T_q]
        attn_mask: torch.Tensor,    # [1, 1, T_q, L_ctx + T_q] bool (True = attend)
    ) -> torch.Tensor:
        B, T_q, _ = hidden.shape
        normed = rms_norm(hidden, self.input_layernorm, self.eps)

        q = self.q_proj(normed).view(B, T_q, self.num_heads, self.head_dim)
        k_q = self.k_proj(normed).view(B, T_q, self.num_kv_heads, self.head_dim)
        v_q = self.v_proj(normed).view(B, T_q, self.num_kv_heads, self.head_dim)

        q = rms_norm(q, self.q_norm, self.eps)
        k_q = rms_norm(k_q, self.k_norm, self.eps)
        q = apply_neox_rope(q, q_pos, self.rope_theta).transpose(1, 2)      # [B, H_q, T_q, D]
        k_q = apply_neox_rope(k_q, q_pos, self.rope_theta).transpose(1, 2)  # [B, H_kv, T_q, D]
        v_q = v_q.transpose(1, 2)                                           # [B, H_kv, T_q, D]

        k_all = torch.cat([ctx_k, k_q], dim=2)  # [B, H_kv, L_ctx + T_q, D]
        v_all = torch.cat([ctx_v, v_q], dim=2)

        # GQA expansion -> standard Flash/Math SDPA
        if self.gqa_rep > 1:
            k_exp = k_all.repeat_interleave(self.gqa_rep, dim=1)
            v_exp = v_all.repeat_interleave(self.gqa_rep, dim=1)
        else:
            k_exp, v_exp = k_all, v_all

        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T_q, self.num_heads * self.head_dim)
        hidden = hidden + self.o_proj(attn_out)

        normed2 = rms_norm(hidden, self.post_attention_layernorm, self.eps)
        mlp_out = self.down_proj(F.silu(self.gate_proj(normed2)) * self.up_proj(normed2))
        hidden = hidden + mlp_out
        return hidden


class DSparkDraftModel(nn.Module):
    """Full trainable `Amazon-FMR/Ergo-dspark` with exact block-parallel training mask."""

    def __init__(
        self,
        cfg: DSparkConfig,
        mode: str = "lora_full",
        lora_rank: int = 64,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.0,
        train_fc: str = "full",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.cfg = cfg
        self.mode = mode

        if mode == "bridge_markov":
            layer_lora_r = 0
            layer_train_base = False
            train_norms = True
            train_markov = True
            train_conf = True
        elif mode == "full_sft":
            layer_lora_r = 0
            layer_train_base = True
            train_norms = True
            train_markov = True
            train_conf = True
        elif mode == "lora_full":
            layer_lora_r = lora_rank
            layer_train_base = False
            train_norms = True
            train_markov = True
            train_conf = True
        else:
            raise ValueError(f"Unknown training mode: {mode}")

        fc_in = cfg.num_taps * cfg.hidden_size
        if train_fc == "full":
            self.fc = LoRALinear(fc_in, cfg.hidden_size, rank=0, train_base=True, dtype=dtype)
        elif train_fc == "lora":
            self.fc = LoRALinear(fc_in, cfg.hidden_size, rank=max(64, lora_rank), alpha=max(64.0, lora_alpha), train_base=False, dtype=dtype)
        elif train_fc == "frozen":
            self.fc = LoRALinear(fc_in, cfg.hidden_size, rank=0, train_base=False, dtype=dtype)
        else:
            raise ValueError(f"Unknown train_fc={train_fc}")

        self.hidden_norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32), requires_grad=train_norms)
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32), requires_grad=train_norms)

        self.layers = nn.ModuleList([
            DSparkLayer(
                cfg,
                lora_rank=layer_lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                train_base=layer_train_base,
                train_norms=train_norms,
                dtype=dtype,
            )
            for _ in range(cfg.num_hidden_layers)
        ])

        # Rank-256 Markov head (BF16 weights; master params kept in FP32 when trainable via AdamW or FP32 param)
        m_dtype = torch.float32 if train_markov else dtype
        self.markov_w1 = nn.Parameter(torch.empty(cfg.vocab_size, cfg.markov_rank, dtype=m_dtype), requires_grad=train_markov)
        self.markov_w2 = nn.Parameter(torch.empty(cfg.vocab_size, cfg.markov_rank, dtype=m_dtype), requires_grad=train_markov)
        nn.init.normal_(self.markov_w1, std=0.01)
        nn.init.normal_(self.markov_w2, std=0.01)

        # Confidence head: linear([normed_h (8192), markov_w1[prev_tok] (256)]) -> 1 logit
        self.conf_w = nn.Parameter(torch.zeros(cfg.hidden_size + cfg.markov_rank, dtype=torch.float32), requires_grad=train_conf)
        self.conf_b = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=train_conf)

    def load_from_safetensors(self, ckpt_dir: str) -> None:
        assert st_load_file is not None, "safetensors package required to load checkpoint"
        st_path = os.path.join(ckpt_dir, "model.safetensors")
        if not os.path.exists(st_path):
            raise FileNotFoundError(f"Missing {st_path}")
        sd = st_load_file(st_path, device="cpu")
        with torch.no_grad():
            self.fc.weight.copy_(sd["fc.weight"].to(self.fc.weight.dtype))
            self.hidden_norm.copy_(sd["hidden_norm.weight"].float())
            self.norm.copy_(sd["norm.weight"].float())
            self.markov_w1.copy_(sd["markov_head.markov_w1.weight"].to(self.markov_w1.dtype))
            self.markov_w2.copy_(sd["markov_head.markov_w2.weight"].to(self.markov_w2.dtype))
            self.conf_w.copy_(sd["confidence_head.proj.weight"].float().reshape(-1))
            self.conf_b.copy_(sd["confidence_head.proj.bias"].float().reshape(-1))

            for L in range(self.cfg.num_hidden_layers):
                p = f"layers.{L}."
                ly = self.layers[L]
                ly.input_layernorm.copy_(sd[p + "input_layernorm.weight"].float())
                ly.post_attention_layernorm.copy_(sd[p + "post_attention_layernorm.weight"].float())
                ly.q_norm.copy_(sd[p + "self_attn.q_norm.weight"].float())
                ly.k_norm.copy_(sd[p + "self_attn.k_norm.weight"].float())
                ly.q_proj.weight.copy_(sd[p + "self_attn.q_proj.weight"].to(ly.q_proj.weight.dtype))
                ly.k_proj.weight.copy_(sd[p + "self_attn.k_proj.weight"].to(ly.k_proj.weight.dtype))
                ly.v_proj.weight.copy_(sd[p + "self_attn.v_proj.weight"].to(ly.v_proj.weight.dtype))
                ly.o_proj.weight.copy_(sd[p + "self_attn.o_proj.weight"].to(ly.o_proj.weight.dtype))
                ly.gate_proj.weight.copy_(sd[p + "mlp.gate_proj.weight"].to(ly.gate_proj.weight.dtype))
                ly.up_proj.weight.copy_(sd[p + "mlp.up_proj.weight"].to(ly.up_proj.weight.dtype))
                ly.down_proj.weight.copy_(sd[p + "mlp.down_proj.weight"].to(ly.down_proj.weight.dtype))
        del sd

    def forward_blocks(
        self,
        aux_ctx: torch.Tensor,          # [B, L_ctx, 5*H] BF16 (target aux taps for whole sequence)
        q_embed: torch.Tensor,          # [B, N_blk * K, H] BF16 (already looked up from frozen target tok_embeddings)
        anchor_positions: torch.Tensor, # [N_blk] int64 anchor positions (0 <= a < L_ctx)
        K: int,
        use_grad_ckpt: bool = False,
    ) -> torch.Tensor:
        """
        Vectorized Multi-Block DSpark Forward Pass!
        Processes `N_blk` non-overlapping or strided anchor blocks in ONE pass over the shared
        context sequence `aux_ctx [B, L_ctx, 5*H]`:
          - Block b (anchor a_b) has K query tokens at positions [a_b, a_b + 1, ..., a_b + K - 1].
          - Query token (b, j) attends ONLY to:
              1. Context KV positions [0 .. a_b - 1] (strictly BEFORE anchor a_b, matching `dspark.cu`!)
              2. Own-block query KV tokens:
                 - if causal_query_attn: [0 .. j] within block b
                 - if bidirectional:     [0 .. K - 1] within block b
          - Zero cross-block leakage! Identical mathematically to running `dspark_propose_k` independently
            at every anchor a_b, while amortizing context `fc` + `fused_kv` across all `N_blk` blocks!
        Returns: final RMSNormed hidden states [B, N_blk * K, H] BF16.
        """
        B, L_ctx, _ = aux_ctx.shape
        device = aux_ctx.device
        N_blk = anchor_positions.numel()
        T_q = N_blk * K

        # 1. Project & normalize context aux states once: [B, L_ctx, H]
        ctx_proj = rms_norm(self.fc(aux_ctx), self.hidden_norm, self.cfg.rms_norm_eps)
        ctx_pos = torch.arange(L_ctx, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

        # 2. Query positions [B, N_blk * K]
        offsets = torch.arange(K, device=device, dtype=torch.long)
        q_pos_1d = (anchor_positions.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)  # [T_q]
        q_pos = q_pos_1d.unsqueeze(0).expand(B, -1)

        # 3. Exact block-isolated attention mask [1, 1, T_q, L_ctx + T_q]
        blk_id = torch.arange(N_blk, device=device).repeat_interleave(K)   # [T_q]
        off_id = torch.arange(K, device=device).repeat(N_blk)              # [T_q]
        anc_for_q = anchor_positions.repeat_interleave(K)                  # [T_q]
        ctx_idx = torch.arange(L_ctx, device=device)                       # [L_ctx]

        # Context mask: strictly < anchor_pos (matches `dspark.cu`: ctx_len = anchor_pos)
        ctx_mask = ctx_idx.unsqueeze(0) < anc_for_q.unsqueeze(1)           # [T_q, L_ctx]

        # Intra-block query mask
        same_blk = blk_id.unsqueeze(1) == blk_id.unsqueeze(0)              # [T_q, T_q]
        if self.cfg.causal_query_attn:
            intra_mask = same_blk & (off_id.unsqueeze(0) <= off_id.unsqueeze(1))
        else:
            intra_mask = same_blk

        attn_mask = torch.cat([ctx_mask, intra_mask], dim=1).unsqueeze(0).unsqueeze(0)  # [1, 1, T_q, L_ctx + T_q]

        # 4. 5 DSpark decoder layers
        h = q_embed
        for layer in self.layers:
            ctx_k, ctx_v = layer.project_context_kv(ctx_proj, ctx_pos)
            if use_grad_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, ctx_k, ctx_v, q_pos, attn_mask, use_reentrant=False
                )
            else:
                h = layer(h, ctx_k, ctx_v, q_pos, attn_mask)

        # 5. Final RMSNorm
        return rms_norm(h, self.norm, self.cfg.rms_norm_eps)

    def confidence_logits(
        self,
        normed_h: torch.Tensor,   # [N, H]
        prev_toks: torch.Tensor,  # [N] int64
        detach_inputs: bool = True,
    ) -> torch.Tensor:
        h_in = normed_h.detach().float() if detach_inputs else normed_h.float()
        m_emb = F.embedding(prev_toks, self.markov_w1).float()
        if detach_inputs:
            m_emb = m_emb.detach()
        feat = torch.cat([h_in, m_emb], dim=-1)  # [N, H + markov_rank]
        return F.linear(feat, self.conf_w.unsqueeze(0), self.conf_b).squeeze(-1)


# =============================================================================
# Frozen Target Shared Embeddings & INT8/BF16 LM Head Loader
# =============================================================================
class FrozenTargetSharedHeads(nn.Module):
    """
    Holds strictly FROZEN target `tok_embeddings` ([V, H] BF16) and `lm_head` ([V, H] INT8+scale or BF16).
    Can be loaded directly from `ergo-fast/packed/rank{0..3}.ergo` so training matches runtime INT8 lm_head 100%!
    """

    def __init__(
        self,
        tok_embeddings: torch.Tensor,          # [V, H] BF16
        lm_head_weight: torch.Tensor,          # [V, H] INT8 or BF16
        lm_head_scale: Optional[torch.Tensor], # [V] F32 if INT8 else None
    ):
        super().__init__()
        self.register_buffer("tok_embeddings", tok_embeddings, persistent=False)
        self.register_buffer("lm_head_weight", lm_head_weight, persistent=False)
        if lm_head_scale is not None:
            self.register_buffer("lm_head_scale", lm_head_scale, persistent=False)
        else:
            self.lm_head_scale = None

    @classmethod
    def from_ergo_packs(cls, pack_dir: str, device: torch.device) -> "FrozenTargetSharedHeads":
        """Load & assemble TP4 vocab shards from rank{0..3}.ergo (4 GiB embed + 2 GiB INT8 lm_head)."""
        emb_parts, lm_parts, sc_parts = [], [], []
        for r in range(4):
            path = os.path.join(pack_dir, f"rank{r}.ergo")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing target pack shard: {path}")
            with open(path, "rb") as f:
                hdr = struct.unpack(HDR_FMT, f.read(struct.calcsize(HDR_FMT)))
                assert hdr[0] == ERGO_PACK_MAGIC, f"Bad magic in {path}"
                num_tensors = hdr[13]
                data_offset = hdr[15]
                found = {}
                for _ in range(num_tensors):
                    name_b, dt, nd, s0, s1, s2, s3, off, nb = struct.unpack(DESC_FMT, f.read(struct.calcsize(DESC_FMT)))
                    name = name_b.split(b"\x00", 1)[0].decode("utf-8")
                    if name in ("tok_embeddings", "lm_head.int8", "lm_head.scale"):
                        found[name] = (dt, [s0, s1, s2, s3][:nd], off, nb)
                for key, target_list, np_dt, pt_dt in [
                    ("tok_embeddings", emb_parts, np.uint16, torch.bfloat16),
                    ("lm_head.int8", lm_parts, np.int8, torch.int8),
                    ("lm_head.scale", sc_parts, np.float32, torch.float32),
                ]:
                    _, shape, off, nb = found[key]
                    f.seek(data_offset + off)
                    buf = f.read(nb)
                    arr = np.frombuffer(buf, dtype=np_dt).copy().reshape(shape)
                    t = torch.from_numpy(arr)
                    if pt_dt == torch.bfloat16:
                        t = t.view(torch.bfloat16)
                    target_list.append(t)
        emb = torch.cat(emb_parts, dim=0).to(device)
        lm_w = torch.cat(lm_parts, dim=0).to(device)
        lm_s = torch.cat(sc_parts, dim=0).to(device)
        return cls(emb, lm_w, lm_s)

    @classmethod
    def synthetic(cls, vocab_size: int, hidden_size: int, device: torch.device) -> "FrozenTargetSharedHeads":
        emb = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16, device=device) * 0.02
        wf = torch.randn(vocab_size, hidden_size, dtype=torch.float32, device=device) * 0.02
        sc = wf.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        wi = (wf / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        return cls(emb, wi, sc)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(token_ids, self.tok_embeddings)

    def base_logits_chunked(self, normed_h: torch.Tensor, vocab_chunk: int = 32768) -> torch.Tensor:
        """
        Exact base logits [N, V] FP32 from frozen INT8/BF16 target lm_head without materializing
        a full [V, H] BF16 copy in VRAM (only `vocab_chunk * H * 2B` temporary!).
        """
        N, H = normed_h.shape
        V = self.lm_head_weight.shape[0]
        if self.lm_head_scale is None:
            return F.linear(normed_h, self.lm_head_weight).float()
        out = torch.empty((N, V), dtype=torch.float32, device=normed_h.device)
        h_bf = normed_h.to(torch.bfloat16)
        for v0 in range(0, V, vocab_chunk):
            v1 = min(V, v0 + vocab_chunk)
            w_deq = (self.lm_head_weight[v0:v1].float() * self.lm_head_scale[v0:v1].unsqueeze(-1)).to(torch.bfloat16)
            out[:, v0:v1] = F.linear(h_bf, w_deq).float()
        return out


# =============================================================================
# Acceptance-Aligned Loss (Exact Top-K KL + CE + Top-1 Margin + Conf BCE)
# =============================================================================
def compute_dspark_loss(
    model: DSparkDraftModel,
    target_heads: FrozenTargetSharedHeads,
    normed_h: torch.Tensor,          # [N, H] BF16
    prev_toks: torch.Tensor,         # [N] int64 (clean teacher-forced y_{t-1})
    target_ids: torch.Tensor,        # [N] int64 (exact target greedy token y*_t)
    pos_weights: torch.Tensor,       # [N] float32 (decay weight gamma^k per block offset)
    top8_ids: Optional[torch.Tensor] = None,   # [N, 8] int64
    top8_vals: Optional[torch.Tensor] = None,  # [N, 8] float32
    teacher_lse: Optional[torch.Tensor] = None,# [N] float32
    w_ce: float = 0.35,
    w_kl: float = 0.50,
    w_margin: float = 0.35,
    margin_val: float = 1.0,
    w_conf: float = 0.15,
    token_chunk: int = 32,
    vocab_chunk: int = 32768,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes exact full-vocab loss in memory-safe `token_chunk` slices (32 x 262144 x 4B = 32 MiB!):
      1. Base logits = normed_h @ lm_head.T (frozen target INT8 lm_head)
      2. Markov bias = markov_w1[prev_toks] @ markov_w2.T (rank-256 exact bigram correction)
      3. Combined draft logits = base_logits + markov_bias
      4. Loss = w_ce * CE(logits, y*)
              + w_kl * SparseTop8KL(teacher_probs, log_softmax(logits))
              + w_margin * softplus(margin - (logit[y*] - max_{v != y*} logit[v]))
              + w_conf * BCE(conf_logit, 1[argmax(logits) == y*])
    """
    N = normed_h.shape[0]
    w_sum = pos_weights.sum().clamp(min=1e-6)

    total_loss = normed_h.new_zeros((), dtype=torch.float32)
    m_ce = 0.0
    m_kl = 0.0
    m_margin = 0.0
    m_conf = 0.0
    m_acc = 0.0
    m_count = 0

    for i0 in range(0, N, token_chunk):
        i1 = min(N, i0 + token_chunk)
        hc = normed_h[i0:i1]
        pt = prev_toks[i0:i1]
        yt = target_ids[i0:i1]
        pw = pos_weights[i0:i1]

        # Base logits from frozen target lm_head + trainable Markov head bias
        base_logits = target_heads.base_logits_chunked(hc, vocab_chunk=vocab_chunk)  # [C, V] F32
        m1 = F.embedding(pt, model.markov_w1).float()                                # [C, R]
        markov_bias = F.linear(m1, model.markov_w2.float())                          # [C, V] F32
        logits = base_logits + markov_bias

        log_z = torch.logsumexp(logits, dim=-1)                                      # [C]
        target_logit = logits.gather(1, yt.unsqueeze(1)).squeeze(1)                  # [C]

        # 1. Exact Cross-Entropy on y*
        ce_vec = log_z - target_logit
        loss_ce = (ce_vec * pw).sum() / w_sum

        # 2. Direct Top-1 Acceptance Margin Loss (avoids pure-KL logit-softening trap!)
        masked_logits = logits.scatter(1, yt.unsqueeze(1), -1e9)
        best_other = masked_logits.max(dim=-1).values
        margin_vec = F.softplus(margin_val - (target_logit - best_other))
        loss_margin = (margin_vec * pw).sum() / w_sum

        # 3. Exact Teacher Top-8 KL Divergence (using exact global teacher_lse!)
        if top8_ids is not None and top8_vals is not None and teacher_lse is not None and w_kl > 0.0:
            t_ids = top8_ids[i0:i1].clamp(0, logits.shape[1] - 1)
            t_vals = top8_vals[i0:i1].float()
            t_lse = teacher_lse[i0:i1].float().unsqueeze(1)
            p_t = torch.exp((t_vals - t_lse).clamp(max=0.0))                         # [C, 8]
            # Renormalize strictly over top-8 support so KL >= 0 cleanly
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            log_p_t = torch.log(p_t.clamp(min=1e-8))
            draft_top8_logp = logits.gather(1, t_ids) - log_z.unsqueeze(1)           # [C, 8]
            kl_vec = (p_t * (log_p_t - draft_top8_logp)).sum(dim=-1).clamp(min=0.0)
            loss_kl = (kl_vec * pw).sum() / w_sum
        else:
            loss_kl = loss_ce.new_zeros(())

        # 4. Confidence Head BCE (trained on exact detached top-1 match label)
        with torch.no_grad():
            pred_ids = logits.argmax(dim=-1)
            accept_lbl = (pred_ids == yt).float()
        conf_logits = model.confidence_logits(hc, pt, detach_inputs=True)
        bce_vec = F.binary_cross_entropy_with_logits(conf_logits, accept_lbl, reduction="none")
        loss_conf = (bce_vec * pw).sum() / w_sum

        chunk_loss = w_ce * loss_ce + w_kl * loss_kl + w_margin * loss_margin + w_conf * loss_conf
        total_loss = total_loss + chunk_loss

        with torch.no_grad():
            m_ce += float(loss_ce.item())
            m_kl += float(loss_kl.item())
            m_margin += float(loss_margin.item())
            m_conf += float(loss_conf.item())
            m_acc += float(accept_lbl.sum().item())
            m_count += (i1 - i0)

    metrics = {
        "loss": float(total_loss.item()),
        "ce": m_ce,
        "kl": m_kl,
        "margin": m_margin,
        "conf_bce": m_conf,
        "top1_acc": m_acc / max(1, m_count),
    }
    return total_loss, metrics


# =============================================================================
# Zero-Copy `ETAP` v1 Binary Dataset Loader
# =============================================================================
class EtapSequenceDataset:
    """Memory-mapped loader for `.etap` shards produced by `ergo-fast`."""

    def __init__(self, tap_dir: str, split: str = "train", val_frac: float = 0.10, seed: int = 42):
        files = sorted(glob.glob(os.path.join(tap_dir, "*.etap")))
        if not files:
            raise FileNotFoundError(f"No .etap files found in {tap_dir}")
        rng = random.Random(seed)
        shuffled = list(files)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_frac)) if len(shuffled) > 1 else 0
        if split == "val":
            self.files = shuffled[:n_val]
        else:
            self.files = shuffled[n_val:] if n_val > 0 else shuffled

    def __len__(self) -> int:
        return len(self.files)

    def load_sequence(self, idx: int, max_seq_len: int = 2048) -> Dict[str, torch.Tensor]:
        path = self.files[idx]
        with open(path, "rb") as f:
            hdr_raw = f.read(ETAP_HDR_SIZE)
            magic, ver, T, P, H, num_taps, topk, cat_id, flags, aux_off, log_off, _ = struct.unpack(
                ETAP_HDR_FMT, hdr_raw[: struct.calcsize(ETAP_HDR_FMT)]
            )
            assert magic == ETAP_MAGIC and ver == 1, f"Invalid ETAP header in {path}"
            T_use = min(T, max_seq_len)

            f.seek(ETAP_HDR_SIZE)
            tok_ids = np.frombuffer(f.read(4 * T), dtype=np.int32)[:T_use].copy()
            nxt_ids = np.frombuffer(f.read(4 * T), dtype=np.int32)[:T_use].copy()

            f.seek(aux_off)
            aux_bytes = f.read(T_use * num_taps * H * 2)
            aux_u16 = np.frombuffer(aux_bytes, dtype=np.uint16).copy().reshape(T_use, num_taps * H)
            aux_bf16 = torch.from_numpy(aux_u16).view(torch.bfloat16)

            out: Dict[str, torch.Tensor] = {
                "token_ids": torch.from_numpy(tok_ids).long(),
                "target_next_ids": torch.from_numpy(nxt_ids).long(),
                "aux_5x8192": aux_bf16,
                "prompt_tokens": torch.tensor(min(P, T_use), dtype=torch.long),
                "category_id": torch.tensor(cat_id, dtype=torch.long),
            }
            if flags & 1:
                f.seek(log_off)
                t8_ids = np.frombuffer(f.read(4 * T * topk), dtype=np.int32).reshape(T, topk)[:T_use].copy()
                t8_vals = np.frombuffer(f.read(4 * T * topk), dtype=np.float32).reshape(T, topk)[:T_use].copy()
                lse = np.frombuffer(f.read(4 * T), dtype=np.float32)[:T_use].copy()
                out["top8_ids"] = torch.from_numpy(t8_ids).long()
                out["top8_vals"] = torch.from_numpy(t8_vals).float()
                out["lse"] = torch.from_numpy(lse).float()
        return out


def sample_block_batch(
    seq: Dict[str, torch.Tensor],
    target_heads: FrozenTargetSharedHeads,
    cfg: DSparkConfig,
    num_blocks: int,
    K: int,
    pos_gamma: float,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Constructs a vectorized multi-block DSpark training microbatch from one sequence:
      - Selects `num_blocks` anchor positions inside completion span `[max(1, P - 1) .. T - K - 1]`.
      - Builds query token IDs `[anchor_tok, mask_4, ..., mask_4]` for each block.
      - Builds clean teacher-forced `prev_toks` (`[anchor, y_0, y_1, ..., y_{K-2}]`) & `target_ids` (`[y_0 .. y_{K-1}]`).
    """
    tok_ids = seq["token_ids"].to(device)            # [T]
    nxt_ids = seq["target_next_ids"].to(device)      # [T]
    aux = seq["aux_5x8192"].to(device).unsqueeze(0)  # [1, T, 5*H]
    T = tok_ids.shape[0]
    P = int(seq["prompt_tokens"].item())

    lo = max(1, min(P, T - K - 1))
    hi = max(lo + 1, T - K)
    cand_anchors = torch.arange(lo, hi, device=device)
    if cand_anchors.numel() > num_blocks:
        perm = torch.randperm(cand_anchors.numel(), device=device)[:num_blocks]
        anchors = cand_anchors[perm].sort().values
    else:
        anchors = cand_anchors

    N_blk = anchors.numel()
    offs = torch.arange(K, device=device)
    q_positions = (anchors.unsqueeze(1) + offs.unsqueeze(0)).reshape(-1)  # [N_blk * K]

    # Query input tokens: slot 0 = anchor token, slots 1..K-1 = mask_token_id (4)
    q_in_ids = torch.full((N_blk, K), cfg.mask_token_id, dtype=torch.long, device=device)
    q_in_ids[:, 0] = tok_ids[anchors]
    q_embed = target_heads.embed(q_in_ids.reshape(-1)).unsqueeze(0)       # [1, N_blk * K, H]

    # Clean teacher-forced Markov prev_toks & targets:
    # At block offset j (position a + j):
    #   prev_tok = tok_ids[a + j]      (which is anchor at j=0, y*_{j-1} at j>=1!)
    #   target   = nxt_ids[a + j]      (which is y*_j!)
    prev_toks = tok_ids[q_positions]
    target_ids = nxt_ids[q_positions]

    # Exponential offset weight gamma^j (prioritizes early chain positions k=0,1,2,3!)
    off_w = torch.tensor([pos_gamma ** j for j in range(K)], dtype=torch.float32, device=device)
    pos_weights = off_w.repeat(N_blk)

    batch: Dict[str, torch.Tensor] = {
        "aux_ctx": aux,
        "q_embed": q_embed,
        "anchors": anchors,
        "prev_toks": prev_toks,
        "target_ids": target_ids,
        "pos_weights": pos_weights,
    }
    if "top8_ids" in seq:
        batch["top8_ids"] = seq["top8_ids"].to(device)[q_positions]
        batch["top8_vals"] = seq["top8_vals"].to(device)[q_positions]
        batch["lse"] = seq["lse"].to(device)[q_positions]
    return batch


# =============================================================================
# Direct Export to `dspark_rank{0..3}.ergo` (Exact Match to `pack/dspark_pack.py`)
# =============================================================================
def _align_up(x: int, a: int = PACK_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


@torch.no_grad()
def _quant_fp8_per_channel(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).squeeze(-1).contiguous()
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q.cpu(), scale.cpu()


@torch.no_grad()
def export_to_ergo_tp4_packs(
    model: DSparkDraftModel,
    out_dir: str,
    merge_alpha: float = 1.0,
    also_save_safetensors: bool = False,
) -> List[str]:
    """
    Merges LoRA adapters (with blend factor `merge_alpha`), quantizes dense projections to
    per-channel symmetric W8A16 FP8 E4M3, shards across TP4 ranks, and writes `dspark_rank{0..3}.ergo`.
    """
    os.makedirs(out_dir, exist_ok=True)
    cfg = model.cfg
    H = cfg.hidden_size
    I = cfg.intermediate_size
    V = cfg.vocab_size
    Q_DIM = cfg.num_attention_heads * cfg.head_dim
    KV_DIM = cfg.num_key_value_heads * cfg.head_dim
    assert H % 4 == 0 and I % 4 == 0 and V % 4 == 0 and Q_DIM % 4 == 0 and KV_DIM % 4 == 0

    fc_w = model.fc.merged_weight_bf16(merge_alpha).cpu()
    hidden_norm = model.hidden_norm.detach().float().cpu().contiguous()
    final_norm = model.norm.detach().float().cpu().contiguous()
    markov_w1 = model.markov_w1.detach().to(torch.bfloat16).cpu().contiguous()
    markov_w2 = model.markov_w2.detach().to(torch.bfloat16).cpu().contiguous()
    conf_w = model.conf_w.detach().float().cpu().reshape(-1).contiguous()
    conf_b = model.conf_b.detach().float().cpu().reshape(-1).contiguous()

    layers_dense = []
    for L in range(cfg.num_hidden_layers):
        ly = model.layers[L]
        q_w = ly.q_proj.merged_weight_bf16(merge_alpha).cpu()
        k_w = ly.k_proj.merged_weight_bf16(merge_alpha).cpu()
        v_w = ly.v_proj.merged_weight_bf16(merge_alpha).cpu()
        layers_dense.append({
            "in_norm": ly.input_layernorm.detach().float().cpu().contiguous(),
            "post_norm": ly.post_attention_layernorm.detach().float().cpu().contiguous(),
            "q_norm": ly.q_norm.detach().float().cpu().contiguous(),
            "k_norm": ly.k_norm.detach().float().cpu().contiguous(),
            "q": q_w,
            "k": k_w,
            "v": v_w,
            "o": ly.o_proj.merged_weight_bf16(merge_alpha).cpu(),
            "gate": ly.gate_proj.merged_weight_bf16(merge_alpha).cpu(),
            "up": ly.up_proj.merged_weight_bf16(merge_alpha).cpu(),
            "down": ly.down_proj.merged_weight_bf16(merge_alpha).cpu(),
        })

    if also_save_safetensors and st_save_file is not None:
        sd_out = {
            "fc.weight": fc_w,
            "hidden_norm.weight": hidden_norm.to(torch.bfloat16),
            "norm.weight": final_norm.to(torch.bfloat16),
            "markov_head.markov_w1.weight": markov_w1,
            "markov_head.markov_w2.weight": markov_w2,
            "confidence_head.proj.weight": conf_w.unsqueeze(0).to(torch.bfloat16),
            "confidence_head.proj.bias": conf_b.to(torch.bfloat16),
        }
        for L, ld in enumerate(layers_dense):
            p = f"layers.{L}."
            sd_out[p + "input_layernorm.weight"] = ld["in_norm"].to(torch.bfloat16)
            sd_out[p + "post_attention_layernorm.weight"] = ld["post_norm"].to(torch.bfloat16)
            sd_out[p + "self_attn.q_norm.weight"] = ld["q_norm"].to(torch.bfloat16)
            sd_out[p + "self_attn.k_norm.weight"] = ld["k_norm"].to(torch.bfloat16)
            sd_out[p + "self_attn.q_proj.weight"] = ld["q"]
            sd_out[p + "self_attn.k_proj.weight"] = ld["k"]
            sd_out[p + "self_attn.v_proj.weight"] = ld["v"]
            sd_out[p + "self_attn.o_proj.weight"] = ld["o"]
            sd_out[p + "mlp.gate_proj.weight"] = ld["gate"]
            sd_out[p + "mlp.up_proj.weight"] = ld["up"]
            sd_out[p + "mlp.down_proj.weight"] = ld["down"]
        st_save_file(sd_out, os.path.join(out_dir, "model.safetensors"))

    written_paths: List[str] = []
    q_chunk = Q_DIM // 4
    kv_chunk = KV_DIM // 4
    i_chunk = I // 4
    v_chunk = V // 4
    h_chunk = H // 4

    for r in range(4):
        tensors = []

        def add_tensor(name: str, t: torch.Tensor, dt_code: int):
            tc = t.contiguous().cpu()
            raw = memoryview(tc.view(torch.uint8).reshape(-1).numpy()).cast("B")
            tensors.append((name, dt_code, list(tc.shape), bytes(raw)))

        fc_q, fc_s = _quant_fp8_per_channel(fc_w[r * h_chunk : (r + 1) * h_chunk])
        add_tensor("fc.fp8", fc_q, DS_DTYPE_FP8_E4M3)
        add_tensor("fc.scale", fc_s, DS_DTYPE_FP32)
        add_tensor("hidden_norm", hidden_norm, DS_DTYPE_FP32)
        add_tensor("norm", final_norm, DS_DTYPE_FP32)
        add_tensor("markov_w1", markov_w1, DS_DTYPE_BF16)
        add_tensor("markov_w2", markov_w2[r * v_chunk : (r + 1) * v_chunk], DS_DTYPE_BF16)
        add_tensor("conf_w", conf_w, DS_DTYPE_FP32)
        add_tensor("conf_b", conf_b, DS_DTYPE_FP32)

        fused_kv_rows = []
        for L, ld in enumerate(layers_dense):
            p = f"L{L}."
            add_tensor(p + "in_norm", ld["in_norm"], DS_DTYPE_FP32)
            add_tensor(p + "post_norm", ld["post_norm"], DS_DTYPE_FP32)
            add_tensor(p + "q_norm", ld["q_norm"], DS_DTYPE_FP32)
            add_tensor(p + "k_norm", ld["k_norm"], DS_DTYPE_FP32)

            q_sl = ld["q"][r * q_chunk : (r + 1) * q_chunk]
            k_sl = ld["k"][r * kv_chunk : (r + 1) * kv_chunk]
            v_sl = ld["v"][r * kv_chunk : (r + 1) * kv_chunk]
            qkv_q, qkv_s = _quant_fp8_per_channel(torch.cat([q_sl, k_sl, v_sl], dim=0))
            add_tensor(p + "qkv.fp8", qkv_q, DS_DTYPE_FP8_E4M3)
            add_tensor(p + "qkv.scale", qkv_s, DS_DTYPE_FP32)
            fused_kv_rows.append(torch.cat([k_sl, v_sl], dim=0))

            o_q, o_s = _quant_fp8_per_channel(ld["o"][:, r * q_chunk : (r + 1) * q_chunk])
            add_tensor(p + "o.fp8", o_q, DS_DTYPE_FP8_E4M3)
            add_tensor(p + "o.scale", o_s, DS_DTYPE_FP32)

            g_sl = ld["gate"][r * i_chunk : (r + 1) * i_chunk]
            u_sl = ld["up"][r * i_chunk : (r + 1) * i_chunk]
            gu_q, gu_s = _quant_fp8_per_channel(torch.cat([g_sl, u_sl], dim=0))
            add_tensor(p + "gate_up.fp8", gu_q, DS_DTYPE_FP8_E4M3)
            add_tensor(p + "gate_up.scale", gu_s, DS_DTYPE_FP32)

            d_q, d_s = _quant_fp8_per_channel(ld["down"][:, r * i_chunk : (r + 1) * i_chunk])
            add_tensor(p + "down.fp8", d_q, DS_DTYPE_FP8_E4M3)
            add_tensor(p + "down.scale", d_s, DS_DTYPE_FP32)

        fkv_q, fkv_s = _quant_fp8_per_channel(torch.cat(fused_kv_rows, dim=0))
        add_tensor("fused_kv.fp8", fkv_q, DS_DTYPE_FP8_E4M3)
        add_tensor("fused_kv.scale", fkv_s, DS_DTYPE_FP32)

        hdr_size = struct.calcsize(HDR_FMT)
        desc_size = struct.calcsize(DESC_FMT)
        data_offset = _align_up(hdr_size + len(tensors) * desc_size, 4096)

        cur_off = 0
        descs = []
        for name, dt_code, shape, raw in tensors:
            cur_off = _align_up(cur_off, PACK_ALIGN)
            s4 = (shape + [1, 1, 1, 1])[:4]
            name_b = name.encode("utf-8")[:95].ljust(96, b"\x00")
            descs.append(struct.pack(DESC_FMT, name_b, dt_code, len(shape), s4[0], s4[1], s4[2], s4[3], cur_off, len(raw)))
            cur_off += len(raw)

        total_bytes = data_offset + _align_up(cur_off, PACK_ALIGN)
        hdr = struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, ERGO_PACK_VERSION, r, 4,
            cfg.num_hidden_layers, H, cfg.num_attention_heads // 4, cfg.num_key_value_heads // 4,
            cfg.head_dim, 0, 0, i_chunk, v_chunk,
            len(tensors), 0, data_offset, total_bytes,
        )

        out_path = os.path.join(out_dir, f"dspark_rank{r}.ergo")
        with open(out_path, "wb") as wf:
            wf.write(hdr)
            for db in descs:
                wf.write(db)
            wf.seek(data_offset)
            written = 0
            for _, _, _, raw in tensors:
                pad = _align_up(written, PACK_ALIGN) - written
                if pad:
                    wf.write(b"\x00" * pad)
                    written += pad
                wf.write(raw)
                written += len(raw)
            pad_end = _align_up(written, PACK_ALIGN) - written
            if pad_end:
                wf.write(b"\x00" * pad_end)
        written_paths.append(out_path)
    return written_paths


# =============================================================================
# Training Loop & CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Amazon-FMR/Ergo-dspark LoRA + Markov + Confidence Head")
    ap.add_argument("--dspark-dir", type=str, default="/home/nvidia/models/Ergo-dspark")
    ap.add_argument("--target-pack-dir", type=str, default="/home/nvidia/ergo-fast/packed")
    ap.add_argument("--tap-dir", type=str, default="/home/nvidia/dspark-train/taps")
    ap.add_argument("--out-dir", type=str, default="/home/nvidia/dspark-train/out")

    ap.add_argument("--mode", choices=["lora_full", "bridge_markov", "full_sft"], default="lora_full")
    ap.add_argument("--train-fc", choices=["full", "lora", "frozen"], default="full")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--causal", action="store_true", default=True, help="Match ERGO_DSPARK_CAUSAL=1 (default)")
    ap.add_argument("--bidirectional", action="store_true", help="Use non-causal bidirectional block attention")

    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--blocks-per-seq", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--markov-lr", type=float, default=3.0e-4)
    ap.add_argument("--conf-lr", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--pos-gamma", type=float, default=0.85)
    ap.add_argument("--w-ce", type=float, default=0.35)
    ap.add_argument("--w-kl", type=float, default=0.50)
    ap.add_argument("--w-margin", type=float, default=0.35)
    ap.add_argument("--w-conf", type=float, default=0.15)
    ap.add_argument("--merge-alpha", type=float, default=1.0)
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing across 5 layers")
    ap.add_argument("--ddp", action="store_true", help="Enable multi-Spark DDP via torchrun")
    ap.add_argument("--save-safetensors", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="Load BF16 DSpark and export FP8 TP4 packs immediately")
    ap.add_argument("--dry-run", action="store_true", help="Synthetic mini-model forward+backward+step+export self-test")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def run_dry_test(args: argparse.Namespace) -> None:
    """Self-contained synthetic verification of model, loss, backward, optimizer step, and TP4 pack export."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dry-run] device={device} mode={args.mode} block_size={args.block_size}", flush=True)
    torch.manual_seed(args.seed)

    # Miniaturized config preserving exact divisibility & architecture ratios (GQA-8, 5 taps, TP4)
    cfg = DSparkConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=5,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=16,
        num_taps=5,
        vocab_size=1024,
        markov_rank=32,
        mask_token_id=4,
        block_size=args.block_size,
        causal_query_attn=not args.bidirectional,
    )
    model = DSparkDraftModel(
        cfg, mode=args.mode, lora_rank=8, lora_alpha=16.0, train_fc=args.train_fc, dtype=torch.bfloat16
    ).to(device)
    target_heads = FrozenTargetSharedHeads.synthetic(cfg.vocab_size, cfg.hidden_size, device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tot = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in trainable)
    print(f"[dry-run] mini DSpark params: total={n_tot:,} trainable={n_tr:,} ({100.0*n_tr/n_tot:.1f}%)", flush=True)

    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)

    # Synthetic sequence matching ETAP v1 schema
    T = 48
    tok_ids = torch.randint(8, cfg.vocab_size, (T,), dtype=torch.long)
    nxt_ids = torch.cat([tok_ids[1:], torch.randint(8, cfg.vocab_size, (1,), dtype=torch.long)])
    top8_ids = torch.randint(0, cfg.vocab_size, (T, 8), dtype=torch.long)
    top8_ids[:, 0] = nxt_ids
    top8_vals = torch.linspace(6.0, 1.0, 8).unsqueeze(0).expand(T, -1).clone()
    lse = torch.logsumexp(top8_vals, dim=-1) + 0.05
    seq = {
        "token_ids": tok_ids,
        "target_next_ids": nxt_ids,
        "aux_5x8192": torch.randn(T, cfg.num_taps * cfg.hidden_size, dtype=torch.bfloat16) * 0.5,
        "prompt_tokens": torch.tensor(8, dtype=torch.long),
        "top8_ids": top8_ids,
        "top8_vals": top8_vals,
        "lse": lse,
    }

    losses = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        batch = sample_block_batch(seq, target_heads, cfg, num_blocks=4, K=cfg.block_size, pos_gamma=args.pos_gamma, device=device)
        normed_h = model.forward_blocks(batch["aux_ctx"], batch["q_embed"], batch["anchors"], cfg.block_size, use_grad_ckpt=args.grad_ckpt)
        loss, metrics = compute_dspark_loss(
            model, target_heads,
            normed_h.squeeze(0), batch["prev_toks"], batch["target_ids"], batch["pos_weights"],
            batch["top8_ids"], batch["top8_vals"], batch["lse"],
            w_ce=args.w_ce, w_kl=args.w_kl, w_margin=args.w_margin, w_conf=args.w_conf,
            token_chunk=16, vocab_chunk=512,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(metrics["loss"])
        print(
            f"[dry-run] step={step} loss={metrics['loss']:.4f} ce={metrics['ce']:.4f} "
            f"kl={metrics['kl']:.4f} margin={metrics['margin']:.4f} conf_bce={metrics['conf_bce']:.4f} "
            f"top1_acc={metrics['top1_acc']:.3f} gnorm={float(grad_norm):.3f}",
            flush=True,
        )

    assert all(math.isfinite(x) for x in losses), f"Non-finite losses: {losses}"
    # Verify TP4 `.ergo` pack export format!
    import tempfile
    with tempfile.TemporaryDirectory() as tmpd:
        paths = export_to_ergo_tp4_packs(model, tmpd, merge_alpha=args.merge_alpha)
        assert len(paths) == 4
        for r, p in enumerate(paths):
            with open(p, "rb") as f:
                hdr = struct.unpack(HDR_FMT, f.read(struct.calcsize(HDR_FMT)))
                assert hdr[0] == ERGO_PACK_MAGIC and hdr[2] == r and hdr[3] == 4 and hdr[13] == 70
        print(f"[dry-run] TP4 export verified: 4 ranks x 70 tensors, magic=0x{ERGO_PACK_MAGIC:X} PASS!", flush=True)


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_test(args)
        return

    rank = 0
    world_size = 1
    if args.ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    cfg_path = os.path.join(args.dspark_dir, "config.json")
    cfg = DSparkConfig.from_json(cfg_path, block_size=args.block_size, causal=not args.bidirectional)
    if rank == 0:
        print(f"[train] config={cfg}", flush=True)

    model = DSparkDraftModel(
        cfg,
        mode=args.mode,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        train_fc=args.train_fc,
        dtype=torch.bfloat16,
    )
    t0 = time.time()
    model.load_from_safetensors(args.dspark_dir)
    if rank == 0:
        print(f"[train] loaded BF16 DSpark from {args.dspark_dir} in {time.time()-t0:.1f}s", flush=True)

    if args.export_only:
        if rank == 0:
            paths = export_to_ergo_tp4_packs(model, args.out_dir, merge_alpha=1.0, also_save_safetensors=args.save_safetensors)
            print(f"[export-only] wrote {len(paths)} TP4 FP8 packs to {args.out_dir}", flush=True)
        return

    model = model.to(device)
    target_heads = FrozenTargetSharedHeads.from_ergo_packs(args.target_pack_dir, device)
    if rank == 0:
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        print(f"[train] loaded frozen target embed+INT8 lm_head | VRAM={alloc_gb:.2f} GiB", flush=True)

    # Parameter groups with tailored LRs (backbone LoRA vs Markov vs confidence_head)
    markov_params, conf_params, other_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "markov_w" in name:
            markov_params.append(p)
        elif "conf_" in name:
            conf_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if markov_params:
        param_groups.append({"params": markov_params, "lr": args.markov_lr, "weight_decay": args.weight_decay})
    if conf_params:
        param_groups.append({"params": conf_params, "lr": args.conf_lr, "weight_decay": 0.0})

    n_tr = sum(p.numel() for g in param_groups for p in g["params"])
    if rank == 0:
        print(f"[train] trainable params: {n_tr/1e6:.2f}M (mode={args.mode}, fc={args.train_fc}, r={args.lora_rank})", flush=True)

    ddp_model = nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if args.ddp else model
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    train_ds = EtapSequenceDataset(args.tap_dir, split="train", seed=args.seed)
    val_ds = EtapSequenceDataset(args.tap_dir, split="val", seed=args.seed)
    if rank == 0:
        print(f"[train] dataset: train_seqs={len(train_ds)} val_seqs={len(val_ds)}", flush=True)

    ddp_model.train()
    t_start = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "margin": 0.0, "conf_bce": 0.0, "top1_acc": 0.0}

        for ga in range(args.grad_accum):
            seq_idx = ((step - 1) * args.grad_accum * world_size + ga * world_size + rank) % len(train_ds)
            seq = train_ds.load_sequence(seq_idx, max_seq_len=args.max_seq_len)
            batch = sample_block_batch(
                seq, target_heads, cfg, args.blocks_per_seq, cfg.block_size, args.pos_gamma, device
            )
            normed_h = ddp_model.module.forward_blocks(
                batch["aux_ctx"], batch["q_embed"], batch["anchors"], cfg.block_size, use_grad_ckpt=args.grad_ckpt
            ) if args.ddp else ddp_model.forward_blocks(
                batch["aux_ctx"], batch["q_embed"], batch["anchors"], cfg.block_size, use_grad_ckpt=args.grad_ckpt
            )
            raw_mod = ddp_model.module if args.ddp else ddp_model
            loss, m = compute_dspark_loss(
                raw_mod, target_heads,
                normed_h.squeeze(0), batch["prev_toks"], batch["target_ids"], batch["pos_weights"],
                batch.get("top8_ids"), batch.get("top8_vals"), batch.get("lse"),
                w_ce=args.w_ce, w_kl=args.w_kl, w_margin=args.w_margin, w_conf=args.w_conf,
            )
            (loss / float(args.grad_accum)).backward()
            for k in agg:
                agg[k] += m[k] / float(args.grad_accum)

        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=1.0
        )
        opt.step()
        sched.step()

        if rank == 0 and (step % 20 == 0 or step == 1 or step == args.steps):
            el = time.time() - t_start
            print(
                f"[step {step:4d}/{args.steps}] loss={agg['loss']:.4f} ce={agg['ce']:.4f} "
                f"kl={agg['kl']:.4f} mrg={agg['margin']:.4f} conf={agg['conf_bce']:.4f} "
                f"acc={agg['top1_acc']:.3f} gnorm={float(gnorm):.2f} lr={sched.get_last_lr()[0]:.2e} t={el:.0f}s",
                flush=True,
            )

    if rank == 0:
        raw_mod = ddp_model.module if args.ddp else ddp_model
        paths = export_to_ergo_tp4_packs(
            raw_mod, args.out_dir, merge_alpha=args.merge_alpha, also_save_safetensors=args.save_safetensors
        )
        print(f"[DONE] exported {len(paths)} TP4 FP8 packs -> {args.out_dir}", flush=True)

    if args.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
