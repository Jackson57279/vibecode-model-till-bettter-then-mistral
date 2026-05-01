"""Multi-head Latent Attention (MLA).

Re-implementation of the DeepSeek V2 attention variant. The point is:

    standard MHA caches K, V per head, so cache = 2 * H * D * N
    MLA caches a single low-rank latent c_kv, so cache = (rank + rope_dim) * N

For a 128-head 128-dim model at 1M tokens this collapses 128 GB of KV cache
to roughly 1 GB. At 50M tokens it's the difference between "needs a TPU pod"
and "runs on a single A100".

K and V are reconstructed *on the fly* from the latent during attention.
RoPE is applied only to the small "rope_head_dim" sub-vector that is cached
separately, so the latent itself is position-free and can be shared across
heads.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MLAConfig
from .rope import apply_rotary_pos_emb


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.to(torch.float32)
        var = x32.pow(2).mean(-1, keepdim=True)
        x32 = x32 * torch.rsqrt(var + self.eps)
        return (x32 * self.weight.to(torch.float32)).to(dtype)


class MultiHeadLatentAttention(nn.Module):
    """MLA module that produces Q, K, V tensors compatible with downstream
    attention modules (NSA, dense, memory retrieval).

    The design exposes ``project_qkv`` so a parent attention block can
    consume q/k/v and run any flavour of attention on top - dense softmax,
    NSA, or sliding window. This keeps MLA orthogonal to the attention
    pattern.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        cfg: MLAConfig,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.cfg = cfg

        self.qk_nope_dim = cfg.qk_nope_head_dim
        self.qk_rope_dim = cfg.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_dim + self.qk_rope_dim
        self.v_head_dim = cfg.v_head_dim

        self.q_a_proj = nn.Linear(hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(cfg.q_lora_rank)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj = nn.Linear(
            hidden_size,
            cfg.kv_lora_rank + self.qk_rope_dim,
            bias=False,
        )
        self.kv_a_norm = RMSNorm(cfg.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            cfg.kv_lora_rank,
            num_kv_heads * (self.qk_nope_dim + self.v_head_dim),
            bias=False,
        )

        self.out_proj = nn.Linear(num_heads * self.v_head_dim, hidden_size, bias=False)

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n, _ = hidden_states.shape
        H = self.num_heads
        Hk = self.num_kv_heads

        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, n, H, self.qk_head_dim)
        q_nope, q_rope = q.split([self.qk_nope_dim, self.qk_rope_dim], dim=-1)

        kv_a = self.kv_a_proj(hidden_states)
        compressed_kv, k_rope = kv_a.split([self.cfg.kv_lora_rank, self.qk_rope_dim], dim=-1)
        compressed_kv = self.kv_a_norm(compressed_kv)
        kv = self.kv_b_proj(compressed_kv).view(bsz, n, Hk, self.qk_nope_dim + self.v_head_dim)
        k_nope, v = kv.split([self.qk_nope_dim, self.v_head_dim], dim=-1)

        k_rope = k_rope.unsqueeze(2)
        q_rope_t = q_rope.transpose(1, 2)
        k_rope_t = k_rope.transpose(1, 2)
        q_rope_t, k_rope_t = apply_rotary_pos_emb(q_rope_t, k_rope_t, cos, sin, unsqueeze_dim=1)
        q_rope = q_rope_t.transpose(1, 2)
        k_rope = k_rope_t.transpose(1, 2)

        k_rope = k_rope.expand(-1, -1, Hk, -1)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        return q, k, v

    def output_projection(self, attn_out: torch.Tensor) -> torch.Tensor:
        bsz, h, n, d = attn_out.shape
        attn_out = attn_out.transpose(1, 2).reshape(bsz, n, h * d)
        return self.out_proj(attn_out)
