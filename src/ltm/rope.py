"""YaRN RoPE for extreme context-length scaling.

Implements the "Yet another RoPE extensioN" recipe (Peng et al. 2023) with the
DeepSeek V2 / NSA-friendly head split: a portion of each query/key carries
positional information via RoPE, the rest is position-free. This split is
required for MLA's low-rank K/V cache.

For 50M+ contexts we additionally support a ``logn`` attention scale that
rescales the softmax temperature with sqrt(log(N)/log(N_train)) to keep
attention entropy stable as N grows.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (
        dim
        * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
        / (2.0 * math.log(base))
    )


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> Tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: float, high: float, dim: int) -> torch.Tensor:
    if low == high:
        high = high + 0.001
    linear = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return torch.clamp(linear, 0.0, 1.0)


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class YarnRotaryEmbedding(nn.Module):
    """RoPE with YaRN scaling. Supports scale factors up to 6000+."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 8192,
        base: float = 500_000.0,
        scaling_factor: float = 1.0,
        original_max_position_embeddings: int = 8192,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.scaling_factor = scaling_factor
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim

        self._build_cache()

    def _build_cache(self) -> None:
        dim = self.dim
        scale = self.scaling_factor
        base = self.base
        orig_max = self.original_max_position_embeddings

        freq_extra = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        freq_inter = 1.0 / (
            scale * base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )

        low, high = _yarn_find_correction_range(
            self.beta_fast, self.beta_slow, dim, base, orig_max
        )
        ramp_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2)
        inv_freq = freq_inter * (1 - ramp_mask) + freq_extra * ramp_mask

        self.register_buffer("inv_freq", inv_freq, persistent=False)

        attn_mscale = (
            _yarn_get_mscale(scale, self.mscale)
            / _yarn_get_mscale(scale, self.mscale_all_dim)
        )
        self.register_buffer(
            "attn_scale", torch.tensor(attn_mscale, dtype=torch.float32), persistent=False
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            seq_len = x.shape[-2]
            position_ids = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            position_ids = position_ids.unsqueeze(0)

        inv_freq = self.inv_freq.to(x.device)
        freqs = torch.einsum("bn,d->bnd", position_ids.float(), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos() * self.attn_scale.to(x.device)
        sin = emb.sin() * self.attn_scale.to(x.device)
        return cos.to(x.dtype), sin.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


def logn_attention_scale(
    seq_len: int, base_seq_len: int = 8192, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """log_n attention scale to stabilise softmax entropy at very long contexts."""
    if seq_len <= base_seq_len:
        return torch.tensor(1.0, dtype=dtype)
    return torch.tensor(
        math.sqrt(math.log(seq_len) / math.log(base_seq_len)), dtype=dtype
    )
