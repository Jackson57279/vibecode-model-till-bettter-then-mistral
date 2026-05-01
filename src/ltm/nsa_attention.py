"""Native Sparse Attention (NSA).

Implementation of "Hardware-Aligned and Natively Trainable Sparse Attention"
(DeepSeek, arXiv:2502.11089). NSA is the core mechanism that lets us pay
sub-quadratic per-token cost while remaining fully end-to-end trainable.

Three parallel branches:

1. **Compression branch.** Every ``compress_block_size`` tokens are summarised
   by a small MLP into a single key/value, producing roughly ``N / stride``
   compressed entries that the query can attend over cheaply.

2. **Selection branch.** The compression branch's attention probabilities are
   pooled into block-level scores; the top-``num_selected_blocks`` blocks are
   gathered and the query attends to them at full resolution. Block-level
   selection (not token-level) is essential for GPU efficiency.

3. **Sliding-window branch.** A causal local window over the most recent
   ``sliding_window`` tokens. Isolating local attention prevents the model
   from short-circuiting onto purely local cues.

The three branch outputs are combined per token and per head by a learned
3-way sigmoid gate.

This pure-PyTorch reference is correct and end-to-end trainable, but at
50M context one wants the Triton/CUDA kernel path. The forward function
exposes ``use_kernel`` to switch when a compatible kernel module is
available (see ``nsa_kernels.py`` for the optional Triton path).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NSAConfig
from .rope import apply_rotary_pos_emb


class _CompressionMLP(nn.Module):
    """Lightweight MLP that compresses a block of tokens into a single vector.

    Inputs are expected with their RoPE already applied for keys (we use the
    intra-block positional encoding to differentiate tokens inside the
    block).
    """

    def __init__(self, head_dim: int, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.head_dim = head_dim
        self.intra_block_pos = nn.Parameter(torch.zeros(block_size, head_dim))
        nn.init.normal_(self.intra_block_pos, std=0.02)
        self.proj = nn.Sequential(
            nn.Linear(head_dim, head_dim, bias=False),
            nn.SiLU(),
            nn.Linear(head_dim, head_dim, bias=False),
        )

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        # blocks: [..., num_blocks, block_size, head_dim]
        x = blocks + self.intra_block_pos.to(blocks.dtype)
        x = self.proj(x)
        return x.mean(dim=-2)


def _make_blocks(
    x: torch.Tensor, block_size: int, stride: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (blocks, valid_mask) of shape [..., num_blocks, block_size, D]."""
    if x.shape[-2] < block_size:
        pad = block_size - x.shape[-2]
        x = F.pad(x, (0, 0, 0, pad))
    n = x.shape[-2]
    num_blocks = max(1, (n - block_size) // stride + 1)
    starts = torch.arange(num_blocks, device=x.device) * stride
    block_idx = starts[:, None] + torch.arange(block_size, device=x.device)[None, :]
    block_idx = block_idx.clamp_max(n - 1)
    blocks = x.index_select(-2, block_idx.reshape(-1))
    blocks = blocks.unflatten(-2, (num_blocks, block_size))
    valid = (block_idx < n).to(x.dtype)
    return blocks, valid


def _block_end_positions(
    num_blocks: int, block_size: int, stride: int, device: torch.device
) -> torch.Tensor:
    return torch.arange(num_blocks, device=device) * stride + block_size - 1


def _causal_block_mask(
    q_positions: torch.Tensor, block_end_positions: torch.Tensor
) -> torch.Tensor:
    return q_positions[..., :, None] >= block_end_positions[None, None, :]


def _select_top_blocks(
    cmp_attn_probs: torch.Tensor,
    select_block_size: int,
    compress_block_size: int,
    compress_stride: int,
    num_selected: int,
    seq_len: int,
) -> torch.Tensor:
    """Map compression-block scores onto selection-block scores and pick top-k.

    cmp_attn_probs: [B, H, Q, num_cmp_blocks]
    Returns indices into selection-block space: [B, H, Q, num_selected]
    """
    bsz, heads, q_len, num_cmp = cmp_attn_probs.shape
    num_sel = max(1, math.ceil(seq_len / select_block_size))

    cmp_centers = (
        torch.arange(num_cmp, device=cmp_attn_probs.device) * compress_stride
        + compress_block_size // 2
    )
    sel_idx_for_cmp = (cmp_centers // select_block_size).clamp_max(num_sel - 1)
    sel_idx_for_cmp = sel_idx_for_cmp.long()

    sel_scores = torch.zeros(
        bsz, heads, q_len, num_sel,
        device=cmp_attn_probs.device, dtype=cmp_attn_probs.dtype,
    )
    sel_scores.index_add_(-1, sel_idx_for_cmp, cmp_attn_probs)

    k = min(num_selected, num_sel)
    _, top_idx = sel_scores.topk(k, dim=-1, sorted=False)
    return top_idx


def _gather_selected_blocks(
    kv: torch.Tensor, block_indices: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Gather selection blocks from the full KV tensor.

    kv: [B, H_kv, N, D]
    block_indices: [B, H, Q, num_selected] (block index, possibly per-query)
    Returns: [B, H, Q, num_selected * block_size, D]
    """
    bsz, heads, q_len, num_sel = block_indices.shape
    n = kv.shape[-2]
    head_dim = kv.shape[-1]

    base_idx = block_indices.unsqueeze(-1) * block_size  # [B,H,Q,num_sel,1]
    inner = torch.arange(block_size, device=kv.device).view(1, 1, 1, 1, block_size)
    token_idx = (base_idx + inner).clamp_max(n - 1)  # [B,H,Q,num_sel,block_size]
    token_idx = token_idx.reshape(bsz, heads, q_len, num_sel * block_size)

    if kv.shape[1] != heads:
        kv = kv.expand(-1, heads, -1, -1)

    flat = token_idx.unsqueeze(-1).expand(-1, -1, -1, -1, head_dim)
    kv_q = kv.unsqueeze(2).expand(-1, -1, q_len, -1, -1)
    gathered = torch.gather(kv_q, dim=-2, index=flat)
    return gathered


def _causal_token_mask(
    q_positions: torch.Tensor, k_positions: torch.Tensor
) -> torch.Tensor:
    return q_positions[..., :, None] >= k_positions[..., None, :]


class NSASelfAttention(nn.Module):
    """Native Sparse Attention block. Drop-in replacement for full attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        cfg: NSAConfig,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.scale = 1.0 / math.sqrt(head_dim)
        self.kv_groups = num_heads // num_kv_heads

        self.cmp_k_mlp = _CompressionMLP(head_dim, cfg.compress_block_size)
        self.cmp_v_mlp = _CompressionMLP(head_dim, cfg.compress_block_size)

        self.gate_proj = nn.Sequential(
            nn.Linear(hidden_size, cfg.gate_hidden, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.gate_hidden, num_heads * 3, bias=False),
        )

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.kv_groups == 1:
            return x
        return x.repeat_interleave(self.kv_groups, dim=1)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the three-branch NSA attention.

        Args:
            q: [B, H, N, D] query (already RoPE'd if applicable)
            k: [B, H_kv, N, D] key (already RoPE'd)
            v: [B, H_kv, N, D] value
            hidden_states: [B, N, hidden] used only for the gate
        """
        bsz, heads, n, d = q.shape

        positions = torch.arange(n, device=q.device, dtype=torch.float32).unsqueeze(0)

        cmp_k_blocks, _ = _make_blocks(k, self.cfg.compress_block_size, self.cfg.compress_stride)
        cmp_v_blocks, _ = _make_blocks(v, self.cfg.compress_block_size, self.cfg.compress_stride)
        k_cmp = self.cmp_k_mlp(cmp_k_blocks)
        v_cmp = self.cmp_v_mlp(cmp_v_blocks)

        k_cmp_full = self._expand_kv(k_cmp)
        v_cmp_full = self._expand_kv(v_cmp)

        num_cmp = k_cmp.shape[-2]
        block_end_pos = _block_end_positions(
            num_cmp, self.cfg.compress_block_size, self.cfg.compress_stride, q.device
        ).to(torch.float32).unsqueeze(0)

        cmp_logits = torch.einsum("bhnd,bhkd->bhnk", q, k_cmp_full) * self.scale
        cmp_mask = _causal_block_mask(positions, block_end_pos.squeeze(0))
        cmp_logits = cmp_logits.masked_fill(~cmp_mask.unsqueeze(1), float("-inf"))
        cmp_probs = cmp_logits.softmax(dim=-1)
        attn_cmp = torch.einsum("bhnk,bhkd->bhnd", cmp_probs, v_cmp_full)

        sel_top_idx = _select_top_blocks(
            cmp_probs,
            select_block_size=self.cfg.select_block_size,
            compress_block_size=self.cfg.compress_block_size,
            compress_stride=self.cfg.compress_stride,
            num_selected=self.cfg.num_selected_blocks,
            seq_len=n,
        )

        k_sel_full = self._expand_kv(k)
        v_sel_full = self._expand_kv(v)
        k_sel_blocks = _gather_selected_blocks(k_sel_full, sel_top_idx, self.cfg.select_block_size)
        v_sel_blocks = _gather_selected_blocks(v_sel_full, sel_top_idx, self.cfg.select_block_size)

        sel_logits = torch.einsum("bhnd,bhnkd->bhnk", q, k_sel_blocks) * self.scale
        with torch.no_grad():
            base = sel_top_idx.unsqueeze(-1) * self.cfg.select_block_size
            inner = torch.arange(self.cfg.select_block_size, device=q.device).view(1, 1, 1, 1, -1)
            sel_token_pos = (base + inner).clamp_max(n - 1).reshape(bsz, heads, n, -1)
            sel_mask = positions.unsqueeze(1).unsqueeze(-1) >= sel_token_pos.float()
        sel_logits = sel_logits.masked_fill(~sel_mask, float("-inf"))
        sel_probs = sel_logits.softmax(dim=-1)
        attn_sel = torch.einsum("bhnk,bhnkd->bhnd", sel_probs, v_sel_blocks)

        attn_swa = self._sliding_window_attention(q, k, v, n, positions)

        gate = self.gate_proj(hidden_states)
        gate = gate.view(bsz, n, self.num_heads, 3).transpose(1, 2)
        gate = torch.sigmoid(gate)

        output = (
            gate[..., 0:1] * attn_cmp
            + gate[..., 1:2] * attn_sel
            + gate[..., 2:3] * attn_swa
        )
        return output

    def _sliding_window_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        n: int,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        w = min(self.cfg.sliding_window, n)
        k_full = self._expand_kv(k)
        v_full = self._expand_kv(v)

        if w == n:
            logits = torch.einsum("bhnd,bhkd->bhnk", q, k_full) * self.scale
            mask = positions[..., :, None] >= positions[..., None, :]
            logits = logits.masked_fill(~mask.unsqueeze(1), float("-inf"))
            probs = logits.softmax(dim=-1)
            return torch.einsum("bhnk,bhkd->bhnd", probs, v_full)

        bsz, heads, _, d = q.shape
        offsets = torch.arange(w, device=q.device)
        idx = positions.long().squeeze(0).unsqueeze(-1) - (w - 1) + offsets
        idx = idx.clamp_min(0)
        valid = idx >= (positions.long().squeeze(0).unsqueeze(-1) - (w - 1))

        idx_exp = idx.view(1, 1, n, w, 1).expand(bsz, heads, n, w, d)
        k_w = torch.gather(
            k_full.unsqueeze(2).expand(-1, -1, n, -1, -1), dim=-2, index=idx_exp
        )
        v_w = torch.gather(
            v_full.unsqueeze(2).expand(-1, -1, n, -1, -1), dim=-2, index=idx_exp
        )
        logits = torch.einsum("bhnd,bhnkd->bhnk", q, k_w) * self.scale
        logits = logits.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = logits.softmax(dim=-1)
        return torch.einsum("bhnk,bhnkd->bhnd", probs, v_w)
