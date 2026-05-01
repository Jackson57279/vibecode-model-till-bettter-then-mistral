"""Magic-style chunk-retrieval memory head.

This is the mechanism that turns 50M-token contexts from "638 H100s of KV
cache" into "fits on a single GPU". The approach is informed by Magic.dev's
LTM-2-mini hints (a "sequence-dimension algorithm" with ~1000x cheaper
attention) and by the Zoology MQAR finding: when each retrieval key is a
single high-dimensional vector, attention behaves as a near-perfect hash
table.

For each ``chunk_size`` tokens we compute one (or a few) summary vectors via
attention pooling. Each summary gets a discriminative "hash key" through a
learned projection - random-orthogonality of high-dimensional projections
gives near-perfect retrieval at any context length. Queries pick the
top-``top_k_chunks`` most relevant chunks and then attend to those chunks'
constituent tokens at full resolution.

Cost per token: ``O(top_k * chunk_size + N/chunk_size)`` instead of ``O(N)``.
At 50M tokens with ``chunk_size=4096`` and ``top_k=64`` this is ~262K
effective attention tokens, several orders of magnitude cheaper.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MemoryRetrievalConfig


class _ChunkSummariser(nn.Module):
    """Attention-pool each chunk into ``num_summary`` learned-query summaries.

    Mean pooling collapses random vectors towards zero. Attention pooling
    against learned queries preserves discriminative information from the
    chunk - this is what enables Magic's "hash-table-like" retrieval.
    """

    def __init__(self, hidden_size: int, num_summary: int = 1) -> None:
        super().__init__()
        self.num_summary = num_summary
        self.queries = nn.Parameter(torch.randn(num_summary, hidden_size) * 0.02)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scale = 1.0 / math.sqrt(hidden_size)

    def forward(self, chunk_tokens: torch.Tensor) -> torch.Tensor:
        # chunk_tokens: [B, num_chunks, chunk_size, hidden]
        bsz, num_chunks, chunk_size, hidden = chunk_tokens.shape
        x = chunk_tokens.reshape(bsz * num_chunks, chunk_size, hidden)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = self.queries.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
        logits = torch.einsum("bnd,bkd->bnk", q, k) * self.scale
        probs = logits.softmax(dim=-1)
        pooled = torch.einsum("bnk,bkd->bnd", probs, v)
        pooled = self.out_proj(pooled)
        return pooled.view(bsz, num_chunks, self.num_summary, hidden)


class ChunkMemoryRetrieval(nn.Module):
    """Cross-attention to the top-k retrieved chunks.

    Queries are produced from the live hidden states. Keys/values come from
    chunk summaries (for retrieval scoring) and from the original chunk
    tokens (for the actual attention payload).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        cfg: MemoryRetrievalConfig,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = cfg.num_memory_heads
        self.head_dim = head_dim
        self.cfg = cfg
        self.attn_scale = 1.0 / math.sqrt(head_dim)
        self.key_scale = 1.0 / math.sqrt(cfg.chunk_key_dim)

        self.summariser = _ChunkSummariser(hidden_size, cfg.chunk_summary_tokens)

        self.q_key_proj = nn.Linear(hidden_size, cfg.chunk_key_dim, bias=False)
        self.k_key_proj = nn.Linear(hidden_size, cfg.chunk_key_dim, bias=False)

        self.q_proj = nn.Linear(hidden_size, self.num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(self.num_heads * head_dim, hidden_size, bias=False)

        self.gate = nn.Parameter(torch.zeros(1))

    def _make_chunks(self, hidden: torch.Tensor) -> torch.Tensor:
        bsz, n, d = hidden.shape
        cs = self.cfg.chunk_size
        if n % cs != 0:
            pad = cs - (n % cs)
            hidden = F.pad(hidden, (0, 0, 0, pad))
        num_chunks = hidden.shape[1] // cs
        return hidden.view(bsz, num_chunks, cs, d)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, n, d = hidden_states.shape
        chunks = self._make_chunks(hidden_states)
        num_chunks = chunks.shape[1]

        summaries = self.summariser(chunks)
        summaries_flat = summaries.view(bsz, num_chunks * self.cfg.chunk_summary_tokens, d)

        q_keys = self.q_key_proj(hidden_states)
        k_keys = self.k_key_proj(summaries_flat)
        scores = torch.einsum("bnd,bkd->bnk", q_keys, k_keys) * self.key_scale

        if position_ids is None:
            position_ids = torch.arange(n, device=hidden_states.device)
        chunk_idx_per_token = (position_ids // self.cfg.chunk_size).long()
        end_chunk = chunk_idx_per_token.unsqueeze(-1)

        sum_per_chunk = self.cfg.chunk_summary_tokens
        sum_chunk_idx = torch.arange(num_chunks, device=hidden_states.device).repeat_interleave(sum_per_chunk)
        causal_mask = sum_chunk_idx.unsqueeze(0) <= end_chunk
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        k = min(self.cfg.top_k_chunks, num_chunks)
        top_scores, top_idx = scores.topk(k * sum_per_chunk, dim=-1, sorted=False)
        top_chunk_idx = (top_idx // sum_per_chunk).clamp_max(num_chunks - 1)

        if self.cfg.expand_chunks_for_attn:
            payload = self._gather_chunk_tokens(chunks, top_chunk_idx)
        else:
            payload = self._gather_summaries(summaries, top_chunk_idx)

        q = self.q_proj(hidden_states).view(bsz, n, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)
        k_payload = self.k_proj(payload).view(bsz, n, payload.shape[-2], self.num_heads, self.head_dim)
        k_payload = k_payload.permute(0, 3, 1, 2, 4)
        v_payload = self.v_proj(payload).view(bsz, n, payload.shape[-2], self.num_heads, self.head_dim)
        v_payload = v_payload.permute(0, 3, 1, 2, 4)

        attn_logits = torch.einsum("bhnd,bhnkd->bhnk", q, k_payload) * self.attn_scale
        attn_probs = attn_logits.softmax(dim=-1)
        attn_out = torch.einsum("bhnk,bhnkd->bhnd", attn_probs, v_payload)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n, self.num_heads * self.head_dim)
        out = self.out_proj(attn_out)
        gate = torch.tanh(self.gate)
        return gate * out

    def _gather_chunk_tokens(
        self, chunks: torch.Tensor, top_chunk_idx: torch.Tensor
    ) -> torch.Tensor:
        bsz, num_chunks, chunk_size, d = chunks.shape
        n = top_chunk_idx.shape[1]
        unique_per_query = top_chunk_idx.shape[-1] // self.cfg.chunk_summary_tokens
        unique_idx = top_chunk_idx[..., :unique_per_query]

        idx_exp = unique_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, chunk_size, d)
        chunks_q = chunks.unsqueeze(1).expand(-1, n, -1, -1, -1)
        gathered = torch.gather(chunks_q, dim=2, index=idx_exp)
        return gathered.reshape(bsz, n, unique_per_query * chunk_size, d)

    def _gather_summaries(
        self, summaries: torch.Tensor, top_chunk_idx: torch.Tensor
    ) -> torch.Tensor:
        bsz, num_chunks, sum_per_chunk, d = summaries.shape
        n, k = top_chunk_idx.shape[1], top_chunk_idx.shape[-1]
        idx_exp = top_chunk_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        flat = summaries.view(bsz, num_chunks * sum_per_chunk, d)
        flat_q = flat.unsqueeze(1).expand(-1, n, -1, -1)
        return torch.gather(flat_q, dim=2, index=idx_exp)
