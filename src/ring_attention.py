"""Ring Attention for sequence parallelism.

Implementation of "Ring Attention with Blockwise Transformers for Near-Infinite
Context" (Liu et al., ICLR 2024). Each rank holds a contiguous slice of the
sequence dimension. During attention, K/V blocks are passed around the ring
of ranks; each rank accumulates partial attention against every K/V block it
sees. Memory per rank is O(N/P * D), so we can train at N=50M with P=64 ranks
holding ~780K tokens each.

This wraps the lower-level dist primitives so the LTM model can be sequence-
parallelised by simply replacing its attention kernel with ``ring_attention``.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_sequence_parallel_world_size(group: Optional[dist.ProcessGroup] = None) -> int:
    if not _is_initialized():
        return 1
    return dist.get_world_size(group=group)


def get_sequence_parallel_rank(group: Optional[dist.ProcessGroup] = None) -> int:
    if not _is_initialized():
        return 0
    return dist.get_rank(group=group)


def _send_recv_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    src: int,
    dst: int,
    group: Optional[dist.ProcessGroup],
) -> Tuple[torch.Tensor, torch.Tensor]:
    k_recv = torch.empty_like(k)
    v_recv = torch.empty_like(v)
    reqs = []
    reqs.append(dist.isend(k, dst=dst, group=group))
    reqs.append(dist.isend(v, dst=dst, group=group))
    reqs.append(dist.irecv(k_recv, src=src, group=group))
    reqs.append(dist.irecv(v_recv, src=src, group=group))
    for r in reqs:
        r.wait()
    return k_recv, v_recv


def _online_softmax_update(
    out: torch.Tensor,
    max_logit: torch.Tensor,
    sum_exp: torch.Tensor,
    new_logits: torch.Tensor,
    new_v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable online softmax accumulation across K/V blocks."""
    block_max = new_logits.amax(dim=-1, keepdim=True)
    new_max = torch.maximum(max_logit, block_max)
    rescale_old = torch.exp(max_logit - new_max)
    rescale_new = torch.exp(new_logits - new_max)

    out = out * rescale_old
    sum_exp = sum_exp * rescale_old.squeeze(-1) + rescale_new.sum(dim=-1)
    out = out + torch.einsum("bhnk,bhkd->bhnd", rescale_new, new_v)
    return out, new_max, sum_exp


def ring_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    group: Optional[dist.ProcessGroup] = None,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Ring-attention over the sequence dimension.

    Each rank passes its own (k, v) shard around the ring exactly ``P``
    times. We accumulate the softmax-weighted output online so we never
    materialise the full attention matrix.

    Args:
        q, k, v: ``[B, H, n_local, D]`` tensors holding the local slice.
        causal: enforce causal masking. Each rank computes whether a
            given remote shard is ``<=`` its own position and zeroes out
            the future.
        softmax_scale: defaults to ``1/sqrt(D)``.
    """
    P = get_sequence_parallel_world_size(group)
    rank = get_sequence_parallel_rank(group)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    if P == 1:
        logits = torch.einsum("bhnd,bhkd->bhnk", q, k) * softmax_scale
        if causal:
            n_local = q.shape[-2]
            mask = torch.tril(torch.ones(n_local, n_local, device=q.device, dtype=torch.bool))
            logits = logits.masked_fill(~mask, float("-inf"))
        probs = logits.softmax(dim=-1)
        return torch.einsum("bhnk,bhkd->bhnd", probs, v)

    n_local = q.shape[-2]
    out = torch.zeros_like(q)
    max_logit = torch.full(
        q.shape[:-1] + (1,), float("-inf"), device=q.device, dtype=q.dtype
    )
    sum_exp = torch.zeros(q.shape[:-1], device=q.device, dtype=q.dtype)

    cur_k = k.clone()
    cur_v = v.clone()
    src_rank = (rank - 1) % P
    dst_rank = (rank + 1) % P

    for step in range(P):
        block_owner = (rank - step) % P
        logits = torch.einsum("bhnd,bhkd->bhnk", q, cur_k) * softmax_scale

        if causal:
            local_pos = (
                torch.arange(n_local, device=q.device) + rank * n_local
            )
            block_pos = (
                torch.arange(cur_k.shape[-2], device=q.device) + block_owner * n_local
            )
            mask = local_pos[:, None] >= block_pos[None, :]
            logits = logits.masked_fill(
                ~mask.unsqueeze(0).unsqueeze(0), float("-inf")
            )

        out, max_logit, sum_exp = _online_softmax_update(
            out, max_logit, sum_exp, logits, cur_v
        )

        if step < P - 1:
            cur_k, cur_v = _send_recv_kv(cur_k, cur_v, src_rank, dst_rank, group)

    out = out / sum_exp.unsqueeze(-1).clamp_min(1e-12)
    return out


def shard_sequence(
    x: torch.Tensor, dim: int = 1, group: Optional[dist.ProcessGroup] = None
) -> torch.Tensor:
    """Slice a tensor along ``dim`` for the local rank."""
    P = get_sequence_parallel_world_size(group)
    if P == 1:
        return x
    rank = get_sequence_parallel_rank(group)
    n = x.shape[dim]
    if n % P != 0:
        pad = P - (n % P)
        pad_shape = list(x.shape)
        pad_shape[dim] = pad
        x = torch.cat([x, x.new_zeros(pad_shape)], dim=dim)
        n = x.shape[dim]
    chunk = n // P
    return x.narrow(dim, rank * chunk, chunk).contiguous()


def gather_sequence(
    x: torch.Tensor, dim: int = 1, group: Optional[dist.ProcessGroup] = None
) -> torch.Tensor:
    """All-gather the sharded sequence back into a full tensor."""
    P = get_sequence_parallel_world_size(group)
    if P == 1:
        return x
    chunks = [torch.empty_like(x) for _ in range(P)]
    dist.all_gather(chunks, x.contiguous(), group=group)
    return torch.cat(chunks, dim=dim)
