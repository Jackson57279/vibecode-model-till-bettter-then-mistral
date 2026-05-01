"""Triton fast-path kernels for NSA.

NSA's selection branch is the hot loop: for every query token we attend over
``num_selected_blocks * select_block_size`` keys/values that have been
indirected through a per-token block-index table. The pure-PyTorch reference
in ``ltm/nsa_attention.py`` is correct but materialises a [B, H, Q, K, D]
tensor; at long context that intermediate dwarfs all other memory.

This module provides a fused Triton kernel that does the same computation
without ever materialising the full attention matrix. Because the selected
block layout is contiguous within each block, we can issue regular
``tl.load`` lines per block and keep tensor cores fed.

Falls back to the pure-PyTorch path if Triton is missing (e.g. CPU dev).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def has_triton() -> bool:
    return _HAS_TRITON


if _HAS_TRITON:

    @triton.jit
    def _nsa_select_fwd_kernel(
        Q,
        K,
        V,
        IDX,
        OUT,
        L,
        stride_q_b,
        stride_q_h,
        stride_q_n,
        stride_q_d,
        stride_k_b,
        stride_k_h,
        stride_k_n,
        stride_k_d,
        stride_v_b,
        stride_v_h,
        stride_v_n,
        stride_v_d,
        stride_idx_b,
        stride_idx_h,
        stride_idx_n,
        stride_idx_k,
        stride_o_b,
        stride_o_h,
        stride_o_n,
        stride_o_d,
        stride_l_b,
        stride_l_h,
        stride_l_n,
        N: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_SEL: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """One Triton program per (batch, head, query) -> attention output.

        Each program loops the ``NUM_SEL`` selected blocks and accumulates a
        block-online softmax with running max/sum to avoid intermediates.
        """
        bid = tl.program_id(0)
        hid = tl.program_id(1)
        qid = tl.program_id(2)

        q_ptr = Q + bid * stride_q_b + hid * stride_q_h + qid * stride_q_n
        offs_d = tl.arange(0, D)
        q = tl.load(q_ptr + offs_d * stride_q_d).to(tl.float32)

        idx_base = (
            IDX
            + bid * stride_idx_b
            + hid * stride_idx_h
            + qid * stride_idx_n
        )

        out_ptr = OUT + bid * stride_o_b + hid * stride_o_h + qid * stride_o_n
        l_ptr = L + bid * stride_l_b + hid * stride_l_h + qid * stride_l_n

        m_i = tl.full((1,), -float("inf"), tl.float32)
        l_i = tl.zeros((1,), tl.float32)
        acc = tl.zeros((D,), tl.float32)

        for i in range(NUM_SEL):
            block_idx = tl.load(idx_base + i * stride_idx_k).to(tl.int32)
            for j in range(BLOCK_SIZE):
                token_id = block_idx * BLOCK_SIZE + j
                k_ptr = (
                    K
                    + bid * stride_k_b
                    + hid * stride_k_h
                    + token_id * stride_k_n
                )
                v_ptr = (
                    V
                    + bid * stride_v_b
                    + hid * stride_v_h
                    + token_id * stride_v_n
                )
                k = tl.load(k_ptr + offs_d * stride_k_d).to(tl.float32)
                v = tl.load(v_ptr + offs_d * stride_v_d).to(tl.float32)
                logit = tl.sum(q * k) * SCALE

                causal = token_id <= qid
                logit = tl.where(causal, logit, -float("inf"))

                m_new = tl.maximum(m_i, logit)
                p = tl.exp(logit - m_new)
                rescale = tl.exp(m_i - m_new)
                acc = acc * rescale + p * v
                l_i = l_i * rescale + p
                m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(out_ptr + offs_d * stride_o_d, out.to(tl.float32))
        tl.store(l_ptr, l_i + tl.log(l_i + 1e-12) + m_i)

    def nsa_select_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_size: int,
        scale: float,
    ) -> torch.Tensor:
        """Fused selection-branch attention via the Triton kernel.

        Args:
            q: [B, H, N, D]
            k: [B, H, N, D] (already RoPE'd)
            v: [B, H, N, D]
            block_indices: [B, H, N, num_sel] - selection-block ids per query
            block_size: tokens per selection block
            scale: ``1/sqrt(D)``
        """
        bsz, heads, n, d = q.shape
        num_sel = block_indices.shape[-1]

        out = torch.empty_like(q, dtype=torch.float32)
        l = torch.zeros((bsz, heads, n), device=q.device, dtype=torch.float32)

        grid = (bsz, heads, n)
        _nsa_select_fwd_kernel[grid](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            block_indices.contiguous().to(torch.int32),
            out,
            l,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *block_indices.stride(),
            *out.stride(),
            *l.stride(),
            N=n,
            H=heads,
            D=d,
            BLOCK_SIZE=block_size,
            NUM_SEL=num_sel,
            SCALE=scale,
        )
        return out.to(q.dtype)

else:

    def nsa_select_attention(*args, **kwargs):
        raise RuntimeError(
            "Triton is not installed. Install triton or use the pure PyTorch "
            "selection branch in src.ltm.nsa_attention."
        )
