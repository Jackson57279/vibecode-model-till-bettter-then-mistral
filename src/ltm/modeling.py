"""LTM-9B model.

Hybrid architecture combining MLA-compressed KV, NSA sparse attention, dense
softmax anchors at the boundaries, and Magic-style chunk-retrieval memory
heads. See ``config.LTMConfig`` for the routing pattern.

Cost per decoded token at 50M context (rough estimates, 9B model):
    pure dense softmax  : 51 TB KV cache, 9.6T FLOPs        (Llama 3.1 style)
    MLA only            : 0.4 TB KV cache, 9.6T FLOPs
    MLA + NSA           : 0.4 TB KV cache, 28 GFLOPs
    MLA + NSA + memory  : 0.4 TB KV cache, 0.6 GFLOPs       <- this
                                                               implementation

That last line is the regime Magic.dev claimed (~1000x cheaper than Llama
405B's attention). Whether the attainable quality matches Magic's
unpublished model is empirical and depends on the training mix - HashHop
co-training (see ``hashhop.py``) is what actually forces the model to use
its retrieval heads.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LTMConfig
from .mla import MultiHeadLatentAttention, RMSNorm
from .memory_retrieval import ChunkMemoryRetrieval
from .nsa_attention import NSASelfAttention
from .rope import YarnRotaryEmbedding


class _DenseAttention(nn.Module):
    """Standard causal softmax attention used in anchor layers."""

    def __init__(self, head_dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_groups = num_heads // num_kv_heads
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.kv_groups != 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)

        bsz, h, n, d = q.shape
        try:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.scale
            )
        except (AttributeError, RuntimeError):
            logits = torch.einsum("bhnd,bhkd->bhnk", q, k) * self.scale
            mask = torch.tril(
                torch.ones(n, n, device=q.device, dtype=torch.bool)
            )
            logits = logits.masked_fill(~mask, float("-inf"))
            probs = logits.softmax(dim=-1)
            return torch.einsum("bhnk,bhkd->bhnd", probs, v)


class LTMMlp(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LTMBlock(nn.Module):
    """One transformer block. Routes to dense / NSA / memory-augmented
    attention based on layer index."""

    def __init__(self, config: LTMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_dense = config.is_dense_layer(layer_idx)
        self.has_memory = config.is_memory_layer(layer_idx)

        head_dim = (
            config.mla.qk_nope_head_dim + config.mla.qk_rope_head_dim
            if config.use_mla
            else config.hidden_size // config.num_attention_heads
        )
        self.head_dim = head_dim

        self.input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if config.use_mla:
            self.mla = MultiHeadLatentAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                cfg=config.mla,
            )
        else:
            self.mla = None
            self.q_proj = nn.Linear(
                config.hidden_size, config.num_attention_heads * head_dim, bias=False
            )
            self.k_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * head_dim, bias=False
            )
            self.v_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * head_dim, bias=False
            )
            self.o_proj = nn.Linear(
                config.num_attention_heads * head_dim, config.hidden_size, bias=False
            )

        if self.is_dense:
            self.attn = _DenseAttention(
                head_dim=head_dim,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
            )
        else:
            self.attn = NSASelfAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=head_dim,
                cfg=config.nsa,
                layer_idx=layer_idx,
            )

        if self.has_memory:
            self.memory = ChunkMemoryRetrieval(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                head_dim=head_dim,
                cfg=config.memory,
            )
        else:
            self.memory = None

        self.mlp = LTMMlp(config.hidden_size, config.intermediate_size)

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mla is not None:
            return self.mla.project_qkv(hidden_states, cos, sin)
        bsz, n, _ = hidden_states.shape
        h = self.q_proj.out_features // self.head_dim
        hk = self.k_proj.out_features // self.head_dim
        q = self.q_proj(hidden_states).view(bsz, n, h, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, n, hk, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, n, hk, self.head_dim).transpose(1, 2)
        return q, k, v

    def _attention_output(
        self,
        attn_out: torch.Tensor,
    ) -> torch.Tensor:
        if self.mla is not None:
            return self.mla.output_projection(attn_out)
        bsz, h, n, d = attn_out.shape
        attn_out = attn_out.transpose(1, 2).reshape(bsz, n, h * d)
        return self.o_proj(attn_out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.input_norm(hidden_states)

        q, k, v = self._project_qkv(x, cos, sin)

        if self.is_dense:
            attn_out = self.attn(q, k, v)
        else:
            attn_out = self.attn(q, k, v, x, cos=cos, sin=sin)

        attn_proj = self._attention_output(attn_out)

        if self.memory is not None:
            mem_out = self.memory(x, position_ids=position_ids)
            attn_proj = attn_proj + mem_out

        hidden_states = residual + attn_proj
        residual = hidden_states
        x = self.post_attn_norm(hidden_states)
        hidden_states = residual + self.mlp(x)
        return hidden_states


class LTMModel(nn.Module):
    """Backbone: token embeddings + N transformer blocks + final norm."""

    def __init__(self, config: LTMConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [LTMBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        rope_dim = config.mla.qk_rope_head_dim if config.use_mla else config.head_dim
        self.rope = YarnRotaryEmbedding(
            dim=rope_dim,
            max_position_embeddings=config.base_max_position_embeddings,
            base=config.rope_theta,
            scaling_factor=config.rope_scaling_factor,
            original_max_position_embeddings=config.rope_original_max_pos,
            beta_fast=config.rope_yarn_beta_fast,
            beta_slow=config.rope_yarn_beta_slow,
            mscale=config.rope_yarn_extrapolation_factor,
            mscale_all_dim=config.rope_yarn_attn_factor,
        )

        self.gradient_checkpointing = config.gradient_checkpointing
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=std)

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, n = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(n, device=input_ids.device).unsqueeze(0)

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rope(hidden_states, position_ids)

        for block in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    block, hidden_states, cos, sin, position_ids, use_reentrant=False
                )
            else:
                hidden_states = block(hidden_states, cos, sin, position_ids)

        return self.norm(hidden_states)


class LTMForCausalLM(nn.Module):
    """LTM model with a language modeling head."""

    def __init__(self, config: LTMConfig) -> None:
        super().__init__()
        self.config = config
        self.model = LTMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def gradient_checkpointing_enable(self) -> None:
        self.model.gradient_checkpointing_enable()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ):
        hidden = self.model(input_ids, position_ids=position_ids)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        class _Output:
            def __init__(self, loss, logits, hidden):
                self.loss = loss
                self.logits = logits
                self.hidden_states = hidden

        return _Output(loss=loss, logits=logits, hidden=hidden)


def estimate_attention_flops_per_token(config: LTMConfig, ctx_len: int) -> dict:
    """Estimate attention FLOPs per decoded token for the LTM architecture
    vs vanilla full softmax attention. Used purely for logging."""
    H = config.num_attention_heads
    D = config.head_dim
    L = config.num_hidden_layers

    full = L * H * D * ctx_len * 2

    nsa_cmp = max(1, ctx_len // config.nsa.compress_stride)
    nsa_sel = config.nsa.num_selected_blocks * config.nsa.select_block_size
    nsa_swa = min(config.nsa.sliding_window, ctx_len)
    nsa_per_layer = H * D * (nsa_cmp + nsa_sel + nsa_swa) * 2
    n_dense = len(config.dense_layers)
    n_nsa = L - n_dense
    nsa_total = n_dense * H * D * ctx_len * 2 + n_nsa * nsa_per_layer

    n_mem = len(config.memory_layers)
    mem_chunks = max(1, ctx_len // config.memory.chunk_size)
    mem_payload = config.memory.top_k_chunks * config.memory.chunk_size
    mem_per_layer = (
        config.memory.num_memory_heads * D * (mem_chunks + mem_payload) * 2
    )
    mem_total = n_mem * mem_per_layer

    total = nsa_total + mem_total
    return {
        "ctx_len": ctx_len,
        "full_attention_flops": full,
        "ltm_flops": total,
        "speedup_vs_full": full / max(1, total),
    }
