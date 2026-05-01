"""LTM-9B model configuration.

Long-Term Memory architecture inspired by Magic.dev's LTM-2-mini, DeepSeek NSA
(Native Sparse Attention, ICLR 2025), and DeepSeek V2's MLA. Targets context
windows up to 50M tokens with sub-quadratic per-token cost.

The architecture is hybrid:
  - Most layers: NSA (compressed + selected + sliding-window branches)
  - A handful of layers: Magic-style chunk-retrieval memory heads
  - First and last few layers: dense attention as anchors / final reasoners
  - All layers use MLA-compressed KV for ~8x cache reduction
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NSAConfig:
    """Native Sparse Attention hyper-parameters.

    See "Hardware-Aligned and Natively Trainable Sparse Attention"
    (DeepSeek, arXiv:2502.11089). The three branches operate in parallel and
    are combined by a learned per-head, per-token gate.
    """

    compress_block_size: int = 32
    compress_stride: int = 16
    select_block_size: int = 64
    num_selected_blocks: int = 16
    sliding_window: int = 4096
    gate_hidden: int = 64
    use_block_sparse_kernel: bool = True


@dataclass
class MemoryRetrievalConfig:
    """Magic-style chunk retrieval head.

    Each ``chunk_size`` tokens are summarised into a single attention-pooled
    vector. Queries retrieve the top-``top_k_chunks`` chunks via a small
    learned hash projection, then attend to those chunks expanded back to
    their constituent tokens. This is the mechanism that makes 50M+ contexts
    affordable: cost is O(N * top_k * chunk_size) instead of O(N^2).
    """

    chunk_size: int = 4096
    chunk_summary_tokens: int = 1
    chunk_key_dim: int = 256
    top_k_chunks: int = 64
    num_memory_heads: int = 8
    expand_chunks_for_attn: bool = True


@dataclass
class MLAConfig:
    """Multi-head Latent Attention (DeepSeek V2)."""

    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128


@dataclass
class LTMConfig:
    """Top-level config for the LTM-9B model."""

    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    use_cache: bool = False

    base_max_position_embeddings: int = 8192
    rope_theta: float = 500_000.0
    rope_scaling_type: str = "yarn"
    rope_scaling_factor: float = 1.0
    rope_original_max_pos: int = 8192
    rope_yarn_beta_fast: float = 32.0
    rope_yarn_beta_slow: float = 1.0
    rope_yarn_extrapolation_factor: float = 1.0
    rope_yarn_attn_factor: float = 0.1

    dense_layers: tuple = (0, 1, 2, 3, 32, 33, 34, 35)
    memory_layers: tuple = (8, 16, 24, 30)

    nsa: NSAConfig = field(default_factory=NSAConfig)
    memory: MemoryRetrievalConfig = field(default_factory=MemoryRetrievalConfig)
    mla: MLAConfig = field(default_factory=MLAConfig)

    use_mla: bool = True
    gradient_checkpointing: bool = True
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    bos_token_id: int = 128_000
    eos_token_id: int = 128_001
    pad_token_id: int = 128_001

    target_max_context: int = 50_000_000

    @property
    def head_dim(self) -> int:
        if self.use_mla:
            return self.mla.qk_nope_head_dim + self.mla.qk_rope_head_dim
        return self.hidden_size // self.num_attention_heads

    def is_dense_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dense_layers

    def is_memory_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.memory_layers

    def is_nsa_layer(self, layer_idx: int) -> bool:
        return not self.is_dense_layer(layer_idx)

    def with_context_length(self, ctx_len: int) -> "LTMConfig":
        """Return a copy of the config rescaled for a target context length."""
        scale = max(1.0, ctx_len / self.rope_original_max_pos)
        new = LTMConfig(**self.__dict__)
        new.rope_scaling_factor = scale
        new.base_max_position_embeddings = ctx_len
        return new


def code_9b_default() -> LTMConfig:
    """The default ~9B parameter LTM code model."""
    return LTMConfig(
        vocab_size=128_256,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        base_max_position_embeddings=8192,
        rope_original_max_pos=8192,
        rope_theta=500_000.0,
    )


def code_0_8b_default() -> LTMConfig:
    """A smaller ~0.8B-ish LTM config for local POCs."""
    return LTMConfig(
        vocab_size=128_256,
        hidden_size=1536,
        intermediate_size=6144,
        num_hidden_layers=24,
        num_attention_heads=12,
        num_key_value_heads=4,
        dense_layers=(0, 1, 2, 3, 20, 21, 22, 23),
        memory_layers=(6, 12, 18, 22),
        base_max_position_embeddings=8192,
        rope_original_max_pos=8192,
        rope_theta=500_000.0,
    )
