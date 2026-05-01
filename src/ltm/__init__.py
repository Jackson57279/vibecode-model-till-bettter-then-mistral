"""LTM (Long-Term Memory) architecture for ultra-long-context language models.

Inspired by Magic.dev's LTM-2-mini, DeepSeek's NSA (Native Sparse Attention),
and DeepSeek V2's Multi-head Latent Attention.

Submodules are imported lazily so importing ``src.hardware`` (e.g. for the
``detect`` CLI subcommand) does not require torch/numpy to be installed.
"""

_LAZY = {
    "LTMConfig": "src.ltm.config",
    "MemoryRetrievalConfig": "src.ltm.config",
    "MLAConfig": "src.ltm.config",
    "NSAConfig": "src.ltm.config",
    "code_9b_default": "src.ltm.config",
    "code_0_8b_default": "src.ltm.config",
    "ChunkMemoryRetrieval": "src.ltm.memory_retrieval",
    "MultiHeadLatentAttention": "src.ltm.mla",
    "RMSNorm": "src.ltm.mla",
    "NSASelfAttention": "src.ltm.nsa_attention",
    "YarnRotaryEmbedding": "src.ltm.rope",
    "apply_rotary_pos_emb": "src.ltm.rope",
    "logn_attention_scale": "src.ltm.rope",
    "LTMBlock": "src.ltm.modeling",
    "LTMModel": "src.ltm.modeling",
    "LTMForCausalLM": "src.ltm.modeling",
    "estimate_attention_flops_per_token": "src.ltm.modeling",
    "make_hashhop_sample": "src.ltm.hashhop",
    "hashhop_token_iterator": "src.ltm.hashhop",
    "hashhop_eval_set": "src.ltm.hashhop",
    "HashHopSample": "src.ltm.hashhop",
}

__all__ = list(_LAZY.keys())


def __getattr__(name):
    if name in _LAZY:
        import importlib

        mod = importlib.import_module(_LAZY[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'src.ltm' has no attribute {name!r}")
