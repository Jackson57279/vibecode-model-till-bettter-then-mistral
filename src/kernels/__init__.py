"""Hardware-aligned Triton fast-path kernels for the LTM model. Lazy."""

_LAZY = {
    "has_triton": "src.kernels.nsa_triton",
    "nsa_select_attention": "src.kernels.nsa_triton",
}

__all__ = list(_LAZY.keys())


def __getattr__(name):
    if name in _LAZY:
        import importlib

        mod = importlib.import_module(_LAZY[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'src.kernels' has no attribute {name!r}")
