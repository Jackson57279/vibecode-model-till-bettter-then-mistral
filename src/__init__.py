"""Source root for the LTM-9B ultra-long-context code model.

Subpackages are imported lazily so that the ``detect`` and ``tune`` CLI
subcommands work on a fresh checkout before heavy ML deps are installed.
"""

__all__ = ["data", "hardware", "kernels", "ltm", "ring_attention"]


def __getattr__(name):
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
