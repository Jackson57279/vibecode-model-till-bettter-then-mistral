"""Fast token-stream data pipeline: parallel tokenize, mmap cache, prefetch.

Imported lazily; the modules require numpy / torch and may not be available
on a freshly checked-out repo before deps are installed.
"""

_LAZY = {
    "CacheIndex": "src.data.cache",
    "TokenCacheReader": "src.data.cache",
    "TokenCacheWriter": "src.data.cache",
    "ParallelTokenizer": "src.data.parallel_tokenize",
    "TokenizeStats": "src.data.parallel_tokenize",
    "PrefetchLoader": "src.data.prefetch",
}

__all__ = list(_LAZY.keys())


def __getattr__(name):
    if name in _LAZY:
        import importlib

        mod = importlib.import_module(_LAZY[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'src.data' has no attribute {name!r}")
