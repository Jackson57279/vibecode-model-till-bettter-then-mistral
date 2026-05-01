"""Memory-mapped tokenized data cache.

We tokenize the streaming code dataset once, write packed token blocks to
flat ``.bin`` files on local NVMe (one file per shard), and then mmap them at
read time. Reads are zero-copy and the OS page cache absorbs the data so the
GPU never waits on disk after warm-up.

Layout::

    cache_dir/
        index.json
        shard-000000.bin   (raw int32 token ids)
        shard-000001.bin
        ...

Each shard file is a contiguous run of int32 tokens; the index maps
shard-id -> num_tokens. The reader treats the whole cache as a single
infinite token stream and yields fixed-length packed sequences from it.
"""
from __future__ import annotations

import json
import logging
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CacheIndex:
    shards: List[str] = field(default_factory=list)
    shard_tokens: List[int] = field(default_factory=list)
    seq_length: int = 0
    dtype: str = "int32"

    @property
    def total_tokens(self) -> int:
        return sum(self.shard_tokens)

    def to_json(self) -> str:
        return json.dumps(
            {
                "shards": self.shards,
                "shard_tokens": self.shard_tokens,
                "seq_length": self.seq_length,
                "dtype": self.dtype,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, raw: str) -> "CacheIndex":
        data = json.loads(raw)
        return cls(**data)


class TokenCacheWriter:
    """Append-only writer that packs token streams into shard files."""

    def __init__(
        self,
        cache_dir: str,
        shard_size_tokens: int = 64_000_000,
        dtype: str = "int32",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size_tokens
        self.dtype = dtype
        self.np_dtype = np.int32 if dtype == "int32" else np.int64

        self.index = CacheIndex(dtype=dtype)
        self._buffer: List[int] = []
        self._buf_count = 0
        self._shard_idx = 0
        self._cur_file = None

        self._open_index_if_exists()
        self._open_new_shard()

    def _open_index_if_exists(self) -> None:
        idx_path = self.cache_dir / "index.json"
        if idx_path.exists():
            self.index = CacheIndex.from_json(idx_path.read_text())
            self._shard_idx = len(self.index.shards)

    def _open_new_shard(self) -> None:
        if self._cur_file is not None:
            self._cur_file.close()
        shard_name = f"shard-{self._shard_idx:06d}.bin"
        path = self.cache_dir / shard_name
        self._cur_file = open(path, "ab")
        self._cur_path = path
        self._cur_count = 0
        if shard_name not in self.index.shards:
            self.index.shards.append(shard_name)
            self.index.shard_tokens.append(0)

    def add_tokens(self, tokens) -> None:
        if not tokens:
            return
        arr = np.asarray(tokens, dtype=self.np_dtype)
        self._cur_file.write(arr.tobytes())
        self._cur_count += arr.size
        self.index.shard_tokens[self._shard_idx] += arr.size

        if self._cur_count >= self.shard_size:
            self._cur_file.flush()
            os.fsync(self._cur_file.fileno())
            self._cur_file.close()
            self._cur_file = None
            self._shard_idx += 1
            self._open_new_shard()

    def close(self) -> None:
        if self._cur_file is not None:
            self._cur_file.flush()
            os.fsync(self._cur_file.fileno())
            self._cur_file.close()
            self._cur_file = None
        idx_path = self.cache_dir / "index.json"
        idx_path.write_text(self.index.to_json())


class TokenCacheReader:
    """mmap-backed reader that yields packed sequences."""

    def __init__(
        self,
        cache_dir: str,
        seq_length: int,
        loop: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        idx_path = self.cache_dir / "index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"No index.json at {self.cache_dir}")

        self.index = CacheIndex.from_json(idx_path.read_text())
        self.seq_length = seq_length
        self.loop = loop
        self.np_dtype = np.int32 if self.index.dtype == "int32" else np.int64
        self._dtype_size = np.dtype(self.np_dtype).itemsize

    def _iter_shard_array(self, shard_name: str) -> np.ndarray:
        path = self.cache_dir / shard_name
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        n_tokens = mm.size() // self._dtype_size
        return np.frombuffer(mm, dtype=self.np_dtype, count=n_tokens)

    def stream_tokens(self) -> Iterator[np.ndarray]:
        while True:
            for shard in self.index.shards:
                yield self._iter_shard_array(shard)
            if not self.loop:
                return

    def stream_packed(
        self, start_offset: int = 0
    ) -> Iterator[np.ndarray]:
        """Yield packed sequences of length ``seq_length + 1`` (for shifted labels)."""
        block = self.seq_length + 1
        carry = np.empty(0, dtype=self.np_dtype)
        skipped = 0

        for arr in self.stream_tokens():
            if carry.size:
                arr = np.concatenate([carry, arr])

            offset = 0
            while offset + block <= arr.size:
                if skipped < start_offset:
                    skipped += 1
                else:
                    yield arr[offset : offset + block].copy()
                offset += self.seq_length

            carry = arr[offset:].copy()
