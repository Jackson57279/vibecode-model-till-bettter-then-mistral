"""Async prefetching dataloader.

Uses a ring of background threads to keep a fixed number of batches in
flight on pinned host memory, with an optional CUDA stream that begins
async H2D copies the moment a batch becomes available. When the GPU asks
for the next batch it just synchronises the copy stream and goes - no
disk, no tokenization, no Python on the hot path.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Iterable, Iterator, Optional

import numpy as np
import torch

from .cache import TokenCacheReader

logger = logging.getLogger(__name__)


class PrefetchLoader:
    """Wrap a packed-sequence iterator and preload N batches on pinned memory.

    The producer thread pulls token blocks from the cache, converts them to
    pinned ``torch.LongTensor``s, and pushes them onto an internal queue.
    The optional CUDA copy stream asynchronously moves the next batch to GPU
    while the model is still computing on the previous one.
    """

    def __init__(
        self,
        reader: TokenCacheReader,
        device: Optional[torch.device] = None,
        prefetch: int = 8,
        pin_memory: bool = True,
        start_offset: int = 0,
    ) -> None:
        self.reader = reader
        self.device = device
        self.pin_memory = pin_memory and torch.cuda.is_available() and device and device.type == "cuda"
        self.start_offset = start_offset

        self._q: "queue.Queue" = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._copy_stream = (
            torch.cuda.Stream(device=device) if self.pin_memory else None
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for block in self.reader.stream_packed(start_offset=self.start_offset):
                if self._stop.is_set():
                    return
                input_ids = torch.from_numpy(block[:-1].astype(np.int64))
                labels = torch.from_numpy(block[1:].astype(np.int64))
                if self.pin_memory:
                    input_ids = input_ids.pin_memory()
                    labels = labels.pin_memory()
                self._q.put((input_ids, labels))
        except Exception as e:
            logger.error(f"prefetch thread crashed: {e}")
            self._q.put(None)

    def __iter__(self) -> Iterator:
        return self

    def __next__(self):
        item = self._q.get()
        if item is None:
            raise StopIteration
        input_ids, labels = item
        if self.device is not None and self._copy_stream is not None:
            with torch.cuda.stream(self._copy_stream):
                input_ids = input_ids.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        elif self.device is not None:
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
        return {"input_ids": input_ids.unsqueeze(0), "labels": labels.unsqueeze(0)}

    def close(self) -> None:
        self._stop.set()
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except queue.Empty:
            pass
