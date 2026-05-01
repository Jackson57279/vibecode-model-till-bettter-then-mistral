"""Multi-process parallel tokenization.

Spawns one worker per physical CPU core (minus a few reserved for the GPU
data path). Each worker pulls raw text from a multiprocessing.Queue, runs
the tokenizer (HF fast tokenizers release the GIL on Rust calls), and pushes
tokenized blocks into an output queue. The main process drains the output
queue and feeds a ``TokenCacheWriter``.

This is the lever that lets us saturate a 64-core box: a single Python
tokenizer on one core caps out around 5-15M tokens/min, with parallel
workers we hit ~700M tokens/min on a Threadripper.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

logger = logging.getLogger(__name__)

_END_OF_STREAM = "__EOS_SENTINEL__"


@dataclass
class TokenizeStats:
    documents: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens_per_sec(self) -> float:
        return self.tokens / max(1e-9, self.seconds)


def _worker(
    worker_id: int,
    in_q: "mp.Queue",
    out_q: "mp.Queue",
    tokenizer_init: Callable,
    add_eos_token_id: Optional[int],
):
    tokenizer = tokenizer_init()
    while True:
        item = in_q.get()
        if item == _END_OF_STREAM:
            out_q.put(_END_OF_STREAM)
            return
        try:
            ids = tokenizer.encode(item, add_special_tokens=True)
            if add_eos_token_id is not None:
                ids.append(add_eos_token_id)
            out_q.put(ids)
        except Exception as e:
            logger.warning(f"worker {worker_id} skipped doc: {e}")


class ParallelTokenizer:
    """Spawn N worker processes that tokenize in parallel."""

    def __init__(
        self,
        tokenizer_init: Callable,
        num_workers: int,
        in_queue_size: int = 4096,
        out_queue_size: int = 4096,
        add_eos_token_id: Optional[int] = None,
    ) -> None:
        self.num_workers = max(1, num_workers)
        ctx = mp.get_context("spawn")
        self.in_q: mp.Queue = ctx.Queue(maxsize=in_queue_size)
        self.out_q: mp.Queue = ctx.Queue(maxsize=out_queue_size)
        self.workers: List[mp.Process] = []
        for i in range(self.num_workers):
            p = ctx.Process(
                target=_worker,
                args=(i, self.in_q, self.out_q, tokenizer_init, add_eos_token_id),
                daemon=True,
            )
            p.start()
            self.workers.append(p)

    def feed(self, text_iter: Iterable[str]) -> None:
        for text in text_iter:
            if not text or len(text) < 8:
                continue
            self.in_q.put(text)
        for _ in range(self.num_workers):
            self.in_q.put(_END_OF_STREAM)

    def drain(self, timeout: float = 5.0) -> Iterable[List[int]]:
        finished = 0
        while finished < self.num_workers:
            try:
                item = self.out_q.get(timeout=timeout)
            except queue.Empty:
                continue
            if item == _END_OF_STREAM:
                finished += 1
                continue
            yield item

    def close(self) -> None:
        for p in self.workers:
            if p.is_alive():
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
