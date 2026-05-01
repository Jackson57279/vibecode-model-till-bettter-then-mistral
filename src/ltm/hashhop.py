"""HashHop training data generator.

Mirrors Magic.dev's HashHop benchmark (github.com/magicproduct/hash-hop). The
key insight is that hashes are *incompressible*, so the model cannot cheat
by using the surrounding text as a semantic anchor. To answer a multi-hop
HashHop query at 50M tokens the model must store the entire chain in its
internal state - exactly the property we want for code retrieval.

We use HashHop as a co-training signal alongside code:
  - 5-15% of training tokens are HashHop chains
  - the chain length and difficulty grow with each context-extension phase
  - this is what forces the NSA selection branch and the memory retrieval
    head to actually learn to do their jobs

Without HashHop training the model will silently degenerate into a
local-attention model at long context.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


HASH_ALPHABET = string.ascii_uppercase + string.ascii_lowercase + string.digits
HASHHOP_HEADER = "<|hashhop|>"
HASHHOP_QUERY = "<|hashhop_query|>"
HASHHOP_ANSWER = "<|hashhop_answer|>"
HASHHOP_END = "<|hashhop_end|>"


def random_hash(length: int = 16, rng: Optional[random.Random] = None) -> str:
    rng = rng or random
    return "".join(rng.choice(HASH_ALPHABET) for _ in range(length))


@dataclass
class HashHopSample:
    prompt: str
    completion: str
    chain: List[str]
    hops: int
    n_pairs: int


def make_hashhop_sample(
    target_tokens: int,
    hops: int = 3,
    chain_of_thought: bool = True,
    hash_length: int = 16,
    chars_per_token: int = 3,
    seed: Optional[int] = None,
) -> HashHopSample:
    """Generate a single HashHop training sample.

    Args:
        target_tokens: approximate sequence length we want to fill
        hops: how many hops in the answer chain (1 is degenerate; 4-6 is hard)
        chain_of_thought: if True, the answer is the full chain h1 -> h2 -> ...
            If False, the answer is the final hash only (much harder).
        hash_length: characters per hash. Longer = more discriminative.
        chars_per_token: rough conversion from chars to tokens.
    """
    rng = random.Random(seed)

    target_chars = target_tokens * chars_per_token
    pair_chars = hash_length * 2 + 4
    n_pairs = max(hops + 1, target_chars // pair_chars)

    chain = [random_hash(hash_length, rng) for _ in range(hops + 1)]
    pairs: List[Tuple[str, str]] = list(zip(chain[:-1], chain[1:]))

    distractors_needed = n_pairs - len(pairs)
    seen = set(chain)
    while distractors_needed > 0:
        a = random_hash(hash_length, rng)
        b = random_hash(hash_length, rng)
        if a in seen or b in seen:
            continue
        seen.add(a)
        seen.add(b)
        pairs.append((a, b))
        distractors_needed -= 1

    rng.shuffle(pairs)
    body = "\n".join(f"{a} -> {b}" for a, b in pairs)

    if chain_of_thought:
        answer_body = " -> ".join(chain)
    else:
        answer_body = f"{chain[0]} -> {chain[-1]}"

    prompt = (
        f"{HASHHOP_HEADER}\n{body}\n{HASHHOP_QUERY} {chain[0]}\n{HASHHOP_ANSWER}"
    )
    completion = f" {answer_body}\n{HASHHOP_END}"

    return HashHopSample(
        prompt=prompt,
        completion=completion,
        chain=chain,
        hops=hops,
        n_pairs=len(pairs),
    )


def hashhop_token_iterator(
    seq_length: int,
    tokenizer,
    hops_min: int = 2,
    hops_max: int = 6,
    cot_ratio: float = 0.7,
    seed: Optional[int] = None,
):
    """Stream tokenised HashHop samples sized for ``seq_length``.

    Yields dicts with ``input_ids`` and ``labels`` ready to feed into the
    standard packed-dataset training loop. Loss is masked to *only* score
    the answer span - we do not want gradient on the (random, incompressible)
    distractor body.
    """
    rng = random.Random(seed)
    while True:
        hops = rng.randint(hops_min, hops_max)
        cot = rng.random() < cot_ratio
        sample = make_hashhop_sample(
            target_tokens=seq_length,
            hops=hops,
            chain_of_thought=cot,
            seed=rng.randint(0, 2**31 - 1),
        )
        prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
        completion_ids = tokenizer.encode(sample.completion, add_special_tokens=False)
        full = prompt_ids + completion_ids
        if len(full) < seq_length + 1:
            pad = [tokenizer.pad_token_id] * (seq_length + 1 - len(full))
            full = full + pad

        full = full[: seq_length + 1]
        labels = list(full[1:])
        prompt_len = min(len(prompt_ids), seq_length)
        for i in range(prompt_len):
            labels[i] = -100
        yield {"input_ids": full[:-1], "labels": labels}


def hashhop_eval_set(
    seq_lengths: List[int],
    hops_list: List[int],
    samples_per_cell: int = 16,
    chain_of_thought: bool = True,
    seed: int = 1234,
) -> List[Dict]:
    """Build a HashHop evaluation grid (length x hops)."""
    samples = []
    for n in seq_lengths:
        for h in hops_list:
            for i in range(samples_per_cell):
                s = make_hashhop_sample(
                    target_tokens=n,
                    hops=h,
                    chain_of_thought=chain_of_thought,
                    seed=seed + i + n + h * 7919,
                )
                samples.append(
                    {
                        "seq_length": n,
                        "hops": h,
                        "prompt": s.prompt,
                        "completion": s.completion,
                        "chain": s.chain,
                    }
                )
    return samples
