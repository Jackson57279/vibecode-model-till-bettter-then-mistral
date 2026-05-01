"""High-throughput training runner.

Spawned by ``launcher.py``. One process per GPU under torchrun. Pulls the
pre-resolved tune from ``$LTM_TUNE_JSON`` env var, instantiates the LTM
model, builds the data pipeline, and runs the training loop using every
performance lever this stack can pull:

  - bf16 throughout
  - DeepSpeed ZeRO at the autotuned stage (with optional NVMe offload)
  - torch.compile at the autotuned mode
  - Flash-Attention sliding window (when available)
  - Triton fused NSA selection kernel (when available)
  - mmap'd token cache + threaded prefetch + pinned-memory async H2D
  - NUMA-pinned worker process
  - Lion optimizer (less optimizer state than AdamW => fits more model)

Two modes:

  ``--mode=prep``   pre-tokenizes the dataset mix to NVMe (run once)
  ``--mode=train``  train one phase
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import itertools
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

try:
    import torch
    import torch.distributed as dist
except ImportError:
    torch = None
    dist = None

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [rank=%(name)s] %(message)s",
)


def _here() -> Path:
    return Path(__file__).resolve().parent


def _project_root() -> Path:
    return _here().parent


sys.path.insert(0, str(_project_root()))

from src.hardware import (
    HardwareProfile,
    TuneResult,
    detect_hardware,
    pin_to_numa_node_for_rank,
    set_thread_env,
)
def _load_tune() -> TuneResult:
    raw = os.environ.get("LTM_TUNE_JSON")
    if not raw:
        from src.hardware import autotune

        profile = detect_hardware()
        return autotune(profile, seq_length=8192)
    data = json.loads(raw)
    data["env"] = data.get("env", {})
    return TuneResult(**data)


def _load_profile() -> HardwareProfile:
    raw = os.environ.get("LTM_PROFILE_JSON")
    if not raw:
        return detect_hardware()
    return HardwareProfile(**json.loads(raw))


def _setup_dist() -> int:
    if dist is not None and dist.is_available() and not dist.is_initialized():
        try:
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        except Exception as e:
            logger.warning(f"dist init failed: {e}")
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if torch is not None and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    logger.name = str(local_rank)
    return rank, local_rank, world_size


def _phase_settings(phase_idx: int) -> dict:
    table = [
        {"seq": 8192, "lr": 3e-4, "hashhop": 0.0, "memory": False, "nsa": False},
        {"seq": 65_536, "lr": 1e-4, "hashhop": 0.10, "memory": False, "nsa": True},
        {"seq": 524_288, "lr": 5e-5, "hashhop": 0.12, "memory": True, "nsa": True},
        {"seq": 4_194_304, "lr": 2e-5, "hashhop": 0.15, "memory": True, "nsa": True},
        {"seq": 16_777_216, "lr": 1e-5, "hashhop": 0.15, "memory": True, "nsa": True},
        {"seq": 50_000_000, "lr": 5e-6, "hashhop": 0.15, "memory": True, "nsa": True},
    ]
    return table[max(0, min(phase_idx, len(table) - 1))]


def _build_model_config(model_profile: str):
    from src.ltm import code_0_8b_default, code_9b_default

    if model_profile == "0.8b":
        return code_0_8b_default()
    return code_9b_default()


def _build_ltm_for_phase(phase_idx: int, model_profile: str):
    s = _phase_settings(phase_idx)
    cfg = _build_model_config(model_profile)
    cfg.base_max_position_embeddings = s["seq"]
    cfg.rope_scaling_factor = max(1.0, s["seq"] / cfg.rope_original_max_pos)
    if not s["memory"]:
        cfg.memory_layers = ()
    if not s["nsa"]:
        cfg.dense_layers = tuple(range(cfg.num_hidden_layers))
    return cfg


def _iter_local_texts(text_dir: str) -> Iterable[str]:
    root = Path(text_dir)
    suffixes = {
        ".c",
        ".cpp",
        ".css",
        ".go",
        ".h",
        ".hpp",
        ".html",
        ".java",
        ".js",
        ".json",
        ".md",
        ".py",
        ".rb",
        ".rs",
        ".sh",
        ".sql",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }
    skip_dirs = {".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "node_modules"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in suffixes:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as e:
            logger.warning(f"skipping {path}: {e}")
            continue
        if text.strip():
            yield text


def _setup_tokenizer():
    from transformers import AutoTokenizer

    model_id = os.environ.get("LTM_TOKENIZER", "Qwen/Qwen2.5-0.5B")
    tok = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, token=os.environ.get("HF_TOKEN")
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    return tok


def _init_tokenizer_worker():
    return _setup_tokenizer()


def _build_optimizer(model, lr: float, weight_decay: float = 0.1):
    try:
        from lion_pytorch import Lion

        return Lion(model.parameters(), lr=lr, weight_decay=weight_decay)
    except ImportError:
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=weight_decay,
        )


def run_prep(args: argparse.Namespace) -> int:
    """Multi-process tokenize the dataset mix to NVMe."""
    from src.data.parallel_tokenize import ParallelTokenizer
    from src.data import TokenCacheWriter

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _setup_tokenizer()

    if args.text_dir:
        logger.info(f"using local text dataset from {args.text_dir}")
        text_iter = itertools.cycle(_iter_local_texts(args.text_dir))
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset(
                "bigcode/the-stack-v2",
                data_dir="data/python",
                split="train",
                streaming=True,
                token=os.environ.get("HF_TOKEN"),
            )
            text_iter = (ex.get("content", "") for ex in ds)
        except Exception as e:
            logger.warning(f"the-stack-v2 unavailable, using fineweb-edu: {e}")
            from datasets import load_dataset

            ds = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=True,
            )
            text_iter = (ex.get("text", "") for ex in ds)

    pool = ParallelTokenizer(
        tokenizer_init=_init_tokenizer_worker,
        num_workers=args.tokenize_workers,
        add_eos_token_id=tokenizer.eos_token_id,
    )

    writer = TokenCacheWriter(str(cache_dir))
    target = args.target_tokens
    written = 0
    start = time.time()

    import threading

    def feeder():
        pool.feed(text_iter)

    feed_thread = threading.Thread(target=feeder, daemon=True)
    feed_thread.start()

    try:
        for ids in pool.drain():
            writer.add_tokens(ids)
            written += len(ids)
            if written % 5_000_000 < len(ids):
                rate = written / (time.time() - start)
                pct = 100 * written / target
                logger.info(
                    f"tokenized {written:,} / {target:,} ({pct:.1f}%) at {rate:,.0f} tok/s"
                )
            if written >= target:
                break
    finally:
        writer.close()
        pool.close()

    logger.info(f"prep done: {written:,} tokens written to {cache_dir}")
    return 0


def run_train(args: argparse.Namespace) -> int:
    if torch is None:
        logger.error("torch is required for training mode")
        return 1
    from src.data import PrefetchLoader, TokenCacheReader
    from src.ltm import (
        LTMForCausalLM,
        estimate_attention_flops_per_token,
        hashhop_token_iterator,
    )

    rank, local_rank, world_size = _setup_dist()
    tune = _load_tune()
    profile = _load_profile()

    set_thread_env(tune.omp_num_threads, tune.mkl_num_threads)
    if profile.numa_topology:
        node = pin_to_numa_node_for_rank(rank, world_size, profile.numa_topology)
        if node is not None and rank == 0:
            logger.info(f"NUMA-pinned rank 0 to node {node}")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    s = _phase_settings(args.phase_idx)
    seq_length = s["seq"]
    lr = s["lr"]

    if rank == 0:
        logger.info(
            f"Training phase {args.phase_idx}: seq_length={seq_length:,} "
            f"lr={lr} hashhop_ratio={s['hashhop']}"
        )

    ltm_cfg = _build_ltm_for_phase(args.phase_idx, args.model_profile)
    tokenizer = _setup_tokenizer()
    ltm_cfg.vocab_size = max(ltm_cfg.vocab_size, len(tokenizer))

    flops = estimate_attention_flops_per_token(ltm_cfg, seq_length)
    if rank == 0:
        logger.info(
            f"attention FLOPs per token: {flops['ltm_flops']:,} "
            f"({flops['speedup_vs_full']:.0f}x cheaper than dense softmax)"
        )

    model = LTMForCausalLM(ltm_cfg)
    model = model.to(dtype=torch.bfloat16 if tune.bf16 else torch.float16)
    if tune.activation_checkpointing:
        model.gradient_checkpointing_enable()

    if tune.use_torch_compile and not args.no_compile:
        try:
            model = torch.compile(model, mode=tune.torch_compile_mode, fullgraph=False)
            if rank == 0:
                logger.info(f"torch.compile enabled (mode={tune.torch_compile_mode})")
        except Exception as e:
            logger.warning(f"torch.compile failed, continuing eager: {e}")

    optimizer = _build_optimizer(model, lr=lr)

    try:
        import deepspeed
        ds_config = tune.deepspeed_config(learning_rate=lr)
        ds_config["scheduler"]["params"]["total_num_steps"] = args.max_steps_per_session
        engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=ds_config,
        )
        use_deepspeed = True
    except ImportError:
        engine = None
        use_deepspeed = False
        if torch.cuda.is_available():
            model = model.cuda()
        if rank == 0:
            logger.info("DeepSpeed unavailable; running eager single-process")

    cache = Path(args.cache_dir)
    if not (cache / "index.json").exists():
        if rank == 0:
            logger.error(
                f"No tokenized cache at {cache}. "
                f"Run `./scripts/fast_train.sh prep` first."
            )
        return 1

    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")

    reader = TokenCacheReader(str(cache), seq_length=seq_length, loop=True)
    loader = PrefetchLoader(
        reader, device=device, prefetch=tune.dataloader_prefetch, pin_memory=tune.pin_memory
    )

    hh_iter = (
        hashhop_token_iterator(
            seq_length=seq_length,
            tokenizer=tokenizer,
            hops_min=2,
            hops_max=6,
            seed=42 + rank,
        )
        if s["hashhop"] > 0
        else None
    )

    import random

    rng = random.Random(args.phase_idx * 1000 + rank)
    step = 0
    last_log = time.time()
    tokens_seen = 0
    target_steps = args.max_steps_per_session

    while step < target_steps:
        try:
            if hh_iter is not None and rng.random() < s["hashhop"]:
                hh = next(hh_iter)
                input_ids = torch.tensor(hh["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
                labels = torch.tensor(hh["labels"], dtype=torch.long, device=device).unsqueeze(0)
            else:
                batch = next(loader)
                input_ids = batch["input_ids"]
                labels = batch["labels"]
        except StopIteration:
            logger.info("data stream exhausted, stopping")
            break

        if use_deepspeed:
            out = engine(input_ids=input_ids, labels=labels)
            loss = out.loss
            engine.backward(loss)
            engine.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        step += 1
        tokens_seen += input_ids.numel() * world_size

        if rank == 0 and step % 10 == 0:
            now = time.time()
            elapsed = now - last_log
            rate = (input_ids.numel() * world_size * 10) / max(1e-6, elapsed)
            ppl = math.exp(min(loss.item(), 10.0))
            logger.info(
                f"step {step}/{target_steps} | loss={loss.item():.4f} ppl={ppl:.2f} "
                f"| {rate/1e6:.2f}M tok/s | total={tokens_seen:,}"
            )
            last_log = now

        if rank == 0 and step % 500 == 0:
            ck_dir = Path(args.checkpoint_dir) / f"phase{args.phase_idx}_step{step}"
            ck_dir.mkdir(parents=True, exist_ok=True)
            if use_deepspeed:
                engine.save_checkpoint(str(Path(args.checkpoint_dir)), tag=f"phase{args.phase_idx}_step{step}")
            else:
                torch.save(model.state_dict(), ck_dir / "pytorch_model.bin")
            tokenizer.save_pretrained(str(ck_dir))
            logger.info(f"saved checkpoint: {ck_dir}")

    if rank == 0:
        final_dir = Path(args.checkpoint_dir) / f"phase_{args.phase_idx}_final"
        final_dir.mkdir(parents=True, exist_ok=True)
        if use_deepspeed:
            engine.save_checkpoint(
                str(Path(args.checkpoint_dir)), tag=f"phase_{args.phase_idx}_final"
            )
            torch.save(engine.module.state_dict(), final_dir / "pytorch_model.bin")
        else:
            torch.save(model.state_dict(), final_dir / "pytorch_model.bin")
        tokenizer.save_pretrained(str(final_dir))
        with open(final_dir / "ltm_config.json", "w") as f:
            json.dump({k: getattr(ltm_cfg, k) for k in vars(ltm_cfg)}, f, indent=2, default=str)
        logger.info(f"phase {args.phase_idx} complete; saved to {final_dir}")

    loader.close()
    if dist is not None and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prep", "train"], default="train")
    parser.add_argument("--phase-idx", type=int, default=0)
    parser.add_argument("--cache-dir", type=str, default="./cache/tokens")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--output-dir", type=str, default="./code-9b-model")
    parser.add_argument("--max-steps-per-session", type=int, default=10_000)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--tokenize-workers", type=int, default=8)
    parser.add_argument("--target-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--text-dir", type=str, default=None)
    parser.add_argument("--model-profile", choices=["0.8b", "9b"], default="9b")
    args = parser.parse_args()

    if args.mode == "prep":
        return run_prep(args)
    return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
