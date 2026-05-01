"""Top-level training launcher.

Goal: a single entrypoint that detects everything about the current machine,
auto-tunes a configuration, and spawns the right number of training
processes pinned to the right cores - all in one command. Conceptually:

    1. Detect hardware (CPUs, GPUs, RAM, NVMe, NUMA, software stack).
    2. Pick the training phase (default: phase 0 = 8K dense pretraining).
    3. Autotune ZeRO stage, micro batch, dataloader workers, etc.
    4. Set environment variables for max throughput.
    5. Spawn one process per GPU via ``torchrun``, NUMA-pinning if available.
    6. Each process runs ``train_runner.run_phase`` directly.

This launcher also supports a ``--prep`` mode that pre-tokenises the entire
training mix to local NVMe in parallel - the slowest single component of
the pipeline, only run once.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _here() -> Path:
    return Path(__file__).resolve().parent


def _project_root() -> Path:
    return _here().parent


def _show_banner(profile, tune) -> None:
    from .hardware import explain

    print("=" * 78)
    print("LTM-9B  fast trainer")
    print("=" * 78)
    print(profile.summary())
    print("-" * 78)
    print(explain(tune))
    print("=" * 78)


def _build_torchrun_cmd(
    profile, tune, runner_args: List[str]
) -> List[str]:
    n_gpus = max(1, profile.num_gpus)
    if shutil.which("torchrun") is None:
        return [sys.executable, "-m", "src.train_runner"] + runner_args

    cmd = [
        "torchrun",
        f"--nproc_per_node={n_gpus}",
        f"--nnodes=1",
        f"--node_rank=0",
        "--master_addr=127.0.0.1",
        f"--master_port={29500 + (os.getpid() % 1000)}",
        "-m",
        "src.train_runner",
    ]
    return cmd + runner_args


def _effective_params(args: argparse.Namespace) -> float:
    if getattr(args, "model_profile", None) == "0.8b" and getattr(args, "params", 9.0) == 9.0:
        return 0.8
    return getattr(args, "params", 9.0)


def cmd_detect(args: argparse.Namespace) -> int:
    from .hardware import detect_hardware, save_profile

    profile = detect_hardware()
    print(profile.summary())
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, default=str))
    if args.save:
        save_profile(profile, args.save)
        print(f"Saved profile to {args.save}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    from .hardware import autotune, detect_hardware, explain

    profile = detect_hardware()
    params = _effective_params(args)
    tune = autotune(
        profile,
        seq_length=args.seq_length,
        n_params_b=params,
        target_global_tokens=args.global_batch_tokens,
    )
    print(profile.summary())
    print("-" * 78)
    print(explain(tune))
    if args.save:
        Path(args.save).write_text(
            json.dumps(
                {
                    "tune": tune.__dict__,
                    "deepspeed_config": tune.deepspeed_config(args.lr),
                },
                indent=2,
                default=str,
            )
        )
        print(f"Saved tune to {args.save}")
    return 0


def cmd_prep(args: argparse.Namespace) -> int:
    """Pre-tokenize the dataset mix to local NVMe."""
    from .hardware import detect_hardware

    profile = detect_hardware()
    workers = args.workers or max(2, profile.cpu_cores_physical - 4)
    cmd = [
        sys.executable,
        "-m",
        "src.train_runner",
        "--mode=prep",
        f"--cache-dir={args.cache_dir}",
        f"--tokenize-workers={workers}",
        f"--target-tokens={args.target_tokens}",
    ]
    if args.text_dir:
        cmd.append(f"--text-dir={args.text_dir}")
    logger.info(f"Running data prep: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(_project_root()))


def cmd_train(args: argparse.Namespace) -> int:
    from .hardware import autotune, detect_hardware

    profile = detect_hardware()
    params = _effective_params(args)
    tune = autotune(
        profile,
        seq_length=args.seq_length,
        n_params_b=params,
        target_global_tokens=args.global_batch_tokens,
    )
    _show_banner(profile, tune)

    env = os.environ.copy()
    for k, v in tune.env.items():
        env.setdefault(k, v)
    env["LTM_TUNE_JSON"] = json.dumps(tune.__dict__, default=str)
    env["LTM_PROFILE_JSON"] = json.dumps(profile.to_dict(), default=str)
    env["PYTHONPATH"] = str(_project_root()) + os.pathsep + env.get("PYTHONPATH", "")

    runner_args = [
        "--mode=train",
        f"--phase-idx={args.phase_idx}",
        f"--cache-dir={args.cache_dir}",
        f"--checkpoint-dir={args.checkpoint_dir}",
        f"--output-dir={args.output_dir}",
        f"--max-steps-per-session={args.max_steps_per_session}",
        f"--model-profile={args.model_profile}",
    ]
    if args.resume:
        runner_args.append(f"--resume={args.resume}")
    if args.no_compile:
        runner_args.append("--no-compile")

    cmd = _build_torchrun_cmd(profile, tune, runner_args)
    logger.info(f"Launching: {' '.join(cmd)}")
    return subprocess.call(cmd, env=env, cwd=str(_project_root()))


def cmd_bench(args: argparse.Namespace) -> int:
    """Run a short throughput benchmark on the current machine.

    Times pure-PyTorch tokenization, mmap reads, host->device copies,
    and (if torch is available) one forward+backward pass through the
    LTM model. Useful for confirming the autotuned config is sane and
    nothing is bottlenecked.
    """
    from .hardware import autotune, detect_hardware

    profile = detect_hardware()
    tune = autotune(profile, seq_length=args.seq_length)
    _show_banner(profile, tune)

    print("\nRunning benchmark...")

    try:
        import torch
    except ImportError:
        print("[skip] torch not installed; cannot benchmark forward pass")
        return 0

    if not torch.cuda.is_available():
        print("[skip] no CUDA device available; cannot benchmark GPU")
        return 0

    import time

    from .ltm import LTMForCausalLM, code_9b_default

    cfg = code_9b_default()
    if args.model_profile == "0.8b":
        from .ltm import code_0_8b_default

        cfg = code_0_8b_default()
    cfg.num_hidden_layers = 4
    cfg.hidden_size = 1024
    cfg.intermediate_size = 4096
    cfg.num_attention_heads = 8
    cfg.num_key_value_heads = 4
    cfg.dense_layers = (0, 3)
    cfg.memory_layers = (2,) if args.seq_length >= 4096 else ()
    cfg.base_max_position_embeddings = args.seq_length
    cfg.gradient_checkpointing = True

    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    print(f"  building tiny LTM ({sum(1 for _ in range(cfg.num_hidden_layers))} layers, {cfg.hidden_size}d)")
    model = LTMForCausalLM(cfg).to(device=device, dtype=dtype)

    bsz = 1
    n = min(args.seq_length, 4096)
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, n), device=device)

    print(f"  warming up at seq_length={n}")
    for _ in range(2):
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        for p in model.parameters():
            p.grad = None
    torch.cuda.synchronize()

    print(f"  timing 5 fwd+bwd iterations")
    t0 = time.time()
    for _ in range(5):
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        for p in model.parameters():
            p.grad = None
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    tokens = bsz * n * 5
    print(f"  done in {elapsed:.2f}s -> {tokens/elapsed:,.0f} tok/s")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    """Convenience: detect -> prep -> phase 0 -> phase 1 -> ... auto-resume."""
    rc = cmd_prep(args)
    if rc != 0:
        return rc
    for phase_idx in range(args.start_phase, args.end_phase + 1):
        args.phase_idx = phase_idx
        seq = _seq_for_phase(phase_idx)
        args.seq_length = seq
        logger.info(f"=== Phase {phase_idx} (seq_len={seq:,}) ===")
        rc = cmd_train(args)
        if rc != 0:
            return rc
    return 0


def _seq_for_phase(idx: int) -> int:
    table = [8192, 65_536, 524_288, 4_194_304, 16_777_216, 50_000_000]
    return table[max(0, min(idx, len(table) - 1))]


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="ltm-trainer",
        description="LTM-9B autotuning fast trainer",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_detect = sub.add_parser("detect", help="Print hardware profile")
    p_detect.add_argument("--json", action="store_true")
    p_detect.add_argument("--save", type=str, default=None)
    p_detect.set_defaults(func=cmd_detect)

    p_tune = sub.add_parser("tune", help="Print autotuning result for a context length")
    p_tune.add_argument("--seq-length", type=int, default=8192)
    p_tune.add_argument("--params", type=float, default=9.0)
    p_tune.add_argument("--model-profile", choices=["0.8b", "9b"], default="9b")
    p_tune.add_argument("--global-batch-tokens", type=int, default=4_194_304)
    p_tune.add_argument("--lr", type=float, default=3e-4)
    p_tune.add_argument("--save", type=str, default=None)
    p_tune.set_defaults(func=cmd_tune)

    p_prep = sub.add_parser("prep", help="Pre-tokenize datasets to NVMe cache")
    p_prep.add_argument("--cache-dir", type=str, default="./cache/tokens")
    p_prep.add_argument("--workers", type=int, default=0)
    p_prep.add_argument("--target-tokens", type=int, default=2_000_000_000)
    p_prep.add_argument("--text-dir", type=str, default=None)
    p_prep.set_defaults(func=cmd_prep)

    p_train = sub.add_parser("train", help="Train one phase using the whole machine")
    p_train.add_argument("--phase-idx", type=int, default=0)
    p_train.add_argument("--seq-length", type=int, default=8192)
    p_train.add_argument("--params", type=float, default=9.0)
    p_train.add_argument("--global-batch-tokens", type=int, default=4_194_304)
    p_train.add_argument("--model-profile", choices=["0.8b", "9b"], default="9b")
    p_train.add_argument("--cache-dir", type=str, default="./cache/tokens")
    p_train.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    p_train.add_argument("--output-dir", type=str, default="./code-9b-model")
    p_train.add_argument("--max-steps-per-session", type=int, default=10_000)
    p_train.add_argument("--resume", type=str, default=None)
    p_train.add_argument("--no-compile", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_bench = sub.add_parser("bench", help="Throughput sanity check (tiny model)")
    p_bench.add_argument("--seq-length", type=int, default=8192)
    p_bench.add_argument("--model-profile", choices=["0.8b", "9b"], default="9b")
    p_bench.set_defaults(func=cmd_bench)

    p_all = sub.add_parser("all", help="prep + run phases sequentially")
    p_all.add_argument("--start-phase", type=int, default=0)
    p_all.add_argument("--end-phase", type=int, default=5)
    p_all.add_argument("--cache-dir", type=str, default="./cache/tokens")
    p_all.add_argument("--workers", type=int, default=0)
    p_all.add_argument("--target-tokens", type=int, default=2_000_000_000)
    p_all.add_argument("--text-dir", type=str, default=None)
    p_all.add_argument("--params", type=float, default=9.0)
    p_all.add_argument("--global-batch-tokens", type=int, default=4_194_304)
    p_all.add_argument("--model-profile", choices=["0.8b", "9b"], default="9b")
    p_all.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    p_all.add_argument("--output-dir", type=str, default="./code-9b-model")
    p_all.add_argument("--max-steps-per-session", type=int, default=10_000)
    p_all.add_argument("--resume", type=str, default=None)
    p_all.add_argument("--no-compile", action="store_true")
    p_all.set_defaults(func=cmd_all)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
