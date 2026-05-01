"""Hardware-aware training autotuner.

Given a ``HardwareProfile`` (from ``detect.py``) and a target context length,
emit a fully-resolved training configuration:

  - DeepSpeed ZeRO stage and offload locations
  - per-GPU micro batch size and gradient accumulation
  - dataloader worker count, prefetch factor, pin_memory
  - torch.compile mode (or disable)
  - sequence-parallel (ring) world size
  - environment variables that improve throughput on this hardware
  - NUMA pinning hints

The choices follow a simple rule: fill RAM first, then NVMe, only spill to
recompute (activation checkpointing) when nothing else fits. Empirically
that ordering minimises step time on 1x and multi-GPU nodes alike.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .detect import HardwareProfile

logger = logging.getLogger(__name__)


@dataclass
class TuneResult:
    """Resolved training configuration for the current machine + context."""

    deepspeed_stage: int
    offload_optimizer: str
    offload_param: str
    nvme_path: Optional[str]

    micro_batch_size: int
    gradient_accumulation: int
    global_batch_tokens: int

    activation_checkpointing: bool
    cpu_activation_checkpointing: bool
    bf16: bool
    fp16: bool

    use_flash_attn: bool
    use_triton_nsa: bool
    use_torch_compile: bool
    torch_compile_mode: str

    ring_world_size: int
    use_ring_attention: bool

    dataloader_workers: int
    dataloader_prefetch: int
    pin_memory: bool

    omp_num_threads: int
    mkl_num_threads: int

    numa_pinning: List[Tuple[int, List[int]]]
    env: Dict[str, str] = field(default_factory=dict)

    target_seq_length: int = 0
    n_params_billion: float = 9.0

    notes: List[str] = field(default_factory=list)

    def env_string(self) -> str:
        return " ".join(f"{k}={v}" for k, v in sorted(self.env.items()))

    def deepspeed_config(self, learning_rate: float, max_grad_norm: float = 1.0) -> Dict:
        cfg: Dict[str, Any] = {
            "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": self.micro_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation,
            "gradient_clipping": max_grad_norm,
            "bf16": {"enabled": self.bf16},
            "fp16": {"enabled": self.fp16},
            "zero_allow_untested_optimizer": True,
            "wall_clock_breakdown": False,
        }
        if self.activation_checkpointing:
            cfg["activation_checkpointing"] = {
                "partition_activations": True,
                "cpu_checkpointing": self.cpu_activation_checkpointing,
                "contiguous_memory_optimization": False,
                "synchronize_checkpoint_boundary": False,
                "profile": False,
            }

        opt_offload = {
            "device": self.offload_optimizer,
            "pin_memory": True,
        }
        param_offload = {
            "device": self.offload_param,
            "pin_memory": True,
        }
        if self.offload_optimizer == "nvme" and self.nvme_path:
            opt_offload["nvme_path"] = self.nvme_path
            opt_offload["buffer_count"] = 4
            opt_offload["fast_init"] = True
        if self.offload_param == "nvme" and self.nvme_path:
            param_offload["nvme_path"] = self.nvme_path
            param_offload["buffer_count"] = 5
            param_offload["buffer_size"] = int(1e9)
            param_offload["max_in_cpu"] = int(1e9)

        if self.deepspeed_stage == 1:
            cfg["zero_optimization"] = {"stage": 1}
        elif self.deepspeed_stage == 2:
            cfg["zero_optimization"] = {
                "stage": 2,
                "offload_optimizer": opt_offload,
                "allgather_partitions": True,
                "allgather_bucket_size": 2e8,
                "overlap_comm": True,
                "reduce_scatter": True,
                "reduce_bucket_size": 2e8,
                "contiguous_gradients": True,
            }
        elif self.deepspeed_stage == 3:
            cfg["zero_optimization"] = {
                "stage": 3,
                "offload_optimizer": opt_offload,
                "offload_param": param_offload,
                "overlap_comm": True,
                "contiguous_gradients": True,
                "sub_group_size": int(1e9),
                "reduce_bucket_size": int(1e8),
                "stage3_prefetch_bucket_size": int(1e8),
                "stage3_param_persistence_threshold": int(1e6),
                "stage3_max_live_parameters": int(1e9),
                "stage3_max_reuse_distance": int(1e9),
                "stage3_gather_16bit_weights_on_model_save": True,
            }
            if self.offload_optimizer == "nvme" or self.offload_param == "nvme":
                cfg["aio"] = {
                    "block_size": 1048576,
                    "queue_depth": 32,
                    "thread_count": 4,
                    "single_submit": False,
                    "overlap_events": True,
                }
        else:
            cfg["zero_optimization"] = {"stage": 0}

        cfg["scheduler"] = {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": learning_rate,
                "warmup_num_steps": 500,
                "total_num_steps": 100_000,
            },
        }
        return cfg


def _params_billion_for(hidden: int, layers: int, ffn: int, vocab: int) -> float:
    embed = vocab * hidden * 2
    per_layer = hidden * hidden * 4 + hidden * ffn * 3 + hidden * 2
    total = embed + layers * per_layer
    return total / 1e9


def _model_memory_gb(n_params_b: float, dtype_bytes: int = 2) -> float:
    return n_params_b * 1e9 * dtype_bytes / 1e9


def _activation_memory_gb(
    seq_len: int, hidden: int, layers: int, batch: int, dtype_bytes: int = 2
) -> float:
    per_layer = seq_len * hidden * batch * dtype_bytes * 4 / 1e9
    return per_layer * layers


def _decide_zero_stage(
    profile: HardwareProfile, n_params_b: float, ng: int
) -> Tuple[int, str, str, Optional[str]]:
    """Pick ZeRO stage and offload destinations.

    Heuristic: try the cheapest option that fits the model + Lion optimizer
    state. Lion is ~6 bytes/param (param + grad + momentum, all bf16/fp32 mix).
    """
    bytes_per_param = 6
    state_per_gpu = (n_params_b * 1e9 * bytes_per_param) / 1e9 / max(1, ng)

    gpu_mem = min((g.memory_gb for g in profile.gpus), default=0.0)

    if gpu_mem == 0.0:
        return 3, "cpu", "cpu", None

    if state_per_gpu < gpu_mem * 0.4:
        return 2, "none", "none", None
    if state_per_gpu < gpu_mem * 0.6 and profile.ram_total_gb > n_params_b * 12:
        return 2, "cpu", "none", None

    if state_per_gpu / max(1, ng) < gpu_mem * 0.5 and profile.ram_total_gb > n_params_b * 14:
        return 3, "cpu", "cpu", None

    nvme_path = profile.nvme[0].path if profile.nvme else None
    if nvme_path:
        return 3, "nvme", "nvme", nvme_path
    return 3, "cpu", "cpu", None


def _decide_micro_batch_and_accum(
    seq_len: int,
    hidden: int,
    layers: int,
    target_global_tokens: int,
    gpu_mem_gb: float,
    n_gpus: int,
) -> Tuple[int, int]:
    if seq_len >= 1_048_576:
        micro = 1
    else:
        peak = (
            seq_len * hidden * 2 * 4 * layers / 1e9
            + seq_len * 2 * 16 / 1e9
        )
        micro = max(1, int(gpu_mem_gb * 0.4 / max(0.5, peak)))
        micro = min(micro, 4)

    tokens_per_step = micro * seq_len * max(1, n_gpus)
    grad_accum = max(1, target_global_tokens // max(1, tokens_per_step))
    return micro, grad_accum


def _decide_ring_size(profile: HardwareProfile, seq_len: int) -> Tuple[int, bool]:
    n = profile.num_gpus
    if n <= 1:
        return 1, False
    if seq_len < 1_000_000:
        return 1, False
    target = max(1, seq_len // 1_000_000)
    ring = min(n, target)
    while n % ring != 0 and ring > 1:
        ring -= 1
    return max(1, ring), ring > 1


def _build_numa_pinning(profile: HardwareProfile) -> List[Tuple[int, List[int]]]:
    if profile.numa_nodes <= 1 or not profile.numa_topology:
        return []
    out = []
    for node, cpus in sorted(profile.numa_topology.items()):
        out.append((node, cpus))
    return out


def autotune(
    profile: HardwareProfile,
    seq_length: int,
    n_params_b: float = 9.0,
    hidden_size: int = 4096,
    num_layers: int = 36,
    target_global_tokens: int = 4_194_304,
    enable_torch_compile: bool = True,
) -> TuneResult:
    notes: List[str] = []
    n_gpus = max(1, profile.num_gpus)

    stage, opt_off, par_off, nvme_path = _decide_zero_stage(profile, n_params_b, n_gpus)
    if stage == 3 and (opt_off == "nvme" or par_off == "nvme"):
        notes.append(f"NVMe offload enabled at {nvme_path}")

    gpu_mem = min((g.memory_gb for g in profile.gpus), default=80.0)
    micro, grad_accum = _decide_micro_batch_and_accum(
        seq_len=seq_length,
        hidden=hidden_size,
        layers=num_layers,
        target_global_tokens=target_global_tokens,
        gpu_mem_gb=gpu_mem,
        n_gpus=n_gpus,
    )

    ring_size, use_ring = _decide_ring_size(profile, seq_length)
    if use_ring:
        notes.append(f"Ring attention engaged with {ring_size}-way sharding")

    activation_ckpt = seq_length > 8192
    cpu_act_ckpt = seq_length > 65_536 and profile.ram_total_gb > 64

    has_compute_capability_8 = (
        any(g.compute_capability[0] >= 8 for g in profile.gpus) if profile.gpus else False
    )
    bf16 = has_compute_capability_8 or not profile.has_cuda
    fp16 = not bf16 and profile.has_cuda

    use_flash_attn = profile.has_flash_attn and has_compute_capability_8
    use_triton_nsa = profile.has_triton and has_compute_capability_8

    use_compile = (
        enable_torch_compile
        and profile.has_torch
        and seq_length <= 524_288
    )
    compile_mode = "max-autotune" if seq_length <= 65_536 else "reduce-overhead"

    workers = max(2, min(profile.cpu_cores_physical - 2 * n_gpus, 32))
    workers = max(workers, n_gpus * 2)
    prefetch = 8 if profile.ram_total_gb > 128 else 4
    pin_memory = profile.has_cuda

    omp = max(1, profile.cpu_cores_physical // max(1, n_gpus))
    mkl = omp

    numa = _build_numa_pinning(profile)

    env: Dict[str, str] = {
        "OMP_NUM_THREADS": str(omp),
        "MKL_NUM_THREADS": str(mkl),
        "TOKENIZERS_PARALLELISM": "true",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
        "NCCL_ASYNC_ERROR_HANDLING": "1",
        "NCCL_IB_DISABLE": "0",
    }
    if profile.num_gpus >= 2:
        env["NCCL_P2P_LEVEL"] = "NVL"
    if has_compute_capability_8:
        env["NVIDIA_TF32_OVERRIDE"] = "1"

    if activation_ckpt:
        notes.append("activation checkpointing enabled")
    if cpu_act_ckpt:
        notes.append("CPU activation checkpointing enabled (long context)")
    if not use_compile:
        notes.append("torch.compile disabled (very long context or no torch)")

    return TuneResult(
        deepspeed_stage=stage,
        offload_optimizer=opt_off,
        offload_param=par_off,
        nvme_path=nvme_path,
        micro_batch_size=micro,
        gradient_accumulation=grad_accum,
        global_batch_tokens=micro * seq_length * n_gpus * grad_accum,
        activation_checkpointing=activation_ckpt,
        cpu_activation_checkpointing=cpu_act_ckpt,
        bf16=bf16,
        fp16=fp16,
        use_flash_attn=use_flash_attn,
        use_triton_nsa=use_triton_nsa,
        use_torch_compile=use_compile,
        torch_compile_mode=compile_mode,
        ring_world_size=ring_size,
        use_ring_attention=use_ring,
        dataloader_workers=workers,
        dataloader_prefetch=prefetch,
        pin_memory=pin_memory,
        omp_num_threads=omp,
        mkl_num_threads=mkl,
        numa_pinning=numa,
        env=env,
        target_seq_length=seq_length,
        n_params_billion=n_params_b,
        notes=notes,
    )


def explain(tune: TuneResult) -> str:
    lines = [
        f"Autotune for {tune.target_seq_length:,}-token context, {tune.n_params_billion}B params:",
        f"  ZeRO stage         : {tune.deepspeed_stage}",
        f"  optimizer offload  : {tune.offload_optimizer}",
        f"  param offload      : {tune.offload_param}",
        f"  NVMe path          : {tune.nvme_path}",
        f"  micro batch / accum: {tune.micro_batch_size} x {tune.gradient_accumulation}"
        f" = {tune.global_batch_tokens:,} tokens/step",
        f"  precision          : bf16={tune.bf16} fp16={tune.fp16}",
        f"  flash-attn         : {tune.use_flash_attn}",
        f"  triton NSA kernel  : {tune.use_triton_nsa}",
        f"  torch.compile      : {tune.use_torch_compile} ({tune.torch_compile_mode})",
        f"  ring attention     : {tune.use_ring_attention} ({tune.ring_world_size}-way)",
        f"  dataloader workers : {tune.dataloader_workers} (prefetch={tune.dataloader_prefetch})",
        f"  OMP/MKL threads    : {tune.omp_num_threads}/{tune.mkl_num_threads}",
        f"  NUMA pinning nodes : {[n for n, _ in tune.numa_pinning]}",
    ]
    for note in tune.notes:
        lines.append(f"  note: {note}")
    return "\n".join(lines)
