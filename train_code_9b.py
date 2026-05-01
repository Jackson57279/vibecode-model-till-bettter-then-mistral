#!/usr/bin/env python3
"""
Train a ~9B parameter LTM (Long-Term Memory) code model from scratch.

Targets a 50M-token context window via a hybrid sparse + retrieval
architecture inspired by Magic.dev's LTM-2-mini, DeepSeek's NSA (Native
Sparse Attention, ICLR 2025), and DeepSeek V2's Multi-head Latent Attention.

Architecture (see src/ltm/):
    - 36 transformer layers
    - 8 dense softmax anchor layers (first 4 + last 4)
    - 28 NSA layers (compress + select + sliding-window branches)
    - 4 layers additionally have a Magic-style chunk-retrieval memory head
    - All layers use MLA-compressed KV cache (~8x smaller than MHA)
    - YaRN RoPE for extreme position scaling

Training phases (progressive context extension):
    Phase 1:    8K dense        - base pretraining
    Phase 2:   64K NSA + window - first sparse attention phase
    Phase 3:  512K NSA + memory - chunk retrieval comes online
    Phase 4:    4M ring + memory- sequence parallelism kicks in
    Phase 5:   16M ring + memory- approaching production scale
    Phase 6:   50M ring + memory- production target (Magic-class)

HashHop co-training (5-15% of tokens) is mixed into every phase from #2
onwards to force the NSA selection branch and memory retrieval head to
actually emerge - without it the model degenerates into a local-attention
model at long context.

Single A100 (40-80GB) with DeepSpeed ZeRO-3 + CPU offload covers phases 1-3.
Phases 4+ require multi-GPU sequence parallelism via ring attention.
"""

import argparse
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import (
    Dataset,
    Features,
    Value,
    concatenate_datasets,
    interleave_datasets,
    load_dataset,
)
from dotenv import load_dotenv
from lion_pytorch import Lion
from torch.utils.data import DataLoader, IterableDataset
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    get_cosine_schedule_with_warmup,
)

import deepspeed
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.ltm import (
    LTMConfig,
    LTMForCausalLM,
    code_9b_default,
    estimate_attention_flops_per_token,
    hashhop_token_iterator,
    make_hashhop_sample,
)
from src.ring_attention import (
    get_sequence_parallel_world_size,
    shard_sequence,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# =============================================================================
# PROGRESSIVE CONTEXT CONFIGURATION
# =============================================================================

@dataclass
class TrainingPhase:
    """Configuration for a single training phase with specific context length."""
    name: str
    seq_length: int
    max_steps: int
    learning_rate: float
    batch_size: int = 1
    grad_accum: int = 64
    deepspeed_stage: int = 2
    offload_optimizer: bool = False
    offload_param: bool = False
    rope_scale: float = 1.0
    yarn_factor: Optional[float] = None
    warmup_steps: int = 1000
    eval_interval: int = 1000
    save_interval: int = 500
    description: str = ""

    enable_nsa: bool = True
    enable_memory: bool = False
    use_ring_attention: bool = False
    ring_size: int = 1
    hashhop_ratio: float = 0.0
    hashhop_min_hops: int = 2
    hashhop_max_hops: int = 4


DEFAULT_PHASES = [
    TrainingPhase(
        name="phase1_base_8k",
        seq_length=8192,
        max_steps=120_000,
        learning_rate=3e-4,
        batch_size=1,
        grad_accum=64,
        deepspeed_stage=2,
        offload_optimizer=True,
        rope_scale=1.0,
        enable_nsa=False,
        enable_memory=False,
        hashhop_ratio=0.0,
        warmup_steps=2000,
        description="Base pre-training at 8K with dense attention"
    ),
    TrainingPhase(
        name="phase2_nsa_64k",
        seq_length=65_536,
        max_steps=40_000,
        learning_rate=1e-4,
        batch_size=1,
        grad_accum=32,
        deepspeed_stage=3,
        offload_optimizer=True,
        rope_scale=8.0,
        yarn_factor=8.0,
        enable_nsa=True,
        enable_memory=False,
        hashhop_ratio=0.10,
        hashhop_min_hops=2,
        hashhop_max_hops=4,
        warmup_steps=1000,
        description="Activate NSA, extend to 64K with YaRN + HashHop co-training"
    ),
    TrainingPhase(
        name="phase3_memory_512k",
        seq_length=524_288,
        max_steps=24_000,
        learning_rate=5e-5,
        batch_size=1,
        grad_accum=8,
        deepspeed_stage=3,
        offload_optimizer=True,
        offload_param=True,
        rope_scale=64.0,
        yarn_factor=64.0,
        enable_nsa=True,
        enable_memory=True,
        hashhop_ratio=0.12,
        hashhop_min_hops=3,
        hashhop_max_hops=5,
        warmup_steps=600,
        description="Activate chunk-retrieval memory, extend to 512K"
    ),
    TrainingPhase(
        name="phase4_ring_4M",
        seq_length=4_194_304,
        max_steps=16_000,
        learning_rate=2e-5,
        batch_size=1,
        grad_accum=4,
        deepspeed_stage=3,
        offload_optimizer=True,
        offload_param=True,
        rope_scale=512.0,
        yarn_factor=512.0,
        enable_nsa=True,
        enable_memory=True,
        use_ring_attention=True,
        ring_size=8,
        hashhop_ratio=0.15,
        hashhop_min_hops=3,
        hashhop_max_hops=6,
        warmup_steps=400,
        description="Ring attention engaged, extend to 4M tokens"
    ),
    TrainingPhase(
        name="phase5_ring_16M",
        seq_length=16_777_216,
        max_steps=10_000,
        learning_rate=1e-5,
        batch_size=1,
        grad_accum=2,
        deepspeed_stage=3,
        offload_optimizer=True,
        offload_param=True,
        rope_scale=2048.0,
        yarn_factor=2048.0,
        enable_nsa=True,
        enable_memory=True,
        use_ring_attention=True,
        ring_size=32,
        hashhop_ratio=0.15,
        hashhop_min_hops=4,
        hashhop_max_hops=8,
        warmup_steps=300,
        description="16M context with deeper ring (32-way)"
    ),
    TrainingPhase(
        name="phase6_ring_50M",
        seq_length=50_000_000,
        max_steps=6_000,
        learning_rate=5e-6,
        batch_size=1,
        grad_accum=1,
        deepspeed_stage=3,
        offload_optimizer=True,
        offload_param=True,
        rope_scale=6103.5,
        yarn_factor=6103.5,
        enable_nsa=True,
        enable_memory=True,
        use_ring_attention=True,
        ring_size=64,
        hashhop_ratio=0.15,
        hashhop_min_hops=4,
        hashhop_max_hops=10,
        warmup_steps=200,
        description="Production target: 50M token context (Magic-class)"
    ),
]


@dataclass
class TrainConfig:
    """Training configuration."""
    # Model architecture
    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    base_max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    use_cache: bool = False
    tie_word_embeddings: bool = False
    
    # Progressive training
    phases: List[TrainingPhase] = field(default_factory=lambda: DEFAULT_PHASES)
    current_phase_idx: int = 0
    
    # Training
    output_dir: str = "./code-9b-model"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    max_steps_per_session: int = 10000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    
    # Optimizer
    optimizer: str = "lion"
    
    # Data
    dataset_mix: Dict[str, float] = field(default_factory=lambda: {
        "the_stack_v2": 0.70,
        "starcoder": 0.15,
        "fineweb_edu": 0.10,
        "openr1_math": 0.05,
    })
    fim_ratio: float = 0.50
    streaming: bool = True
    num_workers: int = 4
    
    # Logging & Checkpointing
    logging_steps: int = 10
    eval_steps: int = 1000
    save_steps: int = 500
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    
    # GGUF Export
    gguf_output_dir: str = "./gguf-export"
    
    # System
    seed: int = 42
    local_rank: int = -1
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}
    
    @property
    def current_phase(self) -> TrainingPhase:
        return self.phases[self.current_phase_idx]


# =============================================================================
# UTILITIES
# =============================================================================

def setup_logging(log_dir: str, rank: int = 0):
    if rank != 0:
        return
    os.makedirs(log_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(log_dir, "training.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hf_token() -> Optional[str]:
    env_paths = [".env", "/content/.env", os.path.expanduser("~/.env")]
    for path in env_paths:
        if os.path.exists(path):
            load_dotenv(path)
            logger.info(f"Loaded .env from {path}")
    
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        logger.info("HF token loaded successfully")
    else:
        logger.warning("No HF token found in .env or environment variables")
    return token


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[Tuple[str, int, int]]:
    """Find the most recent checkpoint. Returns (path, step, phase_idx)."""
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoints = []
    for d in os.listdir(checkpoint_dir):
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(checkpoint_dir, d)):
            parts = d.split("-")
            step = int(parts[1])
            phase_idx = int(parts[2]) if len(parts) > 2 else 0
            checkpoints.append((os.path.join(checkpoint_dir, d), step, phase_idx))
    
    if not checkpoints:
        return None
    
    checkpoints.sort(key=lambda x: (x[2], x[1]))
    latest = checkpoints[-1]
    logger.info(f"Found latest checkpoint: phase={latest[2]}, step={latest[1]}")
    return latest


def get_phase_checkpoints(checkpoint_dir: str, phase_idx: int) -> List[Tuple[str, int]]:
    """Get all checkpoints for a specific phase."""
    if not os.path.exists(checkpoint_dir):
        return []
    
    checkpoints = []
    for d in os.listdir(checkpoint_dir):
        if d.startswith(f"checkpoint-") and os.path.isdir(os.path.join(checkpoint_dir, d)):
            parts = d.split("-")
            cp_phase = int(parts[2]) if len(parts) > 2 else 0
            if cp_phase == phase_idx:
                step = int(parts[1])
                checkpoints.append((os.path.join(checkpoint_dir, d), step))
    
    checkpoints.sort(key=lambda x: x[1])
    return checkpoints


def count_parameters(model: torch.nn.Module) -> tuple:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_memory_usage(seq_length: int, hidden_size: int, batch_size: int, 
                          num_layers: int, vocab_size: int) -> Dict[str, float]:
    """Estimate memory usage in GB for training."""
    # Model parameters
    embed_params = vocab_size * hidden_size * 2  # 2 for input + output (untied)
    layer_params = num_layers * (
        hidden_size * hidden_size * 4 +  # Q, K, V, O projections
        hidden_size * hidden_size * 8 +  # FFN up, gate, down (3x expansion)
        hidden_size * 2                   # 2 layer norms
    )
    total_params = embed_params + layer_params
    
    # Memory estimates
    param_memory = total_params * 2 / 1e9  # bf16
    grad_memory = total_params * 2 / 1e9
    optimizer_memory = total_params * 8 / 1e9  # Lion: 4 bytes per param (momentum)
    
    # Activation memory (approximate, with gradient checkpointing)
    # Each layer: seq_len * batch * hidden * 2 (bf16) * 4 (forward+backward intermediates)
    activation_per_layer = seq_length * batch_size * hidden_size * 2 * 4 / 1e9
    total_activation = activation_per_layer * num_layers
    
    return {
        "params": param_memory,
        "gradients": grad_memory,
        "optimizer": optimizer_memory,
        "activations": total_activation,
        "total": param_memory + grad_memory + optimizer_memory + total_activation,
    }


# =============================================================================
# LTM MODEL CONSTRUCTION
# =============================================================================

def build_ltm_config(config: "TrainConfig", phase: TrainingPhase) -> LTMConfig:
    """Build the LTMConfig for a particular training phase."""
    base = code_0_8b_default() if config.model_profile == "0.8b" else code_9b_default()
    base.vocab_size = config.vocab_size
    base.hidden_size = config.hidden_size
    base.intermediate_size = config.intermediate_size
    base.num_hidden_layers = config.num_hidden_layers
    base.num_attention_heads = config.num_attention_heads
    base.num_key_value_heads = config.num_key_value_heads
    base.rope_theta = config.rope_theta
    base.gradient_checkpointing = config.gradient_checkpointing
    base.tie_word_embeddings = config.tie_word_embeddings

    base.base_max_position_embeddings = phase.seq_length
    if phase.yarn_factor is not None:
        base.rope_scaling_factor = float(phase.yarn_factor)
    else:
        base.rope_scaling_factor = float(phase.rope_scale)

    if not phase.enable_memory:
        base.memory_layers = ()

    if not phase.enable_nsa:
        base.dense_layers = tuple(range(config.num_hidden_layers))

    return base


def create_model(
    config: "TrainConfig", tokenizer: AutoTokenizer, phase: TrainingPhase
) -> LTMForCausalLM:
    """Initialise the LTM model from scratch."""
    ltm_cfg = build_ltm_config(config, phase)
    ltm_cfg.vocab_size = max(ltm_cfg.vocab_size, len(tokenizer))

    model = LTMForCausalLM(ltm_cfg).to(
        dtype=torch.bfloat16 if config.bf16 else torch.float16
    )

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    total = model.num_parameters()
    logger.info(f"LTM model created: {total / 1e9:.2f}B parameters")
    logger.info(
        f"  dense layers: {ltm_cfg.dense_layers}  memory layers: {ltm_cfg.memory_layers}"
    )

    flops = estimate_attention_flops_per_token(ltm_cfg, phase.seq_length)
    logger.info(
        f"  attn FLOPs/token at {phase.seq_length} ctx: "
        f"{flops['ltm_flops']:,} ({flops['speedup_vs_full']:.0f}x cheaper than dense)"
    )
    return model


def load_model_for_phase(
    config: "TrainConfig",
    tokenizer: AutoTokenizer,
    phase: TrainingPhase,
    checkpoint_path: Optional[str] = None,
) -> LTMForCausalLM:
    """Load model for the current phase, possibly from a previous phase checkpoint.

    YaRN extension is applied just by rebuilding the LTM config with a larger
    ``base_max_position_embeddings``; the model's RoPE buffers are recomputed
    when the new model is instantiated. State dict from the previous phase is
    then loaded with strict=False so the rebuilt RoPE buffers are happy.
    """
    if checkpoint_path and os.path.exists(checkpoint_path):
        logger.info(f"Loading model from checkpoint: {checkpoint_path}")
        model = create_model(config, tokenizer, phase)
        ckpt_path = os.path.join(checkpoint_path, "pytorch_model.bin")
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            missing, unexpected = model.load_state_dict(state, strict=False)
            logger.info(
                f"Loaded weights: {len(missing)} missing, {len(unexpected)} unexpected"
            )
        return model

    logger.info(f"Initializing model from scratch for phase: {phase.name}")
    return create_model(config, tokenizer, phase)


# =============================================================================
# TOKENIZER
# =============================================================================

def setup_tokenizer(config: TrainConfig, token: Optional[str] = None) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_id,
        token=token,
        trust_remote_code=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    logger.info(f"Tokenizer loaded: vocab_size={len(tokenizer)}")
    return tokenizer


# =============================================================================
# DATASET PREPARATION
# =============================================================================

FIM_PREFIX = "<fim_prefix>"
FIM_MIDDLE = "<fim_middle>"
FIM_SUFFIX = "<fim_suffix>"


def apply_fim_formatting(text: str, fim_ratio: float = 0.5) -> str:
    if random.random() > fim_ratio:
        return text
    
    lines = text.split("\n")
    if len(lines) < 3:
        return text
    
    mid_idx = random.randint(1, len(lines) - 2)
    suffix_start = random.randint(mid_idx + 1, len(lines) - 1)
    
    prefix = "\n".join(lines[:mid_idx])
    middle = "\n".join(lines[mid_idx:suffix_start])
    suffix = "\n".join(lines[suffix_start:])
    
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{middle}"


def load_code_datasets(config: TrainConfig, tokenizer: AutoTokenizer, 
                       token: Optional[str] = None):
    logger.info("Loading datasets...")

    if config.text_dir:
        logger.info(f"Loading local text dataset from {config.text_dir}")
        return LocalTextDataset(config.text_dir)
    
    datasets_list = []
    weights = []
    
    # 1. The Stack v2
    if config.dataset_mix.get("the_stack_v2", 0) > 0:
        logger.info("Loading the-stack-v2...")
        try:
            stack_py = load_dataset(
                "bigcode/the-stack-v2",
                data_dir="data/python",
                split="train",
                streaming=config.streaming,
                token=token,
            )
            stack_ts = load_dataset(
                "bigcode/the-stack-v2",
                data_dir="data/typescript",
                split="train",
                streaming=config.streaming,
                token=token,
            )
            stack_combined = interleave_datasets([stack_py, stack_ts], probabilities=[0.5, 0.5])
            
            def process_stack(example):
                content = example.get("content", "")
                return {"text": apply_fim_formatting(content, config.fim_ratio) if config.fim_ratio > 0 else content}
            
            stack_combined = stack_combined.map(process_stack, remove_columns=stack_combined.column_names)
            datasets_list.append(stack_combined)
            weights.append(config.dataset_mix["the_stack_v2"])
            logger.info("the-stack-v2 loaded")
        except Exception as e:
            logger.warning(f"Failed to load the-stack-v2: {e}")
    
    # 2. StarCoder Data
    if config.dataset_mix.get("starcoder", 0) > 0:
        logger.info("Loading starcoderdata...")
        try:
            starcoder = load_dataset(
                "bigcode/starcoderdata",
                split="train",
                streaming=config.streaming,
                token=token,
            )
            
            def filter_starcoder(example):
                return example.get("lang", "") in ["python", "typescript", "javascript", "tsx"]
            
            starcoder = starcoder.filter(filter_starcoder)
            
            def process_starcoder(example):
                content = example.get("content", "")
                return {"text": apply_fim_formatting(content, config.fim_ratio) if config.fim_ratio > 0 else content}
            
            starcoder = starcoder.map(process_starcoder, remove_columns=starcoder.column_names)
            datasets_list.append(starcoder)
            weights.append(config.dataset_mix["starcoder"])
            logger.info("starcoderdata loaded")
        except Exception as e:
            logger.warning(f"Failed to load starcoderdata: {e}")
    
    # 3. FineWeb-Edu
    if config.dataset_mix.get("fineweb_edu", 0) > 0:
        logger.info("Loading fineweb-edu...")
        try:
            fineweb = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=config.streaming,
                token=token,
            )
            
            def process_fineweb(example):
                return {"text": example.get("text", "")}
            
            fineweb = fineweb.map(process_fineweb, remove_columns=fineweb.column_names)
            datasets_list.append(fineweb)
            weights.append(config.dataset_mix["fineweb_edu"])
            logger.info("fineweb-edu loaded")
        except Exception as e:
            logger.warning(f"Failed to load fineweb-edu: {e}")
    
    # 4. OpenR1 Math
    if config.dataset_mix.get("openr1_math", 0) > 0:
        logger.info("Loading OpenR1-Math...")
        try:
            math_ds = load_dataset(
                "open-r1/OpenR1-Math-220k",
                split="train",
                streaming=config.streaming,
                token=token,
            )
            
            def process_math(example):
                problem = example.get("problem", "")
                solution = example.get("solution", "")
                return {"text": f"Problem: {problem}\n\nSolution: {solution}"}
            
            math_ds = math_ds.map(process_math, remove_columns=math_ds.column_names)
            datasets_list.append(math_ds)
            weights.append(config.dataset_mix["openr1_math"])
            logger.info("OpenR1-Math loaded")
        except Exception as e:
            logger.warning(f"Failed to load OpenR1-Math: {e}")
    
    if not datasets_list:
        raise ValueError("No datasets could be loaded!")
    
    if len(datasets_list) == 1:
        combined = datasets_list[0]
    else:
        combined = interleave_datasets(
            datasets_list,
            probabilities=[w / sum(weights) for w in weights],
            stopping_strategy="all_exhausted",
        )
    
    logger.info("Dataset interleaving complete")
    return combined


class PackedDataset(IterableDataset):
    """Pack token sequences to fixed length, optionally mixing in HashHop samples.

    HashHop is interleaved at ``hashhop_ratio`` to force the NSA selection
    branch and the chunk-retrieval memory head to actually emerge - this is
    the recipe that Magic.dev described in their LTM-2-mini blog post.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        seq_length: int = 4096,
        fim_ratio: float = 0.5,
        hashhop_ratio: float = 0.0,
        hashhop_min_hops: int = 2,
        hashhop_max_hops: int = 5,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.fim_ratio = fim_ratio
        self.hashhop_ratio = hashhop_ratio
        self.hashhop_min_hops = hashhop_min_hops
        self.hashhop_max_hops = hashhop_max_hops
        self.buffer: List[int] = []
        self._rng = random.Random(seed)
        self._hashhop_iter = (
            hashhop_token_iterator(
                seq_length=seq_length,
                tokenizer=tokenizer,
                hops_min=hashhop_min_hops,
                hops_max=hashhop_max_hops,
                seed=seed,
            )
            if hashhop_ratio > 0
            else None
        )

    def _maybe_emit_hashhop(self):
        if self._hashhop_iter is None:
            return None
        if self._rng.random() < self.hashhop_ratio:
            return next(self._hashhop_iter)
        return None

    def __iter__(self):
        for example in self.dataset:
            sample = self._maybe_emit_hashhop()
            if sample is not None:
                yield sample
                continue

            text = example.get("text", "")
            if not text or len(text.strip()) < 20:
                continue

            tokens = self.tokenizer.encode(text, add_special_tokens=True)
            self.buffer.extend(tokens)

            while len(self.buffer) >= self.seq_length + 1:
                input_ids = self.buffer[: self.seq_length + 1]
                self.buffer = self.buffer[self.seq_length :]

                yield {
                    "input_ids": input_ids[:-1],
                    "labels": input_ids[1:],
                }


# =============================================================================
# DEEPSPEED CONFIGURATION
# =============================================================================

def generate_deepspeed_config(config: TrainConfig, phase: TrainingPhase) -> Dict[str, Any]:
    """Generate DeepSpeed config optimized for current phase."""
    ds_config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": config.max_grad_norm,
        "bf16": {"enabled": config.bf16},
        "fp16": {"enabled": config.fp16},
        "zero_allow_untested_optimizer": True,
    }
    
    # Memory-efficient settings for long sequences
    ds_config["activation_checkpointing"] = {
        "partition_activations": True,
        "cpu_checkpointing": phase.seq_length >= 65536,
        "contiguous_memory_optimization": False,
        "number_checkpoints": None,
        "synchronize_checkpoint_boundary": False,
        "profile": False,
    }
    
    if phase.deepspeed_stage == 0:
        ds_config["zero_optimization"] = {"stage": 0}
    elif phase.deepspeed_stage == 1:
        ds_config["zero_optimization"] = {"stage": 1}
    elif phase.deepspeed_stage == 2:
        ds_config["zero_optimization"] = {
            "stage": 2,
            "offload_optimizer": {
                "device": "cpu" if phase.offload_optimizer else "none",
                "pin_memory": True,
            },
            "allgather_partitions": True,
            "allgather_bucket_size": 1e8 if phase.seq_length >= 65536 else 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 1e8 if phase.seq_length >= 65536 else 2e8,
            "contiguous_gradients": True,
        }
    elif phase.deepspeed_stage == 3:
        ds_config["zero_optimization"] = {
            "stage": 3,
            "offload_optimizer": {
                "device": "cpu" if phase.offload_optimizer else "none",
                "pin_memory": True,
            },
            "offload_param": {
                "device": "cpu" if phase.offload_param else "none",
                "pin_memory": True,
            },
            "overlap_comm": True,
            "contiguous_gradients": True,
            "sub_group_size": 5e8 if phase.seq_length >= 65536 else 1e9,
            "reduce_bucket_size": 5e7 if phase.seq_length >= 65536 else 2e8,
            "stage3_prefetch_bucket_size": 5e7 if phase.seq_length >= 65536 else 2e8,
            "stage3_param_persistence_threshold": 1e6 if phase.seq_length >= 65536 else 2e6,
            "stage3_max_live_parameters": 5e8 if phase.seq_length >= 65536 else 1e9,
            "stage3_max_reuse_distance": 5e8 if phase.seq_length >= 65536 else 1e9,
            "stage3_gather_16bit_weights_on_model_save": True,
        }
    
    # Optimizer: only inject when DeepSpeed owns the optimizer. A JSON AdamW here
    # overrides the Lion/AdamW passed to initialize() and can OOM single-GPU ~9B.
    if config.optimizer == "deepspeed_adam":
        ds_config["optimizer"] = {
            "type": "AdamW",
            "params": {
                "lr": phase.learning_rate,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": config.weight_decay,
            }
        }
    
    ds_config["scheduler"] = {
        "type": "WarmupLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": phase.learning_rate,
            "warmup_num_steps": phase.warmup_steps,
        }
    }
    
    return ds_config


# =============================================================================
# TRAINING LOOP
# =============================================================================

def create_optimizer(model: torch.nn.Module, config: TrainConfig, phase: TrainingPhase):
    if config.optimizer == "lion":
        optimizer = Lion(
            model.parameters(),
            lr=phase.learning_rate,
            weight_decay=config.weight_decay,
        )
        logger.info(f"Using Lion optimizer (LR={phase.learning_rate})")
    elif config.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=phase.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=config.weight_decay,
        )
        logger.info(f"Using AdamW optimizer (LR={phase.learning_rate})")
    elif config.optimizer == "deepspeed_adam":
        optimizer = FusedAdam(
            model.parameters(),
            lr=phase.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=config.weight_decay,
        )
        logger.info(f"Using DeepSpeed FusedAdam (LR={phase.learning_rate})")
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")
    
    return optimizer


def train_phase(config: TrainConfig, phase_idx: int, tokenizer: AutoTokenizer,
                resume_from: Optional[str] = None) -> int:
    """Train a single phase. Returns final step number."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    phase = config.phases[phase_idx]
    
    logger.info("=" * 70)
    logger.info(f"PHASE {phase_idx + 1}/{len(config.phases)}: {phase.name}")
    logger.info(f"Description: {phase.description}")
    logger.info(f"Sequence length: {phase.seq_length}")
    logger.info(f"Learning rate: {phase.learning_rate}")
    logger.info(f"Steps: {phase.max_steps}")
    logger.info(f"DeepSpeed Stage: {phase.deepspeed_stage}")
    logger.info("=" * 70)
    
    # Initialize distributed
    deepspeed.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    if local_rank == 0:
        logger.info(f"Training with {world_size} GPU(s)")
    
    # Load or create model
    if resume_from and os.path.exists(resume_from):
        model = load_model_for_phase(config, tokenizer, phase, resume_from)
    elif phase_idx > 0:
        # Load from previous phase final checkpoint
        prev_phase_dir = os.path.join(config.checkpoint_dir, f"phase_{phase_idx - 1}_final")
        if os.path.exists(prev_phase_dir):
            model = load_model_for_phase(config, tokenizer, phase, prev_phase_dir)
        else:
            model = create_model(config, tokenizer, phase)
    else:
        model = create_model(config, tokenizer, phase)
    
    # Create optimizer
    optimizer = create_optimizer(model, config, phase)
    
    # DeepSpeed config
    ds_config = generate_deepspeed_config(config, phase)
    
    if local_rank == 0:
        phase_dir = os.path.join(config.output_dir, f"phase_{phase_idx}")
        os.makedirs(phase_dir, exist_ok=True)
        with open(os.path.join(phase_dir, "deepspeed_config.json"), "w") as f:
            json.dump(ds_config, f, indent=2)
    
    # Initialize DeepSpeed engine
    model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        config=ds_config,
    )
    
    # TensorBoard
    writer = None
    if local_rank == 0:
        phase_log_dir = os.path.join(config.log_dir, f"phase_{phase_idx}")
        os.makedirs(phase_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=phase_log_dir)
    
    token = load_hf_token()
    raw_dataset = load_code_datasets(config, tokenizer, token)
    packed_dataset = PackedDataset(
        raw_dataset,
        tokenizer,
        phase.seq_length,
        config.fim_ratio,
        hashhop_ratio=phase.hashhop_ratio,
        hashhop_min_hops=phase.hashhop_min_hops,
        hashhop_max_hops=phase.hashhop_max_hops,
        seed=config.seed + phase_idx,
    )
    
    # Training state
    start_step = 0
    global_step = 0
    
    # Resume from checkpoint within this phase
    phase_checkpoints = get_phase_checkpoints(config.checkpoint_dir, phase_idx)
    if phase_checkpoints:
        latest_cp = phase_checkpoints[-1]
        logger.info(f"Resuming phase from checkpoint: {latest_cp[0]}")
        _, client_state = model_engine.load_checkpoint(config.checkpoint_dir)
        start_step = client_state.get("step", 0)
        global_step = start_step
    
    # Training loop
    model_engine.train()
    data_iterator = iter(packed_dataset)
    
    end_step = min(start_step + config.max_steps_per_session, phase.max_steps)
    
    for step in range(start_step, end_step):
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(packed_dataset)
            batch = next(data_iterator)
        
        input_ids = torch.tensor(batch["input_ids"], dtype=torch.long).unsqueeze(0).to(model_engine.local_rank)
        labels = torch.tensor(batch["labels"], dtype=torch.long).unsqueeze(0).to(model_engine.local_rank)
        
        outputs = model_engine(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        
        model_engine.backward(loss)
        model_engine.step()
        
        global_step = step + 1
        
        # Logging
        if local_rank == 0 and global_step % config.logging_steps == 0:
            try:
                current_lr = model_engine.get_lr()[0]
            except:
                current_lr = phase.learning_rate
            
            perplexity = math.exp(min(loss.item(), 10))
            
            logger.info(
                f"Phase {phase_idx + 1} | Step {global_step}/{phase.max_steps} | "
                f"Loss: {loss.item():.4f} | PPL: {perplexity:.2f} | LR: {current_lr:.2e}"
            )
            
            if writer:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/perplexity", perplexity, global_step)
                writer.add_scalar("train/lr", current_lr, global_step)
        
        # Save checkpoint
        if global_step % phase.save_interval == 0 and local_rank == 0:
            tag = f"checkpoint-{global_step}-{phase_idx}"
            logger.info(f"Saving checkpoint: {tag}")
            
            client_state = {"step": global_step, "phase": phase_idx}
            model_engine.save_checkpoint(config.checkpoint_dir, tag=tag, client_state=client_state)
            tokenizer.save_pretrained(os.path.join(config.checkpoint_dir, tag))
            logger.info(f"Checkpoint saved: {tag}")
    
    if local_rank == 0:
        phase_final_dir = os.path.join(config.checkpoint_dir, f"phase_{phase_idx}_final")
        logger.info(f"Saving phase final checkpoint: {phase_final_dir}")

        os.makedirs(phase_final_dir, exist_ok=True)
        torch.save(
            model_engine.module.state_dict(),
            os.path.join(phase_final_dir, "pytorch_model.bin"),
        )
        tokenizer.save_pretrained(phase_final_dir)

        ltm_cfg = build_ltm_config(config, phase)
        with open(os.path.join(phase_final_dir, "ltm_config.json"), "w") as f:
            json.dump({k: getattr(ltm_cfg, k) for k in vars(ltm_cfg)}, f, indent=2, default=str)
        with open(os.path.join(phase_final_dir, "phase_config.json"), "w") as f:
            json.dump({
                "phase_idx": phase_idx,
                "phase_name": phase.name,
                "seq_length": phase.seq_length,
                "final_step": global_step,
            }, f, indent=2)

        logger.info(f"Phase {phase_idx + 1} complete!")
    
    if writer:
        writer.close()
    
    return global_step


# =============================================================================
# MAIN TRAINING ORCHESTRATOR
# =============================================================================

def train_all_phases(config: TrainConfig):
    """Run all training phases sequentially."""
    token = load_hf_token()
    tokenizer = setup_tokenizer(config, token)
    
    # Determine starting phase from checkpoint
    latest = get_latest_checkpoint(config.checkpoint_dir)
    if latest:
        start_phase = latest[2]
        logger.info(f"Resuming from phase {start_phase}")
    else:
        start_phase = 0
        logger.info("Starting from phase 0")
    
    for phase_idx in range(start_phase, len(config.phases)):
        config.current_phase_idx = phase_idx
        phase = config.phases[phase_idx]
        
        # Determine resume point
        resume_from = None
        if phase_idx > 0:
            prev_final = os.path.join(config.checkpoint_dir, f"phase_{phase_idx - 1}_final")
            if os.path.exists(prev_final):
                resume_from = prev_final
        
        # Check for existing checkpoints in this phase
        phase_cps = get_phase_checkpoints(config.checkpoint_dir, phase_idx)
        if phase_cps:
            resume_from = phase_cps[-1][0]
        
        try:
            final_step = train_phase(config, phase_idx, tokenizer, resume_from)
            logger.info(f"Phase {phase_idx + 1} completed at step {final_step}")
        except Exception as e:
            logger.error(f"Phase {phase_idx + 1} failed: {e}")
            raise
    
    logger.info("All phases complete!")
    return True


# =============================================================================
# GGUF EXPORT
# =============================================================================

def export_to_gguf(config: TrainConfig):
    """Export final model to GGUF format."""
    final_model_dir = os.path.join(config.checkpoint_dir, f"phase_{len(config.phases) - 1}_final")
    
    if not os.path.exists(final_model_dir):
        logger.error(f"Final model not found: {final_model_dir}")
        return
    
    logger.info("Starting GGUF export...")
    os.makedirs(config.gguf_output_dir, exist_ok=True)
    
    # Clone llama.cpp
    llama_cpp_dir = os.path.join(config.gguf_output_dir, "llama.cpp")
    if not os.path.exists(llama_cpp_dir):
        subprocess.run(
            ["git", "clone", "https://github.com/ggerganov/llama.cpp.git", llama_cpp_dir],
            check=True,
        )
    
    # Install requirements
    req_file = os.path.join(llama_cpp_dir, "requirements", "requirements-convert_hf_to_gguf.txt")
    if os.path.exists(req_file):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req_file], check=True)
    
    # Convert
    convert_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    fp16_out = os.path.join(config.gguf_output_dir, "code-9b-fp16.gguf")
    
    logger.info(f"Converting to FP16: {fp16_out}")
    subprocess.run(
        [sys.executable, convert_script, final_model_dir, "--outfile", fp16_out, "--outtype", "f16"],
        check=True,
    )
    
    # Quantize
    quantize_binary = os.path.join(llama_cpp_dir, "llama-quantize")
    if os.path.exists(quantize_binary):
        for quant in ["Q4_K_M", "Q5_K_M", "Q8_0"]:
            quant_out = os.path.join(config.gguf_output_dir, f"code-9b-{quant.lower()}.gguf")
            logger.info(f"Quantizing to {quant}...")
            try:
                subprocess.run([quantize_binary, fp16_out, quant_out, quant], check=True)
            except:
                logger.warning(f"Quantization {quant} failed")
    
    logger.info(f"Export complete: {config.gguf_output_dir}")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train 9B code LLM with progressive context")
    
    # Model
    parser.add_argument("--model-profile", type=str, default="9b", choices=["0.8b", "9b"])
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=14336)
    parser.add_argument("--num-layers", type=int, default=36)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=None)
    
    # Training
    parser.add_argument("--output-dir", type=str, default="./code-9b-model")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--max-steps-per-session", type=int, default=10000)
    parser.add_argument("--optimizer", type=str, default="lion", choices=["lion", "adamw", "deepspeed_adam"])
    
    # Data
    parser.add_argument("--fim-ratio", type=float, default=0.5)
    parser.add_argument("--text-dir", type=str, default=None)
    parser.add_argument("--tokenizer-id", type=str, default="Qwen/Qwen2.5-0.5B")
    
    # Export
    parser.add_argument("--export-gguf", action="store_true")
    
    # Hub
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", type=str, default=None)
    
    # System
    parser.add_argument("--seed", type=int, default=42)
    
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model_profile == "0.8b":
        default_dims = {
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "num_layers": 24,
            "num_heads": 12,
            "num_kv_heads": 4,
        }
        for key, value in default_dims.items():
            cli_key = key.replace("num_", "num-").replace("_", "-")
            if f"--{cli_key}" not in sys.argv:
                setattr(args, key, value)
    
    config = TrainConfig(
        model_profile=args.model_profile,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        max_steps_per_session=args.max_steps_per_session,
        optimizer=args.optimizer,
        fim_ratio=args.fim_ratio,
        text_dir=args.text_dir,
        tokenizer_id=args.tokenizer_id,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        seed=args.seed,
    )

    if args.context_length is not None:
        config.phases = [build_custom_phase(args.context_length, args.max_steps_per_session)]
    
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Train all phases
    train_all_phases(config)
    
    # Export if requested
    if args.export_gguf:
        export_to_gguf(config)
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
