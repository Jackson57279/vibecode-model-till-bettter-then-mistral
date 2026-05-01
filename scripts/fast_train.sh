#!/usr/bin/env bash
# Fast LTM-9B trainer that uses 100% of the machine.
#
# Usage:
#   ./scripts/fast_train.sh detect             # print hardware profile
#   ./scripts/fast_train.sh tune --seq-length=65536
#   ./scripts/fast_train.sh prep               # tokenize datasets to NVMe
#   ./scripts/fast_train.sh prep --text-dir=. --target-tokens=1048576
#   ./scripts/fast_train.sh train --phase-idx=1 --model-profile=0.8b
#   ./scripts/fast_train.sh all --start-phase=0 --end-phase=2
#
# All subcommands forward to src.launcher (Python). This wrapper just sets up
# environment variables that need to be in place *before* the Python process
# starts (linker paths, NCCL flags, malloc tuning).

set -euo pipefail

cd "$(dirname "$0")/.."

# --- malloc / threading -----------------------------------------------------
export MALLOC_ARENA_MAX=4
export MALLOC_TRIM_THRESHOLD_=131072
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

# --- NCCL / distributed -----------------------------------------------------
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# --- CUDA / TF32 -----------------------------------------------------------
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export NVIDIA_TF32_OVERRIDE=1
export TORCH_CUDNN_V8_API_ENABLED=1

# --- HF -------------------------------------------------------------------
export TOKENIZERS_PARALLELISM=true
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- python path ----------------------------------------------------------
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

# Pick the right python: prefer the same one used by the IDE
PYBIN="${PYTHON:-python3}"

if [[ ! -d "src" ]]; then
    echo "fast_train.sh must run from repo root (cwd=$PWD)" >&2
    exit 1
fi

if [[ "$#" -eq 0 ]]; then
    echo "Usage: $0 <detect|tune|prep|train|all> [args...]" >&2
    exit 1
fi

exec "$PYBIN" -m src.launcher "$@"
