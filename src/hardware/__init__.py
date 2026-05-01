"""Hardware autodetect, autotune, and NUMA pinning."""

from .autotune import TuneResult, autotune, explain
from .detect import GpuInfo, HardwareProfile, NvmeInfo, detect_hardware, save_profile
from .numa import (
    has_numactl,
    numactl_prefix,
    pin_current_process,
    pin_to_numa_node_for_rank,
    set_thread_env,
)

__all__ = [
    "HardwareProfile",
    "GpuInfo",
    "NvmeInfo",
    "detect_hardware",
    "save_profile",
    "TuneResult",
    "autotune",
    "explain",
    "has_numactl",
    "numactl_prefix",
    "pin_current_process",
    "pin_to_numa_node_for_rank",
    "set_thread_env",
]
