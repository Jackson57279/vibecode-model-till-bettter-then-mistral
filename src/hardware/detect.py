"""Hardware autodetection.

Probes CPUs, GPUs, system memory, NVMe storage, NUMA topology, and the
Python software stack. The result is a single ``HardwareProfile`` object that
the autotuner consumes to derive an optimal training configuration. The
philosophy is: detect once at startup, tune everything from a single
authoritative description of the machine.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class GpuInfo:
    index: int
    name: str
    memory_gb: float
    compute_capability: Tuple[int, int]
    pcie_bus: str = ""
    nvlink: bool = False


@dataclass
class NvmeInfo:
    path: str
    free_gb: float
    total_gb: float
    write_mb_s: float = 0.0


@dataclass
class HardwareProfile:
    cpu_model: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    cpu_freq_max_mhz: float
    ram_total_gb: float
    ram_available_gb: float
    numa_nodes: int
    numa_topology: Dict[int, List[int]] = field(default_factory=dict)
    gpus: List[GpuInfo] = field(default_factory=list)
    nvme: List[NvmeInfo] = field(default_factory=list)
    has_torch: bool = False
    has_cuda: bool = False
    has_triton: bool = False
    has_flash_attn: bool = False
    has_deepspeed: bool = False
    has_nccl: bool = False
    has_xformers: bool = False
    torch_version: str = ""
    cuda_version: str = ""
    nccl_version: str = ""
    platform: str = ""

    @property
    def num_gpus(self) -> int:
        return len(self.gpus)

    @property
    def total_gpu_memory_gb(self) -> float:
        return sum(g.memory_gb for g in self.gpus)

    @property
    def total_nvme_gb(self) -> float:
        return sum(n.total_gb for n in self.nvme)

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary(self) -> str:
        gpu_str = (
            ", ".join(f"{g.name}({g.memory_gb:.0f}GB)" for g in self.gpus)
            if self.gpus
            else "none"
        )
        nvme_str = (
            ", ".join(f"{n.path}({n.free_gb:.0f}GB free)" for n in self.nvme)
            if self.nvme
            else "none"
        )
        return (
            f"Hardware:\n"
            f"  CPU         : {self.cpu_model} ({self.cpu_cores_physical}P/{self.cpu_cores_logical}L)\n"
            f"  RAM         : {self.ram_total_gb:.1f}GB total, {self.ram_available_gb:.1f}GB free\n"
            f"  NUMA nodes  : {self.numa_nodes}\n"
            f"  GPUs        : {self.num_gpus} - {gpu_str}\n"
            f"  NVMe        : {nvme_str}\n"
            f"  Stack       : torch={self.torch_version} cuda={self.cuda_version} "
            f"flash_attn={self.has_flash_attn} triton={self.has_triton} "
            f"deepspeed={self.has_deepspeed}"
        )


def _detect_cpu() -> Tuple[str, int, int, float]:
    cores_logical = os.cpu_count() or 1
    cores_physical = cores_logical
    freq_max = 0.0
    cpu_model = platform.processor() or "unknown"

    try:
        import psutil

        cpu_freq = psutil.cpu_freq()
        if cpu_freq:
            freq_max = cpu_freq.max
        phys = psutil.cpu_count(logical=False)
        if phys:
            cores_physical = phys
    except ImportError:
        pass

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            txt = cpuinfo.read_text()
            for line in txt.splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
            phys_pairs = set()
            cur_phys = None
            for line in txt.splitlines():
                if line.startswith("physical id"):
                    cur_phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and cur_phys is not None:
                    core = line.split(":", 1)[1].strip()
                    phys_pairs.add((cur_phys, core))
                    cur_phys = None
            if phys_pairs:
                cores_physical = len(phys_pairs)
        except OSError:
            pass

    cores_physical = min(cores_physical, cores_logical)
    return cpu_model, cores_physical, cores_logical, freq_max


def _detect_ram() -> Tuple[float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / 1e9, vm.available / 1e9
    except ImportError:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            total = 0.0
            avail = 0.0
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) / 1e6
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1e6
            return total, avail
        return 0.0, 0.0


def _detect_numa() -> Tuple[int, Dict[int, List[int]]]:
    base = Path("/sys/devices/system/node")
    if not base.exists():
        return 1, {0: list(range(os.cpu_count() or 1))}
    nodes = sorted(int(p.name[4:]) for p in base.glob("node*") if p.name[4:].isdigit())
    topology = {}
    for n in nodes:
        cpulist_file = base / f"node{n}" / "cpulist"
        if cpulist_file.exists():
            cpus = _parse_cpu_list(cpulist_file.read_text().strip())
            topology[n] = cpus
    return max(1, len(nodes)), topology


def _parse_cpu_list(spec: str) -> List[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _detect_gpus() -> List[GpuInfo]:
    gpus: List[GpuInfo] = []
    try:
        import torch

        if not torch.cuda.is_available():
            return gpus
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                GpuInfo(
                    index=i,
                    name=props.name,
                    memory_gb=props.total_memory / 1e9,
                    compute_capability=(props.major, props.minor),
                )
            )
    except ImportError:
        gpus.extend(_detect_gpus_via_nvidia_smi())
    return gpus


def _detect_gpus_via_nvidia_smi() -> List[GpuInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                idx = int(parts[0])
                name = parts[1]
                mem_mb = float(parts[2])
                cc = parts[3]
                major, minor = (int(x) for x in cc.split("."))
                gpus.append(
                    GpuInfo(
                        index=idx,
                        name=name,
                        memory_gb=mem_mb / 1024,
                        compute_capability=(major, minor),
                    )
                )
            except (ValueError, IndexError):
                continue
    return gpus


def _detect_nvme() -> List[NvmeInfo]:
    """Pick fast local mountpoints suitable for ZeRO-Infinity offload."""
    candidates = [
        "/scratch", "/local", "/data", "/nvme", "/mnt/nvme",
        os.path.expanduser("~/ltm-scratch"),
        os.path.expanduser("~/.cache"),
        os.path.expanduser("~"),
        "/tmp",
    ]
    seen = set()
    out: List[NvmeInfo] = []
    for path_str in candidates:
        path = Path(path_str)
        if not path.exists() or not path.is_dir():
            continue
        try:
            stat = shutil.disk_usage(path)
        except OSError:
            continue
        if stat.total < 50 * (1024**3):
            continue
        try:
            real = path.resolve()
        except OSError:
            real = path
        if real in seen:
            continue
        seen.add(real)
        out.append(
            NvmeInfo(
                path=str(path),
                free_gb=stat.free / 1e9,
                total_gb=stat.total / 1e9,
            )
        )
    return out


def _detect_software() -> Dict[str, str]:
    info = {
        "torch_version": "",
        "cuda_version": "",
        "nccl_version": "",
        "has_torch": False,
        "has_cuda": False,
        "has_triton": False,
        "has_flash_attn": False,
        "has_deepspeed": False,
        "has_nccl": False,
        "has_xformers": False,
    }

    try:
        import torch  # type: ignore

        info["has_torch"] = True
        info["torch_version"] = torch.__version__
        info["has_cuda"] = bool(torch.cuda.is_available())
        if info["has_cuda"]:
            info["cuda_version"] = torch.version.cuda or ""
            try:
                info["nccl_version"] = ".".join(str(x) for x in torch.cuda.nccl.version())
                info["has_nccl"] = True
            except (AttributeError, RuntimeError):
                pass
    except ImportError:
        pass

    for mod, key in [
        ("triton", "has_triton"),
        ("flash_attn", "has_flash_attn"),
        ("deepspeed", "has_deepspeed"),
        ("xformers", "has_xformers"),
    ]:
        try:
            __import__(mod)
            info[key] = True
        except ImportError:
            info[key] = False

    return info


def detect_hardware() -> HardwareProfile:
    """Run the full hardware probe and return a populated profile."""
    cpu_model, phys, logical, freq_max = _detect_cpu()
    ram_total, ram_avail = _detect_ram()
    numa_n, numa_topo = _detect_numa()
    gpus = _detect_gpus()
    nvme = _detect_nvme()
    sw = _detect_software()

    profile = HardwareProfile(
        cpu_model=cpu_model,
        cpu_cores_physical=phys,
        cpu_cores_logical=logical,
        cpu_freq_max_mhz=freq_max,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        numa_nodes=numa_n,
        numa_topology=numa_topo,
        gpus=gpus,
        nvme=nvme,
        platform=platform.platform(),
        **{k: v for k, v in sw.items()},
    )
    return profile


def save_profile(profile: HardwareProfile, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(profile.to_dict(), f, indent=2, default=str)
