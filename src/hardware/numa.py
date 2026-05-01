"""NUMA pinning helpers.

On a multi-socket box, pinning each rank's main thread to its local NUMA
node and using the local memory pool keeps the H2D copy bandwidth saturated
and avoids cross-socket QPI traffic. We use ``numactl`` when available and
fall back to ``sched_setaffinity`` from Python.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import List, Optional


def has_numactl() -> bool:
    return shutil.which("numactl") is not None


def numactl_prefix(node: int, cpus: Optional[List[int]] = None) -> List[str]:
    """Return a command-prefix list that pins to ``node`` via numactl."""
    if not has_numactl():
        return []
    cmd = ["numactl", f"--cpunodebind={node}", f"--membind={node}"]
    if cpus:
        cpu_str = ",".join(str(c) for c in cpus)
        cmd = ["numactl", f"--physcpubind={cpu_str}", f"--membind={node}"]
    return cmd


def pin_current_process(cpus: List[int]) -> None:
    """Restrict the current process to a fixed CPU set."""
    if not cpus:
        return
    try:
        os.sched_setaffinity(0, set(cpus))
    except (AttributeError, OSError):
        pass


def pin_to_numa_node_for_rank(
    rank: int, world_size: int, numa_topology: dict
) -> Optional[int]:
    """Pick a NUMA node for the given rank and pin the current process to it.

    Returns the chosen node index (or None if no NUMA topology available).
    Distributes ranks evenly across NUMA nodes.
    """
    nodes = sorted(numa_topology.keys())
    if not nodes:
        return None
    node = nodes[rank % len(nodes)]
    pin_current_process(numa_topology[node])
    return node


def set_thread_env(omp: int, mkl: int) -> None:
    """Bake threading env vars into the current environment."""
    os.environ.setdefault("OMP_NUM_THREADS", str(omp))
    os.environ.setdefault("MKL_NUM_THREADS", str(mkl))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(omp))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(omp))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(omp))
