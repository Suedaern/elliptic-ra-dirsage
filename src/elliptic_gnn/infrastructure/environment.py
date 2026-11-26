"""Environment fingerprint, git state and hardware metadata.

Values that cannot be determined are reported as ``None`` (never as a fabricated default).
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from elliptic_gnn.config.hashing import config_hash

__all__ = [
    "TRACKED_PACKAGES",
    "environment_fingerprint",
    "git_state",
    "hardware_metadata",
    "package_versions",
]

TRACKED_PACKAGES = (
    "torch",
    "torch-geometric",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "matplotlib",
    "optuna",
    "pydantic",
    "PyYAML",
    "psutil",
)


def package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in packages:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_state(repo: Path) -> dict[str, Any]:
    """Return ``{"commit": str | None, "dirty": bool | None, "available": bool}``."""
    git = shutil.which("git")
    if git is None:
        return {"commit": None, "dirty": None, "available": False}
    try:
        commit = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        status = subprocess.run(
            [git, "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True, timeout=30
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return {"commit": None, "dirty": None, "available": False}
    return {"commit": commit or None, "dirty": bool(status.strip()), "available": True}


def _nvidia_driver() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None
    return out.splitlines()[0].strip() if out else None


def _cudnn_version(torch: Any) -> int | None:
    backend = torch.backends.cudnn
    return int(backend.version()) if backend.is_available() else None


def hardware_metadata(include_driver: bool = True) -> dict[str, Any]:
    """CPU, RAM and GPU metadata. GPU fields are ``None`` when no CUDA device is usable."""
    import psutil
    import torch

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_bytes": int(psutil.virtual_memory().total),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn_version": _cudnn_version(torch),
        "gpu_name": None,
        "gpu_count": 0,
        "gpu_total_memory_bytes": None,
        "gpu_compute_capability": None,
        "torch_arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        "nvidia_driver": _nvidia_driver() if include_driver else None,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_count=torch.cuda.device_count(),
            gpu_total_memory_bytes=int(props.total_memory),
            gpu_compute_capability=f"{props.major}.{props.minor}",
        )
    return info


def environment_fingerprint(include_driver: bool = True) -> dict[str, Any]:
    """Software and hardware description plus a SHA-256 over it (``fingerprint``)."""
    body = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "os_name": os.name,
        "packages": package_versions(),
        "hardware": hardware_metadata(include_driver=include_driver),
    }
    return {**body, "fingerprint": config_hash(body)}
