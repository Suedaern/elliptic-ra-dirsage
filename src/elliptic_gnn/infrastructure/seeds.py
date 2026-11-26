"""Central seeding and determinism settings.

Bitwise reproducibility is **not** guaranteed. On CUDA, scatter-based aggregation (used by PyG
message passing) relies on atomic additions whose order is not fixed, so floating-point results may
differ in the last bits between runs even with identical seeds. ``deterministic=True`` asks PyTorch
for deterministic kernels where they exist and warns (``warn_only=True``) where they do not.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import canonical_json

__all__ = ["KNOWN_NONDETERMINISTIC_OPS", "SeedReport", "derive_seed", "seed_everything"]

MAX_SEED = 2**32 - 1

#: Operations known to be nondeterministic on CUDA in PyTorch 2.6 (from the PyTorch reproducibility
#: notes and ``torch.use_deterministic_algorithms`` documentation). Recorded with every seeded run.
KNOWN_NONDETERMINISTIC_OPS = (
    "torch.Tensor.index_add_ (CUDA)",
    "torch.Tensor.scatter_add_ / scatter_reduce (CUDA; used by PyG aggregation)",
    "torch.Tensor.index_put_ with accumulate=True (CUDA)",
    "torch.bincount with weights (CUDA)",
    "torch.nn.functional.embedding_bag backward (CUDA)",
    "cuBLAS reductions unless CUBLAS_WORKSPACE_CONFIG is set",
)


@dataclass(frozen=True)
class SeedReport:
    seed: int
    python_seed: int
    numpy_seed: int
    torch_cpu_seed: int
    torch_cuda_seed: int | None
    deterministic_algorithms: bool
    deterministic_warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    cublas_workspace_config: str | None
    pythonhashseed: str | None
    known_nondeterministic_ops: tuple[str, ...] = field(default=KNOWN_NONDETERMINISTIC_OPS)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["known_nondeterministic_ops"] = list(self.known_nondeterministic_ops)
        d["notes"] = list(self.notes)
        return d


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}")
    return seed


def derive_seed(base_seed: int, *keys: str | int | float) -> int:
    """Derive an independent 32-bit seed from a base seed and a tuple of keys.

    Used, for example, for perturbation seeds per (seed, type, level, time step). The derivation
    is a SHA-256 of the canonical JSON of ``[base_seed, *keys]``, so it is stable across platforms
    and Python versions (unlike ``hash()``).
    """
    _check_seed(base_seed)
    digest = hashlib.sha256(canonical_json([base_seed, *keys]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def seed_everything(seed: int, *, deterministic: bool = False, warn_only: bool = True) -> SeedReport:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices) and set determinism flags."""
    import torch

    _check_seed(seed)
    notes: list[str] = []
    random.seed(seed)
    np.random.seed(seed)  # legacy global RNG; new code should use np.random.default_rng(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    cuda_seed: int | None = None
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        cuda_seed = seed
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        notes.append("deterministic algorithms requested; ops without a deterministic kernel warn")
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        notes.append("deterministic algorithms not requested")
    if os.environ.get("PYTHONHASHSEED") is None:
        notes.append("PYTHONHASHSEED unset: affects only set/dict iteration of str in subprocesses")
    return SeedReport(
        seed=seed,
        python_seed=seed,
        numpy_seed=seed,
        torch_cpu_seed=int(torch.initial_seed()),
        torch_cuda_seed=cuda_seed,
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        pythonhashseed=os.environ.get("PYTHONHASHSEED"),
        notes=tuple(notes),
    )
