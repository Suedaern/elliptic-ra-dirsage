"""Hyperparameter candidate proposal (D-56 stays provisional; final lists are approved in Phase 6C).

No Cartesian expansion: each neural list has exactly the approved number of configurations (6), built as a
balanced design in which every level of every dimension appears equally often (twice), with level orders fixed
by a recorded seed. The shared GNN list is used by GraphSAGE, Dir-SAGE, Dir-SAGE-G and RA-DirSAGE (equal
selection opportunity); the MLP has its own list from the same candidate levels. RF: 6 of the 8 approved grid
points. XGBoost: 8 seeded draws from the PROPOSED value lists. RI-DirSAGE-G and SP-DirSAGE inherit
RA-DirSAGE's selection; the uniform control inherits Dir-SAGE-G's (no own search).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import config_hash

__all__ = ["APPROVED_COUNTS", "NEURAL_LEVELS", "candidate_lists", "differences_from_current"]

NEURAL_LEVELS: dict[str, list[Any]] = {
    "hidden_dim": [32, 64, 128],
    "lr": [3e-4, 1e-3, 3e-3],
    "dropout": [0.0, 0.2, 0.5],
    "weight_decay": [0.0, 1e-4, 1e-3],
}
APPROVED_COUNTS = {"rf": 6, "xgb": 8, "mlp": 6, "gnn_shared": 6}
XGB_LEVELS: dict[str, list[Any]] = {
    "max_depth": [3, 4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "scale_pos_weight_policy": ["none", "neg_pos_ratio"],
}
TRAINING_LIMITS = {
    "max_epochs_candidates": [100, 150, 200],
    "patience_candidates": [15, 20, 25],
    "pilot_provisional": {"max_epochs": 200, "patience": 20},
    "selection_rule": "fixed in Phase 6C from pilot learning curves; not tuned per configuration",
}


def _balanced(levels: dict[str, list[Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Balanced design with distinct rows; deterministic redraws (attempt k uses seed [seed, k])."""
    for attempt in range(1000):
        rng = np.random.default_rng([seed, attempt])
        cols = {}
        for name, vals in levels.items():
            reps = np.repeat(np.arange(len(vals)), n // len(vals))
            cols[name] = [vals[i] for i in rng.permutation(reps)]
        rows = [{k: cols[k][i] for k in levels} for i in range(n)]
        if len({tuple(r.values()) for r in rows}) == n:
            return rows
    raise RuntimeError("no distinct balanced design found")  # pragma: no cover


def _distinct_draws(levels: dict[str, list[Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    while len(rows) < n:
        r = {k: v[int(rng.integers(len(v)))] for k, v in levels.items()}
        if r not in rows:
            rows.append(r)
    return rows


def candidate_lists(seed: int = 42) -> dict[str, Any]:
    gnn = _balanced(NEURAL_LEVELS, APPROVED_COUNTS["gnn_shared"], seed)
    mlp = _balanced(NEURAL_LEVELS, APPROVED_COUNTS["mlp"], seed + 1)
    grid = [
        dict(zip(("max_features", "min_samples_leaf", "class_weight"), v, strict=True))
        for v in itertools.product(["sqrt", 0.3], [1, 5], [None, "balanced_subsample"])
    ]
    keep = sorted(np.random.default_rng(seed + 2).choice(len(grid), APPROVED_COUNTS["rf"], replace=False))
    xgb = _distinct_draws(XGB_LEVELS, APPROVED_COUNTS["xgb"], seed + 3)
    out = {
        "status": "PROPOSED (D-56; approval in Phase 6C)",
        "seed": seed,
        "gnn_shared": gnn,
        "mlp": mlp,
        "rf": [grid[i] for i in keep],
        "xgb": xgb,
        "training_limits": TRAINING_LIMITS,
        "optimizer": "Adam with coupled L2 weight decay (current convention); AdamW not used",
        "num_layers": 2,
    }
    out["candidates_sha256"] = config_hash({k: v for k, v in out.items() if k != "status"})
    return out


def differences_from_current() -> list[str]:
    """Differences between the proposal and the Phase 4/5 SEARCH_SPACES (reported, not applied)."""
    return [
        "hidden_dim adds 32 (current {64, 128})",
        "lr adds 3e-4 (current {1e-3, 3e-3})",
        "dropout adds 0.0 (current {0.2, 0.5})",
        "weight_decay becomes a dimension {0, 1e-4, 1e-3} (current fixed 5e-4, not among the candidates)",
        "optimizer unchanged: torch.optim.Adam with weight_decay (coupled L2); AdamW (decoupled) differs "
        "in how "
        "weight decay interacts with the adaptive step and is not adopted silently",
        "SEARCH_SPACES / check_in_search_space are unchanged until the user approves the lists in Phase 6C",
    ]
