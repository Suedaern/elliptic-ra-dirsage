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


# ---------------------------------------------------------------- FAZ 6C final lists (D-89)
ANCHOR: dict[str, Any] = {"hidden_dim": 64, "lr": 1e-3, "dropout": 0.2, "weight_decay": 5e-4}
FINAL_TRAINING: dict[str, dict[str, Any]] = {
    "neural": {
        "max_epochs": 300,
        "patience": 25,
        "min_delta": 0.0,
        "batch_snapshots": 4,
        "optimizer": "adam",
    },
    "xgb": {"n_estimators": 2000, "early_stopping_rounds": 50, "eval_metric": "sklearn_ap"},
    "rf": {"n_estimators": 500},
}
#: RF: the 6-point subset of the 2^3 grid that drops (sqrt, 5, balanced_subsample) and (0.3, 1, None), so that
#: every level of every factor appears exactly 3 times (the Phase 6A subset never paired 0.3 with class
#: weights).
RF_DROPPED = (
    {"max_features": "sqrt", "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
    {"max_features": 0.3, "min_samples_leaf": 1, "class_weight": None},
)
PREFIX = {"gnn_shared": "GNN", "mlp": "MLP", "rf": "RF", "xgb": "XGB"}
SHARED_GNN_MODELS = ("sage", "dirsage", "dirsage_g", "ra_dirsage")


def _hamming(a: dict[str, Any], b: dict[str, Any]) -> int:
    return sum(a[k] != b[k] for k in b)


def replace_nearest_with_anchor(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Replace the draft candidate nearest to the anchor (Hamming distance over the four dimensions; ties ->
    the lowest index), so the anchor costs the least coverage. Returns the list and the replaced index."""
    dist = [_hamming(r, ANCHOR) for r in rows]
    idx = dist.index(min(dist))
    out = [dict(r) for r in rows]
    out[idx] = dict(ANCHOR)
    return out, idx


def marginal_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        for k, v in r.items():
            out.setdefault(k, {})
            out[k][str(v)] = out[k].get(str(v), 0) + 1
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def candidate_config(model: str, params: dict[str, Any], *, seed: int = 42) -> Any:
    """The exact model configuration of one HPO candidate (TX; folds share the configuration)."""
    from elliptic_gnn.models.config import DIRECTIONAL_IDS, FEATURE_DIMS, NeuralTraining, config_for

    if model == "rf":
        return config_for(
            "rf", seed=seed, n_jobs=-1, n_estimators=FINAL_TRAINING["rf"]["n_estimators"], **params
        )
    if model == "xgb":
        t = FINAL_TRAINING["xgb"]
        return config_for(
            "xgb",
            seed=seed,
            device="cpu",
            n_jobs=-1,
            n_estimators=t["n_estimators"],
            early_stopping_rounds=t["early_stopping_rounds"],
            eval_metric=t["eval_metric"],
            **params,
        )
    t = FINAL_TRAINING["neural"]
    training = NeuralTraining(
        device="cuda",
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
        max_epochs=int(t["max_epochs"]),
        patience=int(t["patience"]),
        min_delta=float(t["min_delta"]),
        batch_snapshots=int(t["batch_snapshots"]),
    )
    extra = {"feature_set": "TX"} if model in DIRECTIONAL_IDS else {}
    return config_for(
        model,
        seed=seed,
        in_dim=FEATURE_DIMS["TX"],
        hidden_dim=int(params["hidden_dim"]),
        dropout=float(params["dropout"]),
        training=training,
        **extra,
    )


def final_candidate_lists(seed: int = 42) -> dict[str, Any]:
    """Final FAZ 6C candidate lists with IDs, coverage, duplicate checks and configuration hashes."""
    draft = candidate_lists(seed)
    gnn, gnn_idx = replace_nearest_with_anchor(draft["gnn_shared"])
    mlp, mlp_idx = replace_nearest_with_anchor(draft["mlp"])
    grid = [
        dict(zip(("max_features", "min_samples_leaf", "class_weight"), v, strict=True))
        for v in itertools.product(["sqrt", 0.3], [1, 5], [None, "balanced_subsample"])
    ]
    rf = [g for g in grid if g not in RF_DROPPED]
    lists = {"gnn_shared": gnn, "mlp": mlp, "rf": rf, "xgb": [dict(r) for r in draft["xgb"]]}
    models = {"gnn_shared": SHARED_GNN_MODELS, "mlp": ("mlp",), "rf": ("rf",), "xgb": ("xgb",)}
    out: dict[str, Any] = {"seed": seed, "anchor": ANCHOR, "training": FINAL_TRAINING, "lists": {}}
    for name, rows in lists.items():
        if len(rows) != APPROVED_COUNTS[name]:
            raise ValueError(f"{name}: {len(rows)} candidates, approved {APPROVED_COUNTS[name]}")
        if len({tuple(sorted((k, str(v)) for k, v in r.items())) for r in rows}) != len(rows):
            raise ValueError(f"{name}: duplicate candidates")
        entries = []
        for i, r in enumerate(rows, start=1):
            hashes = {m: candidate_config(m, r, seed=seed).config_hash() for m in models[name]}
            entries.append(
                {
                    "id": f"{PREFIX[name]}-C{i}",
                    "params": r,
                    "config_hashes": hashes,
                    "anchor": name in ("gnn_shared", "mlp") and r == ANCHOR,
                }
            )
        out["lists"][name] = {
            "models": list(models[name]),
            "candidates": entries,
            "marginal_counts": marginal_counts(rows),
            "distinct": True,
        }
    out["replacements"] = {
        "gnn_shared": {"replaced_draft_index": gnn_idx + 1, "replaced": draft["gnn_shared"][gnn_idx]},
        "mlp": {"replaced_draft_index": mlp_idx + 1, "replaced": draft["mlp"][mlp_idx]},
        "rf": {"dropped_grid_points": list(RF_DROPPED)},
    }
    out["draft_candidates_sha256"] = draft["candidates_sha256"]
    out["fits"] = {"rf": 18, "xgb": 24, "mlp": 18, "gnn_shared": 72, "total": 132}
    out["candidates_sha256"] = config_hash({k: v for k, v in out.items() if k != "candidates_sha256"})
    return out


def config_for_ref(config_ref: str, seed: int = 42) -> Any:
    """Resolve an ``hpo:<model>:<index>`` plan reference (0-based index) to its frozen configuration."""
    parts = config_ref.split(":")
    if len(parts) != 3 or parts[0] != "hpo":
        raise ValueError(f"not an HPO reference: {config_ref}")
    _, model, idx = parts
    name = "gnn_shared" if model in SHARED_GNN_MODELS else model
    rows = final_candidate_lists(42)["lists"][name]["candidates"]
    return candidate_config(model, rows[int(idx)]["params"], seed=seed)
