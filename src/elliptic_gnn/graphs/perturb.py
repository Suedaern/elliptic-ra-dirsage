"""Inference-time structural perturbations (P1, P2) and the training-time topology ablation.

* Generators act on one snapshot's directed edge index. They never see labels, features, models or results.
* The node set never changes; the original edge index is never modified in place.
* Seeds (STRUCTURAL_ROBUSTNESS_PROTOCOL §4): ``default_rng(SeedSequence([base_seed, type_id, int(1000*rho),
  t]))``
  with base seeds {101, 202, 303}. The same graph is therefore given to every model and feature set.
* P1: delete ``k = round(rho * |E|)`` edges uniformly without replacement.
* P2: directed double-edge swaps (a->b, c->d) -> (a->d, c->b); rejected if they create a self-loop or a
  duplicate
  or change nothing. Every node's in- and out-degree is preserved exactly. The corruption ratio is
  |E \\ E'| / |E| (edges of the original graph absent from the perturbed graph), not the number of swaps;
  swaps
  that restore original edges are accounted for. Stops at ``ceil(rho * |E|)`` removed original edges or after
  ``100 * |E|`` attempts.
* Topology ablation (E2-TOPO, training-time) reuses P2 with rho = 1.0 ("maximal") and its own seed stream;
  it is a separate artifact type and never mixed with inference perturbations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from elliptic_gnn.infrastructure.seeds import derive_seed

__all__ = [
    "PERTURBATION_TYPE_ID",
    "ConditionSummary",
    "PerturbationResult",
    "classify_condition",
    "delete_edges",
    "perturbation_rng",
    "rewire_edges",
    "topology_ablation_rng",
]

PERTURBATION_TYPE_ID = {"P1": 1, "P2": 2}
TOLERANCE = 0.02
ATTEMPT_FACTOR = 100


def perturbation_rng(
    base_seed: int, ptype: Literal["P1", "P2"], rho: float, step: int
) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([base_seed, PERTURBATION_TYPE_ID[ptype], round(1000 * rho), step])
    )


def topology_ablation_rng(model_seed: int, step: int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(model_seed, "topo", step))


@dataclass
class PerturbationResult:
    ptype: str
    target: float
    edge_index: np.ndarray
    n_original: int
    removed_original: int
    attempts: int = 0
    accepted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    runtime_s: float = 0.0
    degree_preserved: bool | None = None
    deleted_index: np.ndarray | None = None

    @property
    def achieved(self) -> float:
        return self.removed_original / self.n_original if self.n_original else 0.0

    @property
    def target_count(self) -> int:
        return (
            math.ceil(self.target * self.n_original - 1e-9)
            if self.ptype == "P2"
            else round(self.target * self.n_original)
        )

    @property
    def target_reached(self) -> bool:
        return self.removed_original >= self.target_count


def delete_edges(edge_index: np.ndarray, rho: float, rng: np.random.Generator) -> PerturbationResult:
    t0 = time.perf_counter()
    e = int(edge_index.shape[1])
    k = round(rho * e)
    deleted = np.sort(rng.choice(e, size=k, replace=False)) if k else np.zeros(0, dtype=np.int64)
    keep = np.ones(e, dtype=bool)
    keep[deleted] = False
    new = edge_index[:, keep].copy()
    return PerturbationResult(
        "P1",
        rho,
        new,
        e,
        k,
        attempts=k,
        accepted=k,
        runtime_s=time.perf_counter() - t0,
        deleted_index=deleted,
    )


def rewire_edges(
    edge_index: np.ndarray,
    n_nodes: int,
    rho: float,
    rng: np.random.Generator,
    attempt_factor: int = ATTEMPT_FACTOR,
    batch: int = 65_536,
) -> PerturbationResult:
    t0 = time.perf_counter()
    e = int(edge_index.shape[1])
    src = edge_index[0].astype(np.int64).copy()
    dst = edge_index[1].astype(np.int64).copy()
    n = np.int64(max(n_nodes, 1))
    original = set((src * n + dst).tolist())
    current = set(original)
    target = math.ceil(rho * e - 1e-9)
    removed = 0
    attempts = accepted = 0
    rejected = {"same_edge": 0, "no_change": 0, "self_loop": 0, "duplicate": 0}
    max_attempts = attempt_factor * e
    while removed < target and attempts < max_attempts and e >= 2:
        draws = rng.integers(0, e, size=(min(batch, max_attempts - attempts), 2))
        for i, j in draws.tolist():
            attempts += 1
            if i == j:
                rejected["same_edge"] += 1
                continue
            a, b, c, d = int(src[i]), int(dst[i]), int(src[j]), int(dst[j])
            if a == c or b == d:
                rejected["no_change"] += 1
                continue
            if a == d or c == b:
                rejected["self_loop"] += 1
                continue
            k_ad, k_cb = a * int(n) + d, c * int(n) + b
            if k_ad in current or k_cb in current:
                rejected["duplicate"] += 1
                continue
            k_ab, k_cd = a * int(n) + b, c * int(n) + d
            current.remove(k_ab)
            current.remove(k_cd)
            current.add(k_ad)
            current.add(k_cb)
            removed += (k_ab in original) + (k_cd in original) - (k_ad in original) - (k_cb in original)
            dst[i], dst[j] = d, b
            accepted += 1
            if removed >= target:
                break
    order = np.lexsort((dst, src))
    new = np.vstack([src[order], dst[order]])
    same_in = (
        np.array_equal(np.bincount(edge_index[1], minlength=n_nodes), np.bincount(new[1], minlength=n_nodes))
        if e
        else True
    )
    same_out = (
        np.array_equal(np.bincount(edge_index[0], minlength=n_nodes), np.bincount(new[0], minlength=n_nodes))
        if e
        else True
    )
    no_dup = len(current) == e and np.unique(new[0] * n + new[1]).size == e
    no_loop = not np.any(new[0] == new[1]) if e else True
    return PerturbationResult(
        "P2",
        rho,
        new,
        e,
        removed,
        attempts,
        accepted,
        rejected,
        time.perf_counter() - t0,
        degree_preserved=bool(same_in and same_out and no_dup and no_loop),
    )


@dataclass(frozen=True)
class ConditionSummary:
    ptype: str
    level: float
    seed: int
    status: Literal["ACHIEVED", "PARTIAL", "FAILED_REWIRING"]
    pooled_achieved: float
    min_achieved: float
    max_achieved: float
    snapshots_missing_target: tuple[int, ...]


def classify_condition(
    ptype: str, level: float, seed: int, results: dict[int, PerturbationResult]
) -> ConditionSummary:
    """ACHIEVED: every snapshot reaches its target; PARTIAL: pooled realised ratio >= level - 0.02;
    otherwise FAILED_REWIRING. Snapshots are never dropped."""
    total = sum(r.n_original for r in results.values())
    removed = sum(r.removed_original for r in results.values())
    pooled = removed / total if total else 0.0
    missing = tuple(sorted(t for t, r in results.items() if not r.target_reached))
    ach = [r.achieved for r in results.values()] or [0.0]
    if not missing:
        status: Literal["ACHIEVED", "PARTIAL", "FAILED_REWIRING"] = "ACHIEVED"
    elif pooled >= level - TOLERANCE:
        status = "PARTIAL"
    else:
        status = "FAILED_REWIRING"
    return ConditionSummary(ptype, level, seed, status, pooled, min(ach), max(ach), missing)
