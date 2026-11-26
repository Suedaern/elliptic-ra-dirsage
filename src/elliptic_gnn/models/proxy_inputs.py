"""Proxy inputs for the Phase 5 models: attach, recompute on an active graph, shuffle (SP) and perturb.

All functions are label-free: they read features and edges only (labels are carried through unchanged).

* :func:`attach_proxies` computes the raw proxies of every snapshot on its own edge index from its
  (fold-normalised) features, fits the proxy scaler on the **clean training snapshots** of the fold only
  (unless a scaler is given), and stores the normalised proxies with the hash of the edge index they belong
  to.
* :func:`with_active_graph` replaces a snapshot's edge index (e.g. a P1/P2 perturbation) and **recomputes**
  its proxies on that graph with the **training-fitted** scaler; the scaler is never refitted.
* :func:`perturb_fold` applies the Phase 3 generators (same seeds as STRUCTURAL_ROBUSTNESS_PROTOCOL §4) to the
  selected snapshots; node identities, features and labels are unchanged.
* :func:`sp_shuffle` applies the SP-DirSAGE permutation ``derive_seed(model_seed, "sp", t)`` (Phase 3,
  ``graphs.permutation``) jointly to the four proxy columns, within each snapshot. The same permutation is
  used for clean and perturbed versions of a snapshot (it depends only on seed, step and node count), and it
  is applied **after** recomputation and normalisation. Availability masks are derived from the real active
  graph by the network, so they are never permuted (T33).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.graphs.permutation import apply_permutation, permutation_hash, sp_permutation
from elliptic_gnn.graphs.perturb import delete_edges, perturbation_rng, rewire_edges
from elliptic_gnn.graphs.proxies import ProxyScaler, compute_raw_proxies, fit_proxy_scaler
from elliptic_gnn.models.data import FoldData, SnapshotData, edge_index_sha256

__all__ = [
    "PerturbedFold",
    "attach_proxies",
    "perturb_fold",
    "sp_shuffle",
    "with_active_graph",
]


def _normalised_proxies(snap: SnapshotData, edge_index: np.ndarray, scaler: ProxyScaler) -> np.ndarray:
    raw = compute_raw_proxies(snap.x.astype(np.float64), edge_index, snap.n_nodes)
    return scaler.transform(raw)


def attach_proxies(fold: FoldData, *, scaler: ProxyScaler | None = None) -> FoldData:
    """Copy of ``fold`` with normalised proxies (scaler fitted on the clean training snapshots)."""
    train = fold.split("train")
    if not train:
        raise IntegrityError("a fold without training snapshots cannot fit a proxy scaler")
    if scaler is None:
        raws = [compute_raw_proxies(s.x.astype(np.float64), s.edge_index, s.n_nodes) for s in train]
        steps = [s.step for s in train]
        scaler = fit_proxy_scaler(
            raws, fold=fold.fold, feature_set=fold.feature_set, train_steps=(min(steps), max(steps))
        )
    snaps = tuple(
        replace(
            s,
            proxies=_normalised_proxies(s, s.edge_index, scaler),
            proxy_source_sha256=edge_index_sha256(s.edge_index),
        )
        for s in fold.snapshots
    )
    return replace(fold, snapshots=snaps, proxy_scaler=scaler)


def with_active_graph(
    snap: SnapshotData, edge_index: np.ndarray, scaler: ProxyScaler | None, *, x64: np.ndarray | None = None
) -> SnapshotData:
    """Snapshot on another active graph; proxies (if any) recomputed there with the given training scaler.

    ``x64``: float64 standardised features (the Phase 3 proxy path, D-74); without it the snapshot's own
    features (cast to float64) are used.
    """
    edge_index = np.ascontiguousarray(edge_index, dtype=np.int64)
    if snap.proxies is None:
        return replace(snap, edge_index=edge_index)
    if scaler is None:
        raise IntegrityError("recomputing proxies on an active graph needs the training-fitted proxy scaler")
    return replace(
        snap,
        edge_index=edge_index,
        proxies=(
            scaler.transform(compute_raw_proxies(np.asarray(x64, dtype=np.float64), edge_index, snap.n_nodes))
            if x64 is not None
            else _normalised_proxies(snap, edge_index, scaler)
        ),
        proxy_source_sha256=edge_index_sha256(edge_index),
    )


@dataclass(frozen=True)
class PerturbedFold:
    fold: FoldData
    ptype: str
    level: float
    base_seed: int
    edge_sha256: dict[int, str]
    realised_ratio: dict[int, float]


def perturb_fold(
    fold: FoldData,
    ptype: Literal["P1", "P2"],
    level: float,
    base_seed: int,
    *,
    steps: tuple[int, ...] | None = None,
) -> PerturbedFold:
    """Perturb the validation snapshots (or ``steps``) with the Phase 3 generators; the rest is unchanged.

    The generator sees only the edge index, the node count and its seed (never features, labels or models), so
    every model evaluated on this fold receives the identical perturbed graph.
    """
    chosen = set(steps) if steps is not None else {s.step for s in fold.split("val")}
    out, hashes, ratios = [], {}, {}
    for s in fold.snapshots:
        if s.step not in chosen:
            out.append(s)
            continue
        rng = perturbation_rng(base_seed, ptype, level, s.step)
        res = (
            delete_edges(s.edge_index, level, rng)
            if ptype == "P1"
            else rewire_edges(s.edge_index, s.n_nodes, level, rng)
        )
        new = with_active_graph(s, res.edge_index, fold.proxy_scaler)
        hashes[s.step] = edge_index_sha256(new.edge_index)
        ratios[s.step] = res.achieved
        out.append(new)
    return PerturbedFold(replace(fold, snapshots=tuple(out)), ptype, level, base_seed, hashes, ratios)


def sp_shuffle(
    snaps: tuple[SnapshotData, ...], model_seed: int
) -> tuple[tuple[SnapshotData, ...], dict[int, str]]:
    """Jointly permute the proxy rows within each snapshot (SP-DirSAGE); returns the snapshots and permutation
    hashes.

    The edge index, features, labels and node identities are unchanged; the proxy source hash still names the
    snapshot's own active graph (the shuffled proxies are values of that graph, assigned to other nodes).
    """
    out, hashes = [], {}
    for s in snaps:
        if s.proxies is None:
            raise IntegrityError(f"step {s.step}: SP-DirSAGE needs proxies")
        perm, _ = sp_permutation(model_seed, s.step, s.n_nodes)
        hashes[s.step] = permutation_hash(perm)
        out.append(replace(s, proxies=apply_permutation(s.proxies, perm)))
    return tuple(out), hashes
