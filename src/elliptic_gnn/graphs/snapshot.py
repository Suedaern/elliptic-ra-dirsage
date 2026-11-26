"""Per-time-step snapshot graphs with deterministic node indexing.

* Local node index = position of the transaction ID in the ascending-sorted ID array of the snapshot
  (``tx_ids``). The mapping is explicit and stored; no row-position assumption is made.
* ``edge_index`` follows the PyG convention: row 0 = source, row 1 = target. The original direction
  ``txId1 -> txId2`` is preserved. Edges are stored sorted by (source, target) for determinism.
* Labels: illicit = 1, licit = 0, unknown = -1 (a sentinel, never a negative label).
* Building a snapshot for a locked time step (>= 35) is refused unless a Phase 9 test-access grant is given.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt

from elliptic_gnn.data.access import TEST_START, DevelopmentView
from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.infrastructure.test_access import TestAccessGrant, assert_test_access

__all__ = ["LABEL_CODES", "SnapshotGraph", "build_snapshot", "build_snapshots"]

LABEL_CODES = {"1": 1, "2": 0, "unknown": -1}


@dataclass(frozen=True)
class SnapshotGraph:
    step: int
    tx_ids: np.ndarray  # int64, ascending; local index i <-> tx_ids[i]
    edge_index: np.ndarray  # int64 (2, E): [source; target] local indices
    labels: np.ndarray  # int8: 1 illicit, 0 licit, -1 unknown
    _hash_cache: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

    @property
    def n_nodes(self) -> int:
        return int(self.tx_ids.size)

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @cached_property
    def in_degree(self) -> np.ndarray:
        return np.bincount(self.edge_index[1], minlength=self.n_nodes).astype(np.int64)

    @cached_property
    def out_degree(self) -> np.ndarray:
        return np.bincount(self.edge_index[0], minlength=self.n_nodes).astype(np.int64)

    @property
    def labeled_mask(self) -> np.ndarray:
        return self.labels >= 0

    @property
    def unknown_mask(self) -> npt.NDArray[np.bool_]:
        return np.asarray(self.labels == -1, dtype=np.bool_)

    @property
    def positive_mask(self) -> npt.NDArray[np.bool_]:
        return np.asarray(self.labels == 1, dtype=np.bool_)

    @property
    def negative_mask(self) -> npt.NDArray[np.bool_]:
        return np.asarray(self.labels == 0, dtype=np.bool_)

    def availability(self) -> dict[str, np.ndarray]:
        return availability_masks(self.edge_index, self.n_nodes)

    def topology_hash(self) -> str:
        if "topology" not in self._hash_cache:
            h = hashlib.sha256()
            h.update(f"step={self.step};n={self.n_nodes};e={self.n_edges};".encode())
            h.update(np.ascontiguousarray(self.tx_ids, dtype=np.int64).tobytes())
            h.update(np.ascontiguousarray(self.edge_index, dtype=np.int64).tobytes())
            self._hash_cache["topology"] = h.hexdigest()
        return self._hash_cache["topology"]

    def node_order_hash(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.tx_ids, dtype=np.int64).tobytes()).hexdigest()

    def label_hash(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.labels, dtype=np.int8).tobytes()).hexdigest()


def availability_masks(edge_index: np.ndarray, n_nodes: int) -> dict[str, np.ndarray]:
    """self (always), incoming (in-degree > 0), outgoing (out-degree > 0) on the given (active) graph."""
    indeg = np.bincount(edge_index[1], minlength=n_nodes) if edge_index.size else np.zeros(n_nodes, np.int64)
    outdeg = np.bincount(edge_index[0], minlength=n_nodes) if edge_index.size else np.zeros(n_nodes, np.int64)
    return {"self": np.ones(n_nodes, dtype=bool), "incoming": indeg > 0, "outgoing": outdeg > 0}


def _sort_edges(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    order = np.lexsort((dst, src))
    return np.vstack([src[order], dst[order]]).astype(np.int64)


def build_snapshot(
    step: int,
    tx_ids: np.ndarray,
    classes: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    *,
    test_start: int = TEST_START,
    grant: TestAccessGrant | None = None,
) -> SnapshotGraph:
    """Build one snapshot from transaction IDs (any order), their class strings and txId-level edges."""
    if step >= test_start:
        if grant is None:
            raise TestAccessDenied(
                "UNAUTHORIZED_EVALUATION", f"graph construction for locked step {step} refused"
            )
        assert_test_access(grant)
    ids = np.asarray(tx_ids, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    if ids_sorted.size and np.any(ids_sorted[1:] == ids_sorted[:-1]):
        raise IntegrityError(f"step {step}: duplicate transaction IDs")
    cls = np.asarray(classes, dtype=object)[order]
    try:
        labels = np.array([LABEL_CODES[str(c)] for c in cls], dtype=np.int8)
    except KeyError as exc:
        raise IntegrityError(f"step {step}: unexpected class value {exc}") from exc
    src_ids = np.asarray(edge_src, dtype=np.int64)
    dst_ids = np.asarray(edge_dst, dtype=np.int64)
    src = np.searchsorted(ids_sorted, src_ids)
    dst = np.searchsorted(ids_sorted, dst_ids)
    ok = (src < ids_sorted.size) & (dst < ids_sorted.size)
    ok[ok] &= (ids_sorted[src[ok]] == src_ids[ok]) & (ids_sorted[dst[ok]] == dst_ids[ok])
    if not ok.all():
        raise IntegrityError(
            f"step {step}: {int((~ok).sum())} edge endpoint(s) outside the snapshot (cross-snapshot)"
        )
    if np.any(src == dst):
        raise IntegrityError(f"step {step}: self-loop in source edges")
    ei = _sort_edges(src, dst)
    if ei.shape[1] > 1 and np.any((ei[0, 1:] == ei[0, :-1]) & (ei[1, 1:] == ei[1, :-1])):
        raise IntegrityError(f"step {step}: duplicate directed edges")
    return SnapshotGraph(step=step, tx_ids=ids_sorted, edge_index=ei, labels=labels)


def build_snapshots(view: DevelopmentView) -> dict[int, SnapshotGraph]:
    """All development snapshots (steps 1..max_step) from an authorised development view."""
    if not isinstance(view, DevelopmentView) or view.max_step >= TEST_START:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "snapshots are built only from a development view")
    f = view.features
    if int(f["c1"].max()) > view.max_step:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "development view contains locked-period rows")
    cls_of = view.classes.set_index("txId")["class"]
    step_of = dict(zip(f["c0"].to_numpy().tolist(), f["c1"].to_numpy().tolist(), strict=True))
    e = view.edges
    e_step = e["src"].map(step_of).to_numpy()
    out: dict[int, SnapshotGraph] = {}
    for step, g in f.groupby("c1", sort=True):
        ids = g["c0"].to_numpy()
        sel = e_step == step
        out[int(step)] = build_snapshot(
            int(step), ids, cls_of.loc[ids].to_numpy(), e["src"].to_numpy()[sel], e["dst"].to_numpy()[sel]
        )
    return out
