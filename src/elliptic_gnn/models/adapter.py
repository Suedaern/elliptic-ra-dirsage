"""Phase 3 artifacts -> :class:`FoldData` adapter: interface and validation contract (REAL_DATA_ADAPTER in
PROPOSED_ARCHITECTURE.md §9).

Phase 5 scope: the interface, the checks and their tests on **synthetic** artifact fixtures. Executing the
adapter on the real development artifacts is Phase 6 work: a source with ``provenance == "development"`` is
refused by the training-authorisation guard **before anything is loaded**. The final-test period is refused
unconditionally.

Checks, in order (each failure raises; nothing is repaired silently):

1. authorisation (synthetic test vs real fit) - first, before any artifact access;
2. dataset provenance (manifest hash) and feature-set identity (feature set allowed for the fold);
3. snapshot membership: the fold's training and validation steps exactly, contiguous, below the test start;
4. graph representation: directed only;
5. node order: strictly increasing transaction IDs whose hash equals the recorded node-order hash;
6. feature-scaler hash and proxy-scaler hash equal the expected (manifest) values;
7. proxy alignment: one proxy row per node; stored availability masks equal the masks recomputed from the edge
   index; degree proxies equal (log1p(degree) - mean) / std of the training scaler; similarity proxies equal
   the recomputation from the stored features within ``similarity_atol`` (stored features are float32; Phase 3
   computed similarities from float64 standardised values, so exact equality is not expected);
8. perturbation references: the perturbed edge index hash equals the recorded hash, the node set is unchanged,
   and proxies are recomputed on the active graph with the training scaler (never refitted);
9. SP permutations (optional): the permutation of every step equals its recorded hash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

import numpy as np

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.permutation import permutation_hash
from elliptic_gnn.graphs.proxies import ProxyScaler, compute_raw_proxies
from elliptic_gnn.models.data import FoldData, SnapshotData, edge_index_sha256
from elliptic_gnn.models.proxy_inputs import with_active_graph
from elliptic_gnn.training.authorization import assert_authorized, assert_grant_covers

__all__ = [
    "ALLOWED_FEATURE_SETS",
    "TEST_START",
    "AdapterRequest",
    "ArtifactSource",
    "ExpectedIdentity",
    "ProxyRecord",
    "SyntheticArtifactSource",
    "TopologyRecord",
    "build_fold",
    "node_order_sha256",
]

# : TX for every fold; LOCAL/FULL only for F3 (mirrors ``graphs.pipeline.FOLD_FEATURE_SETS``; tested for
# equality).
ALLOWED_FEATURE_SETS = {"F1": ("TX",), "F2": ("TX",), "F3": ("TX", "LOCAL", "FULL")}
TEST_START = 35


def node_order_sha256(tx_ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(tx_ids, dtype=np.int64).tobytes()).hexdigest()


@dataclass(frozen=True)
class TopologyRecord:
    tx_ids: np.ndarray
    edge_index: np.ndarray
    labels: np.ndarray
    node_order_sha256: str


@dataclass(frozen=True)
class ProxyRecord:
    r: np.ndarray
    incoming_available: np.ndarray
    outgoing_available: np.ndarray


class ArtifactSource(Protocol):
    """What the adapter needs from an artifact store (Phase 6 implements it over ``GraphPipeline``)."""

    provenance: Literal["synthetic", "development"]
    provenance_id: str
    dataset_manifest_sha256: str | None
    graph_artifact_root: str | None

    def fold_steps(self, fold: str) -> tuple[tuple[int, int], tuple[int, int]]: ...
    def feature_scaler_hash(self, fold: str, feature_set: str) -> str: ...
    def proxy_scaler(self, fold: str, feature_set: str) -> ProxyScaler: ...
    def topology(self, step: int) -> TopologyRecord: ...
    def features(self, fold: str, feature_set: str, step: int) -> np.ndarray: ...
    def proxies(self, fold: str, feature_set: str, step: int) -> ProxyRecord: ...
    def perturbation(self, ptype: str, level: float, seed: int, step: int) -> tuple[np.ndarray, str]: ...
    def sp_permutation(self, model_seed: int, step: int) -> tuple[np.ndarray, str]: ...


@dataclass(frozen=True)
class ExpectedIdentity:
    """Values from the committed manifests that the loaded artifacts must reproduce."""

    dataset_manifest_sha256: str | None
    feature_scaler_hash: str
    proxy_scaler_hash: str | None


@dataclass(frozen=True)
class AdapterRequest:
    fold: str
    feature_set: str
    with_proxies: bool = True
    graph_representation: str = "directed"
    perturbation: tuple[Literal["P1", "P2"], float, int] | None = None
    sp_model_seed: int | None = None
    similarity_atol: float = 1e-4
    purpose: Literal["training", "adapter_validation", "pilot"] = "training"
    float64_atol: float = 1e-6


def _authorise(source: ArtifactSource, req: AdapterRequest) -> None:
    """Synthetic fixtures: synthetic test. Development sources: ``adapter_validation`` (artifact checks
    only; the resulting development fold is still refused by every fit/predict), ``pilot`` (Phase 6B: only
    inside an active pilot grant for exactly this fold, feature set, dataset and graph root) or
    ``real_fit``."""
    if source.provenance == "synthetic":
        assert_authorized("synthetic_test")
    elif req.purpose == "adapter_validation":
        assert_authorized("adapter_validation")
    elif req.purpose == "pilot":
        assert_grant_covers(
            req.fold, req.feature_set, source.dataset_manifest_sha256, source.graph_artifact_root
        )
    else:
        assert_authorized("real_fit")


def _steps(source: ArtifactSource, req: AdapterRequest) -> tuple[list[int], list[int]]:
    (t0, t1), (v0, v1) = source.fold_steps(req.fold)
    if not (t0 <= t1 < v0 <= v1) or v0 != t1 + 1:
        raise IntegrityError(f"{req.fold}: training and validation ranges must be contiguous and ordered")
    if v1 >= TEST_START:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", f"{req.fold} reaches the locked test period")
    return list(range(t0, t1 + 1)), list(range(v0, v1 + 1))


def _check_proxies(
    step: int,
    rec: ProxyRecord,
    topo: TopologyRecord,
    x: np.ndarray,
    scaler: ProxyScaler,
    atol: float,
    x64: np.ndarray | None = None,
) -> np.ndarray:
    n = topo.tx_ids.size
    if rec.r.shape != (n, 4):
        raise IntegrityError(f"step {step}: proxy rows do not align with the node order")
    ei = topo.edge_index
    indeg = np.bincount(ei[1], minlength=n) if ei.size else np.zeros(n, np.int64)
    outdeg = np.bincount(ei[0], minlength=n) if ei.size else np.zeros(n, np.int64)
    if not (
        np.array_equal(rec.incoming_available, indeg > 0)
        and np.array_equal(rec.outgoing_available, outdeg > 0)
    ):
        raise IntegrityError(f"step {step}: stored availability masks differ from the edge index")
    deg = (np.log1p(np.stack([indeg, outdeg], 1).astype(np.float64)) - scaler.mean[:2]) / scaler.std[:2]
    if not np.allclose(rec.r[:, :2], deg, atol=1e-5):
        raise IntegrityError(f"step {step}: degree proxies do not match the graph and the proxy scaler")
    source_x = x64 if x64 is not None else x.astype(np.float64)
    recomputed = scaler.transform(compute_raw_proxies(np.asarray(source_x, dtype=np.float64), ei, n))
    if not np.allclose(rec.r[:, 2:], recomputed[:, 2:], atol=atol):
        raise IntegrityError(f"step {step}: similarity proxies do not match the stored features")
    out: np.ndarray = rec.r.astype(np.float32)
    return out


def replace_proxies(snap: SnapshotData, r: np.ndarray, edge_index: np.ndarray) -> SnapshotData:
    return replace(snap, proxies=r.astype(np.float32), proxy_source_sha256=edge_index_sha256(edge_index))


def build_fold(source: ArtifactSource, req: AdapterRequest, expected: ExpectedIdentity) -> FoldData:
    _authorise(source, req)  # before any artifact is touched
    f64 = getattr(source, "standardized_features64", None)
    if source.dataset_manifest_sha256 != expected.dataset_manifest_sha256:
        raise IntegrityError("dataset manifest hash differs from the expected provenance")
    if req.feature_set not in ALLOWED_FEATURE_SETS.get(req.fold, ()):
        raise IntegrityError(f"feature set {req.feature_set} is not built for fold {req.fold}")
    if req.graph_representation != "directed":
        raise IntegrityError("the adapter provides the directed graph only (views are derived by the models)")
    train, val = _steps(source, req)
    if source.feature_scaler_hash(req.fold, req.feature_set) != expected.feature_scaler_hash:
        raise IntegrityError("feature scaler hash differs from the manifest")
    scaler: ProxyScaler | None = None
    if req.with_proxies:
        scaler = source.proxy_scaler(req.fold, req.feature_set)
        if scaler.scaler_hash != expected.proxy_scaler_hash:
            raise IntegrityError("proxy scaler hash differs from the manifest")
        if scaler.fold != req.fold or scaler.feature_set != req.feature_set:
            raise IntegrityError("proxy scaler belongs to another fold or feature set")
    snaps: list[SnapshotData] = []
    for step in train + val:
        topo = source.topology(step)
        if node_order_sha256(topo.tx_ids) != topo.node_order_sha256:
            raise IntegrityError(f"step {step}: node order differs from the recorded node-order hash")
        x = np.asarray(source.features(req.fold, req.feature_set, step), dtype=np.float32)
        split: Literal["train", "val"] = "train" if step in train else "val"
        snap = SnapshotData(step, split, topo.tx_ids, x, topo.edge_index, topo.labels.astype(np.int8))
        x64 = f64(req.fold, req.feature_set, step) if (f64 is not None and scaler is not None) else None
        if scaler is not None:
            atol = req.float64_atol if x64 is not None else req.similarity_atol
            r = _check_proxies(
                step, source.proxies(req.fold, req.feature_set, step), topo, x, scaler, atol, x64
            )
            snap = replace_proxies(snap, r, topo.edge_index)
        if req.perturbation is not None and split == "val":
            ptype, level, seed = req.perturbation
            ei, recorded = source.perturbation(ptype, level, seed, step)
            if edge_index_sha256(ei) != recorded:
                raise IntegrityError(f"step {step}: perturbed edge index differs from its recorded hash")
            if ei.size and ei.max() >= snap.n_nodes:
                raise IntegrityError(f"step {step}: perturbed graph changes the node set")
            snap = with_active_graph(snap, ei, scaler, x64=x64)
        if req.sp_model_seed is not None:
            perm, recorded = source.sp_permutation(req.sp_model_seed, step)
            if perm.size != snap.n_nodes or permutation_hash(perm) != recorded:
                raise IntegrityError(f"step {step}: SP permutation differs from its recorded hash")
        snaps.append(snap)
    synthetic = source.provenance == "synthetic"
    return FoldData(
        fold=req.fold,
        feature_set=req.feature_set,
        snapshots=tuple(snaps),
        provenance=source.provenance,
        provenance_id=source.provenance_id,
        dataset_manifest_sha256=None if synthetic else source.dataset_manifest_sha256,
        graph_artifact_root=None if synthetic else source.graph_artifact_root,
        preprocessing_hash=expected.feature_scaler_hash,
        proxy_scaler=scaler,
    )


@dataclass
class SyntheticArtifactSource:
    """In-memory artifact fixture built from a synthetic fold (tests and sentinels only; never real data).

    ``tamper`` names one check to break (e.g. ``"node_order"``) so tests can show that the adapter refuses it.
    """

    fold: FoldData
    tamper: str | None = None
    provenance: Literal["synthetic", "development"] = "synthetic"
    provenance_id: str = "synthetic:adapter-fixture"
    dataset_manifest_sha256: str | None = None
    graph_artifact_root: str | None = None
    accessed: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.fold.synthetic or self.fold.proxy_scaler is None:
            raise IntegrityError("the fixture needs a synthetic fold with proxies")

    def _snap(self, step: int) -> SnapshotData:
        return next(s for s in self.fold.snapshots if s.step == step)

    def fold_steps(self, fold: str) -> tuple[tuple[int, int], tuple[int, int]]:
        self.accessed.append("fold_steps")
        tr = [s.step for s in self.fold.split("train")]
        va = [s.step for s in self.fold.split("val")]
        if self.tamper == "test_period":
            return (min(tr), max(tr)), (min(va), TEST_START)
        return (min(tr), max(tr)), (min(va), max(va))

    def feature_scaler_hash(self, fold: str, feature_set: str) -> str:
        self.accessed.append("feature_scaler_hash")
        return "f" * 64 if self.tamper == "feature_scaler" else self.fold.preprocessing_hash

    def proxy_scaler(self, fold: str, feature_set: str) -> ProxyScaler:
        self.accessed.append("proxy_scaler")
        assert self.fold.proxy_scaler is not None
        if self.tamper == "proxy_scaler":
            return replace(self.fold.proxy_scaler, mean=self.fold.proxy_scaler.mean + 1.0)
        return self.fold.proxy_scaler

    def topology(self, step: int) -> TopologyRecord:
        self.accessed.append("topology")
        s = self._snap(step)
        order = node_order_sha256(s.tx_ids)
        return TopologyRecord(
            s.tx_ids, s.edge_index, s.labels, "0" * 64 if self.tamper == "node_order" else order
        )

    def features(self, fold: str, feature_set: str, step: int) -> np.ndarray:
        self.accessed.append("features")
        return self._snap(step).x

    def proxies(self, fold: str, feature_set: str, step: int) -> ProxyRecord:
        self.accessed.append("proxies")
        s = self._snap(step)
        assert s.proxies is not None
        ei, n = s.edge_index, s.n_nodes
        inc = np.bincount(ei[1], minlength=n) > 0 if ei.size else np.zeros(n, bool)
        out = np.bincount(ei[0], minlength=n) > 0 if ei.size else np.zeros(n, bool)
        r = s.proxies.copy()
        if self.tamper == "proxy_rows":
            r = r[::-1].copy()
        if self.tamper == "proxy_rows_count":
            r = r[:-1]
        if self.tamper == "masks":
            inc = ~inc
        if self.tamper == "similarity":
            r[:, 2] += 0.5
        return ProxyRecord(r, inc, out)

    def perturbation(self, ptype: str, level: float, seed: int, step: int) -> tuple[np.ndarray, str]:
        from elliptic_gnn.graphs.perturb import delete_edges, perturbation_rng, rewire_edges

        self.accessed.append("perturbation")
        s = self._snap(step)
        rng = perturbation_rng(seed, ptype, level, step)  # type: ignore[arg-type]
        res = (
            delete_edges(s.edge_index, level, rng)
            if ptype == "P1"
            else rewire_edges(s.edge_index, s.n_nodes, level, rng)
        )
        recorded = edge_index_sha256(res.edge_index)
        ei = res.edge_index
        if self.tamper == "perturbation":
            ei = ei[:, 1:]
        if self.tamper == "perturbation_nodes":
            ei = np.hstack([ei, np.array([[0], [s.n_nodes]])])
            recorded = edge_index_sha256(ei)
        return ei, recorded

    def sp_permutation(self, model_seed: int, step: int) -> tuple[np.ndarray, str]:
        from elliptic_gnn.graphs.permutation import sp_permutation

        self.accessed.append("sp_permutation")
        perm, _ = sp_permutation(model_seed, step, self._snap(step).n_nodes)
        recorded = permutation_hash(perm)
        return (perm[::-1].copy() if self.tamper == "sp_permutation" else perm), recorded
