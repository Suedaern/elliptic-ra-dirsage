"""Phase 3 graph infrastructure on synthetic graphs (no real data required)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.data.access import load_development_data
from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.artifacts import BUILDER_VERSION, GraphArtifactStore, StaleCacheError, content_hash
from elliptic_gnn.graphs.permutation import apply_permutation, permutation_hash, sp_permutation
from elliptic_gnn.graphs.perturb import (
    classify_condition,
    delete_edges,
    perturbation_rng,
    rewire_edges,
    topology_ablation_rng,
)
from elliptic_gnn.graphs.preprocessing import fit_feature_scaler, population_hash
from elliptic_gnn.graphs.proxies import compute_raw_proxies, fit_proxy_scaler
from elliptic_gnn.graphs.representations import (
    incoming_view,
    outgoing_view,
    undirected_corruption,
    undirected_stats,
    undirected_view,
)
from elliptic_gnn.graphs.snapshot import SnapshotGraph, availability_masks, build_snapshot, build_snapshots
from tests.unit.test_data_phase2 import EXPECTED, GOOD, lic_root, make_zip, synth_repo, write_dataset  # noqa: F401

UP = {
    "dataset_manifest_sha256": "a" * 64,
    "feature_mapping_sha256": "b" * 64,
    "partition_manifest_sha256": "c" * 64,
}


def chain(step: int = 3) -> SnapshotGraph:
    # transactions given in scrambled order; a(30) -> b(10) -> c(20)
    return build_snapshot(
        step, np.array([30, 10, 20]), np.array(["1", "2", "unknown"]), np.array([30, 10]), np.array([10, 20])
    )


# ---------------------------------------------------------------- snapshot construction and indexing
def test_deterministic_indexing_and_direction() -> None:
    s = chain()
    assert s.tx_ids.tolist() == [10, 20, 30]  # local index = ascending txId
    # edges: 30->10 is (2 -> 0), 10->20 is (0 -> 1); stored sorted by (source, target)
    assert s.edge_index.tolist() == [[0, 2], [1, 0]]
    assert s.labels.tolist() == [0, -1, 1]  # 10: class 2 licit, 20: unknown, 30: class 1 illicit
    assert s.in_degree.tolist() == [1, 1, 0] and s.out_degree.tolist() == [1, 0, 1]
    # incoming view aggregates at target from source; outgoing view reverses
    assert incoming_view(s.edge_index).tolist() == s.edge_index.tolist()
    assert outgoing_view(s.edge_index).tolist() == [[1, 0], [0, 2]]
    assert chain().topology_hash() == s.topology_hash()


def test_masks_and_label_codes() -> None:
    s = chain()
    assert s.labeled_mask.tolist() == [True, False, True]
    assert s.unknown_mask.tolist() == [False, True, False]
    assert s.positive_mask.tolist() == [False, False, True] and s.negative_mask.tolist() == [
        True,
        False,
        False,
    ]
    assert not np.any(s.labels[s.labeled_mask] == -1)


@pytest.mark.parametrize(
    ("ids", "cls", "src", "dst", "match"),
    [
        ([1, 1], ["1", "2"], [], [], "duplicate transaction IDs"),
        ([1, 2], ["1", "9"], [], [], "unexpected class"),
        ([1, 2], ["1", "2"], [1], [3], "cross-snapshot"),
        ([1, 2], ["1", "2"], [1], [1], "self-loop"),
        ([1, 2], ["1", "2"], [1, 1], [2, 2], "duplicate directed"),
    ],
)
def test_snapshot_integrity_errors(
    ids: list[int], cls: list[str], src: list[int], dst: list[int], match: str
) -> None:
    with pytest.raises(IntegrityError, match=match):
        build_snapshot(2, np.array(ids), np.array(cls), np.array(src), np.array(dst))


def test_locked_step_refused_and_grant_checked() -> None:
    with pytest.raises(TestAccessDenied, match="UNAUTHORIZED_EVALUATION"):
        build_snapshot(35, np.array([1]), np.array(["1"]), np.zeros(0), np.zeros(0))
    from elliptic_gnn.infrastructure.test_access import TestAccessGrant

    forged = TestAccessGrant("x", "C", "0" * 64, (), "t")
    with pytest.raises(TestAccessDenied, match="not issued"):
        build_snapshot(40, np.array([1]), np.array(["1"]), np.zeros(0), np.zeros(0), grant=forged)


def test_empty_and_single_node_graphs() -> None:
    e = build_snapshot(1, np.zeros(0, np.int64), np.zeros(0, object), np.zeros(0), np.zeros(0))
    assert e.n_nodes == 0 and e.n_edges == 0
    one = build_snapshot(1, np.array([5]), np.array(["unknown"]), np.zeros(0), np.zeros(0))
    av = one.availability()
    assert (
        av["self"].tolist() == [True]
        and av["incoming"].tolist() == [False]
        and av["outgoing"].tolist() == [False]
    )
    assert undirected_view(one.edge_index).shape == (2, 0)
    assert availability_masks(np.zeros((2, 0), np.int64), 0)["self"].size == 0


# ---------------------------------------------------------------- representations
def test_undirected_view() -> None:
    ei = np.array([[0, 1, 1], [1, 0, 2]])  # reciprocal 0<->1 plus 1->2
    u = undirected_view(ei)
    assert u.tolist() == [[0, 1, 1, 2], [1, 0, 2, 1]]
    st = undirected_stats(ei)
    assert st == {"directed_edges": 3, "undirected_arcs": 4, "undirected_pairs": 2, "collapsed_reciprocal": 2}
    assert undirected_corruption(ei, ei, 3) == 0.0
    assert undirected_corruption(ei, np.array([[0], [2]]), 3) == 1.0
    assert undirected_corruption(np.zeros((2, 0), np.int64), ei, 3) == 0.0


def test_availability_cases() -> None:
    # 0 -> 1 -> 2, node 3 isolated: 0 out only, 1 both, 2 in only, 3 neither
    ei = np.array([[0, 1], [1, 2]])
    av = availability_masks(ei, 4)
    assert av["incoming"].tolist() == [False, True, True, False]
    assert av["outgoing"].tolist() == [True, True, False, False]
    # node becoming isolated after deleting its only edge
    after = availability_masks(np.array([[1], [2]]), 4)
    assert not after["incoming"][0] and not after["outgoing"][0]


# ---------------------------------------------------------------- fold-local scaler
def blocks(seed: int = 0) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = {}
    for t in range(1, 7):
        x = rng.normal(size=(5, 3))
        x[:, 2] = 7.0  # constant feature
        out[t] = (np.arange(5) + 100 * t, x)
    return out


def test_scaler_fit_transform_and_constant() -> None:
    b = blocks()
    sc = fit_feature_scaler(
        b, fold="F1", feature_set="TX", columns=(2, 3, 4), train_steps=(1, 4), dataset_manifest_sha256="d"
    )
    train = np.vstack([b[t][1] for t in range(1, 5)])
    np.testing.assert_allclose(sc.mean, train.mean(axis=0))
    np.testing.assert_allclose(sc.var, train.var(axis=0))
    assert sc.constant.tolist() == [False, False, True] and sc.n_fit == 20
    z = sc.transform(b[5][1])
    assert z.dtype == np.float32 and np.all(z[:, 2] == 0)
    np.testing.assert_allclose(sc.transform(train).mean(axis=0)[:2], 0, atol=1e-6)
    assert sc.fit_population_sha256 == population_hash(np.concatenate([b[t][0] for t in range(1, 5)]))
    s = sc.summary()
    assert "mean" not in s and s["scaler_hash"] == sc.scaler_hash and "mean" in sc.full_record()
    with pytest.raises(IntegrityError, match="shape"):
        sc.transform(np.zeros((2, 5)))
    bad = b[5][1].copy()
    bad[0, 0] = np.nan
    with pytest.raises(IntegrityError, match="before scaling"):
        sc.transform(bad)
    with pytest.raises(IntegrityError, match="incomplete"):
        fit_feature_scaler(
            {1: b[1]},
            fold="F1",
            feature_set="TX",
            columns=(2, 3, 4),
            train_steps=(1, 4),
            dataset_manifest_sha256="d",
        )
    nb = dict(b)
    nb[2] = (b[2][0], np.full((5, 3), np.inf))
    with pytest.raises(IntegrityError, match="non-finite"):
        fit_feature_scaler(
            nb,
            fold="F1",
            feature_set="TX",
            columns=(2, 3, 4),
            train_steps=(1, 4),
            dataset_manifest_sha256="d",
        )


def test_scaler_ignores_validation_and_after_check(monkeypatch: pytest.MonkeyPatch) -> None:
    b = blocks()
    kw: dict[str, Any] = {
        "fold": "F1",
        "feature_set": "TX",
        "columns": (2, 3, 4),
        "train_steps": (1, 4),
        "dataset_manifest_sha256": "d",
    }
    mutated = {t: (ids, x * 50 if t > 4 else x) for t, (ids, x) in b.items()}
    assert fit_feature_scaler(b, **kw).scaler_hash == fit_feature_scaler(mutated, **kw).scaler_hash  # S5
    sc = fit_feature_scaler(b, **kw)
    huge = np.full((1, 3), 1e308)
    with pytest.raises(IntegrityError, match="after scaling"):
        type(sc)(**{**sc.__dict__, "var": np.array([1e-300, 1.0, 0.0])}).transform(huge)


# ---------------------------------------------------------------- proxies
def test_proxies_by_hand() -> None:
    # 0 -> 2, 1 -> 2, 2 -> 3 ; node 4 zero-norm with edge 4 -> 3
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [0.0, 0.0]])
    ei = np.array([[0, 1, 2, 4], [2, 2, 3, 3]])
    rp = compute_raw_proxies(x, ei, 5)
    s2 = np.sqrt(2)
    assert rp.values[2, 2] == pytest.approx((1 / s2 + 1 / s2) / 2)  # incoming to 2 from 0 and 1
    assert rp.values[2, 3] == pytest.approx(-1.0)  # outgoing 2 -> 3, opposite direction
    assert rp.values[3, 2] == pytest.approx((-1.0 + 0.0) / 2)  # from 2 (cos -1) and 4 (zero-norm -> 0)
    assert rp.zero_norm_pairs == 1
    assert rp.values[0, 0] == 0.0 and rp.values[2, 0] == pytest.approx(math.log1p(2))
    assert rp.values[0, 2] == 0.0 and not rp.incoming_available[0]  # empty in-neighbourhood placeholder
    assert rp.values[3, 3] == 0.0 and not rp.outgoing_available[3]
    with pytest.raises(IntegrityError, match="node count"):
        compute_raw_proxies(x, ei, 4)


def test_proxy_scaler_policy() -> None:
    x = np.random.default_rng(1).normal(size=(6, 3))
    ei = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    rp = compute_raw_proxies(x, ei, 6)
    ps = fit_proxy_scaler([rp], fold="F1", feature_set="TX", train_steps=(1, 1))
    assert ps.n_fit == (6, 6, 4, 4)  # degrees: all nodes; similarities: nodes with that neighbourhood
    np.testing.assert_allclose(ps.mean[2], rp.values[rp.incoming_available, 2].mean())
    z = ps.transform(rp)
    assert z.dtype == np.float32
    assert np.all(z[~rp.incoming_available, 2] == 0) and np.all(z[~rp.outgoing_available, 3] == 0)
    assert ps.summary()["proxy_scaler_hash"] == ps.scaler_hash
    iso = compute_raw_proxies(x, np.zeros((2, 0), np.int64), 6)
    with pytest.raises(IntegrityError, match="empty proxy fit population"):
        fit_proxy_scaler([iso], fold="F1", feature_set="TX", train_steps=(1, 1))


def test_proxy_scaler_constant_and_nonfinite() -> None:
    x = np.ones((3, 2))
    ei = np.array([[0, 1], [1, 2]])
    rp = compute_raw_proxies(x, ei, 3)
    ps = fit_proxy_scaler([rp], fold="F1", feature_set="TX", train_steps=(1, 1))
    assert np.all(ps.std > 0)
    with pytest.raises(IntegrityError, match="non-finite normalised"):
        type(ps)(ps.fold, ps.feature_set, ps.train_steps, ps.mean, np.zeros(4) * np.nan, ps.n_fit).transform(
            rp
        )


# ---------------------------------------------------------------- SP permutation
def test_sp_permutation_deterministic_and_joint() -> None:
    p1, s1 = sp_permutation(42, 7, 50)
    p2, s2 = sp_permutation(42, 7, 50)
    assert np.array_equal(p1, p2) and s1 == s2 and sorted(p1.tolist()) == list(range(50))
    assert not np.array_equal(p1, sp_permutation(42, 8, 50)[0]) and not np.array_equal(
        p1, sp_permutation(123, 7, 50)[0]
    )
    r = np.arange(200, dtype=np.float32).reshape(50, 4)
    rp = apply_permutation(r, p1)
    assert all(np.array_equal(rp[v], r[p1[v]]) for v in range(50))  # whole vector moves together
    assert permutation_hash(p1) == permutation_hash(p2)
    with pytest.raises(ValueError, match="length"):
        apply_permutation(r, p1[:10])


# ---------------------------------------------------------------- P1 / P2
def random_graph(n: int = 60, e: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keys = set()
    while len(keys) < e:
        a, b = rng.integers(0, n, 2)
        if a != b:
            keys.add((int(a), int(b)))
    k = np.array(sorted(keys)).T
    return k.astype(np.int64)


def test_p1_deletion() -> None:
    ei = random_graph()
    orig = ei.copy()
    r = delete_edges(ei, 0.25, perturbation_rng(101, "P1", 0.25, 3))
    assert r.edge_index.shape[1] == 150 and r.removed_original == 50 and r.target_reached
    assert np.array_equal(ei, orig)  # original immutable
    kept = set(map(tuple, r.edge_index.T.tolist()))
    deleted = set(map(tuple, ei[:, r.deleted_index].T.tolist()))
    assert kept.isdisjoint(deleted) and len(kept | deleted) == 200
    r0 = delete_edges(ei, 0.0, perturbation_rng(101, "P1", 0.0, 3))
    assert np.array_equal(r0.edge_index, ei)
    r2 = delete_edges(ei, 0.25, perturbation_rng(101, "P1", 0.25, 3))
    assert np.array_equal(r.edge_index, r2.edge_index)  # reproducible
    assert not np.array_equal(
        r.edge_index, delete_edges(ei, 0.25, perturbation_rng(202, "P1", 0.25, 3)).edge_index
    )


def test_p2_degree_preservation_and_ratio() -> None:
    ei = random_graph()
    orig = ei.copy()
    r = rewire_edges(ei, 60, 0.5, perturbation_rng(101, "P2", 0.5, 3))
    assert r.degree_preserved and r.target_reached
    assert np.array_equal(np.bincount(r.edge_index[0], minlength=60), np.bincount(ei[0], minlength=60))
    assert np.array_equal(np.bincount(r.edge_index[1], minlength=60), np.bincount(ei[1], minlength=60))
    assert not np.any(r.edge_index[0] == r.edge_index[1])
    assert np.unique(r.edge_index[0] * 60 + r.edge_index[1]).size == 200
    true_removed = len(set(map(tuple, ei.T.tolist())) - set(map(tuple, r.edge_index.T.tolist())))
    assert true_removed == r.removed_original and r.achieved >= 0.5  # ratio from edge sets, not swap count
    assert np.array_equal(ei, orig)
    assert np.array_equal(
        r.edge_index, rewire_edges(ei, 60, 0.5, perturbation_rng(101, "P2", 0.5, 3)).edge_index
    )
    assert np.array_equal(rewire_edges(ei, 60, 0.0, perturbation_rng(1, "P2", 0.0, 1)).edge_index, ei)


def test_p2_rejections_and_bounded_attempts() -> None:
    # star-like constrained graph: 0 -> {1,2,3}; swaps produce duplicates or no change -> target unreachable
    ei = np.array([[0, 0, 0], [1, 2, 3]])
    r = rewire_edges(ei, 4, 0.5, perturbation_rng(101, "P2", 0.5, 1))
    assert r.attempts == 300 and r.accepted == 0 and not r.target_reached  # bounded: 100 * |E|
    assert r.rejected["no_change"] + r.rejected["same_edge"] == 300 and r.degree_preserved
    # 2-cycle: (0->1, 1->0) swap would create self-loops
    loop = rewire_edges(np.array([[0, 1], [1, 0]]), 2, 0.5, perturbation_rng(1, "P2", 0.5, 1))
    assert loop.rejected["self_loop"] > 0 and loop.accepted == 0
    dup = rewire_edges(np.array([[0, 1, 0], [2, 3, 3]]), 4, 1.0, perturbation_rng(3, "P2", 1.0, 1))
    assert dup.rejected["duplicate"] + dup.rejected["no_change"] + dup.rejected["same_edge"] > 0
    empty = rewire_edges(np.zeros((2, 0), np.int64), 3, 0.5, perturbation_rng(1, "P2", 0.5, 1))
    assert empty.attempts == 0 and empty.achieved == 0.0 and empty.degree_preserved


def test_condition_classification() -> None:
    ei = random_graph()
    ok = {t: rewire_edges(ei, 60, 0.25, perturbation_rng(101, "P2", 0.25, t)) for t in (1, 2)}
    assert classify_condition("P2", 0.25, 101, ok).status == "ACHIEVED"
    star = rewire_edges(np.array([[0, 0, 0], [1, 2, 3]]), 4, 0.25, perturbation_rng(1, "P2", 0.25, 9))
    partial = {**ok, 9: star}
    c = classify_condition("P2", 0.25, 101, partial)
    assert c.status == "PARTIAL" and c.snapshots_missing_target == (9,)
    failed = classify_condition("P2", 0.25, 101, {9: star})
    assert failed.status == "FAILED_REWIRING" and failed.pooled_achieved == 0.0
    assert classify_condition("P2", 0.25, 1, {}).status == "ACHIEVED"


def test_topology_ablation_stream_is_separate() -> None:
    a = topology_ablation_rng(42, 3).integers(0, 10**9)
    b = perturbation_rng(42, "P2", 1.0, 3).integers(0, 10**9)
    assert a != b and topology_ablation_rng(42, 3).integers(0, 10**9) == a


# ---------------------------------------------------------------- artifact store
def test_artifact_store_cache_and_integrity(tmp_path: Path) -> None:
    store = GraphArtifactStore(tmp_path, UP)
    k = store.key(kind="features", fold="F1", feature_set="TX", snapshot=3, scaler_hash="s1")
    arrays = {"x": np.arange(6, dtype=np.float32).reshape(2, 3)}
    e = store.save("features/F1/TX/snapshot_03.npz", arrays, k)
    assert e["content_sha256"] == content_hash(arrays) and store.written == 1
    store.save("features/F1/TX/snapshot_03.npz", arrays, k)
    assert store.reused == 1  # cache reuse
    loaded = store.load("features/F1/TX/snapshot_03.npz", k)
    assert np.array_equal(loaded["x"], arrays["x"])
    with pytest.raises(StaleCacheError, match="different key"):  # S10: wrong fold / scaler key
        store.load(
            "features/F1/TX/snapshot_03.npz",
            store.key(kind="features", fold="F3", feature_set="TX", snapshot=3, scaler_hash="s1"),
        )
    with pytest.raises(StaleCacheError, match="refusing"):  # stale: same path, other scaler
        store.save(
            "features/F1/TX/snapshot_03.npz",
            arrays,
            store.key(kind="features", fold="F1", feature_set="TX", snapshot=3, scaler_hash="s2"),
        )
    store.flush_index()
    store2 = GraphArtifactStore(tmp_path, UP)
    assert store2.verify_all() == [] and store2.disk_usage() > 0
    p = store.base / "features/F1/TX/snapshot_03.npz"
    p.write_bytes(p.read_bytes()[:-3] + b"xyz")
    assert any("hash mismatch" in x for x in store2.verify_all())
    with pytest.raises(StaleCacheError, match="hash mismatch"):
        store2.load("features/F1/TX/snapshot_03.npz", k)
    with pytest.raises(StaleCacheError, match="not in index"):
        store2.load("nope.npz", k)
    p.unlink()
    assert any("missing" in x for x in store2.verify_all())


def test_artifact_store_versioning_and_key_validation(tmp_path: Path) -> None:
    a = GraphArtifactStore(tmp_path, UP)
    b = GraphArtifactStore(tmp_path, {**UP, "dataset_manifest_sha256": "d" * 64})
    assert a.base != b.base and BUILDER_VERSION in json.dumps(a.key(kind="topology"))
    with pytest.raises(ValueError, match="upstream"):
        GraphArtifactStore(tmp_path, {"x": "y"})
    with pytest.raises(ValueError, match="unknown"):
        a.key(kind="topology", bogus=1)
    with pytest.raises(ValueError, match="reserved"):
        a.save("x.npz", {"__meta__": np.zeros(1)}, a.key(kind="topology"))


def test_artifact_content_tamper_detected(tmp_path: Path) -> None:
    import io

    store = GraphArtifactStore(tmp_path, UP)
    k = store.key(kind="topology", snapshot=1)
    store.save("t.npz", {"a": np.arange(3)}, k)
    p = store.base / "t.npz"
    with np.load(p, allow_pickle=False) as z:
        meta = z["__meta__"]
    buf = io.BytesIO()
    np.savez(buf, __meta__=meta, a=np.arange(3) + 1)  # same embedded key, different content
    p.write_bytes(buf.getvalue())
    import hashlib

    store.index["t.npz"]["file_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(StaleCacheError, match="content hash"):
        store.load("t.npz", k)


# ---------------------------------------------------------------- access boundary
def test_graphs_package_never_imports_raw_reader() -> None:
    pkg = Path(__file__).resolve().parents[2] / "src" / "elliptic_gnn" / "graphs"
    offenders = []
    for f in pkg.glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("elliptic_gnn.data.reader")
            ):
                offenders.append(f.name)
            if isinstance(node, ast.Import) and any(
                a.name.startswith("elliptic_gnn.data.reader") for a in node.names
            ):
                offenders.append(f.name)
            if isinstance(node, ast.Name) and node.id in {
                "read_dataset",
                "read_features",
                "read_features_until",
            }:
                offenders.append(f.name)
    assert offenders == []


def test_build_snapshots_requires_development_view(tmp_path: Path) -> None:
    from elliptic_gnn.data.access import development_view
    from elliptic_gnn.data.reader import read_dataset

    ds = read_dataset(write_dataset(tmp_path / "raw"))
    with pytest.raises(TestAccessDenied):
        build_snapshots(ds)  # type: ignore[arg-type]
    view = development_view(ds.features, ds.classes, ds.edges)
    forged = type(view)(ds.features, ds.classes, ds.edges, 34)
    with pytest.raises(TestAccessDenied, match="locked-period rows"):
        build_snapshots(forged)
    snaps = build_snapshots(view)
    assert sorted(snaps) == list(range(1, 35)) and all(
        s.n_nodes == 4 and s.n_edges == 3 for s in snaps.values()
    )


# ---------------------------------------------------------------- end-to-end on a synthetic repository
@pytest.fixture
def graph_repo(synth_repo: Path) -> Path:  # noqa: F811 - imported fixture
    from elliptic_gnn.data.pipeline import Phase2Pipeline

    p2 = Phase2Pipeline(synth_repo)
    p2.validate()
    p2.build_manifest()
    p2.feature_mapping()
    p2.split_validate()
    p2.eda()
    return synth_repo


def test_load_development_data_boundary(graph_repo: Path) -> None:
    log = graph_repo / "artifacts/manifests/test_access_audit.jsonl"
    view = load_development_data(graph_repo, purpose="test")
    assert int(view.features["c1"].max()) == 34 and len(view.features) == 136
    with pytest.raises(TestAccessDenied):
        load_development_data(graph_repo, purpose="test", max_step=35)
    events = [json.loads(x) for x in log.read_text().splitlines() if '"development_access"' in x]
    assert [e["outcome"] for e in events][-2:] == ["granted", "refused_locked_step"]
    with (graph_repo / "data/raw/elliptic/elliptic_txs_classes.csv").open("a") as fh:
        fh.write("1,1\n")
    with pytest.raises(IntegrityError, match="integrity"):
        load_development_data(graph_repo, purpose="tampered")
    assert '"refused_integrity"' in log.read_text()


def test_graph_pipeline_end_to_end(graph_repo: Path) -> None:
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    pipe = GraphPipeline(graph_repo)
    out = pipe.build()
    assert out["construction"]["totals"]["snapshots"] == 34 and out["construction"]["totals"]["nodes"] == 136
    assert out["construction"]["original_topology_unchanged_after_perturbation"]
    again = GraphPipeline(graph_repo).build()
    assert (
        again["resources"]["artifacts_written"] == 0 and again["resources"]["artifacts_reused_from_cache"] > 0
    )
    val = pipe.validate()
    assert val["status"] == "PASSED", [k for k, v in val["checks"].items() if not v]
    sent = pipe.leakage_check()
    assert sent["status"] == "PASSED", {k: v for k, v in sent["sentinels"].items() if not v["passed"]}
    pm = json.loads(
        (graph_repo / "artifacts/manifests/graphs/perturbation_manifest.json").read_text(encoding="utf-8")
    )
    statuses = {c["status"] for c in pm["conditions"] if c["ptype"] == "P2"}
    assert statuses <= {"ACHIEVED", "PARTIAL", "FAILED_REWIRING"}
    # every condition carries an explicit status; unattainable targets are tested on constrained graphs above
    assert len(pm["conditions"]) == 2 * 3 * 3
    assert all(r["degree_preserved"] for r in pm["records"] if r["ptype"] == "P2")
    st = pipe.status()
    assert st["artifacts_in_index"] > 0 and all(st["manifests"].values())
    with pytest.raises(TestAccessDenied):
        pipe.refuse_test_graph()
    sp = json.loads(
        (graph_repo / "artifacts/manifests/graphs/sp_permutation_manifest.json").read_text(encoding="utf-8")
    )
    assert len(sp["entries"]) == 5 * 34
    # committed scaler manifest carries no per-feature statistics
    sm = json.loads(
        (graph_repo / "artifacts/manifests/graphs/scaler_manifest.json").read_text(encoding="utf-8")
    )
    assert all("mean" not in s and "var" not in s for s in sm["scalers"])


def test_graph_pipeline_stale_scaler_record(graph_repo: Path) -> None:
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    pipe = GraphPipeline(graph_repo)
    pipe.build()
    rec = pipe.store.base / "scalers" / "F1_TX.json"
    d = json.loads(rec.read_text(encoding="utf-8"))
    d["scaler_hash"] = "0" * 64
    rec.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(StaleCacheError, match="scaler record"):
        GraphPipeline(graph_repo).build()


def test_cli_graph_commands(graph_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_NOT_IMPLEMENTED, EXIT_OK, main

    r = ["--root", str(graph_repo)]
    assert main([*r, "graph", "build"]) == EXIT_OK
    for cmd in ("status", "validate", "manifest", "proxies", "perturb", "leakage-check"):
        assert main([*r, "graph", cmd]) == EXIT_OK, cmd
    assert main([*r, "graph", "build", "--include-test"]) == EXIT_FAILED  # refused (TestAccessDenied)
    idx = next((graph_repo / "artifacts/graphs").glob("*/index.json"))
    first = next(iter(json.loads(idx.read_text(encoding="utf-8"))))
    (idx.parent / first).write_bytes(b"tampered")
    assert main([*r, "graph", "manifest"]) == EXIT_FAILED
    assert main([*r, "graph", "validate"]) == EXIT_FAILED
    for cmd in ("train", "optimize", "evaluate"):
        assert main([cmd]) == EXIT_NOT_IMPLEMENTED
    capsys.readouterr()


def test_cli_leakage_failure_exit(
    graph_repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from elliptic_gnn.cli.main import EXIT_FAILED, main
    from elliptic_gnn.graphs import sentinels

    assert main(["--root", str(graph_repo), "graph", "build"]) == 0
    monkeypatch.setattr(
        sentinels, "s11_unknown_exclusion", lambda snaps: {"passed": False, "detail": "forced"}
    )
    assert main(["--root", str(graph_repo), "graph", "leakage-check"]) == EXIT_FAILED
    capsys.readouterr()


def test_sentinel_negative_paths(graph_repo: Path) -> None:
    from elliptic_gnn.graphs import sentinels as sn
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    pipe = GraphPipeline(graph_repo)
    pipe.build()
    snaps = {t: pipe.load_topology(t) for t in range(1, 35)}
    # S1 with a development ID inside the test list
    bad = sn.s1_temporal_isolation(snaps, np.array([snaps[1].tx_ids[0]]), list(pipe.store.index.values()))
    assert not bad["passed"]
    # S2 with a wrong fit population
    sm = {(s["fold"], s["feature_set"]): dict(s) for s in pipe._read("scaler_manifest.json")["scalers"]}
    sm[("F1", "TX")]["fit_population_count"] = 1
    sm[("F2", "TX")]["train_steps"] = [1, 99]
    assert not sn.s2_fold_isolation(sm, snaps, pipe.tp)["passed"]
    # S7 with a changed topology record
    cm = pipe._read("graph_construction_manifest.json")
    cm["snapshots"][0]["topology_sha256"] = "0" * 64
    assert not sn.s7_graph_integrity(cm, snaps)["passed"]
    # S11 with a corrupted labelled mask
    t1 = snaps[1]
    corrupted = {1: SnapshotGraph(1, t1.tx_ids, t1.edge_index, np.array([1, 0, -1, 2], dtype=np.int8))}
    assert not sn.s11_unknown_exclusion(corrupted)["passed"]

    # S10 when substitution is not detected
    class Lax:
        def load(self, rel: str, key: dict[str, Any]) -> dict[str, Any]:
            return {}

        def key(self, **kw: Any) -> dict[str, Any]:
            return kw

    lax = type("P", (), {"store": Lax(), "_scaler_hashes": lambda self: ({("F3", "TX"): "h"}, {})})()
    assert not sn.s10_cross_fold_cache(lax)["passed"]  # type: ignore[arg-type]


def test_read_features_until_filters_and_errors(tmp_path: Path) -> None:
    from elliptic_gnn.data.reader import RawDataError, read_features_until

    d = write_dataset(tmp_path / "raw")
    f = d / "elliptic_txs_features.csv"
    df, discarded = read_features_until(f, 34, chunksize=7)
    assert int(df["c1"].max()) == 34 and len(df) == 136 and discarded == 60
    assert df["c0"].dtype == np.int64
    lines = f.read_text().splitlines()
    (tmp_path / "h.csv").write_text("txId,step\n" + "\n".join(lines) + "\n")
    with pytest.raises(RawDataError, match="header"):
        read_features_until(tmp_path / "h.csv", 34)
    bad_step = lines.copy()
    bad_step[3] = bad_step[3].replace(",1,", ",x,", 1)
    (tmp_path / "s.csv").write_text("\n".join(bad_step) + "\n")
    with pytest.raises(RawDataError, match="not plain decimal"):
        read_features_until(tmp_path / "s.csv", 34)
    bad_id = lines.copy()
    bad_id[3] = "1.5" + bad_id[3][bad_id[3].index(",") :]
    (tmp_path / "i.csv").write_text("\n".join(bad_id) + "\n")
    with pytest.raises(RawDataError, match="not plain decimal"):
        read_features_until(tmp_path / "i.csv", 34)
    (tmp_path / "m.csv").write_text("\n".join([*lines[:5], lines[5] + ",1,2"]) + "\n")
    with pytest.raises(RawDataError, match="malformed"):
        read_features_until(tmp_path / "m.csv", 34)
    assert read_features_until(f, 0)[0].empty
