"""Amendment v1.0.4: E2-TOPO graph construction, verification and application (synthetic repository only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import e2_topo as e2
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture


@pytest.fixture
def built(graph_repo: Path) -> Path:  # noqa: F811
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    GraphPipeline(graph_repo).build()
    return graph_repo


def test_validate_rewired_invariants() -> None:
    ei = np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
    assert all(e2.validate_rewired(ei, np.array([[0, 1, 2, 3], [2, 3, 0, 1]]), 4).values())
    checks = e2.validate_rewired(ei, np.array([[0, 0, 2, 3], [1, 2, 3, 0]]), 4)
    assert not checks["out_degree_preserved"]
    assert not e2.validate_rewired(ei, np.array([[0, 1, 2, 3], [0, 2, 3, 1]]), 4)["no_self_loops"]
    assert not e2.validate_rewired(ei, np.array([[0, 0, 2, 3], [1, 1, 3, 0]]), 4)["no_duplicate_edges"]
    assert not e2.validate_rewired(ei, np.array([[0, 1, 2], [1, 2, 3]]), 4)["edge_count_preserved"]
    assert not e2.validate_rewired(ei, np.array([[0, 1, 2, 3], [1, 2, 3, 9]]), 4)["nodes_in_range"]
    assert all(e2.validate_rewired(np.zeros((2, 0), np.int64), np.zeros((2, 0), np.int64), 3).values())


def test_build_verify_apply_and_write_once(built: Path) -> None:
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    root = built
    pipe = GraphPipeline(root)
    index_before = pipe.store.index_path.read_bytes()
    clean = {t: pipe.load_topology(t).edge_index.copy() for t in (1, 34)}
    body = e2.build_e2_graphs(root)
    assert body["status"] == "COMPLETE" and body["steps"] == list(range(1, 35))
    assert body["test_period_graphs"].startswith("not constructed")
    for rec in body["snapshots"]:
        assert rec["status"] in ("ACHIEVED", "BELOW_TARGET") and all(rec["checks"].values())
        assert 0.0 <= rec["achieved_ratio"] <= 1.0 and rec["attempts"] <= rec["attempt_budget"]
        assert rec["original_sha256"] != rec["rewired_sha256"] or rec["achieved_ratio"] == 0.0
    assert 0.0 < body["pooled_edge_weighted_achieved_ratio"] <= 1.0  # synthetic graphs may reach 1.0
    # the frozen graph store and the clean graphs are untouched
    assert pipe.store.index_path.read_bytes() == index_before
    assert all(np.array_equal(GraphPipeline(root).load_topology(t).edge_index, clean[t]) for t in clean)
    assert not list(e2.e2_dir(root).glob("seed404/snapshot_3[5-9].npz"))
    v = e2.verify_e2_graphs(root)
    assert v["passed"] and v["manifest_sha256"] == body["manifest_sha256"]
    with pytest.raises(IntegrityError, match="never overwritten"):
        e2.build_e2_graphs(root)

    @dataclass(frozen=True)
    class Snap:
        step: int
        edge_index: np.ndarray
        n_nodes: int
        proxies: Any = None

    @dataclass(frozen=True)
    class Fold:
        snapshots: tuple[Snap, ...]

    topo = pipe.load_topology(3)
    fold = Fold((Snap(3, topo.edge_index, topo.n_nodes),))
    new, info = e2.apply_e2_topology(root, fold)
    rec = next(r for r in body["snapshots"] if r["snapshot"] == 3)
    assert info["active_graph_sha256"]["3"] == rec["rewired_sha256"]
    assert new.snapshots[0].edge_index.shape == topo.edge_index.shape
    with pytest.raises(IntegrityError, match="proxy-free"):
        e2.apply_e2_topology(root, Fold((Snap(3, topo.edge_index, topo.n_nodes, proxies=np.zeros(1)),)))
    with pytest.raises(IntegrityError, match="differs from the E2-TOPO original"):
        e2.apply_e2_topology(root, Fold((Snap(3, topo.edge_index[:, ::-1], topo.n_nodes),)))
    with pytest.raises(IntegrityError, match="no E2-TOPO graph"):
        e2.apply_e2_topology(root, Fold((Snap(40, topo.edge_index, topo.n_nodes),)))
    # tampering with a stored graph is detected by verification and refused by application
    path = e2.e2_dir(root) / rec["file"]
    original = path.read_bytes()
    np.savez(path, edge_index=topo.edge_index)
    assert not e2.verify_e2_graphs(root)["passed"]
    with pytest.raises(IntegrityError, match="missing or changed"):
        e2.apply_e2_topology(root, fold)
    path.write_bytes(original)
    assert e2.verify_e2_graphs(root)["passed"]
    manifest = e2.e2_dir(root) / "e2_topo_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["pooled_edge_weighted_achieved_ratio"] = -1.0
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert "self-hash" in e2.verify_e2_graphs(root)["problems"][0]


def test_generator_failure_is_failed_without_fallback(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.graphs.perturb as perturb

    root = built
    real = perturb.rewire_edges

    def flaky(ei: np.ndarray, n: int, rho: float, rng: Any, **kw: Any) -> Any:
        if ei.shape[1] and n and rng is not None and flaky.calls == 2:  # type: ignore[attr-defined]
            flaky.calls += 1  # type: ignore[attr-defined]
            raise RuntimeError("injected generator error")
        flaky.calls += 1  # type: ignore[attr-defined]
        res = real(ei, n, rho, rng, **kw)
        if flaky.calls == 5:  # type: ignore[attr-defined]
            return replace(res, edge_index=np.vstack([res.edge_index[0], res.edge_index[0]]))  # self loops
        return res

    flaky.calls = 0  # type: ignore[attr-defined]
    monkeypatch.setattr(perturb, "rewire_edges", flaky)
    body = e2.build_e2_graphs(root, steps=(1, 2, 3, 4, 5))
    assert body["status"] == "FAILED" and len(body["failures"]) == 2
    assert [r["status"] for r in body["snapshots"]].count("FAILED") == 2
    assert not e2.verify_e2_graphs(root)["passed"]
    with pytest.raises(IntegrityError, match="no fallback"):
        e2.apply_e2_topology(root, object())
    with pytest.raises(IntegrityError, match="never overwritten"):
        e2.build_e2_graphs(root)


def test_infeasible_rewiring_reported_not_hidden(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A snapshot whose rewiring is infeasible (no admissible swap) keeps its graph and reports ratio 0."""
    import elliptic_gnn.graphs.perturb as perturb

    real = perturb.rewire_edges

    def no_swaps(ei: np.ndarray, n: int, rho: float, rng: Any, **kw: Any) -> Any:
        return real(ei, n, rho, rng, attempt_factor=0)

    monkeypatch.setattr(perturb, "rewire_edges", no_swaps)
    body = e2.build_e2_graphs(built, steps=(1, 2))
    assert body["status"] == "COMPLETE"
    assert {r["status"] for r in body["snapshots"]} == {"BELOW_TARGET"}
    assert body["pooled_edge_weighted_achieved_ratio"] == 0.0
    assert all(r["achieved_ratio"] == 0.0 and r["attempts"] == 0 for r in body["snapshots"])


def test_development_steps_only(built: Path) -> None:
    with pytest.raises(IntegrityError, match="development graphs only"):
        e2.build_e2_graphs(built, steps=(35,))
    assert e2.load_e2_manifest(built) is None
    assert e2.verify_e2_graphs(built) == {"passed": False, "problems": ["E2-TOPO manifest missing"]}
