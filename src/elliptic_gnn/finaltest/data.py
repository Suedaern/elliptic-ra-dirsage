"""Locked-test data path (amendment v1.0.5; FINAL_TEST_EXECUTION_GUIDE.md §3).

Fail closed: every function that touches test-period data requires a live :class:`TestAccessGrant` issued by
the
single-campaign lock (:func:`assert_test_access`); every access, granted or denied, is appended to the test-
access
audit log. Development adapters and sources keep refusing steps >= 35 (unchanged).

* :func:`load_test_view` reads the raw files after verifying the dataset manifest and keeps test rows (steps
  35-49)
  and edges whose endpoints are both test transactions; no development row is returned.
* :func:`build_test_graphs` builds the test snapshots with the frozen graph construction (``build_snapshot``
  with the
  grant), applies the **F3 training-only** feature scalers (TX 21, LOCAL 93, FULL 165 columns; transaction
  ID and
  time step are never features) and the F3 training proxy scalers (float64 path, one float32 conversion).
  Nothing is
  fitted on test data; class weights, scalers, thresholds and probabilities are never updated.
* :func:`build_e2_test_graphs` applies the frozen E2-TOPO rule to steps 35-49 (seed 404, target 1.0, 100 x |E|
  attempts, one shared realisation; BELOW_TARGET / FAILED reported, no fallback).
* :func:`build_test_perturbations` generates the 18 frozen P1/P2 conditions on steps 35-49 (shared by all
  models;
  ACHIEVED / PARTIAL / FAILED_REWIRING by ``classify_condition``; no snapshot omitted).
* :func:`test_fold` assembles one evaluation fold on an active graph condition, recomputing proxies on the
  active
  graph with the training proxy scaler. The frozen model code evaluates it through its evaluation split (named
  ``val`` in ``models``; disclosed in AMENDMENT_IMPLEMENTATION_v1.0.5.md); provenance
  ``finaltest:<campaign>``.

Artifacts are write-once under ``artifacts/finaltest/<campaign>/graphs/`` (git-ignored) with hash manifests.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError, TestAccessDenied

__all__ = [
    "TEST_STEPS",
    "TestView",
    "build_e2_test_graphs",
    "build_test_graphs",
    "build_test_perturbations",
    "graph_root",
    "load_test_view",
    "test_fold",
    "verify_test_graphs",
]

TEST_STEPS = tuple(range(35, 50))
FEATURE_SETS = ("TX", "LOCAL", "FULL")
LEVELS = (0.1, 0.25, 0.5)
REALISATIONS = (101, 202, 303)


@dataclass(frozen=True)
class TestView:
    __test__ = False
    features: Any
    classes: Any
    edges: Any


def graph_root(campaign_id: str) -> str:
    return f"artifacts/finaltest/{campaign_id}/graphs"


def _audit(root: Path, entry: dict[str, Any]) -> None:
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.infrastructure.paths import audit_log_path

    cfg = load_research_config(Path(root) / "configs" / "project.yaml")
    log = audit_log_path(Path(root), cfg.test_access.audit_log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"ts": datetime.now(tz=UTC).isoformat(timespec="seconds"), **entry}, sort_keys=True)
            + "\n"
        )


def _require(root: Path, grant: Any, purpose: str) -> None:
    from elliptic_gnn.infrastructure.test_access import assert_test_access

    try:
        assert_test_access(grant)
    except TestAccessDenied as exc:
        _audit(
            root,
            {
                "event": "final_test_data_access",
                "outcome": "denied",
                "reason_code": exc.reason_code,
                "purpose": purpose,
            },
        )
        raise


def load_test_view(root: Path, grant: Any, *, purpose: str) -> TestView:
    """Test rows (steps 35-49) and test-internal edges, only under a live grant."""
    import pandas as pd

    from elliptic_gnn.data.manifest import verify_manifest
    from elliptic_gnn.data.reader import (
        CLASSES_FILE,
        EDGES_FILE,
        FEATURES_FILE,
        read_classes,
        read_edges,
        read_features,
    )

    root = Path(root)
    _require(root, grant, purpose)
    problems = verify_manifest(root / "data" / "manifests" / "dataset_manifest.json", root)
    if problems:
        raise IntegrityError(f"dataset integrity check failed: {problems}")
    raw = root / "data" / "raw" / "elliptic"
    feats, _, fi = read_features(raw / FEATURES_FILE)
    classes, _, ci = read_classes(raw / CLASSES_FILE)
    edges, _, ei = read_edges(raw / EDGES_FILE)
    if fi or ci or ei:
        raise IntegrityError(f"parse issues: {(fi + ci + ei)[:3]}")
    test = feats.loc[(feats["c1"] >= TEST_STEPS[0]) & (feats["c1"] <= TEST_STEPS[-1])]
    ids = pd.Index(test["c0"])
    view = TestView(
        test,
        classes.loc[classes["txId"].isin(ids)],
        edges.loc[edges["src"].isin(ids) & edges["dst"].isin(ids)],
    )
    _audit(
        root,
        {
            "event": "final_test_data_access",
            "outcome": "granted",
            "purpose": purpose,
            "campaign_id": grant.campaign_id,
            "steps": [TEST_STEPS[0], TEST_STEPS[-1]],
            "grants_training": False,
        },
    )
    return view


# ---------------------------------------------------------------- write-once store
def _npz(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def _save(base: Path, rel: str, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    from elliptic_gnn.infrastructure.atomic import atomic_write_bytes

    data = _npz(arrays)
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, data, overwrite=False)
    return {"file": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _load(base: Path, entry: dict[str, Any]) -> dict[str, np.ndarray]:
    path = base / entry["file"]
    data = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise IntegrityError(f"test graph artifact {entry['file']} missing or changed")
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}


def _write_manifest(base: Path, name: str, body: dict[str, Any]) -> dict[str, Any]:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    body = dict(body)
    body["manifest_sha256"] = config_hash(body)
    atomic_write_json(base / name, body, overwrite=False)
    return body


def read_manifest(root: Path, campaign_id: str, name: str) -> dict[str, Any] | None:
    path = Path(root) / graph_root(campaign_id) / name
    if not path.is_file():
        return None
    body = json.loads(path.read_text(encoding="utf-8"))
    if config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) != body.get("manifest_sha256"):
        raise IntegrityError(f"{name}: manifest self-hash mismatch")
    return dict(body)


def _scalers(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """F3 training-only feature and proxy scalers (rebuilt from their records; hashes verified)."""
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.models.pipeline_source import rebuild_feature_scaler, rebuild_proxy_scaler

    pipe = GraphPipeline(Path(root))
    sm = {s["feature_set"]: s for s in pipe._read("scaler_manifest.json")["scalers"] if s["fold"] == "F3"}
    pm = {
        p["feature_set"]: p
        for p in pipe._read("proxy_scaler_manifest.json")["proxy_scalers"]
        if p["fold"] == "F3"
    }
    fsc, psc = {}, {}
    for fs in FEATURE_SETS:
        rec = json.loads((pipe.store.base / "scalers" / f"F3_{fs}.json").read_text(encoding="utf-8"))
        if rec["scaler_hash"] != sm[fs]["scaler_hash"]:
            raise IntegrityError(f"F3/{fs} scaler record differs from the scaler manifest")
        fsc[fs] = rebuild_feature_scaler(rec)
        psc[fs] = rebuild_proxy_scaler(pm[fs])
        if list(fsc[fs].train_steps) != [1, 28] or list(psc[fs].train_steps) != [1, 28]:
            raise IntegrityError(f"F3/{fs} scalers are not the training-only (steps 1-28) scalers")
    return fsc, psc


def build_test_graphs(root: Path, campaign_id: str, grant: Any) -> dict[str, Any]:
    """Clean test snapshots 35-49, features of TX/LOCAL/FULL and proxies (frozen F3 training scalers)."""
    from elliptic_gnn.data.feature_mapping import feature_columns
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.graphs.proxies import compute_raw_proxies
    from elliptic_gnn.graphs.snapshot import build_snapshot
    from elliptic_gnn.models.data import edge_index_sha256

    root = Path(root)
    base = root / graph_root(campaign_id)
    if (base / "test_graph_manifest.json").exists():
        raise IntegrityError("test graphs exist; they are built once")
    view = load_test_view(root, grant, purpose=f"final test graph construction {campaign_id}")
    pipe = GraphPipeline(root)
    fsc, psc = _scalers(root)
    f = view.features.set_index("c0")
    cls_of = view.classes.set_index("txId")["class"]
    cols = [f"c{k}" for k in range(2, 167)]
    per = []
    for t in TEST_STEPS:
        rows = view.features.loc[view.features["c1"] == t]
        ids = rows["c0"].to_numpy(dtype=np.int64)
        e = view.edges.loc[view.edges["src"].isin(ids)]
        snap = build_snapshot(
            t,
            ids,
            cls_of.loc[ids].to_numpy(),
            e["src"].to_numpy(),  # strict, as for development
            e["dst"].to_numpy(),
            grant=grant,
        )
        raw = f.loc[snap.tx_ids, cols].to_numpy(dtype=np.float64)
        rec: dict[str, Any] = {
            "step": t,
            "nodes": snap.n_nodes,
            "edges": snap.n_edges,
            "edge_sha256": edge_index_sha256(snap.edge_index),
            "node_order_sha256": snap.node_order_hash(),
            "topology": _save(
                base,
                f"topology/snapshot_{t:02d}.npz",
                {"tx_ids": snap.tx_ids, "edge_index": snap.edge_index, "labels": snap.labels},
            ),
            "features": {},
        }
        for fs in FEATURE_SETS:
            idx = [c - 2 for c in feature_columns(fs, pipe.tx)]  # type: ignore[arg-type]
            block = raw[:, idx]
            x32, x64 = fsc[fs].transform(block), fsc[fs].transform64(block)
            rp = compute_raw_proxies(x64, snap.edge_index, snap.n_nodes)
            r = psc[fs].transform(rp)
            rec["features"][fs] = _save(
                base,
                f"features/{fs}/snapshot_{t:02d}.npz",
                {
                    "x": x32,
                    "x64": x64,
                    "r": r.astype(np.float32),
                    "incoming_available": rp.incoming_available,
                    "outgoing_available": rp.outgoing_available,
                },
            )
            if not (np.isfinite(x32).all() and np.isfinite(r).all()):
                raise IntegrityError(f"step {t}/{fs}: non-finite test features or proxies")
        per.append(rec)
    return _write_manifest(
        base,
        "test_graph_manifest.json",
        {
            "schema_id": "final-test-graph-manifest/v1",
            "campaign_id": campaign_id,
            "steps": list(TEST_STEPS),
            "feature_scalers": {fs: fsc[fs].scaler_hash for fs in FEATURE_SETS},
            "proxy_scalers": {fs: psc[fs].scaler_hash for fs in FEATURE_SETS},
            "fitted_on_test": False,
            "edge_index_convention": "row 0 = source, row 1 = target (original direction)",
            "snapshots": per,
        },
    )


def _topology(root: Path, campaign_id: str) -> tuple[dict[str, Any], dict[int, dict[str, np.ndarray]]]:
    base = Path(root) / graph_root(campaign_id)
    man = read_manifest(root, campaign_id, "test_graph_manifest.json")
    if man is None:
        raise IntegrityError("test graphs missing")
    return man, {r["step"]: _load(base, r["topology"]) for r in man["snapshots"]}


def build_e2_test_graphs(root: Path, campaign_id: str, grant: Any) -> dict[str, Any]:
    """Frozen E2-TOPO rule on the test snapshots (one shared realisation)."""
    from elliptic_gnn.experiments.e2_topo import E2_SEED, E2_TARGET, validate_rewired
    from elliptic_gnn.graphs.perturb import perturbation_rng, rewire_edges
    from elliptic_gnn.models.data import edge_index_sha256

    root = Path(root)
    _require(root, grant, f"final test E2 graphs {campaign_id}")
    base = root / graph_root(campaign_id)
    if (base / "e2_test_manifest.json").exists():
        raise IntegrityError("E2 test graphs exist; they are built once")
    man, topo = _topology(root, campaign_id)
    recs, failed = [], []
    for t in TEST_STEPS:
        ei, n = topo[t]["edge_index"], int(topo[t]["tx_ids"].size)
        rec: dict[str, Any] = {
            "snapshot": t,
            "n_edges": int(ei.shape[1]),
            "original_sha256": edge_index_sha256(ei),
        }
        try:
            res = rewire_edges(ei, n, E2_TARGET, perturbation_rng(E2_SEED, "P2", E2_TARGET, t))
            checks = validate_rewired(ei, res.edge_index, n)
        except Exception as exc:
            recs.append(rec | {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
            failed.append(t)
            continue
        if not all(checks.values()):
            recs.append(rec | {"status": "FAILED", "checks": checks})
            failed.append(t)
            continue
        recs.append(
            rec
            | {
                "status": "ACHIEVED" if res.target_reached else "BELOW_TARGET",
                "achieved_ratio": float(res.achieved),
                "attempts": int(res.attempts),
                "attempt_budget": 100 * int(ei.shape[1]),
                "accepted_swaps": int(res.accepted),
                "rewired_sha256": edge_index_sha256(res.edge_index),
                "checks": checks,
                "artifact": _save(base, f"e2/snapshot_{t:02d}.npz", {"edge_index": res.edge_index}),
            }
        )
    ok = [r for r in recs if r["status"] != "FAILED"]
    edges = sum(r["n_edges"] for r in ok)
    body = _write_manifest(
        base,
        "e2_test_manifest.json",
        {
            "schema_id": "final-test-e2-manifest/v1",
            "campaign_id": campaign_id,
            "status": "FAILED" if failed else "COMPLETE",
            "failures": failed,
            "rule": "perturbation_rng(404, 'P2', 1.0, t); target 1.0; 100 x |E| attempts",
            "pooled_edge_weighted_achieved_ratio": sum(r["achieved_ratio"] * r["n_edges"] for r in ok) / edges
            if edges
            else 0.0,
            "snapshots": recs,
            "test_graph_manifest_sha256": man["manifest_sha256"],
        },
    )
    if failed:
        raise IntegrityError(f"E2 test graph construction FAILED at steps {failed} (no fallback)")
    return body


def build_test_perturbations(root: Path, campaign_id: str, grant: Any) -> dict[str, Any]:
    """The 18 frozen P1/P2 conditions on the test snapshots, shared by every model."""
    from elliptic_gnn.graphs.perturb import classify_condition, delete_edges, perturbation_rng, rewire_edges
    from elliptic_gnn.models.data import edge_index_sha256

    root = Path(root)
    _require(root, grant, f"final test perturbations {campaign_id}")
    base = root / graph_root(campaign_id)
    if (base / "test_perturbation_manifest.json").exists():
        raise IntegrityError("test perturbations exist; they are built once")
    man, topo = _topology(root, campaign_id)
    records, conditions = [], []
    for ptype in ("P1", "P2"):
        for lv in LEVELS:
            for seed in REALISATIONS:
                results = {}
                for t in TEST_STEPS:
                    ei, n = topo[t]["edge_index"], int(topo[t]["tx_ids"].size)
                    rng = perturbation_rng(seed, ptype, lv, t)
                    res = delete_edges(ei, lv, rng) if ptype == "P1" else rewire_edges(ei, n, lv, rng)
                    results[t] = res
                    records.append(
                        {
                            "ptype": ptype,
                            "level": lv,
                            "seed": seed,
                            "step": t,
                            "n_edges_original": res.n_original,
                            "n_edges_perturbed": int(res.edge_index.shape[1]),
                            "realised_ratio": res.achieved,
                            "target_reached": res.target_reached,
                            "attempts": res.attempts,
                            "edge_sha256": edge_index_sha256(res.edge_index),
                            "artifact": _save(
                                base,
                                f"perturbations/{ptype}/rho{round(lv * 1000):03d}/seed{seed}/"
                                f"snapshot_{t:02d}.npz",
                                {"edge_index": res.edge_index},
                            ),
                        }
                    )
                c = classify_condition(ptype, lv, seed, results)
                conditions.append(
                    {
                        "condition": f"{ptype}/rho={lv}/seed={seed}",
                        "ptype": ptype,
                        "level": lv,
                        "seed": seed,
                        "status": c.status,
                        "pooled_realised_ratio": c.pooled_achieved,
                        "min_realised_ratio": c.min_achieved,
                        "max_realised_ratio": c.max_achieved,
                        "snapshots_missing_target": list(c.snapshots_missing_target),
                    }
                )
    return _write_manifest(
        base,
        "test_perturbation_manifest.json",
        {
            "schema_id": "final-test-perturbation-manifest/v1",
            "campaign_id": campaign_id,
            "tolerance": 0.02,
            "conditions": conditions,
            "records": records,
            "test_graph_manifest_sha256": man["manifest_sha256"],
        },
    )


def verify_test_graphs(root: Path, campaign_id: str) -> dict[str, Any]:
    """Re-verify every stored test artifact against its manifest (no test data is read from the raw files)."""
    base = Path(root) / graph_root(campaign_id)
    problems: list[str] = []
    out: dict[str, Any] = {}
    for name, key in (
        ("test_graph_manifest.json", "snapshots"),
        ("e2_test_manifest.json", "snapshots"),
        ("test_perturbation_manifest.json", "records"),
    ):
        try:
            man = read_manifest(root, campaign_id, name)
        except IntegrityError as exc:
            problems.append(str(exc))
            continue
        out[name] = None if man is None else man["manifest_sha256"]
        for r in (man or {}).get(key, []):
            for entry in [r.get("topology"), r.get("artifact"), *(r.get("features") or {}).values()]:
                if entry:
                    try:
                        _load(base, entry)
                    except IntegrityError as exc:
                        problems.append(str(exc))
    return {
        "passed": not problems and all(out.get(n) for n in out),
        "manifests": out,
        "problems": problems[:10],
    }


def test_fold(
    root: Path,
    campaign_id: str,
    feature_set: str,
    *,
    with_proxies: bool,
    graph_condition: str,
    perturbation: tuple[Any, ...] | None,
    grant: Any,
) -> tuple[Any, dict[str, Any]]:
    """One evaluation fold on the requested graph condition (clean, E2 rewired or a P1/P2 condition)."""
    from elliptic_gnn.graphs.proxies import compute_raw_proxies
    from elliptic_gnn.models.data import FoldData, SnapshotData, edge_index_sha256

    root = Path(root)
    _require(root, grant, f"final test fold {campaign_id} {feature_set} {graph_condition}")
    base = root / graph_root(campaign_id)
    man, topo = _topology(root, campaign_id)
    _, psc = _scalers(root)
    ps = psc[feature_set]
    if man["proxy_scalers"][feature_set] != ps.scaler_hash:
        raise IntegrityError("proxy scaler differs from the one the test graphs were built with")
    active: dict[int, np.ndarray] = {}
    status = None
    if graph_condition == "p2_max_rewired":
        e2 = read_manifest(root, campaign_id, "e2_test_manifest.json")
        if e2 is None or e2["status"] != "COMPLETE":
            raise IntegrityError("E2 test graphs missing or failed; no fallback to the clean test graph")
        active = {r["snapshot"]: _load(base, r["artifact"])["edge_index"] for r in e2["snapshots"]}
        status = {
            "e2_manifest_sha256": e2["manifest_sha256"],
            "pooled_achieved_ratio": e2["pooled_edge_weighted_achieved_ratio"],
        }
    elif perturbation is not None:
        pm = read_manifest(root, campaign_id, "test_perturbation_manifest.json")
        if pm is None:
            raise IntegrityError("test perturbations missing")
        ptype, lv, seed = perturbation
        active = {
            r["step"]: _load(base, r["artifact"])["edge_index"]
            for r in pm["records"]
            if (r["ptype"], r["level"], r["seed"]) == (ptype, lv, seed)
        }
        cond = next(c for c in pm["conditions"] if (c["ptype"], c["level"], c["seed"]) == (ptype, lv, seed))
        status = {"condition": cond, "perturbation_manifest_sha256": pm["manifest_sha256"]}
        if sorted(active) != list(TEST_STEPS):
            raise IntegrityError(f"perturbation {graph_condition} does not cover every test snapshot")
    elif graph_condition != "clean":
        raise IntegrityError(f"unknown graph condition {graph_condition}")
    snaps, hashes = [], {}
    for r in man["snapshots"]:
        t = r["step"]
        feats = _load(base, r["features"][feature_set])
        ei = np.ascontiguousarray(active.get(t, topo[t]["edge_index"]), dtype=np.int64)
        proxies, src = None, None
        if with_proxies:
            proxies = ps.transform(compute_raw_proxies(feats["x64"], ei, int(topo[t]["tx_ids"].size))).astype(
                np.float32
            )
            src = edge_index_sha256(ei)
        snaps.append(
            SnapshotData(
                t,
                "val",
                topo[t]["tx_ids"].astype(np.int64),
                feats["x"].astype(np.float32),
                ei,
                topo[t]["labels"].astype(np.int8),
                proxies,
                src,
            )
        )
        hashes[str(t)] = edge_index_sha256(ei)
    dm = json.loads((root / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    fold = FoldData(
        "F3",
        feature_set,
        tuple(snaps),
        "development",
        f"finaltest:{campaign_id}",
        dataset_manifest_sha256=dm["manifest_sha256"],
        graph_artifact_root=graph_root(campaign_id),
        preprocessing_hash=man["feature_scalers"][feature_set],
        proxy_scaler=ps if with_proxies else None,
    )
    return fold, {
        "active_graph_sha256": hashes,
        "graph_status": status,
        "test_graph_manifest_sha256": man["manifest_sha256"],
    }
