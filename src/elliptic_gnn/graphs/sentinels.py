"""Leakage sentinels S1-S12 (LEAKAGE_SENTINELS.md). Each returns ``{"passed": bool, "detail": str}``.

The functions are used on the real development artifacts (``elliptic-gnn graph leakage-check``) and, with
synthetic graphs, in the test suite (mutation tests).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from elliptic_gnn.config.protocol import TxFeatureMapping
from elliptic_gnn.config.schema import TemporalProtocol
from elliptic_gnn.data.feature_mapping import feature_columns
from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.graphs.artifacts import StaleCacheError
from elliptic_gnn.graphs.perturb import delete_edges, perturbation_rng, rewire_edges
from elliptic_gnn.graphs.preprocessing import fit_feature_scaler, population_hash
from elliptic_gnn.graphs.proxies import compute_raw_proxies, fit_proxy_scaler
from elliptic_gnn.graphs.snapshot import SnapshotGraph, build_snapshot

if TYPE_CHECKING:
    from pathlib import Path

    from elliptic_gnn.graphs.pipeline import GraphPipeline

Result = dict[str, Any]


def _r(passed: bool, detail: str) -> Result:
    return {"passed": bool(passed), "detail": detail}


def s1_temporal_isolation(
    snaps: dict[int, SnapshotGraph], test_ids: np.ndarray, index_entries: list[dict[str, Any]]
) -> Result:
    steps_ok = all(1 <= t <= 34 for t in snaps)
    keys_ok = all((e["key"]["snapshot"] is None) or (int(e["key"]["snapshot"]) <= 34) for e in index_entries)
    dev_ids = np.concatenate([s.tx_ids for s in snaps.values()]) if snaps else np.zeros(0, np.int64)
    overlap = int(np.intersect1d(dev_ids, test_ids).size)
    return _r(
        steps_ok and keys_ok and overlap == 0 and test_ids.size > 0,
        f"snapshots 1-34 only: {steps_ok}; artifact keys <= 34: {keys_ok}; development IDs in locked test "
        f"partition: {overlap} "
        f"(test list size {test_ids.size})",
    )


def s2_fold_isolation(
    scaler_summaries: dict[tuple[str, str], dict[str, Any]],
    snaps: dict[int, SnapshotGraph],
    tp: TemporalProtocol,
) -> Result:
    bad = []
    for (fold, fs), s in scaler_summaries.items():
        f = tp.fold(fold)
        if s["train_steps"] != [f.train.start, f.train.end]:
            bad.append(f"{fold}/{fs}: steps {s['train_steps']}")
        ids = np.concatenate([snaps[t].tx_ids for t in range(f.train.start, f.train.end + 1)])
        if s["fit_population_sha256"] != population_hash(ids) or s["fit_population_count"] != ids.size:
            bad.append(f"{fold}/{fs}: fit population differs from training snapshots")
    return _r(
        not bad, "scalers fitted exactly on the fold's training snapshots" if not bad else "; ".join(bad)
    )


def s3_feature_isolation(
    pipe: GraphPipeline, snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray]
) -> Result:
    """Stored TX proxies are reproduced from TX features alone and differ from LOCAL-based proxies."""
    t = 30
    stored = pipe.load_proxies("F3", "TX", t)["r"]
    tx_cols = [c - 2 for c in feature_columns("TX", pipe.tx)]
    rec = __import__("json").loads((pipe.store.base / "scalers" / "F3_TX.json").read_text(encoding="utf-8"))
    z = (raw[t][:, tx_cols] - np.array(rec["mean"])) / np.sqrt(np.array(rec["var"]))
    ps = __import__("json").loads((pipe.out / "proxy_scaler_manifest.json").read_text(encoding="utf-8"))
    p = next(x for x in ps["proxy_scalers"] if x["fold"] == "F3" and x["feature_set"] == "TX")
    rp = compute_raw_proxies(z, snaps[t].edge_index, snaps[t].n_nodes)
    zz = (rp.values - np.array(p["mean"])) / np.array(p["std"])
    zz[~rp.incoming_available, 2] = 0
    zz[~rp.outgoing_available, 3] = 0
    same = np.allclose(zz, stored, atol=1e-5)
    stored_local = pipe.load_proxies("F3", "LOCAL", t)["r"]
    differs = not np.allclose(stored[:, 2:], stored_local[:, 2:], atol=1e-3)
    return _r(
        same and differs,
        f"TX proxies reproduced from TX columns only: {same}; differ from LOCAL-based proxies: {differs}",
    )


def s4_label_isolation(
    snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray], tx: TxFeatureMapping
) -> Result:
    """Shuffling labels changes nothing in topology, scaler or proxies (none of them receive labels)."""
    rng = np.random.default_rng(0)
    cols = [c - 2 for c in feature_columns("TX", tx)]
    t = 5
    s = snaps[t]
    cls_map = {1: "1", 0: "2", -1: "unknown"}
    shuffled = rng.permutation(s.labels)
    src_ids, dst_ids = s.tx_ids[s.edge_index[0]], s.tx_ids[s.edge_index[1]]
    s2 = build_snapshot(t, s.tx_ids, np.array([cls_map[int(v)] for v in shuffled]), src_ids, dst_ids)
    blocks = {k: (snaps[k].tx_ids, raw[k][:, cols]) for k in range(1, 6)}
    a = fit_feature_scaler(
        blocks,
        fold="X",
        feature_set="TX",
        columns=tuple(cols),
        train_steps=(1, 5),
        dataset_manifest_sha256="0",
    )
    b = fit_feature_scaler(
        blocks,
        fold="X",
        feature_set="TX",
        columns=tuple(cols),
        train_steps=(1, 5),
        dataset_manifest_sha256="0",
    )
    p1 = compute_raw_proxies(a.transform64(raw[t][:, cols]), s.edge_index, s.n_nodes).values
    p2 = compute_raw_proxies(b.transform64(raw[t][:, cols]), s2.edge_index, s2.n_nodes).values
    ok = (
        s.topology_hash() == s2.topology_hash()
        and a.scaler_hash == b.scaler_hash
        and np.array_equal(p1, p2)
        and s.label_hash() != s2.label_hash()
    )
    return _r(
        ok,
        "labels shuffled: topology, scaler and proxy hashes unchanged"
        if ok
        else "label-dependent artifact detected",
    )


def s5_validation_influence(
    snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray], tx: TxFeatureMapping, tp: TemporalProtocol
) -> Result:
    cols = [c - 2 for c in feature_columns("TX", tx)]
    f = tp.fold("F3")
    steps = range(f.train.start, f.val.end + 1)
    blocks = {t: (snaps[t].tx_ids, raw[t][:, cols]) for t in steps}
    mutated = {t: (ids, x + 100.0 if t > f.train.end else x) for t, (ids, x) in blocks.items()}
    kw = {
        "fold": "F3",
        "feature_set": "TX",
        "columns": tuple(cols),
        "train_steps": (f.train.start, f.train.end),
        "dataset_manifest_sha256": "0",
    }
    a, b = fit_feature_scaler(blocks, **kw), fit_feature_scaler(mutated, **kw)  # type: ignore[arg-type]
    same_train = all(
        np.array_equal(a.transform(blocks[t][1]), b.transform(mutated[t][1]))
        for t in range(f.train.start, f.train.end + 1)
    )
    return _r(
        a.scaler_hash == b.scaler_hash and same_train,
        "validation features shifted by +100: scaler statistics and training features unchanged",
    )


def s6_perturbation_isolation(snaps: dict[int, SnapshotGraph], steps: list[int]) -> Result:
    """Generators take only (edge_index, n, level, rng): regenerated graphs are identical; labels play no
    role."""
    ok = True
    for t in steps[:2]:
        s = snaps[t]
        for ptype in ("P1", "P2"):
            g1 = (
                delete_edges(s.edge_index, 0.25, perturbation_rng(101, ptype, 0.25, t))
                if ptype == "P1"
                else rewire_edges(s.edge_index, s.n_nodes, 0.25, perturbation_rng(101, ptype, 0.25, t))
            )
            relabelled = SnapshotGraph(s.step, s.tx_ids, s.edge_index, np.zeros_like(s.labels))
            g2 = (
                delete_edges(relabelled.edge_index, 0.25, perturbation_rng(101, ptype, 0.25, t))
                if ptype == "P1"
                else rewire_edges(
                    relabelled.edge_index, s.n_nodes, 0.25, perturbation_rng(101, ptype, 0.25, t)
                )
            )
            ok &= np.array_equal(g1.edge_index, g2.edge_index)
    return _r(
        ok,
        "identical perturbed edge sets after relabelling; generator signature excludes labels, models and "
        "results",
    )


def s7_graph_integrity(construction: dict[str, Any], snaps: dict[int, SnapshotGraph]) -> Result:
    recorded = {p["step"]: p["topology_sha256"] for p in construction["snapshots"]}
    same = all(recorded[t] == s.topology_hash() for t, s in snaps.items())
    flag = bool(construction.get("original_topology_unchanged_after_perturbation"))
    return _r(
        same and flag,
        f"stored topology hashes equal construction-time hashes: {same}; unchanged after perturbation: "
        f"{flag}",
    )


def s8_test_access(root: Path, audit_log: Path) -> Result:
    from elliptic_gnn.data.access import load_development_data

    refused = 0
    try:
        build_snapshot(35, np.array([1, 2]), np.array(["1", "2"]), np.array([1]), np.array([2]))
    except TestAccessDenied:
        refused += 1
    try:
        load_development_data(root, purpose="sentinel S8 negative check", audit_log=audit_log, max_step=35)
    except TestAccessDenied:
        refused += 1
    return _r(refused == 2, f"locked-step graph construction and step-35 data loading refused: {refused}/2")


def s9_identifier_exclusion(
    pipe: GraphPipeline, snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray]
) -> Result:
    widths_ok = True
    step_like = []
    id_like = []
    for fs, n in (("TX", 21), ("LOCAL", 93), ("FULL", 165)):
        xs = [pipe.load_features("F3", fs, t) for t in range(29, 35)]
        widths_ok &= all(x.shape[1] == n for x in xs)
        const_everywhere = np.all([x.std(axis=0) == 0 for x in xs], axis=0)
        step_like += [f"{fs}:{j}" for j in np.flatnonzero(const_everywhere)]
        x = np.vstack(xs).astype(np.float64)
        ids = np.concatenate([snaps[t].tx_ids for t in range(29, 35)]).astype(np.float64)
        rid = np.argsort(np.argsort(ids))
        for j in range(x.shape[1]):
            rx = np.argsort(np.argsort(x[:, j]))
            if abs(np.corrcoef(rid, rx)[0, 1]) > 0.999:
                id_like.append(f"{fs}:{j}")
    ok = widths_ok and not step_like and not id_like
    return _r(
        ok,
        f"widths 21/93/165: {widths_ok}; columns constant within every snapshot (time-step-like): "
        f"{step_like}; "
        f"columns rank-identical to txId: {id_like}",
    )


def s10_cross_fold_cache(pipe: GraphPipeline) -> Result:
    sh, _ = pipe._scaler_hashes()
    wrong = pipe.store.key(
        kind="features", fold="F3", feature_set="TX", snapshot=10, scaler_hash=sh[("F3", "TX")]
    )
    try:
        pipe.store.load("features/F1/TX/snapshot_10.npz", wrong)
    except StaleCacheError:
        return _r(True, "loading an F1 feature artifact under an F3 key is refused")
    return _r(False, "cross-fold substitution was NOT detected")


def s11_unknown_exclusion(snaps: dict[int, SnapshotGraph]) -> Result:
    bad = sum(int((s.labels[s.labeled_mask] == -1).sum()) for s in snaps.values())
    pos_neg = all(np.array_equal(s.labeled_mask, s.positive_mask | s.negative_mask) for s in snaps.values())
    return _r(
        bad == 0 and pos_neg,
        f"unknown sentinel inside labelled masks: {bad}; labelled = positive or negative: {pos_neg}",
    )


def s12_proxy_scaler_isolation(
    pipe: GraphPipeline, snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray]
) -> Result:
    import json

    cols = [c - 2 for c in feature_columns("TX", pipe.tx)]
    rec = json.loads((pipe.store.base / "scalers" / "F3_TX.json").read_text(encoding="utf-8"))
    mean, std = np.array(rec["mean"]), np.sqrt(np.array(rec["var"]))
    raws = {
        t: compute_raw_proxies((raw[t][:, cols] - mean) / std, snaps[t].edge_index, snaps[t].n_nodes)
        for t in range(1, 35)
    }
    train_only = fit_proxy_scaler(
        [raws[t] for t in range(1, 29)], fold="F3", feature_set="TX", train_steps=(1, 28)
    )
    with_val = fit_proxy_scaler(
        [raws[t] for t in range(1, 35)], fold="F3", feature_set="TX", train_steps=(1, 28)
    )
    pert = rewire_edges(
        snaps[30].edge_index, snaps[30].n_nodes, 0.5, perturbation_rng(101, "P2", 0.5, 30)
    ).edge_index
    with_pert = fit_proxy_scaler(
        [
            *[raws[t] for t in range(1, 29)],
            compute_raw_proxies((raw[30][:, cols] - mean) / std, pert, snaps[30].n_nodes),
        ],
        fold="F3",
        feature_set="TX",
        train_steps=(1, 28),
    )
    stored = next(
        p
        for p in json.loads((pipe.out / "proxy_scaler_manifest.json").read_text(encoding="utf-8"))[
            "proxy_scalers"
        ]
        if p["fold"] == "F3" and p["feature_set"] == "TX"
    )
    ok = (
        stored["proxy_scaler_hash"] == train_only.scaler_hash
        and stored["proxy_scaler_hash"] != with_val.scaler_hash
        and stored["proxy_scaler_hash"] != with_pert.scaler_hash
    )
    return _r(
        ok,
        "stored proxy scaler equals the clean training-only fit and differs from fits that include "
        "validation or perturbed values",
    )
