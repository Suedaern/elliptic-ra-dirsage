"""Phase 3 orchestration: development graphs (steps 1-34), fold-local scalers, proxies, perturbations, SP
permutations.

Data enters only through :func:`elliptic_gnn.data.access.load_development_data` (audited; locked rows
discarded at
parse time). Committed outputs are aggregate metadata in ``artifacts/manifests/graphs/``; tensors, scaler
statistics, proxy values, perturbed edge sets and permutation arrays stay in git-ignored
``artifacts/graphs/``.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.loader import load_matrix, load_protocol, load_research_config
from elliptic_gnn.data.access import DevelopmentView, integrity_only_access, load_development_data
from elliptic_gnn.data.feature_mapping import feature_columns
from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.artifacts import GraphArtifactStore, StaleCacheError
from elliptic_gnn.graphs.permutation import permutation_hash, sp_permutation
from elliptic_gnn.graphs.perturb import (
    PerturbationResult,
    classify_condition,
    delete_edges,
    perturbation_rng,
    rewire_edges,
)
from elliptic_gnn.graphs.preprocessing import FeatureScaler, fit_feature_scaler
from elliptic_gnn.graphs.proxies import compute_raw_proxies, fit_proxy_scaler
from elliptic_gnn.graphs.representations import undirected_corruption, undirected_stats
from elliptic_gnn.graphs.snapshot import SnapshotGraph, availability_masks, build_snapshot, build_snapshots
from elliptic_gnn.infrastructure.atomic import atomic_write_json
from elliptic_gnn.infrastructure.paths import audit_log_path
from elliptic_gnn.infrastructure.resources import ResourceMonitor

__all__ = ["FOLD_FEATURE_SETS", "GraphPipeline"]


def _pert_path(ptype: str, level: float, seed: int, step: int) -> str:
    return f"perturbations/{ptype}/rho{round(level * 1000):03d}/seed{seed}/snapshot_{step:02d}.npz"


#: TX for every fold (HPO + primary); LOCAL/FULL only for F3 (secondary benchmark E7-FS).
FOLD_FEATURE_SETS = {"F1": ("TX",), "F2": ("TX",), "F3": ("TX", "LOCAL", "FULL")}


class GraphPipeline:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        cfg = load_research_config(self.root / "configs" / "project.yaml")
        self.protocol = load_protocol(self.root / cfg.protocol_file)
        self.matrix = load_matrix(self.root / cfg.experiment_matrix_file)
        self.audit_log = audit_log_path(self.root, cfg.test_access.audit_log)
        man = self.root / "data" / "manifests"
        dm = json.loads((man / "dataset_manifest.json").read_text(encoding="utf-8"))
        pm = json.loads((man / "partition_manifest.json").read_text(encoding="utf-8"))
        self.upstream = {
            "dataset_manifest_sha256": dm["manifest_sha256"],
            "feature_mapping_sha256": hashlib.sha256((man / "feature_mapping.json").read_bytes()).hexdigest(),
            "partition_manifest_sha256": pm["manifest_sha256"],
        }
        self.store = GraphArtifactStore(self.root, self.upstream)
        self.out = self.root / "artifacts" / "manifests" / "graphs"
        self.tp = self.protocol.temporal_protocol()
        self.tx = self.protocol.tx_feature_mapping
        self.levels = [lv for lv in self.protocol.metrics.rda.levels if lv > 0]
        self.base_seeds = list(self.matrix.perturbations.base_seeds)
        self.model_seeds = list(self.protocol.shuffled_proxy_control.seeds)
        f3 = self.tp.fold("F3")
        self.robustness_steps = list(range(f3.val.start, f3.val.end + 1))

    # ---------------------------------------------------------------- helpers
    def _write(self, name: str, obj: Any) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.out / name, obj, overwrite=True)

    def _read(self, name: str) -> Any:
        return json.loads((self.out / name).read_text(encoding="utf-8"))

    def _view(self, purpose: str) -> DevelopmentView:
        return load_development_data(self.root, purpose=purpose, audit_log=self.audit_log)

    def _fold_steps(self, fold: str) -> tuple[tuple[int, int], list[int]]:
        f = self.tp.fold(fold)
        return (f.train.start, f.train.end), list(range(f.train.start, f.val.end + 1))

    @staticmethod
    def _raw_blocks(view: DevelopmentView, snaps: dict[int, SnapshotGraph]) -> dict[int, np.ndarray]:
        f = view.features.set_index("c0")
        cols = [f"c{k}" for k in range(2, 167)]
        return {t: f.loc[s.tx_ids, cols].to_numpy(dtype=np.float64) for t, s in snaps.items()}

    def _key(self, kind: str, **kw: Any) -> dict[str, Any]:
        return self.store.key(kind=kind, **kw)

    # ---------------------------------------------------------------- build
    def build(self) -> dict[str, Any]:
        timings: dict[str, float] = {}
        with ResourceMonitor(sample_interval_s=0.1) as total:
            t0 = time.perf_counter()
            view = self._view("phase3 development graph construction")
            snaps = build_snapshots(view)
            raw = self._raw_blocks(view, snaps)
            del view
            timings["load_and_graph_construction_s"] = time.perf_counter() - t0
            topo_hash_before = {t: s.topology_hash() for t, s in snaps.items()}
            construction = self._save_topology(snaps)
            t0 = time.perf_counter()
            scalers, proxies_summary = self._features_and_proxies(snaps, raw)
            timings["features_and_proxies_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            pert = self._perturbations(snaps, raw, scalers)
            timings["perturbation_generation_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            sp = self._sp_permutations(snaps)
            timings["sp_permutations_s"] = time.perf_counter() - t0
            unchanged = all(snaps[t].topology_hash() == h for t, h in topo_hash_before.items())
            if not unchanged:  # pragma: no cover - guarded by construction
                raise IntegrityError("original topology changed during perturbation generation")
            construction["original_topology_unchanged_after_perturbation"] = unchanged
            self.store.flush_index()
        rep = total.report
        resources = {
            "note": "preprocessing measurements only; not a model-training runtime estimate",
            "wall_time_s": rep.wall_time_s,
            "cpu_process_time_s": rep.cpu_process_time_s,
            "peak_sampled_rss_bytes": rep.peak_sampled_rss_bytes,
            "os_peak_rss_bytes": rep.os_peak_rss_bytes,
            "stages_s": timings,
            "artifacts_in_index": len(self.store.index),
            "artifacts_written": self.store.written,
            "artifacts_reused_from_cache": self.store.reused,
            "disk_usage_bytes": self.store.disk_usage(),
            "artifact_root": f"artifacts/graphs/{self.store.root_hash}",
        }
        self._write("graph_construction_manifest.json", construction)
        self._write(
            "scaler_manifest.json",
            {"schema_id": "fold-scaler-manifest/v1", "scalers": [s.summary() for s in scalers.values()]},
        )
        self._write("proxy_scaler_manifest.json", proxies_summary)
        self._write("perturbation_manifest.json", pert)
        self._write("sp_permutation_manifest.json", sp)
        self._write("resource_profile.json", resources)
        return {
            "construction": construction,
            "resources": resources,
            "p2_status": {c["condition"]: c["status"] for c in pert["conditions"] if c["ptype"] == "P2"},
        }

    def _save_topology(self, snaps: dict[int, SnapshotGraph]) -> dict[str, Any]:
        per = []
        for t, s in sorted(snaps.items()):
            self.store.save(
                f"topology/snapshot_{t:02d}.npz",
                {"tx_ids": s.tx_ids, "edge_index": s.edge_index, "labels": s.labels},
                self._key("topology", snapshot=t),
            )
            av = s.availability()
            per.append(
                {
                    "step": t,
                    "nodes": s.n_nodes,
                    "edges": s.n_edges,
                    **undirected_stats(s.edge_index),
                    "illicit": int(s.positive_mask.sum()),
                    "licit": int(s.negative_mask.sum()),
                    "unknown": int(s.unknown_mask.sum()),
                    "no_incoming": int((~av["incoming"]).sum()),
                    "no_outgoing": int((~av["outgoing"]).sum()),
                    "isolated": int((~av["incoming"] & ~av["outgoing"]).sum()),
                    "topology_sha256": s.topology_hash(),
                    "node_order_sha256": s.node_order_hash(),
                }
            )
        return {
            "schema_id": "graph-construction-manifest/v1",
            "upstream": self.upstream,
            "artifact_root": f"artifacts/graphs/{self.store.root_hash}",
            "builder": "graph-builder/1",
            "scope": "development snapshots 1-34 only",
            "edge_index_convention": "row 0 = source (txId1), row 1 = target (txId2)",
            "node_index_convention": "ascending transaction ID within the snapshot",
            "label_codes": {"illicit": 1, "licit": 0, "unknown": -1},
            "undirected_representation": "both directions per directed edge; reciprocal duplicates "
            "collapsed; no self-loops; sorted; derived on load",
            "snapshots": per,
            "totals": {
                "snapshots": len(per),
                "nodes": sum(p["nodes"] for p in per),
                "edges": sum(p["edges"] for p in per),
                "undirected_arcs": sum(p["undirected_arcs"] for p in per),
                "isolated": sum(p["isolated"] for p in per),
            },
        }

    def _features_and_proxies(
        self, snaps: dict[int, SnapshotGraph], raw: dict[int, np.ndarray]
    ) -> tuple[dict[tuple[str, str], FeatureScaler], dict[str, Any]]:
        scalers: dict[tuple[str, str], FeatureScaler] = {}
        psum = []
        for fold, sets in FOLD_FEATURE_SETS.items():
            train, steps = self._fold_steps(fold)
            for fs in sets:
                cols = tuple(feature_columns(fs, self.tx))  # type: ignore[arg-type]
                idx = [c - 2 for c in cols]
                blocks = {t: (snaps[t].tx_ids, raw[t][:, idx]) for t in steps}
                sc = fit_feature_scaler(
                    blocks,
                    fold=fold,
                    feature_set=fs,
                    columns=cols,
                    train_steps=train,
                    dataset_manifest_sha256=self.upstream["dataset_manifest_sha256"],
                )
                scalers[(fold, fs)] = sc
                self._save_scaler_record(sc)
                raws = {}
                for t in steps:
                    x32 = sc.transform(blocks[t][1])
                    self.store.save(
                        f"features/{fold}/{fs}/snapshot_{t:02d}.npz",
                        {"x": x32},
                        self._key(
                            "features", fold=fold, feature_set=fs, snapshot=t, scaler_hash=sc.scaler_hash
                        ),
                    )
                    raws[t] = compute_raw_proxies(
                        sc.transform64(blocks[t][1]), snaps[t].edge_index, snaps[t].n_nodes
                    )
                ps = fit_proxy_scaler(
                    [raws[t] for t in range(train[0], train[1] + 1)],
                    fold=fold,
                    feature_set=fs,
                    train_steps=train,
                )
                for t in steps:
                    r = ps.transform(raws[t])
                    self.store.save(
                        f"proxies/{fold}/{fs}/snapshot_{t:02d}.npz",
                        {
                            "r": r,
                            "incoming_available": raws[t].incoming_available,
                            "outgoing_available": raws[t].outgoing_available,
                        },
                        self._key(
                            "proxies",
                            fold=fold,
                            feature_set=fs,
                            snapshot=t,
                            scaler_hash=sc.scaler_hash,
                            proxy_scaler_hash=ps.scaler_hash,
                        ),
                    )
                psum.append(
                    {
                        **ps.summary(),
                        "scaler_hash": sc.scaler_hash,
                        "zero_norm_pairs": int(sum(raws[t].zero_norm_pairs for t in steps)),
                        "nodes_without_incoming": int(
                            sum((~raws[t].incoming_available).sum() for t in steps)
                        ),
                        "nodes_without_outgoing": int(
                            sum((~raws[t].outgoing_available).sum() for t in steps)
                        ),
                    }
                )
        return scalers, {
            "schema_id": "proxy-scaler-manifest/v1",
            "proxy_scalers": psum,
            "note": "values computed from the active feature set on the active graph; "
            "not validated reliability scores",
        }

    def _save_scaler_record(self, sc: FeatureScaler) -> None:
        path = self.store.base / "scalers" / f"{sc.fold}_{sc.feature_set}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = sc.full_record()
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")).get("scaler_hash") != rec["scaler_hash"]:
                raise StaleCacheError(f"refusing to overwrite scaler record {path.name}")
            return
        atomic_write_json(path, rec)

    def _perturbations(
        self,
        snaps: dict[int, SnapshotGraph],
        raw: dict[int, np.ndarray],
        scalers: dict[tuple[str, str], FeatureScaler],
    ) -> dict[str, Any]:
        sc = scalers[("F3", "TX")]
        cols = [c - 2 for c in feature_columns("TX", self.tx)]
        train, _ = self._fold_steps("F3")
        train_raws = [
            compute_raw_proxies(sc.transform64(raw[t][:, cols]), snaps[t].edge_index, snaps[t].n_nodes)
            for t in range(train[0], train[1] + 1)
        ]
        ps = fit_proxy_scaler(train_raws, fold="F3", feature_set="TX", train_steps=train)
        records, conditions = [], []
        identity_ok = True
        for t in self.robustness_steps:  # level 0 must equal the original graph
            s = snaps[t]
            p1 = delete_edges(s.edge_index, 0.0, perturbation_rng(101, "P1", 0.0, t))
            p2 = rewire_edges(s.edge_index, s.n_nodes, 0.0, perturbation_rng(101, "P2", 0.0, t))
            identity_ok &= np.array_equal(p1.edge_index, s.edge_index) and np.array_equal(
                p2.edge_index, s.edge_index
            )
        for ptype in ("P1", "P2"):
            for level in self.levels:
                for seed in self.base_seeds:
                    results: dict[int, PerturbationResult] = {}
                    for t in self.robustness_steps:
                        s = snaps[t]
                        rng = perturbation_rng(seed, ptype, level, t)
                        res = (
                            delete_edges(s.edge_index, level, rng)
                            if ptype == "P1"
                            else rewire_edges(s.edge_index, s.n_nodes, level, rng)
                        )
                        results[t] = res
                        arrays = {"edge_index": res.edge_index}
                        if res.deleted_index is not None:
                            arrays["deleted_index"] = res.deleted_index
                        entry = self.store.save(
                            _pert_path(ptype, level, seed, t),
                            arrays,
                            self._key(
                                "perturbation",
                                snapshot=t,
                                perturbation_type=ptype,
                                perturbation_level=level,
                                perturbation_seed=seed,
                            ),
                        )
                        av = availability_masks(res.edge_index, s.n_nodes)
                        rp = ps.transform(
                            compute_raw_proxies(sc.transform64(raw[t][:, cols]), res.edge_index, s.n_nodes)
                        )
                        records.append(
                            {
                                "ptype": ptype,
                                "level": level,
                                "seed": seed,
                                "step": t,
                                "n_nodes": s.n_nodes,
                                "n_edges_original": res.n_original,
                                "n_edges_perturbed": int(res.edge_index.shape[1]),
                                "target_ratio": level,
                                "target_count": res.target_count,
                                "removed_original": res.removed_original,
                                "realised_ratio": res.achieved,
                                "target_reached": res.target_reached,
                                "undirected_effective_corruption": undirected_corruption(
                                    s.edge_index, res.edge_index, s.n_nodes
                                ),
                                "attempts": res.attempts,
                                "accepted": res.accepted,
                                "rejected": res.rejected,
                                "runtime_s": res.runtime_s,
                                "degree_preserved": res.degree_preserved,
                                "self_loops": int((res.edge_index[0] == res.edge_index[1]).sum()),
                                "duplicates": int(
                                    res.edge_index.shape[1]
                                    - np.unique(res.edge_index[0] * s.n_nodes + res.edge_index[1]).size
                                ),
                                "isolated_after": int((~av["incoming"] & ~av["outgoing"]).sum()),
                                "proxies_finite": bool(np.isfinite(rp).all()),
                                "edge_hash": entry["content_sha256"],
                            }
                        )
                    c = classify_condition(ptype, level, seed, results)
                    conditions.append(
                        {
                            "condition": f"{ptype}/rho={level}/seed={seed}",
                            "ptype": ptype,
                            "level": level,
                            "seed": seed,
                            "status": c.status if ptype == "P2" else "ACHIEVED_EXACT_COUNT",
                            "pooled_realised_ratio": c.pooled_achieved,
                            "min_realised_ratio": c.min_achieved,
                            "max_realised_ratio": c.max_achieved,
                            "snapshots_missing_target": list(c.snapshots_missing_target),
                        }
                    )
        return {
            "schema_id": "perturbation-manifest/v1",
            "artifact_type": "inference_time_robustness",
            "scope": f"F3 validation snapshots {self.robustness_steps[0]}-{self.robustness_steps[-1]}; "
            "topology only, shared by all models and feature sets",
            "seed_rule": "default_rng(SeedSequence([base_seed, type_id, int(1000*rho), t])); "
            "independent of model, feature set and labels",
            "attempt_budget": "100 * |E| per snapshot (P2)",
            "tolerance": 0.02,
            "level_zero_identical_to_original": bool(identity_ok),
            "conditions": conditions,
            "records": records,
        }

    def _sp_permutations(self, snaps: dict[int, SnapshotGraph]) -> dict[str, Any]:
        entries = []
        for seed in self.model_seeds:
            for t, s in sorted(snaps.items()):
                perm, derived = sp_permutation(seed, t, s.n_nodes)
                self.store.save(
                    f"sp_permutations/seed{seed}/snapshot_{t:02d}.npz",
                    {"perm": perm},
                    self._key(
                        "sp_permutation", fold="F3", feature_set="TX", snapshot=t, perturbation_seed=seed
                    ),
                )
                entries.append(
                    {
                        "snapshot": t,
                        "model_seed": seed,
                        "derived_seed": derived,
                        "n_nodes": s.n_nodes,
                        "node_order_sha256": s.node_order_hash(),
                        "permutation_sha256": permutation_hash(perm),
                        "source_graph_sha256": s.topology_hash(),
                        "feature_set": "TX",
                        "fold": "F3",
                        "fixed_points": int((perm == np.arange(s.n_nodes)).sum()),
                    }
                )
        return {
            "schema_id": "sp-permutation-manifest/v1",
            "policy": "within snapshot; joint over the four proxy dimensions; no labels; "
            "derive_seed(model_seed, 'sp', t); "
            "same permutation on clean and perturbed graphs (recompute -> normalise -> permute); masks "
            "not permuted",
            "entries": entries,
        }

    # ---------------------------------------------------------------- validate
    def _scaler_hashes(self) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
        sm = self._read("scaler_manifest.json")["scalers"]
        pm = self._read("proxy_scaler_manifest.json")["proxy_scalers"]
        return (
            {(s["fold"], s["feature_set"]): s["scaler_hash"] for s in sm},
            {(p["fold"], p["feature_set"]): p["proxy_scaler_hash"] for p in pm},
        )

    def load_topology(self, t: int) -> SnapshotGraph:
        a = self.store.load(f"topology/snapshot_{t:02d}.npz", self._key("topology", snapshot=t))
        return SnapshotGraph(step=t, tx_ids=a["tx_ids"], edge_index=a["edge_index"], labels=a["labels"])

    def load_features(self, fold: str, fs: str, t: int) -> np.ndarray:
        sh, _ = self._scaler_hashes()
        return self.store.load(
            f"features/{fold}/{fs}/snapshot_{t:02d}.npz",
            self._key("features", fold=fold, feature_set=fs, snapshot=t, scaler_hash=sh[(fold, fs)]),
        )["x"]

    def load_proxies(self, fold: str, fs: str, t: int) -> dict[str, np.ndarray]:
        sh, ph = self._scaler_hashes()
        return self.store.load(
            f"proxies/{fold}/{fs}/snapshot_{t:02d}.npz",
            self._key(
                "proxies",
                fold=fold,
                feature_set=fs,
                snapshot=t,
                scaler_hash=sh[(fold, fs)],
                proxy_scaler_hash=ph[(fold, fs)],
            ),
        )

    def validate(self) -> dict[str, Any]:
        checks: dict[str, bool] = {}
        problems = self.store.verify_all()
        checks["artifact_hashes_intact"] = not problems
        exp = self.protocol.dataset.expected
        eda = json.loads(
            (self.root / "artifacts" / "metrics" / "phase2" / "development_eda.json").read_text(
                encoding="utf-8"
            )
        )
        tot = eda["totals"]
        snaps = {t: self.load_topology(t) for t in range(1, 35)}
        checks["snapshot_count_34"] = len(snaps) == 34
        checks["development_nodes_match_phase2"] = (
            sum(s.n_nodes for s in snaps.values()) == tot["transactions"]
        )
        checks["development_edges_match_phase2"] = (
            sum(s.n_edges for s in snaps.values()) == tot["edges_within_development"]
        )
        checks["label_counts_match_phase2_eda"] = (
            sum(int(s.positive_mask.sum()) for s in snaps.values()) == tot["illicit"]
            and sum(int(s.negative_mask.sum()) for s in snaps.values()) == tot["licit"]
            and sum(int(s.unknown_mask.sum()) for s in snaps.values()) == tot["unknown"]
        )
        checks["local_indices_valid"] = all(
            s.edge_index.size == 0 or (s.edge_index.min() >= 0 and s.edge_index.max() < s.n_nodes)
            for s in snaps.values()
        )
        checks["no_self_loops"] = all(not np.any(s.edge_index[0] == s.edge_index[1]) for s in snaps.values())
        checks["no_duplicate_edges"] = all(
            np.unique(s.edge_index[0] * s.n_nodes + s.edge_index[1]).size == s.n_edges for s in snaps.values()
        )
        checks["node_ids_sorted_unique"] = all(bool(np.all(np.diff(s.tx_ids) > 0)) for s in snaps.values())
        checks["masks_consistent"] = all(
            np.array_equal(s.labeled_mask, s.positive_mask | s.negative_mask)
            and not np.any(s.labeled_mask & s.unknown_mask)
            for s in snaps.values()
        )
        checks["isolated_nodes_match_phase2"] = (
            sum(int(((s.in_degree == 0) & (s.out_degree == 0)).sum()) for s in snaps.values())
            == eda["degree"]["isolated_transactions"]
        )
        # edge direction: compare with the raw development edges (audited access)
        view = self._view("phase3 graph validation (edge direction and features)")
        raw = self._raw_blocks(view, snaps)
        step_of = dict(zip(view.features["c0"].tolist(), view.features["c1"].tolist(), strict=True))
        direction_ok = True
        for t, s in snaps.items():
            sel = view.edges["src"].map(step_of).to_numpy() == t
            src = np.searchsorted(s.tx_ids, view.edges["src"].to_numpy()[sel])
            dst = np.searchsorted(s.tx_ids, view.edges["dst"].to_numpy()[sel])
            direction_ok &= set(zip(src.tolist(), dst.tolist(), strict=True)) == set(
                zip(s.edge_index[0].tolist(), s.edge_index[1].tolist(), strict=True)
            )
        checks["edge_direction_txid1_to_txid2"] = direction_ok
        checks["no_cross_snapshot_edges"] = exp.cross_time_edges == 0 and direction_ok
        dims_ok, finite_ok, fold_consistent, tx_local_consistent, proxy_ok, avail_ok = (
            True,
            True,
            True,
            True,
            True,
            True,
        )
        sm = {(s["fold"], s["feature_set"]): s for s in self._read("scaler_manifest.json")["scalers"]}
        for fold, sets in FOLD_FEATURE_SETS.items():
            _, steps = self._fold_steps(fold)
            for fs in sets:
                n_feat = {"TX": 21, "LOCAL": 93, "FULL": 165}[fs]
                for t in steps:
                    x = self.load_features(fold, fs, t)
                    dims_ok &= x.shape == (snaps[t].n_nodes, n_feat) and x.dtype == np.float32
                    finite_ok &= bool(np.isfinite(x).all())
                    p = self.load_proxies(fold, fs, t)
                    proxy_ok &= p["r"].shape == (snaps[t].n_nodes, 4) and bool(np.isfinite(p["r"]).all())
                    proxy_ok &= bool(
                        np.all(p["r"][~p["incoming_available"], 2] == 0)
                        and np.all(p["r"][~p["outgoing_available"], 3] == 0)
                    )
                    av = snaps[t].availability()
                    avail_ok &= np.array_equal(p["incoming_available"], av["incoming"]) and np.array_equal(
                        p["outgoing_available"], av["outgoing"]
                    )
                cols = [c - 2 for c in sm[(fold, fs)]["feature_order_csv_columns"]]
                fold_consistent &= sm[(fold, fs)]["n_features"] == len(cols)
        # fold-local consistency: inverse transforms of F1 and F3 TX features recover the same raw values
        rec = {}
        for fold in ("F1", "F3"):
            r = json.loads((self.store.base / "scalers" / f"{fold}_TX.json").read_text(encoding="utf-8"))
            x = self.load_features(fold, "TX", 10).astype(np.float64)
            rec[fold] = x * np.sqrt(np.array(r["var"])) + np.array(r["mean"])
        fold_consistent &= bool(np.allclose(rec["F1"], rec["F3"], atol=1e-4, rtol=1e-4))
        fold_consistent &= bool(np.allclose(rec["F3"], raw[10][:, :21], atol=1e-4, rtol=1e-4))
        rl = json.loads((self.store.base / "scalers" / "F3_LOCAL.json").read_text(encoding="utf-8"))
        xl = self.load_features("F3", "LOCAL", 10).astype(np.float64) * np.sqrt(
            np.array(rl["var"])
        ) + np.array(rl["mean"])
        tx_local_consistent = bool(np.allclose(xl[:, :21], rec["F3"], atol=1e-4, rtol=1e-4))
        checks.update(
            feature_dimensions=dims_ok,
            finite_features=finite_ok,
            finite_and_masked_proxies=proxy_ok,
            availability_masks_match_degrees=avail_ok,
            fold_local_inverse_consistency=fold_consistent,
            tx_equals_first_21_local_columns=tx_local_consistent,
        )
        # perturbations
        pman = self._read("perturbation_manifest.json")
        recs = pman["records"]
        checks["p2_exact_degree_preservation"] = all(
            r["degree_preserved"] for r in recs if r["ptype"] == "P2"
        )
        checks["p1_deletion_counts_exact"] = all(
            r["removed_original"] == round(r["level"] * r["n_edges_original"])
            and r["n_edges_perturbed"] == r["n_edges_original"] - r["removed_original"]
            for r in recs
            if r["ptype"] == "P1"
        )
        checks["p2_edge_count_preserved"] = all(
            r["n_edges_perturbed"] == r["n_edges_original"] for r in recs if r["ptype"] == "P2"
        )
        checks["perturbed_no_self_loops_or_duplicates"] = all(
            r["self_loops"] == 0 and r["duplicates"] == 0 for r in recs
        )
        checks["perturbed_proxies_finite"] = all(r["proxies_finite"] for r in recs)
        checks["level_zero_identical"] = bool(pman["level_zero_identical_to_original"])
        node_ok = True
        for r in recs:
            a = self.store.load(
                _pert_path(r["ptype"], r["level"], r["seed"], r["step"]),
                self._key(
                    "perturbation",
                    snapshot=r["step"],
                    perturbation_type=r["ptype"],
                    perturbation_level=r["level"],
                    perturbation_seed=r["seed"],
                ),
            )
            ei = a["edge_index"]
            node_ok &= ei.size == 0 or int(ei.max()) < r["n_nodes"]
        checks["perturbed_node_count_preserved"] = node_ok
        result = {
            "schema_id": "graph-validation/v1",
            "status": "PASSED" if all(checks.values()) else "FAILED",
            "checks": checks,
            "artifact_problems": problems,
        }
        self._write("graph_validation.json", result)
        return result

    # ---------------------------------------------------------------- leakage sentinels
    def leakage_check(self) -> dict[str, Any]:
        from elliptic_gnn.graphs import sentinels as sn

        res: dict[str, dict[str, Any]] = {}
        snaps = {t: self.load_topology(t) for t in range(1, 35)}
        test_ids_path = self.root / "data" / "manifests" / "splits" / "TEST_locked.txt"
        with integrity_only_access(
            self.audit_log,
            "phase3 sentinel S1: test-partition membership vs development artifacts",
            ["partition_membership"],
        ):
            test_ids = (
                np.loadtxt(test_ids_path, dtype=np.int64)
                if test_ids_path.is_file()
                else np.zeros(0, np.int64)
            )
        res["S1"] = sn.s1_temporal_isolation(snaps, test_ids, list(self.store.index.values()))
        view = self._view("phase3 leakage sentinels")
        raw = self._raw_blocks(view, snaps)
        sm = {(s["fold"], s["feature_set"]): s for s in self._read("scaler_manifest.json")["scalers"]}
        res["S2"] = sn.s2_fold_isolation(sm, snaps, self.tp)
        res["S3"] = sn.s3_feature_isolation(self, snaps, raw)
        res["S4"] = sn.s4_label_isolation(snaps, raw, self.tx)
        res["S5"] = sn.s5_validation_influence(snaps, raw, self.tx, self.tp)
        res["S6"] = sn.s6_perturbation_isolation(snaps, self.robustness_steps)
        res["S7"] = sn.s7_graph_integrity(self._read("graph_construction_manifest.json"), snaps)
        res["S8"] = sn.s8_test_access(self.root, self.audit_log)
        res["S9"] = sn.s9_identifier_exclusion(self, snaps, raw)
        res["S10"] = sn.s10_cross_fold_cache(self)
        res["S11"] = sn.s11_unknown_exclusion(snaps)
        res["S12"] = sn.s12_proxy_scaler_isolation(self, snaps, raw)
        out = {
            "schema_id": "leakage-sentinels/v1",
            "status": "PASSED" if all(r["passed"] for r in res.values()) else "FAILED",
            "sentinels": res,
        }
        self._write("leakage_sentinels.json", out)
        return out

    def status(self) -> dict[str, Any]:
        return {
            "artifact_root": str(self.store.base.relative_to(self.root).as_posix()),
            "artifacts_in_index": len(self.store.index),
            "manifests": {
                n: (self.out / n).is_file()
                for n in (
                    "graph_construction_manifest.json",
                    "scaler_manifest.json",
                    "proxy_scaler_manifest.json",
                    "perturbation_manifest.json",
                    "sp_permutation_manifest.json",
                    "graph_validation.json",
                    "leakage_sentinels.json",
                    "resource_profile.json",
                )
            },
        }

    def refuse_test_graph(self) -> None:
        """Explicit CLI path: final-test graph preparation is never authorised here."""
        build_snapshot(35, np.array([1]), np.array(["unknown"]), np.zeros(0), np.zeros(0))
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "unreachable")  # pragma: no cover
