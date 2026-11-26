"""Real development-artifact source for the adapter (REAL_DATA_ADAPTER.md; PROXY_NUMERICAL_CONSISTENCY.md).

Implements :class:`elliptic_gnn.models.adapter.ArtifactSource` over the Phase 3 :class:`GraphPipeline` store
and manifests. Every artifact read goes through ``GraphArtifactStore.load`` (file SHA-256 against the index,
embedded key against the expected key, content hash). Steps >= 35 are refused before any read. Each session
writes one ``development_artifact_access`` event (start and end, with counts) to the test-access audit log;
raw development features for the float64 proxy path are read only through the audited
``load_development_data``.

Proxy precision policy (T40, D-74): proxies are computed in float64 from ``FeatureScaler.transform64`` of the
raw development features (the Phase 3 computation), normalised with the training-fitted proxy scaler, and
converted to float32 once, at the model-input boundary; the same functions are used for clean and perturbed
graphs. The scalers are rebuilt from their stored records and must reproduce their manifest hashes.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.preprocessing import FeatureScaler
from elliptic_gnn.graphs.proxies import ProxyScaler
from elliptic_gnn.models.adapter import TEST_START, ProxyRecord, TopologyRecord
from elliptic_gnn.models.data import edge_index_sha256

__all__ = ["PipelineArtifactSource", "rebuild_feature_scaler", "rebuild_proxy_scaler"]


def rebuild_feature_scaler(record: dict[str, Any]) -> FeatureScaler:
    sc = FeatureScaler(
        fold=record["fold"],
        feature_set=record["feature_set"],
        columns=tuple(record["feature_order_csv_columns"]),
        train_steps=tuple(record["train_steps"]),
        n_fit=int(record["fit_population_count"]),
        fit_population_sha256=record["fit_population_sha256"],
        mean=np.asarray(record["mean"], dtype=np.float64),
        var=np.asarray(record["var"], dtype=np.float64),
        constant=np.asarray(record["var"], dtype=np.float64) == 0.0,
        dataset_manifest_sha256=record["dataset_manifest_sha256"],
    )
    if sc.scaler_hash != record["scaler_hash"]:
        raise IntegrityError(
            f"feature scaler {record['fold']}/{record['feature_set']} does not reproduce its hash"
        )
    return sc


def rebuild_proxy_scaler(summary: dict[str, Any]) -> ProxyScaler:
    ps = ProxyScaler(
        fold=summary["fold"],
        feature_set=summary["feature_set"],
        train_steps=tuple(summary["train_steps"]),
        mean=np.asarray(summary["mean"], dtype=np.float64),
        std=np.asarray(summary["std"], dtype=np.float64),
        n_fit=tuple(int(c) for c in summary["fit_counts"]),  # type: ignore[arg-type]
    )
    if ps.scaler_hash != summary["proxy_scaler_hash"]:
        raise IntegrityError(
            f"proxy scaler {summary['fold']}/{summary['feature_set']} does not reproduce its hash"
        )
    return ps


class PipelineArtifactSource:
    """Adapter source over the real Phase 3 development artifacts (``provenance = "development"``)."""

    provenance: Literal["synthetic", "development"] = "development"

    def __init__(self, root: Path, *, purpose: str) -> None:
        from elliptic_gnn.graphs.pipeline import GraphPipeline

        self.root = Path(root)
        self.purpose = purpose
        self.pipe = GraphPipeline(self.root)
        self.dataset_manifest_sha256: str | None = self.pipe.upstream["dataset_manifest_sha256"]
        self.graph_artifact_root: str | None = f"artifacts/graphs/{self.pipe.store.root_hash}"
        self.provenance_id = f"development:{self.pipe.store.root_hash}"
        self.reads = 0
        self._raw: dict[int, np.ndarray] | None = None
        self._scalers = {
            (s["fold"], s["feature_set"]): s for s in self.pipe._read("scaler_manifest.json")["scalers"]
        }
        self._proxy_scalers = {
            (p["fold"], p["feature_set"]): p
            for p in self.pipe._read("proxy_scaler_manifest.json")["proxy_scalers"]
        }
        self._pert = {
            (r["ptype"], r["level"], r["seed"], r["step"]): r["edge_hash"]
            for r in self.pipe._read("perturbation_manifest.json")["records"]
        }
        self._sp = {
            (e["model_seed"], e["snapshot"]): e
            for e in self.pipe._read("sp_permutation_manifest.json")["entries"]
        }
        self._audit("started")

    # ---------------------------------------------------------------- audit
    def _audit(self, outcome: str) -> None:
        entry = {
            "ts": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "event": "development_artifact_access",
            "outcome": outcome,
            "purpose": self.purpose,
            "artifact_reads": self.reads,
            "grants_training_or_evaluation": False,
            "test_lock_state": "LOCKED",
        }
        log = self.pipe.audit_log
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def close(self) -> None:
        self._audit("completed")

    @staticmethod
    def _check_step(step: int) -> None:
        if step >= TEST_START:
            raise TestAccessDenied(
                "UNAUTHORIZED_EVALUATION", f"step {step} belongs to the locked test period"
            )

    # ---------------------------------------------------------------- ArtifactSource
    def fold_steps(self, fold: str) -> tuple[tuple[int, int], tuple[int, int]]:
        f = self.pipe.tp.fold(fold)
        return (f.train.start, f.train.end), (f.val.start, f.val.end)

    def feature_scaler_hash(self, fold: str, feature_set: str) -> str:
        return str(self._scalers[(fold, feature_set)]["scaler_hash"])

    def feature_scaler(self, fold: str, feature_set: str) -> FeatureScaler:
        path = self.pipe.store.base / "scalers" / f"{fold}_{feature_set}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["scaler_hash"] != self.feature_scaler_hash(fold, feature_set):
            raise IntegrityError("restricted scaler record differs from the scaler manifest")
        return rebuild_feature_scaler(record)

    def proxy_scaler(self, fold: str, feature_set: str) -> ProxyScaler:
        return rebuild_proxy_scaler(self._proxy_scalers[(fold, feature_set)])

    def topology(self, step: int) -> TopologyRecord:
        self._check_step(step)
        self.reads += 1
        g = self.pipe.load_topology(step)
        return TopologyRecord(g.tx_ids, g.edge_index, g.labels, g.node_order_hash())

    def features(self, fold: str, feature_set: str, step: int) -> np.ndarray:
        self._check_step(step)
        self.reads += 1
        return self.pipe.load_features(fold, feature_set, step)

    def proxies(self, fold: str, feature_set: str, step: int) -> ProxyRecord:
        self._check_step(step)
        self.reads += 1
        a = self.pipe.load_proxies(fold, feature_set, step)
        return ProxyRecord(a["r"], a["incoming_available"], a["outgoing_available"])

    def perturbation(self, ptype: str, level: float, seed: int, step: int) -> tuple[np.ndarray, str]:
        from elliptic_gnn.graphs.pipeline import _pert_path

        self._check_step(step)
        self.reads += 1
        key = self.pipe._key(
            "perturbation",
            snapshot=step,
            perturbation_type=ptype,
            perturbation_level=level,
            perturbation_seed=seed,
        )
        rel = _pert_path(ptype, level, seed, step)
        ei = self.pipe.store.load(rel, key)["edge_index"]  # file hash, key and content hash verified here
        if self.pipe.store.index[rel]["content_sha256"] != self._pert[(ptype, level, seed, step)]:
            raise IntegrityError(f"perturbation {rel} differs from the perturbation manifest")
        return ei, edge_index_sha256(ei)

    def sp_permutation(self, model_seed: int, step: int) -> tuple[np.ndarray, str]:
        self._check_step(step)
        self.reads += 1
        key = self.pipe._key(
            "sp_permutation", fold="F3", feature_set="TX", snapshot=step, perturbation_seed=model_seed
        )
        perm = self.pipe.store.load(f"sp_permutations/seed{model_seed}/snapshot_{step:02d}.npz", key)["perm"]
        return perm, str(self._sp[(model_seed, step)]["permutation_sha256"])

    def sp_node_order(self, model_seed: int, step: int) -> str:
        return str(self._sp[(model_seed, step)]["node_order_sha256"])

    # ---------------------------------------------------------------- float64 proxy path (T40)
    def standardized_features64(self, fold: str, feature_set: str, step: int) -> np.ndarray:
        """FeatureScaler.transform64 of the raw development features (audited loader; steps <= 34 only)."""
        self._check_step(step)
        if self._raw is None:
            from elliptic_gnn.data.access import load_development_data

            view = load_development_data(
                self.root, purpose=f"{self.purpose}: float64 proxy path", audit_log=self.pipe.audit_log
            )
            topo = {t: self.pipe.load_topology(t) for t in range(1, TEST_START)}
            self._raw = self.pipe._raw_blocks(view, topo)
        sc = self.feature_scaler(fold, feature_set)
        cols = [c - 2 for c in sc.columns]
        return sc.transform64(self._raw[step][:, cols])
