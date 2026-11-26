"""Development adapter integrity validation and proxy numerical consistency (Phase 6A; REAL_DATA_ADAPTER.md,
PROXY_NUMERICAL_CONSISTENCY.md).

Authorised in Phase 6A as ``adapter_validation``: artifact loading, hash verification, shape and alignment
checks, fold construction, feature/proxy consistency, CPU tensor construction and a device transfer for memory
measurement. **No model is built, run, fitted or evaluated**; the development folds built here are refused by
every fit/predict call (checked). Steps 35-49 are never read. Outputs are aggregate (counts, dimensions,
hashes, maxima of differences, timings); no feature, proxy or label value is written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.graphs.proxies import compute_raw_proxies
from elliptic_gnn.models.adapter import AdapterRequest, ExpectedIdentity, build_fold, node_order_sha256
from elliptic_gnn.models.data import FoldData
from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
from elliptic_gnn.training.authorization import (
    TrainingNotAuthorizedError,
    assert_authorized,
    assert_fold_allowed,
)

__all__ = ["FOLD_SETS", "TOLERANCES", "proxy_consistency", "validate_development_adapter"]

FOLD_SETS = (("F1", "TX"), ("F2", "TX"), ("F3", "TX"), ("F3", "LOCAL"), ("F3", "FULL"))
#: float32 machine epsilon ~ 1.19e-7; standardised proxies are O(1-10): 1e-6 allows a few ulps of float32
#: rounding on
#: the float64 path (expected 0); the float32-feature path differs by accumulated rounding of 21-165 products.
TOLERANCES = {"float64_path_max_abs": 1e-6, "float32_feature_path_max_abs": 1e-4, "log_degree_max_abs": 1e-6}


def _expected(root: Path, source: PipelineArtifactSource, fold: str, fs: str) -> ExpectedIdentity:
    dm = json.loads((root / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    return ExpectedIdentity(
        dm["manifest_sha256"],
        source.feature_scaler_hash(fold, fs),
        source._proxy_scalers[(fold, fs)]["proxy_scaler_hash"],
    )


def _approved_columns(root: Path, fs: str) -> list[int]:
    fm = json.loads((root / "data" / "manifests" / "feature_mapping.json").read_text(encoding="utf-8"))
    return next(list(f["included_csv_columns"]) for f in fm["feature_sets"] if f["name"] == fs)


def _fold_summary(fold: FoldData, construction: dict[int, dict[str, Any]]) -> dict[str, Any]:
    label_ok = True
    counts = {"train": [0, 0, 0], "val": [0, 0, 0]}
    for s in fold.snapshots:
        c = construction[s.step]
        got = (int((s.labels == 1).sum()), int((s.labels == 0).sum()), int((s.labels == -1).sum()))
        label_ok &= got == (c["illicit"], c["licit"], c["unknown"]) and s.n_nodes == c["nodes"]
        label_ok &= node_order_sha256(s.tx_ids) == c["node_order_sha256"]
        for i, v in enumerate(got):
            counts[s.split][i] += v
    return {
        "steps": [s.step for s in fold.snapshots],
        "train_steps": [s.step for s in fold.split("train")],
        "val_steps": [s.step for s in fold.split("val")],
        "feature_dim": fold.in_dim,
        "proxy_dim": int(fold.snapshots[0].proxies.shape[1]) if fold.has_proxies else 0,  # type: ignore[union-attr]
        "nodes": int(sum(s.n_nodes for s in fold.snapshots)),
        "edges": int(sum(s.edge_index.shape[1] for s in fold.snapshots)),
        "labels_illicit_licit_unknown": counts,
        "labels_and_node_order_match_construction_manifest": bool(label_ok),
        "finite_features": bool(all(np.isfinite(s.x).all() for s in fold.snapshots)),
        "finite_proxies": bool(
            all(s.proxies is None or np.isfinite(s.proxies).all() for s in fold.snapshots)
        ),
        "proxy_scaler_hash": fold.proxy_scaler_hash,
        "array_bytes": int(
            sum(s.x.nbytes + s.edge_index.nbytes + s.labels.nbytes + s.tx_ids.nbytes for s in fold.snapshots)
            + sum(s.proxies.nbytes for s in fold.snapshots if s.proxies is not None)
        ),
    }


def _device_transfer(fold: FoldData) -> dict[str, Any]:
    """Copy the fold's tensors to CUDA and measure memory; no model is involved."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    tensors = []
    for s in fold.snapshots:
        tensors.append(torch.from_numpy(s.x).cuda())
        tensors.append(torch.from_numpy(s.edge_index).cuda())
        if s.proxies is not None:
            tensors.append(torch.from_numpy(s.proxies).cuda())
    torch.cuda.synchronize()
    out = {
        "cuda": True,
        "allocated_bytes": int(torch.cuda.memory_allocated() - base),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated() - base),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "device_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }
    del tensors
    torch.cuda.empty_cache()
    return out


def proxy_consistency(source: PipelineArtifactSource, fold: str = "F3", fs: str = "TX") -> dict[str, Any]:
    """Stored proxies vs float64/float32 recomputation; P2 degree preservation; common path."""
    ps = source.proxy_scaler(fold, fs)
    (t0, _), (_, v1) = source.fold_steps(fold)
    d64 = d32 = ddeg = 0.0
    zero_norm = missing_nonzero = 0
    for step in range(t0, v1 + 1):
        topo = source.topology(step)
        stored = source.proxies(fold, fs, step)
        x64 = source.standardized_features64(fold, fs, step)
        x32 = source.features(fold, fs, step)
        raw64 = compute_raw_proxies(x64, topo.edge_index, topo.tx_ids.size)
        zero_norm += raw64.zero_norm_pairs
        r64 = ps.transform(raw64)
        r32 = ps.transform(compute_raw_proxies(x32.astype(np.float64), topo.edge_index, topo.tx_ids.size))
        d64 = max(d64, float(np.max(np.abs(r64 - stored.r))))
        d32 = max(d32, float(np.max(np.abs(r32 - stored.r))))
        n = topo.tx_ids.size
        deg = np.stack(
            [np.bincount(topo.edge_index[1], minlength=n), np.bincount(topo.edge_index[0], minlength=n)], 1
        )
        ddeg = max(ddeg, float(np.max(np.abs((np.log1p(deg) - ps.mean[:2]) / ps.std[:2] - stored.r[:, :2]))))
        missing_nonzero += int((stored.r[~stored.incoming_available, 2] != 0).sum())
        missing_nonzero += int((stored.r[~stored.outgoing_available, 3] != 0).sum())
    p2_degree_equal = True
    p2_similarity_changed = False
    for step in range(fold_val_start(source, fold), v1 + 1):
        topo = source.topology(step)
        x64 = source.standardized_features64(fold, fs, step)
        clean = ps.transform(compute_raw_proxies(x64, topo.edge_index, topo.tx_ids.size))
        ei, _ = source.perturbation("P2", 0.25, 101, step)
        pert = ps.transform(compute_raw_proxies(x64, ei, topo.tx_ids.size))
        p2_degree_equal &= bool(np.array_equal(clean[:, :2], pert[:, :2]))
        p2_similarity_changed |= not np.array_equal(clean[:, 2:], pert[:, 2:])
    return {
        "fold": fold,
        "feature_set": fs,
        "max_abs_float64_path_vs_stored": d64,
        "max_abs_float32_feature_path_vs_stored": d32,
        "max_abs_log_degree_vs_stored": ddeg,
        "zero_norm_pairs": zero_norm,
        "unavailable_similarity_not_zero": missing_nonzero,
        "p2_degree_proxies_identical": p2_degree_equal,
        "p2_similarity_proxies_changed": p2_similarity_changed,
        "tolerances": TOLERANCES,
        "float64_path_within_tolerance": d64 <= TOLERANCES["float64_path_max_abs"],
        "log_degree_within_tolerance": ddeg <= TOLERANCES["log_degree_max_abs"],
        "policy": "float64 features (transform64) -> raw proxies -> training proxy scaler -> float32 once; "
        "identical functions for clean and perturbed graphs",
    }


def fold_val_start(source: PipelineArtifactSource, fold: str) -> int:
    return source.fold_steps(fold)[1][0]


def validate_development_adapter(root: Path, *, measure_device: bool = True) -> dict[str, Any]:
    assert_authorized("adapter_validation")
    root = Path(root)
    t_start = time.perf_counter()
    source = PipelineArtifactSource(
        root, purpose="phase6a development adapter validation (no model execution)"
    )
    construction = {
        s["step"]: s
        for s in json.loads(
            (root / "artifacts" / "manifests" / "graphs" / "graph_construction_manifest.json").read_text(
                encoding="utf-8"
            )
        )["snapshots"]
    }
    report: dict[str, Any] = {"folds": {}, "checks": {}, "synthetic": False, "model_execution": "none"}
    try:
        for fold, fs in FOLD_SETS:
            t0 = time.perf_counter()
            fd = build_fold(
                source,
                AdapterRequest(fold, fs, purpose="adapter_validation"),
                _expected(root, source, fold, fs),
            )
            summary = _fold_summary(fd, construction)
            summary["approved_columns_match"] = source.feature_scaler(fold, fs).columns == tuple(
                _approved_columns(root, fs)
            )
            summary["seconds"] = time.perf_counter() - t0
            if fold == "F3" and fs == "TX" and measure_device:
                summary["device_transfer"] = _device_transfer(fd)
            try:
                assert_fold_allowed(fd)
                summary["model_execution_refused"] = False
            except TrainingNotAuthorizedError:
                summary["model_execution_refused"] = True
            report["folds"][f"{fold}/{fs}"] = summary
        for ptype in ("P1", "P2"):
            fd = build_fold(
                source,
                AdapterRequest(
                    "F3",
                    "TX",
                    perturbation=(ptype, 0.25, 101),
                    sp_model_seed=42,
                    purpose="adapter_validation",
                ),
                _expected(root, source, "F3", "TX"),
            )
            report["folds"][f"F3/TX/{ptype}-0.25-seed101+SP42"] = {
                "val_steps": [s.step for s in fd.split("val")],
                "proxies_recomputed_on_active_graph": all(
                    s.proxy_source_sha256 is not None for s in fd.split("val")
                ),
                "finite_proxies": bool(
                    all(np.isfinite(s.proxies).all() for s in fd.split("val") if s.proxies is not None)
                ),
            }
        report["proxy_consistency"] = proxy_consistency(source)
        refused = False
        try:
            source.topology(35)
        except TestAccessDenied:
            refused = True
        report["checks"]["test_step_35_refused"] = refused
        report["checks"]["tx_dimension_21"] = report["folds"]["F3/TX"]["feature_dim"] == 21
        report["checks"]["local_full_dimensions"] = (
            report["folds"]["F3/LOCAL"]["feature_dim"],
            report["folds"]["F3/FULL"]["feature_dim"],
        ) == (93, 165)
        report["checks"]["all_labels_aligned"] = all(
            v.get("labels_and_node_order_match_construction_manifest", True) for v in report["folds"].values()
        )
        report["checks"]["all_columns_approved"] = all(
            v.get("approved_columns_match", True) for v in report["folds"].values()
        )
        report["checks"]["model_execution_refused_for_development_folds"] = all(
            v.get("model_execution_refused", True) for v in report["folds"].values()
        )
        report["artifact_reads"] = source.reads
    finally:
        source.close()
    report["seconds_total"] = time.perf_counter() - t_start
    report["passed"] = bool(
        all(report["checks"].values())
        and report["proxy_consistency"]["float64_path_within_tolerance"]
        and report["proxy_consistency"]["log_degree_within_tolerance"]
        and report["proxy_consistency"]["p2_degree_proxies_identical"]
        and report["proxy_consistency"]["unavailable_similarity_not_zero"] == 0
    )
    return report
