"""Isolated synthetic repository for validating the production FAZ 10 analysis entry point (amendment v1.0.6).

Builds, in an empty directory, every input the real analysis reads: the frozen protocol and policy files
(copied byte-identically), a synthetic main development summary (validation AP), the final checkpoint
manifest, final test plan, final metric and prediction manifests, the FAZ 10 analysis-input manifest
(self-hashed) and 670 synthetic prediction artifacts (``synthetic=True``) for the frozen evaluation design,
plus the aggregate sources of the descriptive analysis. Metric records are produced with the frozen
``evaluate`` so that the input recomputation check is exercised. No real data are read or written.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.analysis.inputs import (
    DESIGN,
    FINAL_DIR,
    INPUT_MANIFEST,
    LEVEL_CODES,
    MODEL_SEEDS,
    TEST_STEPS,
    parse_condition,
)
from elliptic_gnn.config.hashing import config_hash

__all__ = ["build_synthetic_repository", "seal"]

GATED = ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform")
QUALITY = {
    "rf": 1.4,
    "xgb": 1.2,
    "mlp": 1.1,
    "sage": 0.9,
    "dirsage": 1.2,
    "dirsage_g": 1.3,
    "ra_dirsage": 1.25,
    "ri_dirsage_g": 1.15,
    "sp_dirsage": 1.3,
    "dirsage_uniform": 1.0,
}
VALIDATION = {
    "rf": 0.61,
    "xgb": 0.64,
    "mlp": 0.58,
    "sage": 0.75,
    "dirsage": 0.80,
    "dirsage_g": 0.78,
    "ra_dirsage": 0.781,
}


def _finite(obj: Any) -> Any:
    """Undefined metrics are stored as null (never 0), as in the real final metric manifest."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def seal(body: dict[str, Any]) -> dict[str, Any]:
    body = _finite({k: v for k, v in body.items() if k != "manifest_sha256"})
    body["manifest_sha256"] = config_hash(body)
    return body


def _write(root: Path, rel: Path | str, body: Any) -> None:
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _h(*parts: Any) -> str:
    return config_hash(list(parts))


def _gates(rng: np.random.Generator, n_nodes: int) -> dict[str, Any]:
    def layer() -> dict[str, Any]:
        w = rng.dirichlet([3, 1.5, 1.5])
        return {
            "channels": {
                c: {
                    "mean": float(v),
                    "mean_when_available": float(min(1.0, v * 1.2)),
                    "median": float(v),
                    "std": 0.1,
                }
                for c, v in zip(("self", "in", "out"), w, strict=True)
            },
            "normalised_entropy_mean_k_ge_2": float(rng.uniform(0.3, 0.8)),
            "mean_weight_by_availability_pattern": {
                "self_in_out": {"self": float(w[0]), "in": float(w[1]), "out": float(w[2])}
            },
        }

    third = n_nodes // 3
    return {
        "summary": {
            "availability_patterns": {
                "self_in": third,
                "self_in_out": n_nodes - 2 * third,
                "self_only": 0,
                "self_out": third,
            },
            "fusion": "gate",
            "layers": [layer(), layer()],
        },
        "extras": {
            "layers": [{"saturated_fraction_k_ge_2": float(rng.uniform(0, 0.3))} for _ in range(2)],
            "masked_channel_violations": 0,
        },
        "validation": {"passed": True, "isolated_nodes": 0, "max_abs_sum_deviation": 1e-7},
    }


def build_synthetic_repository(
    root: Path,
    source_root: Path,
    *,
    nodes_per_step: int = 24,
    unknown_per_step: int = 4,
    seed: int = 7,
) -> dict[str, Any]:
    """Write a complete synthetic FAZ 10 input repository under ``root`` (must be empty or absent)."""
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, save_predictions
    from elliptic_gnn.models.data import PredictionSet

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    rng = np.random.default_rng(seed)
    for cfg_rel in (
        "configs/protocols/research_protocol_v1.0.0.yaml",
        "configs/protocols/protocol_policies_v1.0.0.yaml",
    ):
        (root / cfg_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(source_root) / cfg_rel, root / cfg_rel)
    steps = np.repeat(np.array(TEST_STEPS, dtype=np.int64), nodes_per_step + unknown_per_step)
    node_ids = np.concatenate(
        [np.arange(nodes_per_step + unknown_per_step) + 1000 * t for t in TEST_STEPS]
    ).astype(np.int64)
    labels = []
    for i, _t in enumerate(TEST_STEPS):
        k = max(2, round(nodes_per_step * (0.25 if i < 8 else 0.12)))
        y = np.array([1] * k + [0] * (nodes_per_step - k) + [-1] * unknown_per_step, dtype=np.int8)
        labels.append(rng.permutation(y))
    lab = np.concatenate(labels)
    signal = rng.normal(0, 1, lab.size)
    step_effect = {int(t): float(rng.normal(0, 0.5)) for t in TEST_STEPS}
    # main development summary (validation)
    slots_dev = []
    for fs in ("TX", "LOCAL", "FULL"):
        for m in ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"):
            for s in MODEL_SEEDS:
                slots_dev.append(
                    {
                        "model_id": m,
                        "feature_set": fs,
                        "fold": "F3",
                        "seed": s,
                        "eligible": True,
                        "metrics": {
                            "pooled_ap": VALIDATION[m] + (0.15 if fs != "TX" else 0) + 0.001 * (s % 7)
                        },
                        "n_params": None if m in ("rf", "xgb") else 1000 + len(m),
                        "checkpoint_bytes": 100000 + len(m),
                    }
                )
    _write(
        root,
        "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json",
        seal(
            {
                "schema_id": "main-development-summary/v1",
                "label": "DEVELOPMENT / VALIDATION (synthetic)",
                "development_only": True,
                "slots": slots_dev,
            }
        ),
    )
    entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    pred_entries: list[dict[str, Any]] = []
    ck_slots: list[dict[str, Any]] = []
    auth = "SYN-A1"
    for n, (exp, m, fs, cond) in enumerate(DESIGN):
        for s in MODEL_SEEDS:
            slot_id = f"{m}:{fs}:{'e2' if cond == 'p2_max_rewired' else 'clean'}:s{s}"
            ck = _h("ck", slot_id)
            parsed = parse_condition(cond)
            noise = rng.normal(0, 1, lab.size)
            shift = np.array([step_effect[int(t)] for t in steps])
            q = QUALITY[m] * (0.8 if cond == "p2_max_rewired" else 1.0)
            if parsed is not None:
                q *= 1 - (0.25 if parsed[0] == "P2" else 0.15) * parsed[1]
            z = q * (lab == 1) * 1.5 + 0.6 * signal + 0.8 * noise + 0.2 * shift + 0.05 * (s % 5)
            scores = 1 / (1 + np.exp(-z + 1))
            pred = PredictionSet(
                m, s, "F3", fs, "probability", steps.copy(), node_ids.copy(), lab.copy(), scores
            )
            op = f"{exp}:{m}:{fs}:s{s}:{cond}"
            rel = (
                Path("artifacts/finaltest/SYN/runs")
                / f"R{n:03d}_{m}_{fs}_s{s}_{cond}"
                / "predictions_test.npz"
            )
            sha = save_predictions(
                root / rel,
                pred,
                PredictionArtifactMeta(
                    experiment_id=exp,
                    run_id=op,
                    model_id=m,
                    model_seed=s,
                    fold="F3",
                    feature_set=fs,
                    split="val",
                    score_type="probability",
                    checkpoint_sha256=ck,
                    dataset_manifest_sha256=None,
                    preprocessing_hash="synthetic",
                    perturbation=cond,
                    synthetic=True,
                    n_rows=int(lab.size),
                ),
            )
            thr: dict[str, Any] = {
                "default": 0.5,
                "f1_opt": 0.55,
                "low_fpr": 0.8,
                "low_fpr_status": "OK",
                "validation_predictions_sha256": _h("val", slot_id),
                "bound_checkpoint_sha256": ck,
                "target_fpr": 0.01,
            }
            rep = evaluate(pred, {k: thr[k] for k in ("default", "f1_opt", "low_fpr")})
            status = "ACHIEVED" if parsed is not None else None
            rec_path = root / rel.parent / "run_record.json"
            rec_path.write_text(
                json.dumps(
                    {
                        "sp_permutations": {
                            "steps": 15,
                            "permutation_sha256": {str(t): _h("perm", s, t) for t in TEST_STEPS},
                        }
                        if m == "sp_dirsage"
                        else None
                    }
                ),
                encoding="utf-8",
            )
            entries.append(
                {
                    "op_id": op,
                    "experiment_id": exp,
                    "model_id": m,
                    "feature_set": fs,
                    "model_seed": s,
                    "graph_condition": cond,
                    "perturbation_seed": parsed[2] if parsed else None,
                    "slot_id": slot_id,
                    "status": "COMPLETED",
                    "eligible": True,
                    "checkpoint_sha256": ck,
                    "predictions_file": rel.as_posix(),
                    "predictions_sha256": sha,
                    "active_graph_sha256": {},
                    "threshold_provenance": thr,
                    "undefined_snapshots": {},
                    "condition_status": status,
                }
            )
            rows.append(
                {
                    "op_id": op,
                    "operation": "test_inference",
                    "experiment_id": exp,
                    "model_id": m,
                    "feature_set": fs,
                    "seed": s,
                    "graph_condition": cond,
                    "slot_id": slot_id,
                    "status": "COMPLETED",
                    "eligible": True,
                    "thresholds": thr,
                    "gates": _gates(rng, int(lab.size)) if m in GATED else None,
                    "resources": {
                        "fold_construction_s": 0.1,
                        "predict_wall_s": 0.2,
                        "end_to_end_job_wall_s": 0.5,
                        "process_os_peak_rss_bytes": 10**9,
                        "gpu_peak_allocated_bytes": 10**8,
                        "gpu_peak_reserved_bytes": 2 * 10**8,
                    },
                    "metrics": {
                        "pooled_ap": rep.pooled_ap,
                        "macro_snapshot_ap": rep.macro_ap,
                        "roc_auc": rep.pooled_roc_auc,
                        "per_snapshot_ap": {str(k): v for k, v in rep.per_snapshot_ap.items()},
                        "undefined_snapshots": {},
                        "at_threshold": rep.threshold_metrics,
                    },
                }
            )
            pred_entries.append({"op_id": op, "predictions_sha256": sha, "run_dir": rel.parent.as_posix()})
            if not any(x["slot_id"] == slot_id for x in ck_slots):
                ck_slots.append({"slot_id": slot_id, "checkpoint_sha256": ck, "eligible": True})
    metric = seal({"schema_id": "final-metric-manifest/v1", "authorization_id": auth, "rows": rows})
    predm = seal(
        {"schema_id": "final-prediction-manifest/v1", "authorization_id": auth, "entries": pred_entries}
    )
    ckm = seal({"schema_id": "final-checkpoint-manifest/v1", "slots": ck_slots})
    plan = seal({"schema_id": "final-test-plan/v1", "synthetic": True})
    _write(root, FINAL_DIR / f"final_metric_manifest_{auth}.json", metric)
    _write(root, FINAL_DIR / f"final_prediction_manifest_{auth}.json", predm)
    _write(root, FINAL_DIR / "final_checkpoint_manifest.json", ckm)
    _write(root, FINAL_DIR / "final_test_plan.json", plan)
    man = seal(
        {
            "schema_id": "faz10-analysis-input-manifest/v1",
            "label": "SYNTHETIC",
            "synthetic": True,
            "authorization_id": auth,
            "test_campaign_id": "SYN",
            "final_metric_manifest_sha256": metric["manifest_sha256"],
            "final_prediction_manifest_sha256": predm["manifest_sha256"],
            "final_checkpoint_manifest_sha256": ckm["manifest_sha256"],
            "final_test_plan_sha256": plan["manifest_sha256"],
            "entries": entries,
        }
    )
    _write(root, INPUT_MANIFEST, man)
    # descriptive aggregate sources
    _write(
        root,
        "data/manifests/partition_manifest.json",
        {
            "manifest_sha256": _h("part"),
            "partitions": [
                {
                    "fold": "F3",
                    "role": "train",
                    "steps": {"start": 1, "end": 28},
                    "n_transactions": 1000,
                    "n_labelled": 300,
                },
                {
                    "fold": "F3",
                    "role": "val",
                    "steps": {"start": 29, "end": 34},
                    "n_transactions": 200,
                    "n_labelled": 60,
                },
            ],
        },
    )
    _write(root, "data/manifests/dataset_manifest.json", {"manifest_sha256": _h("ds")})
    _write(
        root,
        "artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json",
        {
            "inherited": {
                "dirsage_uniform": "dirsage_g",
                "ri_dirsage_g": "ra_dirsage",
                "sp_dirsage": "ra_dirsage",
            },
            "models": {
                m: {
                    "selected_candidate": "C1",
                    "raw_highest_candidate": "C1",
                    "selected_config": {
                        "hidden_dim": 64,
                        "num_layers": 2,
                        "dropout": 0.2,
                        "training": {"lr": 0.001, "weight_decay": 0.0005},
                    },
                }
                for m in ("mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage", "rf", "xgb")
            },
        },
    )
    dev_e2 = [
        {"snapshot": t, "status": "BELOW_TARGET", "n_edges": 100, "achieved_ratio": 0.99}
        for t in range(1, 35)
    ]
    _write(
        root,
        "artifacts/metrics/phase8/phase8_tables.json",
        {
            "e2_topology": {"sage": {}, "dirsage": {}},
            "e2_graphs": {"pooled_achieved_ratio": 0.99, "status": "COMPLETE", "per_snapshot": dev_e2},
            "s_cost": {
                m: {"model_only_latency_s": 0.01, "end_to_end_latency_s": 0.02, "checkpoint_bytes": 10**5}
                for m in QUALITY
            },
        },
    )
    _write(root, "artifacts/metrics/phase7b/main_profiling.json", {"synthetic": True})
    gdir = Path("artifacts/finaltest/FAZ9-FINAL/graphs")
    _write(
        root,
        gdir / "e2_test_manifest.json",
        {
            "pooled_edge_weighted_achieved_ratio": 0.99,
            "status": "COMPLETE",
            "snapshots": [{"achieved_ratio": 0.99, "status": "BELOW_TARGET"} for _ in TEST_STEPS],
        },
    )
    _write(
        root,
        gdir / "test_perturbation_manifest.json",
        {
            "conditions": [
                {
                    "ptype": pt,
                    "level": lv,
                    "seed": ps,
                    "pooled_realised_ratio": lv * (1.0 if pt == "P1" else 1.001),
                    "status": "ACHIEVED",
                }
                for pt in ("P1", "P2")
                for lv in LEVEL_CODES.values()
                for ps in (101, 202, 303)
            ]
        },
    )
    _write(root, gdir / "test_graph_manifest.json", {"fitted_on_test": False})
    return {
        "entries": len(entries),
        "labelled": int((lab >= 0).sum()),
        "manifest_sha256": man["manifest_sha256"],
    }
