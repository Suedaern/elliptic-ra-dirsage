"""Phase 6B pilot analysis: run table, run 7 vs run 10 reproducibility, resource summary and the runtime /
disk projection for the remaining experiment matrix (COMPUTATIONAL_FEASIBILITY.md).

Reads the local pilot records (git-ignored) and writes **aggregate** summaries only (no node-level values).
The projection is an extrapolation from one F3/TX pilot per model; every scaling factor is stated and three
scenarios (lower / central / conservative) are reported.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.experiments.pilot_runner import (
    LEDGER_FILE,
    PILOT_ROOT,
    _clean,
    _hashes,
    job_config,
    pilot_jobs,
    run_identity,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus

__all__ = ["determinism", "load_records", "projection", "run_table", "write_summaries"]

OUT_DIR = Path("artifacts") / "metrics" / "phase6b"
#: Node counts per development fold (training + validation snapshots; adapter validation, Phase 6A) and
#: labelled training nodes (tabular fit population).
FOLD_NODES = {"F1": 100_193, "F2": 116_529, "F3": 136_265}
FOLD_LABELLED_TRAIN = {"F1": 1_280 + 14_764, "F2": 2_029 + 19_264, "F3": 2_542 + 22_665}
F3_VAL_NODES = 920 + 3_767 + 15_049
#: Locked test period size (number of test transaction IDs, sentinel S1 output; no test data was read).
TEST_NODES = 67_504
FEATURE_DIMS = {"TX": 21, "LOCAL": 93, "FULL": 165}


def load_records(root: Path) -> dict[str, dict[str, Any]]:
    """Latest attempt per pilot job: run record (completed) or failure record, with ledger status."""
    root = Path(root).resolve()
    from elliptic_gnn.experiments.pilot import load_pilot_plan

    pilot = load_pilot_plan(root)
    h = _hashes(root)
    out: dict[str, dict[str, Any]] = {}
    with Ledger(root / LEDGER_FILE) as ledger:
        for pj in pilot_jobs(root):
            ident = run_identity(pj, job_config(pilot, pj).config_hash(), h["dataset_manifest_sha256"])
            atts = ledger.attempts(ident.run_key())
            if not atts:
                out[pj.number] = {
                    "status": "NOT_ATTEMPTED",
                    "job_id": pj.job.job_id,
                    "model_id": pj.job.model_id,
                }
                continue
            a = atts[-1]
            d = root / PILOT_ROOT / pj.slug / a.attempt_id
            if a.status == RunStatus.COMPLETED:
                rec = json.loads((d / "run_record.json").read_text(encoding="utf-8"))
            elif (d / "failure.json").is_file():
                rec = json.loads((d / "failure.json").read_text(encoding="utf-8"))
            else:
                rec = {}
            rec |= {
                "ledger_status": a.status.value,
                "ledger_runtime_s": a.runtime_s,
                "_dir": str(d),
                "failure_reason": a.failure_reason,
                "job_id": pj.job.job_id,
                "model_id": pj.job.model_id,
            }
            out[pj.number] = rec
    progress = root / PILOT_ROOT / "progress.jsonl"
    if progress.is_file():
        for line in progress.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["job"] in out:
                out[e["job"]]["orchestrator_wall_s"] = e["wall_s"]
    return out


def run_table(records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for number, r in records.items():
        if not number.startswith("run"):
            continue
        row: dict[str, Any] = {
            "run": number,
            "model": r.get("model_id"),
            "status": r.get("ledger_status", r.get("status")),
        }
        if r.get("ledger_status") == "COMPLETED":
            m = r["metrics"]
            f1 = m["at_threshold"]["f1_opt"]
            d05 = m["at_threshold"]["default"]
            tr = r["training"]
            res = r["resources"]
            row |= {
                "pooled_ap": m["pooled_ap"],
                "macro_snapshot_ap": m["macro_snapshot_ap"],
                "roc_auc": m["roc_auc"],
                "f1_at_f1_opt": f1["f1_illicit"],
                "mcc_at_f1_opt": f1["mcc"],
                "f1_at_0_5": d05["f1_illicit"],
                "mcc_at_0_5": d05["mcc"],
                "best_epoch_or_iteration": tr.get("best_epoch", tr.get("best_iteration")),
                "stopping_epoch_or_rounds": tr.get("epochs_run", tr.get("boosting_rounds_run")),
                "training_wall_s": res["training_wall_s"],
                "job_wall_s": r.get("orchestrator_wall_s", res["end_to_end_job_wall_s"]),
                "peak_rss_bytes": res["process_os_peak_rss_bytes"],
                "gpu_peak_allocated_bytes": res["gpu_peak_allocated_bytes"],
                "gpu_peak_reserved_bytes": res["gpu_peak_reserved_bytes"],
            }
        else:
            row["failure"] = r.get("failure_reason") or r.get("error")
        rows.append(row)
    return rows


def _max_abs(a: list[float], b: list[float]) -> dict[str, Any]:
    n = min(len(a), len(b))
    x, y = np.asarray(a[:n]), np.asarray(b[:n])
    diff = np.abs(x - y)
    first = int(np.argmax(diff > 0)) + 1 if np.any(diff > 0) else None
    return {
        "compared_epochs": n,
        "max_abs_diff": float(diff.max()) if n else None,
        "first_differing_epoch": first,
        "lengths": [len(a), len(b)],
    }


def determinism(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run 7 vs run 10 (PILOT_REPRODUCIBILITY_ASSESSMENT §1); descriptive, no pass tolerance."""
    from elliptic_gnn.evaluation.predictions import load_predictions

    r7, r10 = records.get("run-07", {}), records.get("run-10", {})
    if r7.get("ledger_status") != "COMPLETED" or r10.get("ledger_status") != "COMPLETED":
        return {"status": "NOT_ASSESSABLE", "reason": "run 7 or run 10 did not complete"}
    identity_fields = (
        "config_hash",
        "training_population_sha256",
        "validation_population_sha256",
        "dataset_manifest_sha256",
        "graph_artifact_root",
        "feature_scaler_hash",
        "proxy_scaler_hash",
        "device",
    )
    ident = {
        f: {"run7": r7.get(f), "run10": r10.get(f), "equal": r7.get(f) == r10.get(f)} for f in identity_fields
    }
    ident["seed"] = {
        "run7": r7["config"]["seed"],
        "run10": r10["config"]["seed"],
        "equal": r7["config"]["seed"] == r10["config"]["seed"],
    }
    ident["experiment_id"] = {
        "run7": r7["experiment_id"],
        "run10": r10["experiment_id"],
        "equal": r7["experiment_id"] == r10["experiment_id"],
    }
    t7, t10 = r7["training"], r10["training"]
    d7, d10 = Path(r7["_dir"]), Path(r10["_dir"])
    p7, _ = load_predictions(d7 / "predictions_val.npz", expected_sha256=r7["predictions"]["sha256"])
    p10, _ = load_predictions(d10 / "predictions_val.npz", expected_sha256=r10["predictions"]["sha256"])
    aligned = bool(np.array_equal(p7.node_ids, p10.node_ids) and np.array_equal(p7.steps, p10.steps))
    dp = np.abs(p7.scores - p10.scores)
    g7, g10 = np.load(d7 / "gates_val.npz"), np.load(d10 / "gates_val.npz")
    dg = np.abs(g7["alphas"] - g10["alphas"])
    best_equal = t7["best_epoch"] == t10["best_epoch"] and t7["epochs_run"] == t10["epochs_run"]
    bitwise = (
        best_equal and float(dp.max()) == 0.0 and t7["best_parameter_sha256"] == t10["best_parameter_sha256"]
    )
    outcome = (
        "bitwise identical" if bitwise else ("numerically different" if best_equal else "trajectory diverged")
    )
    return {
        "status": "ASSESSED",
        "outcome": outcome,
        "identity_checks": ident,
        "all_identity_checks_equal": all(v["equal"] for k, v in ident.items() if k != "experiment_id"),
        "initial_parameter_sha256_equal": t7["initial_parameter_sha256"] == t10["initial_parameter_sha256"],
        "best_parameter_sha256_equal": t7["best_parameter_sha256"] == t10["best_parameter_sha256"],
        "best_epoch": [t7["best_epoch"], t10["best_epoch"]],
        "stopping_epoch": [t7["epochs_run"], t10["epochs_run"]],
        "best_val_ap": [t7["best_val_ap"], t10["best_val_ap"]],
        "best_val_ap_abs_diff": abs(t7["best_val_ap"] - t10["best_val_ap"]),
        "train_loss_trajectory": _max_abs(t7["train_loss_trajectory"], t10["train_loss_trajectory"]),
        "val_ap_trajectory": _max_abs(t7["val_ap_trajectory"], t10["val_ap_trajectory"]),
        "initial_train_loss_abs_diff": abs(t7["initial_train_loss"] - t10["initial_train_loss"]),
        "predictions": {
            "aligned": aligned,
            "max_abs_diff": float(dp.max()),
            "mean_abs_diff": float(dp.mean()),
            "share_rows_differing": float((dp > 0).mean()),
        },
        "pooled_ap": [r7["metrics"]["pooled_ap"], r10["metrics"]["pooled_ap"]],
        "gates": {"max_abs_diff": float(dg.max()), "mean_abs_diff": float(dg.mean())},
        "runtime_training_wall_s": [r7["resources"]["training_wall_s"], r10["resources"]["training_wall_s"]],
        "gpu_peak_allocated_bytes": [
            r7["resources"]["gpu_peak_allocated_bytes"],
            r10["resources"]["gpu_peak_allocated_bytes"],
        ],
        "note": "descriptive; no passing tolerance was pre-specified; the two runs are not independent seeds",
    }


def _neural_width_factor(model: str, feature_set: str, hidden: int) -> float:
    """Ratio of trainable parameters to the F3/TX hidden-64 pilot network (dense-compute proxy)."""
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.config import DIRECTIONAL_IDS, config_for
    from elliptic_gnn.models.gnn.networks import count_parameters

    def params(fs: str, h: int) -> int:
        extra = {"feature_set": fs} if model in DIRECTIONAL_IDS else {}
        m: Any = make_baseline(config_for(model, in_dim=FEATURE_DIMS[fs], hidden_dim=h, **extra))
        return int(count_parameters(m.net)["total"])

    return params(feature_set, hidden) / params("TX", 64)


def projection(
    root: Path,
    records: dict[str, dict[str, Any]],
    *,
    max_epochs: int = 200,
    h128_runtime_ratio: dict[str, float] | None = None,
    neural_training_factor: float = 1.0,
) -> dict[str, Any]:
    """Runtime and disk projection for the remaining matrix (pilot jobs excluded)."""
    from elliptic_gnn.experiments.plan import load_plan

    plan = load_plan(root)
    done = {
        r["model_id"]: r
        for k, r in records.items()
        if k.startswith("run") and r.get("ledger_status") == "COMPLETED"
    }
    neural_epochs = [r["training"]["epochs_run"] for r in done.values() if "epochs_run" in r["training"]]
    min_epochs = min(neural_epochs) if neural_epochs else 200
    parent = {"ri_dirsage_g": "ri_dirsage_g", "sp_dirsage": "sp_dirsage", "dirsage_uniform": "dirsage_g"}
    cache: dict[tuple[str, str, int], float] = {}

    def width(model: str, fs: str, h: int) -> float:
        key = (model, fs, h)
        if key not in cache:
            cache[key] = _neural_width_factor(model, fs, h)
        return cache[key]

    groups: dict[str, dict[str, float]] = defaultdict(
        lambda: {"jobs": 0, "lower_s": 0.0, "central_s": 0.0, "conservative_s": 0.0}
    )
    missing: set[str] = set()
    for j in plan.by_operation("train"):
        if j.stage == "pilot":
            continue
        src_model = parent.get(j.model_id, j.model_id)
        r = done.get(src_model)
        if r is None:
            missing.add(j.model_id)
            continue
        res, tr = r["resources"], r["training"]
        job_wall = r.get("orchestrator_wall_s", res["end_to_end_job_wall_s"])
        overhead = max(0.0, job_wall - res["training_wall_s"])
        g = groups[j.experiment_id]
        g["jobs"] += 1
        if j.model_id in ("rf", "xgb"):
            n_factor = FOLD_LABELLED_TRAIN[j.fold] / FOLD_LABELLED_TRAIN["F3"]
            d = FEATURE_DIMS[j.feature_set]
            if j.model_id == "rf":
                # split search ~ sqrt(d) features per split (HPO also 0.3*d); n log n in the samples
                f_c = (d / 21) ** 0.5 * (1.37 if j.stage == "hpo" else 1.0)
                f_hi = (0.3 * d) / 21**0.5  # max_features = 0.3 d instead of sqrt(d)
                t = res["training_wall_s"] * n_factor
                g["lower_s"] += overhead + t * (d / 21) ** 0.5 * 0.8
                g["central_s"] += overhead + t * f_c
                g["conservative_s"] += overhead + t * max(f_c, f_hi) * 1.5
            else:
                per_round = tr["seconds_per_round"] * n_factor
                rounds = tr["boosting_rounds_run"]
                f_c = d / 21  # histogram building is linear in the number of features
                g["lower_s"] += overhead + per_round * rounds * f_c * 0.6
                g["central_s"] += overhead + per_round * rounds * f_c * (1.33 if j.stage == "hpo" else 1.0)
                g["conservative_s"] += overhead + per_round * 2000 * f_c * 1.33
            continue
        spe = tr["seconds_per_epoch"] * FOLD_NODES[j.fold] / FOLD_NODES["F3"]
        epochs = tr["epochs_run"]
        g["lower_s"] += overhead + spe * width(src_model, j.feature_set, 32) * min_epochs
        g["central_s"] += overhead + spe * width(src_model, j.feature_set, 64) * epochs
        h128 = (
            h128_runtime_ratio.get(src_model, max(h128_runtime_ratio.values()))
            * width(src_model, j.feature_set, 64)
            if h128_runtime_ratio
            else width(src_model, j.feature_set, 128)
        )
        f = neural_training_factor
        g["central_s"] += spe * width(src_model, j.feature_set, 64) * epochs * (f - 1.0)
        g["lower_s"] += spe * width(src_model, j.feature_set, 32) * min_epochs * (f - 1.0)
        g["conservative_s"] += overhead + spe * max(1.0, h128) * max_epochs * f
    # inference-only work
    pert = [r for k, r in records.items() if k.startswith("eval") and r.get("ledger_status") == "COMPLETED"]
    if pert:
        per_eval = float(
            np.mean([r.get("orchestrator_wall_s", r["resources"]["end_to_end_job_wall_s"]) for r in pert])
        )
        infer_only = float(np.mean([r["resources"]["inference_wall_s"] for r in pert]))
        groups["E5-ROB (inference)"] = {
            "jobs": 540,
            "lower_s": 540 * infer_only * 3,
            "central_s": 540 * per_eval,
            "conservative_s": 540 * per_eval * 1.5,
        }
    bench = [r["resources"]["inference_benchmark"]["end_to_end_latency_s_median"] for r in done.values()]
    over = [
        max(0.0, r.get("orchestrator_wall_s", 0.0) - r["resources"]["training_wall_s"]) for r in done.values()
    ]
    if bench:
        groups["S-COST (inference)"] = {
            "jobs": 9,
            "lower_s": 9 * 7 * float(np.mean(bench)),
            "central_s": 9 * (7 * float(np.mean(bench)) + float(np.mean(over))),
            "conservative_s": 9 * (7 * float(np.max(bench)) + float(np.max(over))) * 1.5,
        }
        test_scale = TEST_NODES / F3_VAL_NODES
        per_test = per_eval if pert else 20.0
        groups["Locked test inference (Phase 9, 670)"] = {
            "jobs": 670,
            "lower_s": 670 * float(np.mean(bench)) * test_scale,
            "central_s": 670 * (per_test + float(np.mean(bench)) * test_scale),
            "conservative_s": 670 * (per_test + float(np.max(bench)) * test_scale) * 1.5,
        }
    groups["Statistical analysis (Method D + exploratory randomization)"] = {
        "jobs": 0,
        "lower_s": 1.0 * 3600,
        "central_s": 2.0 * 3600,
        "conservative_s": 4.0 * 3600,
    }
    total = {k: sum(g[k] for g in groups.values()) for k in ("lower_s", "central_s", "conservative_s")}
    ck = {r["model_id"]: r["checkpoint"]["bytes"] for r in done.values()}
    pred_b = float(np.mean([r["predictions"]["bytes"] for r in done.values()])) if done else 0.0
    disk_ck = sum(
        ck.get(parent.get(j.model_id, j.model_id), 0)
        for j in plan.by_operation("train")
        if j.stage != "pilot"
    )
    disk = {
        "checkpoints_bytes_central": disk_ck,
        "validation_predictions_bytes": pred_b * 255,
        "robustness_predictions_bytes": pred_b * 540,
        "test_predictions_bytes": pred_b * (TEST_NODES / F3_VAL_NODES) * 670,
        "note": "checkpoint sizes as measured on F3/TX (RF dominates, about 55 MB per forest; size scales "
        "with "
        "samples and leaves, not feature width); conservative allowance: twice the total",
    }
    disk["total_bytes"] = sum(v for v in disk.values() if isinstance(v, float | int))
    disk["total_bytes_conservative"] = 2 * disk["total_bytes"]
    return {
        "groups": dict(groups),
        "total_s": total,
        "total_hours": {k.replace("_s", "_h"): v / 3600 for k, v in total.items()},
        "models_without_pilot_measurement": sorted(missing),
        "assumptions": {
            "neural": "seconds/epoch from the F3/TX hidden-64 pilot x fold nodes / F3 nodes x parameter "
            "ratio of "
            "the target network (feature set, hidden size); lower: hidden 32 and the shortest observed pilot "
            "epochs; central: hidden 64 and the model's observed epochs; conservative: hidden 128 (>= 1) "
            "and the "
            "200-epoch cap",
            "rf": "pilot training time x labelled-sample ratio x sqrt(d) split cost (HPO max_features 0.3 "
            "x1.37)",
            "xgb": "pilot seconds/round x labelled-sample ratio x d/21; rounds as observed (central) or the "
            "2000-round cap (conservative); depth-8 allowance x1.33",
            "overhead": "per-job fixed cost = orchestrator wall time - training time (process start, "
            "artifact "
            "loading, checkpoint, prediction, benchmark)",
            "inference": "E5-ROB per evaluation as measured in the pilot perturbation jobs; locked test "
            "scaled by "
            "test nodes (67,504) / F3 validation nodes",
            "statistics": "Phase 6A benchmark: exhaustive randomization PF1-PF8 about 1.5 h; bootstrap "
            "intervals "
            "minutes",
            "e2_topo": "E2-TOPO graphs are deferred (D-61); their 10 runs are projected like E1 runs on the "
            "clean "
            "graph",
            "reuse": "7 seed-42 final checkpoints are reused from HPO (no training)",
        },
        "disk": disk,
        "label": "EXTRAPOLATION from one F3/TX pilot per model; not an exact estimate for FULL or larger "
        "hidden "
        "sizes",
    }


def write_summaries(root: Path) -> dict[str, Path]:
    root = Path(root).resolve()
    records = load_records(root)
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    det = determinism(records)
    proj = projection(root, records)
    public = {}
    for k, r in records.items():
        public[k] = {kk: vv for kk, vv in r.items() if kk not in ("_dir", "header", "traceback")}
        if "header" in r:
            public[k]["header"] = {
                kk: r["header"][kk]
                for kk in (
                    "authorization_sha256",
                    "job_id",
                    "attempt_id",
                    "run_key",
                    "git",
                    "start_time",
                    "preflight",
                )
            }
            public[k]["header"]["environment_fingerprint"] = r["header"]["environment"]["fingerprint"]
    paths = {
        "records": out / "pilot_records.json",
        "table": out / "pilot_run_table.json",
        "determinism": out / "determinism_run7_run10.json",
        "projection": out / "runtime_projection.json",
    }
    payloads = {"records": public, "table": run_table(records), "determinism": det, "projection": proj}
    for key, path in paths.items():
        path.write_text(json.dumps(_clean(payloads[key]), indent=1, sort_keys=True), encoding="utf-8")
    return paths
