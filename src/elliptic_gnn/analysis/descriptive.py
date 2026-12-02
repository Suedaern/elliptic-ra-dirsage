"""Descriptive final analysis from stored aggregates and stored predictions only (amendment v1.0.6).

Sources: the validated :class:`AnalysisInputs` (canonical predictions and final metric records), the final
test graph, E2 and perturbation manifests (aggregate metadata: counts, ratios, statuses), the frozen
development manifests (partitions, HPO selection, main and controlled summaries) and the existing profiling
tables. No model is loaded, no benchmark is run, no test feature or graph tensor is read and nothing
node-level is returned.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import theilslopes  # type: ignore[import-untyped]

from elliptic_gnn.analysis.inputs import (
    CLEAN,
    E2_CONDITION,
    FEATURE_SETS,
    LEVEL_CODES,
    MAIN_MODELS,
    MODEL_SEEDS,
    PERTURBATION_SEEDS,
    ROBUSTNESS_MODELS,
    AnalysisInputs,
    EntryKey,
)
from elliptic_gnn.analysis.method_d import paired_summary
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.statistics.fast_ap import single_ap
from elliptic_gnn.statistics.robustness import rda_realised, robustness_summary

__all__ = [
    "GRAPH_MANIFESTS",
    "clean_results",
    "computational_costs",
    "dataset_characteristics",
    "e2_topology",
    "gate_diagnostics",
    "model_configurations",
    "robustness",
    "seed_stats",
    "temporal",
    "thresholds",
    "validation_vs_test",
]

GRAPH_DIR = Path("artifacts/finaltest/FAZ9-FINAL/graphs")
GRAPH_MANIFESTS = {
    "test_graph_manifest": GRAPH_DIR / "test_graph_manifest.json",
    "e2_test_manifest": GRAPH_DIR / "e2_test_manifest.json",
    "test_perturbation_manifest": GRAPH_DIR / "test_perturbation_manifest.json",
}
THRESHOLDS = ("default", "f1_opt", "low_fpr")
THRESHOLD_METRICS = (
    "precision",
    "recall",
    "f1_illicit",
    "fpr",
    "fp_per_1000_licit",
    "mcc",
    "balanced_accuracy",
    "tp",
    "fp",
    "tn",
    "fn",
)
GATED = ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform")


def _load(root: Path, rel: Path | str) -> dict[str, Any]:
    p = Path(root) / rel
    if not p.is_file():
        raise IntegrityError(f"missing aggregate source {Path(rel).as_posix()}")
    out: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    return out


def seed_stats(values: Mapping[int, float | None]) -> dict[str, Any]:
    """Per-seed values, mean, sample SD (ddof = 1), median, min, max; undefined values excluded and
    counted.
    """
    v = {s: x for s, x in values.items() if x is not None and not (isinstance(x, float) and math.isnan(x))}
    arr = np.array([v[s] for s in sorted(v)], dtype=float)
    out: dict[str, Any] = {
        "per_seed": {str(s): v[s] for s in sorted(v)},
        "n": int(arr.size),
        "n_undefined": len(values) - len(v),
    }
    if arr.size:
        out |= {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if arr.size > 1 else None,
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return out


def _metric(inputs: AnalysisInputs, model: str, fs: str, cond: str, key: str) -> dict[int, float]:
    return {s: float(inputs.metric_rows[EntryKey(model, fs, cond, s)]["metrics"][key]) for s in MODEL_SEEDS}


# ---------------------------------------------------------------- dataset, configuration
def dataset_characteristics(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    part = _load(root, "data/manifests/partition_manifest.json")
    ds = _load(root, "data/manifests/dataset_manifest.json")
    pos, neg = inputs.pos_per_step, inputs.neg_per_step
    support = {
        str(t): {
            "labelled": int(pos[i] + neg[i]),
            "illicit": int(pos[i]),
            "licit": int(neg[i]),
            "prevalence": float(pos[i] / (pos[i] + neg[i])),
        }
        for i, t in enumerate(inputs.steps)
    }
    return {
        "partitions": [
            {k: p.get(k) for k in ("fold", "role", "steps", "n_transactions", "n_labelled")}
            for p in part["partitions"]
        ],
        "test_period": {
            "steps": [inputs.steps[0], inputs.steps[-1]],
            "labelled": int(inputs.labels.size),
            "illicit": int((inputs.labels == 1).sum()),
            "licit": int((inputs.labels == 0).sum()),
            "unknown_rows_excluded_from_metrics": inputs.n_unknown_rows,
            "pooled_prevalence": float((inputs.labels == 1).mean()),
        },
        "test_support_per_step": support,
        "dataset_manifest_sha256": ds.get("manifest_sha256"),
        "partition_manifest_sha256": part.get("manifest_sha256"),
        "license": "CC BY-NC-ND 4.0 (redistribution of the dataset or derived node-level artifacts is not "
        "permitted)",
    }


def model_configurations(root: Path) -> dict[str, Any]:
    sel = _load(root, "artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json")
    main = _load(root, "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json")
    out: dict[str, Any] = {"selected": {}, "inherited": sel.get("inherited"), "parameters": {}}
    keys = (
        "hidden_dim",
        "num_layers",
        "dropout",
        "aggregation",
        "activation",
        "fusion",
        "proxy_mode",
        "n_estimators",
        "max_depth",
        "learning_rate",
        "min_samples_leaf",
        "max_features",
        "subsample",
        "colsample_bytree",
        "class_weight",
    )
    for m, rec in sorted(sel["models"].items()):
        cfg = rec.get("selected_config") or {}
        tr = cfg.get("training") or {}
        out["selected"][m] = {
            "candidate": rec.get("selected_candidate"),
            "raw_highest_candidate": rec.get("raw_highest_candidate"),
            **{k: cfg[k] for k in keys if k in cfg},
            **{
                f"training.{k}": tr[k]
                for k in ("lr", "weight_decay", "max_epochs", "patience", "loss", "batch_snapshots")
                if k in tr
            },
        }
    for s in main["slots"]:
        if s.get("n_params") is not None:
            out["parameters"].setdefault(f"{s['model_id']}/{s['feature_set']}", set()).add(int(s["n_params"]))
    out["parameters"] = {k: sorted(v) for k, v in sorted(out["parameters"].items())}
    return out


# ---------------------------------------------------------------- clean results and rankings
def clean_results(inputs: AnalysisInputs) -> dict[str, Any]:
    groups = sorted(
        {(k.model, k.feature_set, k.condition) for k in inputs.entries if not k.condition.startswith("P")}
    )
    res: dict[str, Any] = {}
    for m, fs, g in groups:
        res[f"{m}/{fs}/{g}"] = {
            k: seed_stats(_metric(inputs, m, fs, g, k)) for k in ("pooled_ap", "macro_snapshot_ap", "roc_auc")
        }
    rankings = {}
    for fs in FEATURE_SETS:
        means = {m: res[f"{m}/{fs}/{CLEAN}"]["pooled_ap"]["mean"] for m in MAIN_MODELS}
        rankings[fs] = [[m, means[m]] for m in sorted(means, key=lambda x: -means[x])]
    return {
        "by_arm": res,
        "rankings": rankings,
        "ranking_rule": "descending mean over the five seeds of per-seed pooled test AP (no ties observed)",
    }


def validation_vs_test(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    main = _load(root, "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json")
    val: dict[tuple[str, str], dict[int, float]] = {}
    for s in main["slots"]:
        val.setdefault((s["model_id"], s["feature_set"]), {})[int(s["seed"])] = float(
            s["metrics"]["pooled_ap"]
        )
    out: dict[str, Any] = {}
    for fs in FEATURE_SETS:
        rows = {}
        for m in MAIN_MODELS:
            v = val[(m, fs)]
            t = _metric(inputs, m, fs, CLEAN, "pooled_ap")
            rows[m] = {
                "validation": seed_stats(v),
                "test": seed_stats(t),
                "test_minus_validation": paired_summary(t, v),
            }
        vr = sorted(MAIN_MODELS, key=lambda x: -rows[x]["validation"]["mean"])
        tr = sorted(MAIN_MODELS, key=lambda x: -rows[x]["test"]["mean"])
        out[fs] = {
            "models": rows,
            "validation_ranking": vr,
            "test_ranking": tr,
            "rank_change": {m: vr.index(m) - tr.index(m) for m in MAIN_MODELS},
        }
    out["label"] = (
        "validation = F3 validation steps 29-34 (development); test = locked steps 35-49; "
        "the validation ranking was fixed before the test was opened"
    )
    return out


# ---------------------------------------------------------------- robustness
def _perturbation_ratios(root: Path) -> dict[tuple[str, float, int], float]:
    pm = _load(root, GRAPH_MANIFESTS["test_perturbation_manifest"])
    return {
        (c["ptype"], float(c["level"]), int(c["seed"])): float(c["pooled_realised_ratio"])
        for c in pm["conditions"]
    }


def robustness(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    """60 nominal RDA records (6 models x 5 seeds x P1/P2) and the mandatory companion metrics (SAP §6.1)."""
    ratios = _perturbation_ratios(root)
    pm = _load(root, GRAPH_MANIFESTS["test_perturbation_manifest"])
    prevalence = float((inputs.labels == 1).mean())
    by_seed: dict[str, Any] = {}
    max_diff = 0.0
    for m in ROBUSTNESS_MODELS:
        for s in MODEL_SEEDS:
            clean = float(inputs.metric_rows[EntryKey(m, "TX", CLEAN, s)]["metrics"]["pooled_ap"])
            per_type: dict[str, Any] = {}
            for pt in ("P1", "P2"):
                real: dict[float, list[float]] = {}
                status: dict[float, str] = {}
                sec: dict[str, Any] = {}
                for code, lv in LEVEL_CODES.items():
                    vals, thr_rows = [], []
                    for ps in PERTURBATION_SEEDS:
                        k = EntryKey(m, "TX", f"{pt}-{code}-s{ps}", s)
                        stored = float(inputs.metric_rows[k]["metrics"]["pooled_ap"])
                        max_diff = max(max_diff, abs(stored - single_ap(inputs.scores[k], inputs.labels)))
                        vals.append(stored)
                        thr_rows.append(inputs.metric_rows[k]["metrics"]["at_threshold"])
                        st = str(inputs.entries[k]["condition_status"])
                        status[lv] = "FAILED_REWIRING" if "FAILED_REWIRING" in (st, status.get(lv)) else st
                    real[lv] = vals
                    for thr in ("default", "f1_opt", "low_fpr"):
                        for met in ("f1_illicit", "precision", "recall", "fpr", "fp_per_1000_licit"):
                            xs = [r[thr].get(met) for r in thr_rows if r[thr].get(met) is not None]
                            sec[f"{lv}/{thr}/{met}"] = float(np.mean(xs)) if xs else None
                ap = {0.0: clean} | {lv: float(np.mean(v)) for lv, v in real.items()}
                sm = robustness_summary(ap, condition_status=status)
                realised_x = {
                    lv: float(np.mean([ratios[(pt, lv, ps)] for ps in PERTURBATION_SEEDS])) for lv in real
                }
                per_type[pt] = {
                    "clean_ap": sm.clean_ap,
                    "ap_per_level": {str(k): v for k, v in sm.ap_per_level.items()},
                    "ap_per_realisation": {str(k): v for k, v in real.items()},
                    "realisation_sd": {str(k): float(np.std(v, ddof=1)) for k, v in real.items()},
                    "worst_single_realisation_ap": float(min(min(v) for v in real.values())),
                    "absolute_degradation": {str(k): v for k, v in sm.absolute_degradation.items()},
                    "relative_degradation": {
                        str(k): v / sm.clean_ap for k, v in sm.absolute_degradation.items()
                    }
                    if sm.clean_ap >= 2 * prevalence
                    else None,
                    "mean_perturbed_ap": sm.mean_perturbed_ap,
                    "worst_level_ap_within_type": sm.worst_perturbed_ap,
                    "rda": sm.rda,
                    "rda_status": sm.rda_status,
                    "realised_ratio_rda": rda_realised(
                        [(0.0, clean)] + [(realised_x[lv], ap[lv]) for lv in real]
                    ),
                    "realised_mean_ratios": {str(k): v for k, v in realised_x.items()},
                    "condition_status": {str(k): v for k, v in status.items()},
                    "fixed_threshold_metrics": sec,
                }
            worst6 = min(min(float(v) for v in per_type[pt]["ap_per_level"].values()) for pt in ("P1", "P2"))
            by_seed[f"{m}/s{s}"] = per_type | {"worst_condition_ap_6": worst6}
    if max_diff > 1e-12:
        raise IntegrityError(f"stored robustness AP differs from the recomputation ({max_diff:.3g})")
    summary: dict[str, Any] = {}
    for m in ROBUSTNESS_MODELS:
        for pt in ("P1", "P2"):

            def col(key: str, pt: str = pt, m: str = m) -> dict[int, float]:
                return {s: by_seed[f"{m}/s{s}"][pt][key] for s in MODEL_SEEDS}

            summary[f"{m}/{pt}"] = {
                k: seed_stats(col(k))
                for k in (
                    "clean_ap",
                    "mean_perturbed_ap",
                    "worst_level_ap_within_type",
                    "rda",
                    "realised_ratio_rda",
                )
            }
            for lvs in ("0.1", "0.25", "0.5"):
                summary[f"{m}/{pt}"][f"ap_{lvs}"] = seed_stats(
                    {s: by_seed[f"{m}/s{s}"][pt]["ap_per_level"][lvs] for s in MODEL_SEEDS}
                )
                summary[f"{m}/{pt}"][f"degradation_{lvs}"] = seed_stats(
                    {s: by_seed[f"{m}/s{s}"][pt]["absolute_degradation"][lvs] for s in MODEL_SEEDS}
                )
        summary[f"{m}/worst_condition_ap_6"] = seed_stats(
            {s: by_seed[f"{m}/s{s}"]["worst_condition_ap_6"] for s in MODEL_SEEDS}
        )
    n_rda = sum(1 for v in by_seed.values() for pt in ("P1", "P2") if v[pt]["rda_status"] == "NOMINAL")
    return {
        "by_seed": by_seed,
        "summary": summary,
        "nominal_rda_records": n_rda,
        "negative_rda_records": sum(
            1
            for v in by_seed.values()
            for pt in ("P1", "P2")
            if v[pt]["rda"] is not None and v[pt]["rda"] < 0
        ),
        "conditions": pm["conditions"],
        "relative_degradation_rule": "reported only if clean AP >= 2 x pooled prevalence "
        f"({2 * prevalence:.4f})",
        "worst_condition_definition": "SAP §6.1: min of AP(rho) over the 6 conditions (2 types x 3 levels); "
        "the "
        "within-type minimum is reported separately as worst_level_ap_within_type",
        "realised_ratio_rda_note": "sensitivity only; trapezoid over mean realised ratios normalised by "
        "their range; "
        "never compared with a nominal-grid RDA (D-48)",
        "weights": [0.10, 0.25, 0.40, 0.25],
    }


# ---------------------------------------------------------------- E2-TOPO
def e2_topology(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    p8 = _load(root, "artifacts/metrics/phase8/phase8_tables.json")
    e2 = _load(root, GRAPH_MANIFESTS["e2_test_manifest"])
    test = {}
    for m in ("sage", "dirsage"):
        real = _metric(inputs, m, "TX", CLEAN, "pooled_ap")
        rew = _metric(inputs, m, "TX", E2_CONDITION, "pooled_ap")
        test[m] = {
            "real": seed_stats(real),
            "rewired": seed_stats(rew),
            "real_minus_rewired": paired_summary(real, rew),
        }
    snaps = e2["snapshots"]
    snaps = snaps if isinstance(snaps, list) else list(snaps.values())
    dev_snaps = p8["e2_graphs"]["per_snapshot"]
    return {
        "test": test,
        "development": {m: p8["e2_topology"][m] for m in ("sage", "dirsage") if m in p8["e2_topology"]},
        "test_graphs": {
            "pooled_edge_weighted_achieved_ratio": e2["pooled_edge_weighted_achieved_ratio"],
            "status": e2["status"],
            "snapshot_ratio_min": float(min(x["achieved_ratio"] for x in snaps)),
            "snapshot_ratio_max": float(max(x["achieved_ratio"] for x in snaps)),
            "snapshot_status": sorted({str(x.get("status", "")) for x in snaps}),
            "n_snapshots": len(snaps),
        },
        "development_graphs": {
            "pooled_edge_weighted_achieved_ratio": p8["e2_graphs"]["pooled_achieved_ratio"],
            "status": p8["e2_graphs"]["status"],
            "snapshot_ratio_min": float(min(x["achieved_ratio"] for x in dev_snaps)),
            "snapshot_ratio_max": float(max(x["achieved_ratio"] for x in dev_snaps)),
            "snapshot_status": sorted({str(x["status"]) for x in dev_snaps}),
            "n_snapshots": len(dev_snaps),
        },
        "limitations": [
            "one rewiring realisation (seed 404) shared by both models and all seeds",
            "maximum feasible degree-preserving rewiring replaced about 99 % of edges, not 100 % "
            "(BELOW_TARGET "
            "snapshots are reported, not hidden)",
            "rewiring is applied in training and evaluation; architecture capacity and other design "
            "differences "
            "between GraphSAGE and Dir-SAGE remain potential confounds of any direction-related reading",
        ],
    }


# ---------------------------------------------------------------- temporal
def temporal(inputs: AnalysisInputs, pairs: Iterable[tuple[str, str]]) -> dict[str, Any]:
    steps = list(inputs.steps)
    pos, neg = inputs.pos_per_step, inputs.neg_per_step
    out: dict[str, Any] = {
        "steps": steps,
        "prevalence": {str(t): float(pos[i] / (pos[i] + neg[i])) for i, t in enumerate(steps)},
        "illicit": {str(t): int(pos[i]) for i, t in enumerate(steps)},
        "licit": {str(t): int(neg[i]) for i, t in enumerate(steps)},
        "boundary": "pre = 35-42, post = 43-49 (pre-registered; no other boundary examined)",
        "arms": {},
    }
    groups = sorted(
        {(k.model, k.feature_set, k.condition) for k in inputs.entries if not k.condition.startswith("P")}
    )
    deg_by_arm: dict[str, dict[int, float]] = {}
    for m, fs, g in groups:
        per = {
            s: inputs.metric_rows[EntryKey(m, fs, g, s)]["metrics"]["per_snapshot_ap"] for s in MODEL_SEEDS
        }
        curve = {t: float(np.mean([per[s][str(t)] for s in MODEL_SEEDS])) for t in steps}
        deg = {
            s: float(
                np.mean([per[s][str(t)] for t in steps if t < 43])
                - np.mean([per[s][str(t)] for t in steps if t >= 43])
            )
            for s in MODEL_SEEDS
        }
        slope_seed = {s: float(theilslopes([per[s][str(t)] for t in steps], steps)[0]) for s in MODEL_SEEDS}
        ts = theilslopes([curve[t] for t in steps], steps)
        key = f"{m}/{fs}/{g}"
        deg_by_arm[key] = deg
        out["arms"][key] = {
            "per_step_mean_ap": {str(t): v for t, v in curve.items()},
            "per_step_ap_by_seed": {
                str(s): {t: per[s][str(t)] for t in map(str, steps)} for s in MODEL_SEEDS
            },
            "pre_mean_ap": float(np.mean([curve[t] for t in steps if t < 43])),
            "post_mean_ap": float(np.mean([curve[t] for t in steps if t >= 43])),
            "degradation_pre_minus_post": seed_stats(deg),
            "theil_sen_slope_seed_mean_curve": float(ts[0]),
            "theil_sen_slope_interval_95": [float(ts[2]), float(ts[3])],
            "theil_sen_slope_per_seed": seed_stats(slope_seed),
            "macro_ap": seed_stats(_metric(inputs, m, fs, g, "macro_snapshot_ap")),
        }
    out["paired_degradation"] = {
        f"{a}-{b}": paired_summary(deg_by_arm[f"{a}/TX/clean"], deg_by_arm[f"{b}/TX/clean"]) for a, b in pairs
    }
    out["notes"] = [
        "AP depends on prevalence; post-43 steps have 2-56 illicit nodes, so per-step AP is highly variable",
        "Theil-Sen slope interval is scipy's 95 % interval of the slope (descriptive), not a temporal "
        "bootstrap",
        "no causal attribution to external events (L01)",
    ]
    return out


# ---------------------------------------------------------------- thresholds
def thresholds(inputs: AnalysisInputs) -> dict[str, Any]:
    groups = sorted(
        {(k.model, k.feature_set, k.condition) for k in inputs.entries if not k.condition.startswith("P")}
    )
    out: dict[str, Any] = {"clean": {}, "perturbed": {}, "target_fpr": 0.01}
    for m, fs, g in groups:
        rec: dict[str, Any] = {}
        for thr in THRESHOLDS:
            rows = {
                s: inputs.metric_rows[EntryKey(m, fs, g, s)]["metrics"]["at_threshold"][thr]
                for s in MODEL_SEEDS
            }
            vals: dict[str, Any] = {
                met: seed_stats({s: rows[s].get(met) for s in MODEL_SEEDS}) for met in THRESHOLD_METRICS
            }
            vals["threshold"] = seed_stats({s: rows[s].get("threshold") for s in MODEL_SEEDS})
            vals["undefined_precision_seeds"] = [s for s in MODEL_SEEDS if rows[s].get("precision") is None]
            rec[thr] = vals
        lf = rec["low_fpr"]["fpr"]
        rec["low_fpr_target_vs_achieved"] = {
            "target": 0.01,
            "achieved_mean": lf.get("mean"),
            "seeds_above_target": sum(1 for v in lf["per_seed"].values() if v > 0.01),
        }
        out["clean"][f"{m}/{fs}/{g}"] = rec
    for m in ROBUSTNESS_MODELS:
        for pt in ("P1", "P2"):
            for code, lv in LEVEL_CODES.items():
                cell = {}
                for thr in THRESHOLDS:
                    for met in ("precision", "recall", "f1_illicit", "fpr", "fp_per_1000_licit"):
                        xs = [
                            inputs.metric_rows[EntryKey(m, "TX", f"{pt}-{code}-s{ps}", s)]["metrics"][
                                "at_threshold"
                            ][thr].get(met)
                            for s in MODEL_SEEDS
                            for ps in PERTURBATION_SEEDS
                        ]
                        xs = [x for x in xs if x is not None]
                        cell[f"{thr}/{met}"] = float(np.mean(xs)) if xs else None
                out["perturbed"][f"{m}/{pt}/{lv}"] = cell
    out["notes"] = [
        "thresholds are the frozen per-seed clean F3 validation thresholds (0.5, F1-optimal, low-FPR "
        "target 0.01); none was re-selected or calibrated on test data",
        "precision is undefined (null) when no transaction is flagged; it is never set to 0",
    ]
    return out


# ---------------------------------------------------------------- gates
def _layer(g: dict[str, Any], i: int) -> dict[str, Any]:
    lay = g["summary"]["layers"][i]
    ext = g["extras"]["layers"][i]
    return {
        "self": lay["channels"]["self"]["mean"],
        "in": lay["channels"]["in"]["mean"],
        "out": lay["channels"]["out"]["mean"],
        "in_when_available": lay["channels"]["in"]["mean_when_available"],
        "out_when_available": lay["channels"]["out"]["mean_when_available"],
        "entropy": lay["normalised_entropy_mean_k_ge_2"],
        "saturated": ext["saturated_fraction_k_ge_2"],
        "self_in_out_pattern": (lay.get("mean_weight_by_availability_pattern") or {}).get("self_in_out"),
    }


def gate_diagnostics(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    recs: dict[str, list[dict[str, Any]]] = {}
    patterns: dict[str, list[dict[str, int]]] = {}
    valid = sp_ok = n = n_sp = 0
    for k, row in sorted(inputs.metric_rows.items()):
        g = row.get("gates")
        if k.model not in GATED or not g:
            continue
        n += 1
        valid += bool(g["validation"]["passed"]) and g["extras"].get("masked_channel_violations", 0) == 0
        cond = "clean" if not k.condition.startswith("P") else k.condition.rsplit("-s", 1)[0]
        key = f"{k.model}/{k.feature_set}/{cond}"
        recs.setdefault(key, []).append(
            {f"L{i + 1}": _layer(g, i) for i in range(len(g["summary"]["layers"]))}
            | {"isolated_nodes": g["validation"].get("isolated_nodes")}
        )
        patterns.setdefault(key, []).append(g["summary"]["availability_patterns"])
    for k, e in sorted(inputs.entries.items()):
        if k.model != "sp_dirsage":
            continue
        n_sp += 1
        rr = root / Path(str(e["predictions_file"])).parent / "run_record.json"
        rec = json.loads(rr.read_text(encoding="utf-8")) if rr.is_file() else {}
        perms = rec.get("sp_permutations") or {}
        sp_ok += int(
            perms.get("steps") == len(inputs.steps)
            and len(perms.get("permutation_sha256", {})) == len(inputs.steps)
        )
    summary: dict[str, Any] = {}
    for key, lst in recs.items():
        cell: dict[str, Any] = {"n": len(lst)}
        for layer in lst[0]:
            if not layer.startswith("L"):
                continue
            cell[layer] = {
                f: float(np.mean([r[layer][f] for r in lst]))
                for f in (
                    "self",
                    "in",
                    "out",
                    "in_when_available",
                    "out_when_available",
                    "entropy",
                    "saturated",
                )
            }
            sio = [r[layer]["self_in_out_pattern"] for r in lst if r[layer]["self_in_out_pattern"]]
            if sio:
                cell[layer]["within_self_in_out_pattern"] = {
                    c: float(np.mean([x[c] for x in sio])) for c in ("self", "in", "out")
                }
        pat = patterns[key]
        tot = {p: float(np.mean([x[p] for x in pat])) for p in pat[0]}
        cell["availability_patterns_mean_nodes"] = tot
        cell["isolated_nodes_max"] = max(int(r["isolated_nodes"] or 0) for r in lst)
        summary[key] = cell
    shifts: dict[str, Any] = {}
    for key, cell in summary.items():
        model, fs, cond = key.split("/")
        if cond == "clean" or fs != "TX":
            continue
        base = summary.get(f"{model}/TX/clean")
        if base is None:
            continue
        s = {}
        for layer in ("L1", "L2"):
            if layer in cell and layer in base:
                s[layer] = {
                    "overall_self_shift": cell[layer]["self"] - base[layer]["self"],
                    "overall_in_shift": cell[layer]["in"] - base[layer]["in"],
                    "overall_out_shift": cell[layer]["out"] - base[layer]["out"],
                    "entropy_shift": cell[layer]["entropy"] - base[layer]["entropy"],
                    "within_unchanged_pattern_self_shift": (
                        cell[layer]["within_self_in_out_pattern"]["self"]
                        - base[layer]["within_self_in_out_pattern"]["self"]
                        if "within_self_in_out_pattern" in cell[layer]
                        and "within_self_in_out_pattern" in base[layer]
                        else None
                    ),
                }
        s["availability_pattern_change"] = {
            p: cell["availability_patterns_mean_nodes"][p] - base["availability_patterns_mean_nodes"][p]
            for p in base["availability_patterns_mean_nodes"]
        }
        shifts[key] = s
    return {
        "records": n,
        "records_valid": valid,
        "sp_records": n_sp,
        "sp_records_with_verified_permutations": sp_ok,
        "summary": summary,
        "clean_to_perturbed": shifts,
        "interpretation": [
            "overall shifts mix mechanical masking (P1 deletion changes which channels are available; masked "
            "channels are exactly zero by construction) with learned weight changes; the within-pattern "
            "shift "
            "(nodes with all three channels available) is the closer description of learned behaviour",
            "P2 rewiring preserves in/out degrees, so availability patterns are unchanged and any shift is a "
            "within-pattern change",
            "gate weights are descriptive; they are not causal explanations and proxies are not measured "
            "reliability",
            "proxy value distributions are not stored as aggregates for the test period and were not "
            "computed "
            "(reading test graph tensors is outside FAZ 10)",
        ],
    }


# ---------------------------------------------------------------- costs
def computational_costs(root: Path, inputs: AnalysisInputs) -> dict[str, Any]:
    p8 = _load(root, "artifacts/metrics/phase8/phase8_tables.json")
    p7 = _load(root, "artifacts/metrics/phase7b/main_profiling.json")
    main = _load(root, "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json")
    test: dict[str, Any] = {}
    for m in sorted({k.model for k in inputs.metric_rows}):
        rr = [r["resources"] for k, r in inputs.metric_rows.items() if k.model == m and r.get("resources")]
        test[m] = {
            f: float(np.median([x[f] for x in rr if x.get(f) is not None]))
            if any(x.get(f) is not None for x in rr)
            else None
            for f in (
                "fold_construction_s",
                "predict_wall_s",
                "end_to_end_job_wall_s",
                "process_os_peak_rss_bytes",
                "gpu_peak_allocated_bytes",
                "gpu_peak_reserved_bytes",
            )
        }
        test[m]["records"] = len(rr)
    ck: dict[str, list[int]] = {}
    for s in main["slots"]:
        if s.get("checkpoint_bytes"):
            ck.setdefault(f"{s['model_id']}/{s['feature_set']}", []).append(int(s["checkpoint_bytes"]))
    prog = Path(root) / "artifacts/campaigns/FAZ9-FINAL-A1/progress.jsonl"
    wall = None
    if prog.is_file():
        rows = [json.loads(x) for x in prog.read_text(encoding="utf-8").splitlines() if x.strip()]
        wall = {
            "operations": len(rows),
            "process_wall_total_s": float(sum(r["wall_s"] for r in rows)),
            "median_process_wall_s": float(np.median([r["wall_s"] for r in rows])),
        }
    return {
        "training_faz7b": p7,
        "inference_benchmark_faz8_validation": p8.get("s_cost"),
        "test_inference_median_by_model": test,
        "checkpoint_bytes_median": {k: float(np.median(v)) for k, v in sorted(ck.items())},
        "final_campaign_processes": wall,
        "notes": [
            "model-only and end-to-end latencies are the FAZ 8 benchmark on F3 validation (19,736 nodes); no "
            "new "
            "benchmark was run",
            "test-period inference times come from the FAZ 9B run records (job body inside a separate "
            "process); "
            "process start-up dominated the campaign wall time",
            "training costs are historical (FAZ 7B/FAZ 8); the final evaluation reused checkpoints",
        ],
    }
