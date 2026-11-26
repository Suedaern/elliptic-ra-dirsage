"""Known-value self-checks of the metric and statistics utilities (``metrics|statistics validate``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

from elliptic_gnn.evaluation.metrics import average_precision, roc_auc, threshold_metrics
from elliptic_gnn.evaluation.thresholds import select_thresholds
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import PairedBundle, paired_bootstrap
from elliptic_gnn.statistics.effects import holm_adjust, paired_effect
from elliptic_gnn.statistics.robustness import rda_nominal, robustness_summary

__all__ = ["metric_checks", "statistics_checks"]


def _ok(cond: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(cond), "detail": detail}


def metric_checks() -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    yu = np.concatenate([y, -np.ones(50, dtype=int)])
    su = np.concatenate([s, rng.random(50)])
    tm = threshold_metrics(yu, su, 0.5)
    pred = (s >= 0.5).astype(int)
    out = {
        "ap_equals_sklearn": _ok(
            math.isclose(average_precision(yu, su), average_precision_score(y, s)), "unknown rows filtered"
        ),
        "roc_auc_equals_sklearn": _ok(math.isclose(roc_auc(yu, su), roc_auc_score(y, s)), ""),
        "f1_equals_sklearn": _ok(math.isclose(tm["f1_illicit"], f1_score(y, pred)), ""),
        "mcc_equals_sklearn": _ok(math.isclose(tm["mcc"], matthews_corrcoef(y, pred)), ""),
        "confusion_sums": _ok(
            tm["tn"] + tm["fp"] + tm["fn"] + tm["tp"] == 300, "TN+FP+FN+TP = labelled count"
        ),
        "single_class_ap_is_nan": _ok(
            math.isnan(average_precision(np.ones(5, int), np.linspace(0, 1, 5))), "undefined -> NaN, not 0"
        ),
        "known_ap_value": _ok(
            math.isclose(
                average_precision(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])), (1 + 2 / 3) / 2
            ),
            "AP([1,0,1,0] ranked) = 0.8333",
        ),
    }
    n = 200
    labels = np.array([1] * 20 + [0] * 180, dtype=np.int8)
    scores = np.concatenate([np.linspace(0.6, 1.0, 20), np.linspace(0.0, 0.7, 180)])
    p = PredictionSet(
        "x", 0, "SYN", "TX", "probability", np.ones(n, np.int64), np.arange(n, dtype=np.int64), labels, scores
    )
    thr = select_thresholds(p, target_fpr=0.01, checkpoint_sha256="0" * 64)
    tml = threshold_metrics(labels, scores, thr.low_fpr)
    out["low_fpr_feasible"] = _ok(
        tml["fpr"] <= 0.01 and thr.low_fpr_status == "OK", f"validation FPR {tml['fpr']:.4f} <= 0.01"
    )
    return out


def statistics_checks() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    adj = holm_adjust(
        {f"PF{i}": p for i, p in enumerate([0.01, 0.04, 0.03, 0.005, 0.5, 0.2, 0.02, 0.001], start=1)}
    )
    expected = {
        "PF8": 0.008,
        "PF4": 0.035,
        "PF1": 0.06,
        "PF7": 0.1,
        "PF3": 0.12,
        "PF2": 0.12,
        "PF6": 0.4,
        "PF5": 0.5,
    }
    out["holm_known_values"] = _ok(
        all(math.isclose(adj[k], v) for k, v in expected.items()), "matches hand-computed Holm"
    )
    ap = {0.0: 0.8, 0.10: 0.7, 0.25: 0.6, 0.50: 0.5}
    out["rda_known_value"] = _ok(math.isclose(rda_nominal(ap), 0.25 * 0.1 + 0.40 * 0.2 + 0.25 * 0.3), "0.18")
    out["rda_negative_allowed"] = _ok(
        rda_nominal({0.0: 0.5, 0.10: 0.6, 0.25: 0.6, 0.50: 0.6}) < 0, "improving curve"
    )
    out["rda_failed_rewiring"] = _ok(
        robustness_summary(ap, condition_status={0.5: "FAILED_REWIRING"}).rda is None,
        "nominal RDA not reported",
    )
    eff = paired_effect({1: 0.5, 2: 0.6}, {1: 0.4, 2: 0.4})
    out["paired_effect"] = _ok(math.isclose(eff.mean, 0.15) and eff.sign_agreement == 1.0, "")
    rng = np.random.default_rng(1)
    steps = np.repeat(np.arange(1, 9), 40)
    labels = rng.choice(np.array([0, 1], dtype=np.int8), size=steps.size, p=[0.7, 0.3])
    ids = np.arange(steps.size, dtype=np.int64)

    def ps(shift: float, s: int) -> PredictionSet:
        r = np.random.default_rng(s)
        sc = np.clip(labels * shift + r.random(steps.size) * 0.5, 0, 1)
        return PredictionSet("m", s, "SYN", "TX", "probability", steps.astype(np.int64), ids, labels, sc)

    bundle = PairedBundle({s: ps(0.6, s) for s in (1, 2, 3)}, {s: ps(0.0, s + 10) for s in (1, 2, 3)})
    r1 = paired_bootstrap(bundle, n_resamples=200, seed=3)
    r2 = paired_bootstrap(bundle, n_resamples=200, seed=3)
    out["bootstrap_known_effect"] = _ok(
        r1.ci_low > 0 and r1.p_value_sap < 0.05, f"CI [{r1.ci_low:.3f}, {r1.ci_high:.3f}]"
    )
    out["bootstrap_reproducible"] = _ok(r1 == r2, "same seed -> identical result")
    return out
