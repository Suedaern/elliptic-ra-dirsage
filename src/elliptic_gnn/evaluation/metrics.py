"""Unified evaluation metrics (EVALUATION_METRICS.md). Positive class = illicit (1).

* Unknown labels (-1) are filtered out explicitly before any metric.
* AP = ``sklearn.metrics.average_precision_score`` (step-wise; not trapezoidal PR-AUC).
* Threshold-free metrics (AP, ROC-AUC) are computed on scores; threshold-dependent metrics on probabilities
  with a
  rule ``predict illicit iff probability >= threshold``.
* Undefined metrics (single-class or empty labelled set; precision without positive predictions) are NaN,
  never 0.
  Excluded snapshots are counted with reasons. Pooled AP and macro (per-snapshot mean) AP are reported
  separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet

__all__ = [
    "EvaluationReport",
    "average_precision",
    "evaluate",
    "roc_auc",
    "threshold_metrics",
    "validate_metric_inputs",
]

NAN = float("nan")


def validate_metric_inputs(
    labels: npt.NDArray[Any], scores: npt.NDArray[Any], *, probability: bool = False
) -> None:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape:
        raise IntegrityError("labels and scores have different shapes")
    if labels.size == 0:
        raise IntegrityError("empty prediction input")
    if not np.isin(labels, (-1, 0, 1)).all():
        raise IntegrityError("labels must be in {-1, 0, 1}")
    if not np.isfinite(scores).all():
        raise IntegrityError("scores contain NaN or infinity")
    if probability and (scores.min() < 0 or scores.max() > 1):
        raise IntegrityError("probabilities outside [0, 1]")


def _labelled(
    labels: npt.NDArray[Any], scores: npt.NDArray[Any]
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float64]]:
    keep = np.asarray(labels) >= 0
    return np.asarray(labels)[keep].astype(np.int8), np.asarray(scores, dtype=np.float64)[keep]


def average_precision(labels: npt.NDArray[Any], scores: npt.NDArray[Any]) -> float:
    validate_metric_inputs(labels, scores)
    y, s = _labelled(labels, scores)
    if y.size == 0 or len(np.unique(y)) < 2:
        return NAN
    return float(average_precision_score(y, s))


def roc_auc(labels: npt.NDArray[Any], scores: npt.NDArray[Any]) -> float:
    validate_metric_inputs(labels, scores)
    y, s = _labelled(labels, scores)
    if y.size == 0 or len(np.unique(y)) < 2:
        return NAN
    return float(roc_auc_score(y, s))


def _div(a: float, b: float) -> float:
    return a / b if b else NAN


def threshold_metrics(
    labels: npt.NDArray[Any], probs: npt.NDArray[Any], threshold: float
) -> dict[str, float]:
    """Confusion matrix (TN, FP, FN, TP) and derived metrics at ``probability >= threshold``."""
    validate_metric_inputs(labels, probs, probability=True)
    y, p = _labelled(labels, probs)
    pred = p >= threshold
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    tn = float(np.sum(~pred & (y == 0)))
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    fpr = _div(fp, fp + tn)
    tnr = _div(tn, tn + fp)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _div(tp * tn - fp * fn, denom)
    bal = (recall + tnr) / 2 if not (math.isnan(recall) or math.isnan(tnr)) else NAN
    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1_illicit": f1,
        "fpr": fpr,
        "mcc": mcc,
        "balanced_accuracy": bal,
        "fp_per_1000_licit": _div(1000.0 * fp, fp + tn),
    }


@dataclass
class EvaluationReport:
    pooled_ap: float
    pooled_roc_auc: float
    macro_ap: float
    per_snapshot_ap: dict[int, float]
    excluded_snapshots: dict[int, str]
    n_labelled: int
    n_unknown_excluded: int
    threshold_metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate(pred: PredictionSet, thresholds: dict[str, float] | None = None) -> EvaluationReport:
    probs = pred.probabilities()
    per: dict[int, float] = {}
    excluded: dict[int, str] = {}
    for step in np.unique(pred.steps).tolist():
        m = pred.steps == step
        y = pred.labels[m]
        lab = y[y >= 0]
        if lab.size == 0:
            excluded[int(step)] = "no labelled nodes"
        elif len(np.unique(lab)) < 2:
            excluded[int(step)] = "single class"
        else:
            per[int(step)] = average_precision(y, pred.scores[m])
    macro = float(np.mean(list(per.values()))) if per else NAN
    report = EvaluationReport(
        pooled_ap=average_precision(pred.labels, pred.scores),
        pooled_roc_auc=roc_auc(pred.labels, pred.scores),
        macro_ap=macro,
        per_snapshot_ap=per,
        excluded_snapshots=excluded,
        n_labelled=int((pred.labels >= 0).sum()),
        n_unknown_excluded=int((pred.labels < 0).sum()),
    )
    for name, thr in (thresholds or {}).items():
        report.threshold_metrics[name] = threshold_metrics(pred.labels, probs, thr)
    return report
