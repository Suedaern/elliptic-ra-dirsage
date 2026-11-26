"""Threshold selection on validation predictions only (THRESHOLD_SELECTION.md).

Decision rule everywhere: predict illicit iff probability >= tau. Candidates are the distinct validation
probabilities plus +inf (predict nothing).

* ``default``: tau = 0.5.
* ``f1_opt``: tau maximising illicit F1 on labelled validation nodes; ties -> the largest tau (most
  conservative).
* ``low_fpr``: target FPR from the protocol (0.01, D-08). Feasible = empirical validation FPR <= target. Among
  feasible thresholds, maximise recall; ties -> the largest tau. If only tau = +inf is feasible (no
  non-trivial
  threshold), status ``NO_FEASIBLE_NONTRIVIAL`` and tau = +inf (never relaxed silently). Empirical FPR moves
  in
  steps of 1/n_licit, so the achieved validation FPR can be well below the target.
Selected thresholds are frozen with the hashes of the checkpoint and the validation predictions; test FPR is
reported as observed and need not equal the target.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet

__all__ = ["ThresholdSet", "select_thresholds"]


@dataclass(frozen=True)
class ThresholdSet:
    default: float
    f1_opt: float
    low_fpr: float
    low_fpr_status: str
    target_fpr: float
    validation_fpr_at_low_fpr: float
    validation_recall_at_low_fpr: float
    validation_predictions_sha256: str
    checkpoint_sha256: str

    def as_dict(self) -> dict[str, float]:
        return {"default": self.default, "f1_opt": self.f1_opt, "low_fpr": self.low_fpr}

    def record(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _prediction_hash(pred: PredictionSet) -> str:
    h = hashlib.sha256()
    for a in (pred.steps, pred.node_ids, pred.labels, pred.scores):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def select_thresholds(val: PredictionSet, *, target_fpr: float, checkpoint_sha256: str) -> ThresholdSet:
    if val.meta.get("split", "val") != "val":
        raise IntegrityError("thresholds can only be selected on validation predictions")
    if not 0 < target_fpr < 1:
        raise ValueError("target FPR must be in (0, 1)")
    keep = val.labels >= 0
    y = val.labels[keep]
    p = val.probabilities()[keep]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise IntegrityError("threshold selection needs both classes in the labelled validation nodes")
    cand = np.concatenate([np.unique(p)[::-1], [np.inf]])  # descending thresholds
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    tp_cum = np.cumsum(ys == 1)
    fp_cum = np.cumsum(ys == 0)
    best_f1, tau_f1 = -1.0, np.inf
    feasible_best, tau_low, fpr_low, rec_low = -1.0, np.inf, 0.0, 0.0
    for tau in cand:
        k = (
            int(np.searchsorted(-ps, -tau, side="right")) if np.isfinite(tau) else 0
        )  # number predicted positive
        tp = int(tp_cum[k - 1]) if k else 0
        fp = int(fp_cum[k - 1]) if k else 0
        f1 = 2 * tp / (2 * tp + fp + (n_pos - tp))
        if f1 > best_f1:  # strict: ties keep the larger (earlier) threshold
            best_f1, tau_f1 = f1, float(tau)
        fpr, rec = fp / n_neg, tp / n_pos
        if fpr <= target_fpr and rec > feasible_best:
            feasible_best, tau_low, fpr_low, rec_low = rec, float(tau), fpr, rec
    status = "OK" if np.isfinite(tau_low) else "NO_FEASIBLE_NONTRIVIAL"
    return ThresholdSet(
        0.5, tau_f1, tau_low, status, target_fpr, fpr_low, rec_low, _prediction_hash(val), checkpoint_sha256
    )
