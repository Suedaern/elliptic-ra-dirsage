"""Vectorised average precision, numerically identical to ``sklearn.metrics.average_precision_score``.

AP = sum over distinct score thresholds (descending) of (R_k - R_{k-1}) * P_k, where tied scores form one
threshold (sklearn's step-wise definition; SAP §1). Two batch forms are used by the randomization and
bootstrap code:

* :func:`batch_ap`: R score vectors sharing one label vector (e.g. one row per swap pattern);
* :func:`weighted_ap_presorted`: one fixed score vector and R weight vectors (e.g. one row per bootstrap
  replicate; a step drawn k times gives its nodes weight k, which equals duplicating the rows).

Equality with sklearn (including ties and weights) is tested in ``tests/unit/test_statistics_phase6a.py``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from elliptic_gnn.errors import IntegrityError

__all__ = ["PresortedScores", "batch_ap", "single_ap", "weighted_ap_presorted"]

FArr = npt.NDArray[np.float64]


def _group_ends(sorted_scores: FArr) -> npt.NDArray[np.bool_]:
    """True at the last position of each run of equal scores (along the last axis)."""
    last = np.ones(sorted_scores.shape, dtype=bool)
    last[..., :-1] = sorted_scores[..., :-1] != sorted_scores[..., 1:]
    return last


def _ap_from_cumulative(tps: FArr, fps: FArr, last: npt.NDArray[np.bool_]) -> FArr:
    total_pos = tps[..., -1]
    tp_end = np.where(last, tps, 0.0)
    prev = np.maximum.accumulate(tp_end, axis=-1)
    prev = np.concatenate([np.zeros((*prev.shape[:-1], 1)), prev[..., :-1]], axis=-1)
    denom = tps + fps
    prec = np.divide(tps, denom, out=np.zeros_like(tps), where=denom > 0)
    contrib = np.where(last, (tps - prev) * prec, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out: FArr = contrib.sum(axis=-1) / total_pos
    return out


def batch_ap(scores: FArr, labels: npt.NDArray[np.integer]) -> FArr:
    """AP of each row of ``scores`` (R, N) against ``labels`` (N,) in {0, 1}."""
    scores = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    y = np.asarray(labels)
    if scores.shape[-1] != y.size or not np.isin(y, (0, 1)).all():
        raise IntegrityError("batch_ap needs labels in {0, 1} aligned with the score columns")
    if y.sum() == 0 or y.sum() == y.size:
        raise IntegrityError("AP is undefined without both classes")
    order = np.argsort(-scores, axis=-1, kind="mergesort")
    s = np.take_along_axis(scores, order, axis=-1)
    ys = y[order].astype(np.float64)
    tps = np.cumsum(ys, axis=-1)
    fps = np.cumsum(1.0 - ys, axis=-1)
    return _ap_from_cumulative(tps, fps, _group_ends(s))


def single_ap(scores: FArr, labels: npt.NDArray[np.integer]) -> float:
    return float(batch_ap(scores[None, :], labels)[0])


class PresortedScores:
    """One score vector sorted once, for many weight vectors (bootstrap replicates)."""

    def __init__(self, scores: FArr, labels: npt.NDArray[np.integer]) -> None:
        scores = np.asarray(scores, dtype=np.float64)
        self.order = np.argsort(-scores, kind="mergesort")
        self.y = np.asarray(labels)[self.order].astype(np.float64)
        self.last = _group_ends(scores[self.order])

    def ap(self, weights: FArr) -> FArr:
        """AP for each row of ``weights`` (R, N), given in the original (unsorted) node order."""
        w = np.atleast_2d(np.asarray(weights, dtype=np.float64))[:, self.order]
        tps = np.cumsum(w * self.y, axis=-1)
        fps = np.cumsum(w * (1.0 - self.y), axis=-1)
        if np.any(tps[:, -1] <= 0) or np.any(fps[:, -1] <= 0):
            raise IntegrityError("a weighted replicate lacks one of the classes (AP undefined)")
        return _ap_from_cumulative(tps, fps, np.broadcast_to(self.last, w.shape))


def weighted_ap_presorted(scores: FArr, labels: npt.NDArray[np.integer], weights: FArr) -> FArr:
    return PresortedScores(scores, labels).ap(weights)
