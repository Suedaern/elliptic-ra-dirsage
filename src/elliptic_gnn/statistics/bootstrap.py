"""Paired temporal bootstrap (STATISTICAL_ANALYSIS_PLAN §4-§5).

* Resampling unit: the time step (snapshot). One draw of steps is shared by every compared model and every
  seed.
* Within a replicate, each (model, seed) pooled AP is recomputed from the predictions of the drawn steps; a
  step drawn
  k times contributes its rows k times. The multiplicity lives in the draw index, not in the prediction sets,
  so
  prediction-ID uniqueness is never violated.
* Primary contrast: Delta = mean_s AP_{A,s} - mean_s AP_{B,s} (single-model primary; seeds are not resampled).
* Draws whose pooled labelled set has no illicit (or no licit) node are redrawn (SAP §5); redraws are counted
  and a
  cap prevents infinite loops.
* Sensitivity: moving-block bootstrap (block length l) and the two-level variant that also resamples seeds.
* p-value as pre-registered in SAP §7: twice the smaller tail proportion of the bootstrap Delta distribution
  around 0.
  This is a percentile-bootstrap p-value, not a test under an explicitly centred null (open question for Phase
  6).
* These intervals reflect temporal sampling only; they do not remove entity-overlap dependence (L09 M3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet

__all__ = ["BootstrapResult", "PairedBundle", "draw_steps", "paired_bootstrap"]


@dataclass(frozen=True)
class _StepRows:
    labels: dict[int, npt.NDArray[np.int8]]
    scores: dict[int, npt.NDArray[np.float64]]


def _split_by_step(p: PredictionSet) -> _StepRows:
    keep = p.labels >= 0
    labels, scores = {}, {}
    for t in np.unique(p.steps).tolist():
        m = (p.steps == t) & keep
        labels[int(t)] = p.labels[m]
        scores[int(t)] = p.scores[m]
    return _StepRows(labels, scores)


class PairedBundle:
    """Predictions of two models x the same seeds on the same evaluation population."""

    def __init__(self, a: dict[int, PredictionSet], b: dict[int, PredictionSet]) -> None:
        if sorted(a) != sorted(b) or not a:
            raise IntegrityError("both models need predictions for the same, non-empty seed list")
        ref = next(iter(a.values())).key_set()
        for preds in (a, b):
            for p in preds.values():
                if p.key_set() != ref:
                    raise IntegrityError("all models and seeds must cover the same evaluation population")
        self.seeds = sorted(a)
        self.a = {s: _split_by_step(a[s]) for s in self.seeds}
        self.b = {s: _split_by_step(b[s]) for s in self.seeds}
        first = self.a[self.seeds[0]]
        self.steps = sorted(first.labels)
        self.pos_per_step = np.array([int((first.labels[t] == 1).sum()) for t in self.steps])
        self.neg_per_step = np.array([int((first.labels[t] == 0).sum()) for t in self.steps])


def draw_steps(
    n_steps: int,
    n_resamples: int,
    rng: np.random.Generator,
    *,
    block_length: int | None = None,
    valid: npt.NDArray[np.int64] | None = None,
    neg: npt.NDArray[np.int64] | None = None,
    max_redraws: int = 1000,
) -> tuple[npt.NDArray[np.int64], int]:
    """``n_resamples`` draws of step indices (iid or moving blocks); one-class draws are redrawn."""
    draws = np.empty((n_resamples, n_steps), dtype=np.int64)
    redraws = 0
    for b in range(n_resamples):
        for _ in range(max_redraws + 1):
            if block_length is None:
                idx = rng.integers(0, n_steps, size=n_steps)
            else:
                if not 1 <= block_length <= n_steps:
                    raise ValueError("block length must be in [1, n_steps]")
                starts = rng.integers(
                    0, n_steps - block_length + 1, size=int(np.ceil(n_steps / block_length))
                )
                idx = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n_steps]
            if valid is None or (valid[idx].sum() > 0 and (neg is None or neg[idx].sum() > 0)):
                break
            redraws += 1
        else:
            raise IntegrityError("could not draw a replicate with both classes")
        draws[b] = idx
    return draws, redraws


def _ap(rows: _StepRows, steps: list[int], idx: npt.NDArray[np.int64]) -> float:
    y = np.concatenate([rows.labels[steps[i]] for i in idx])
    s = np.concatenate([rows.scores[steps[i]] for i in idx])
    return float(average_precision_score(y, s))


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    replicates: int
    redraws: int
    p_value_sap: float
    per_seed_estimates: dict[int, float]
    variant: str


def paired_bootstrap(
    bundle: PairedBundle,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    variant: Literal["iid", "block", "hierarchical"] = "iid",
    block_length: int = 3,
) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    n = len(bundle.steps)
    all_idx = np.arange(n)
    per_seed = {
        s: _ap(bundle.a[s], bundle.steps, all_idx) - _ap(bundle.b[s], bundle.steps, all_idx)
        for s in bundle.seeds
    }
    estimate = float(np.mean(list(per_seed.values())))
    draws, redraws = draw_steps(
        n,
        n_resamples,
        rng,
        block_length=block_length if variant == "block" else None,
        valid=bundle.pos_per_step,
        neg=bundle.neg_per_step,
    )
    deltas = np.empty(n_resamples)
    for b in range(n_resamples):
        seeds = bundle.seeds if variant != "hierarchical" else None
        if seeds is None:
            sa = rng.choice(bundle.seeds, size=len(bundle.seeds), replace=True).tolist()
            sb = rng.choice(bundle.seeds, size=len(bundle.seeds), replace=True).tolist()
        else:
            sa = sb = seeds
        deltas[b] = np.mean([_ap(bundle.a[s], bundle.steps, draws[b]) for s in sa]) - np.mean(
            [_ap(bundle.b[s], bundle.steps, draws[b]) for s in sb]
        )
    alpha = 1 - confidence
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0))))
    return BootstrapResult(
        estimate, float(lo), float(hi), confidence, n_resamples, redraws, p, per_seed, variant
    )
