"""Paired temporal bootstrap (STATISTICAL_ANALYSIS_PLAN §4-§5).

* Resampling unit: the time step (snapshot). One draw of steps is shared by every compared model and every
  seed.
* Within a replicate, each (model, seed) pooled AP is recomputed from the predictions of the drawn steps; a
  step drawn k times contributes its rows k times. The multiplicity lives in the draw index, not in the
  prediction sets, so prediction-ID uniqueness is never violated.
* Primary contrast: Delta = mean_s AP_{A,s} - mean_s AP_{B,s} (single-model primary; seeds are not resampled).
* Draws whose pooled labelled set has no illicit (or no licit) node are redrawn (SAP §5); redraws are counted
  and a cap prevents infinite loops.
* Sensitivity: moving-block bootstrap (block length l) and the two-level variant that also resamples seeds.
* Two p-values are reported (O-STAT-1, D-64):
  - ``p_value_sap``: SAP §7 as pre-registered, 2 * min(P(D* <= 0), P(D* >= 0)) (percentile-interval
    inversion);
  - ``p_value_centered``: candidate primary test under a centred null, p = (1 + #{|D*_b - D_hat| >= |D_hat|})
    / (B + 1). The bootstrap distribution is shifted to mean D_hat - D_hat = 0 (null of no difference with the
    observed dependence structure); the +1 terms are the finite-replicate correction (the observed statistic
    counts as one replicate, so p > 0). With n = 15 dependent test steps this is an approximate, not an exact
    finite-sample test.
* Replicate accounting (O-STAT-2, D-65): a draw whose pooled labelled set lacks either class is invalid (AP
  undefined) and is redrawn. Attempts are bounded by ``max_attempts_factor * B``; the result records valid and
  invalid replicates, attempts and the rejection rate. If fewer than B valid replicates are obtained within
  the bound, the status is INSUFFICIENT_VALID_REPLICATES and no interval or p-value is reported. Redrawing
  makes the bootstrap conditional on both classes being present (a documented limitation).
* ``expected_n_steps`` (O-STAT-5) makes the number of evaluation steps explicit (15 for the final test 35-49).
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

__all__ = [
    "FINAL_TEST_STEPS",
    "BootstrapResult",
    "DrawReport",
    "PairedBundle",
    "centered_p_value",
    "draw_steps",
    "draw_valid_steps",
    "paired_bootstrap",
    "sap_p_value",
]

#: final-test period (locked); 15 steps (O-STAT-5)
FINAL_TEST_STEPS = tuple(range(35, 50))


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

    def __init__(
        self,
        a: dict[int, PredictionSet],
        b: dict[int, PredictionSet],
        *,
        expected_n_steps: int | None = None,
    ) -> None:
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
        if expected_n_steps is not None and len(self.steps) != expected_n_steps:
            raise IntegrityError(f"expected {expected_n_steps} evaluation steps, found {len(self.steps)}")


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


@dataclass(frozen=True)
class DrawReport:
    draws: npt.NDArray[np.int64]  # (valid, n_steps)
    requested: int
    valid: int
    invalid: int
    attempts: int
    max_attempts: int
    status: Literal["OK", "INSUFFICIENT_VALID_REPLICATES"]

    @property
    def rejection_rate(self) -> float:
        return self.invalid / self.attempts if self.attempts else 0.0


def draw_valid_steps(
    n_steps: int,
    n_resamples: int,
    rng: np.random.Generator,
    *,
    pos: npt.NDArray[np.int64],
    neg: npt.NDArray[np.int64],
    block_length: int | None = None,
    max_attempts_factor: int = 10,
) -> DrawReport:
    """Draw until ``n_resamples`` valid replicates (both classes) or ``max_attempts_factor * B`` attempts."""
    if block_length is not None and not 1 <= block_length <= n_steps:
        raise ValueError("block length must be in [1, n_steps]")
    max_attempts = max_attempts_factor * n_resamples
    out: list[npt.NDArray[np.int64]] = []
    attempts = invalid = 0
    while len(out) < n_resamples and attempts < max_attempts:
        attempts += 1
        if block_length is None:
            idx = rng.integers(0, n_steps, size=n_steps)
        else:
            starts = rng.integers(0, n_steps - block_length + 1, size=int(np.ceil(n_steps / block_length)))
            idx = np.concatenate([np.arange(st, st + block_length) for st in starts])[:n_steps]
        if pos[idx].sum() > 0 and neg[idx].sum() > 0:
            out.append(idx)
        else:
            invalid += 1
    draws = np.array(out, dtype=np.int64).reshape(len(out), n_steps)
    status: Literal["OK", "INSUFFICIENT_VALID_REPLICATES"] = (
        "OK" if len(out) == n_resamples else "INSUFFICIENT_VALID_REPLICATES"
    )
    return DrawReport(draws, n_resamples, len(out), invalid, attempts, max_attempts, status)


def sap_p_value(deltas: npt.NDArray[np.float64]) -> float:
    """SAP §7 as pre-registered: twice the smaller tail proportion of the bootstrap distribution around 0."""
    return min(1.0, 2 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0))))


def centered_p_value(deltas: npt.NDArray[np.float64], estimate: float) -> float:
    """Two-sided test of D = 0 against the centred bootstrap distribution (finite-replicate correction)."""
    extreme = int(np.sum(np.abs(deltas - estimate) >= abs(estimate) - 1e-15))
    return (1 + extreme) / (deltas.size + 1)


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
    p_value_centered: float = float("nan")
    invalid_replicates: int = 0
    attempts: int = 0
    rejection_rate: float = 0.0
    status: str = "OK"
    n_steps: int = 0


def paired_bootstrap(
    bundle: PairedBundle,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    variant: Literal["iid", "block", "hierarchical"] = "iid",
    block_length: int = 3,
    max_attempts_factor: int = 10,
) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    n = len(bundle.steps)
    all_idx = np.arange(n)
    per_seed = {
        s: _ap(bundle.a[s], bundle.steps, all_idx) - _ap(bundle.b[s], bundle.steps, all_idx)
        for s in bundle.seeds
    }
    estimate = float(np.mean(list(per_seed.values())))
    rep = draw_valid_steps(
        n,
        n_resamples,
        rng,
        pos=bundle.pos_per_step,
        neg=bundle.neg_per_step,
        block_length=block_length if variant == "block" else None,
        max_attempts_factor=max_attempts_factor,
    )
    nan = float("nan")
    if rep.status != "OK":
        return BootstrapResult(
            estimate,
            nan,
            nan,
            confidence,
            rep.valid,
            rep.invalid,
            nan,
            per_seed,
            variant,
            nan,
            invalid_replicates=rep.invalid,
            attempts=rep.attempts,
            rejection_rate=rep.rejection_rate,
            status=rep.status,
            n_steps=n,
        )
    draws, redraws = rep.draws, rep.invalid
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
    return BootstrapResult(
        estimate,
        float(lo),
        float(hi),
        confidence,
        n_resamples,
        redraws,
        sap_p_value(deltas),
        per_seed,
        variant,
        centered_p_value(deltas, estimate),
        invalid_replicates=rep.invalid,
        attempts=rep.attempts,
        rejection_rate=rep.rejection_rate,
        status=rep.status,
        n_steps=n,
    )
