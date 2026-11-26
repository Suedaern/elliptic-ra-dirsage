"""Synthetic calibration of the paired temporal bootstrap tests (O-STAT-1; STATISTICAL_ANALYSIS_PLAN §13).

Generates paired prediction sets for two models on ``n_steps`` synthetic steps with step-level heterogeneity
(a shared per-step signal strength and a per-step prevalence, some steps with few or no positives) and
correlated model scores. Under the null both models have the same expected signal; under the alternative model
A's signal is larger by ``effect``. The empirical rejection rates of the SAP percentile p-value and of the
centred-null p-value estimate size (null) and power (alternative). Synthetic only; this says nothing about the
Elliptic results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import PairedBundle, paired_bootstrap

__all__ = ["CalibrationResult", "simulate_calibration", "synthetic_pair"]


def synthetic_pair(
    rng: np.random.Generator, *, n_steps: int = 15, nodes: int = 60, effect: float = 0.0
) -> tuple[PredictionSet, PredictionSet]:
    steps, ids, labels, sa, sb = [], [], [], [], []
    for t in range(n_steps):
        prev = rng.uniform(0.02, 0.25)
        y = (rng.random(nodes) < prev).astype(np.int8)
        signal = max(0.1, rng.normal(1.0, 0.4))  # shared step-level difficulty
        shared = rng.normal(size=nodes)
        steps.append(np.full(nodes, 35 + t, np.int64))
        ids.append(np.arange(nodes, dtype=np.int64) + 1000 * t)
        labels.append(y)
        sa.append((signal + effect) * y + 0.7 * shared + 0.7 * rng.normal(size=nodes))
        sb.append(signal * y + 0.7 * shared + 0.7 * rng.normal(size=nodes))

    def ps(model: str, scores: list[np.ndarray]) -> PredictionSet:
        return PredictionSet(
            model, 42, "SYN", "TX", "logit", np.concatenate(steps), np.concatenate(ids),
            np.concatenate(labels), np.concatenate(scores).astype(np.float64),
        )  # fmt: skip

    return ps("a", sa), ps("b", sb)


@dataclass(frozen=True)
class CalibrationResult:
    trials: int
    n_resamples: int
    effect: float
    alpha: float
    reject_sap: float
    reject_centered: float
    mean_p_sap: float
    mean_p_centered: float
    monte_carlo_se: float
    mean_rejection_rate_of_draws: float
    skipped_trials: int

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def simulate_calibration(
    *,
    trials: int = 200,
    n_resamples: int = 499,
    effect: float = 0.0,
    alpha: float = 0.05,
    seed: int = 0,
    n_steps: int = 15,
    nodes: int = 60,
) -> CalibrationResult:
    rng = np.random.default_rng(seed)
    p_sap, p_cen, rej = [], [], []
    skipped = 0
    for i in range(trials):
        a, b = synthetic_pair(rng, n_steps=n_steps, nodes=nodes, effect=effect)
        if len(np.unique(a.labels)) < 2:  # pragma: no cover - practically impossible with these settings
            skipped += 1
            continue
        r = paired_bootstrap(PairedBundle({42: a}, {42: b}), n_resamples=n_resamples, seed=10_000 + i)
        if r.status != "OK":  # pragma: no cover - only if almost every step lacks positives
            skipped += 1
            continue
        p_sap.append(r.p_value_sap)
        p_cen.append(r.p_value_centered)
        rej.append(r.rejection_rate)
    ps, pc = np.array(p_sap), np.array(p_cen)
    rs = float(np.mean(ps <= alpha))
    return CalibrationResult(
        trials=len(ps),
        n_resamples=n_resamples,
        effect=effect,
        alpha=alpha,
        reject_sap=rs,
        reject_centered=float(np.mean(pc <= alpha)),
        mean_p_sap=float(ps.mean()),
        mean_p_centered=float(pc.mean()),
        monte_carlo_se=float(np.sqrt(alpha * (1 - alpha) / max(len(ps), 1))),
        mean_rejection_rate_of_draws=float(np.mean(rej)),
        skipped_trials=skipped,
    )
