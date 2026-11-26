"""PF7 bootstrap wrapper: paired temporal bootstrap of -Delta RDA (O-STAT-4, D-67; SAP §6-§7).

Model A = ra_dirsage, model B = dirsage_g in PF7. For every replicate, one draw of evaluation steps is shared
by both models, every seed, every corruption level and every perturbation realisation. Within a replicate, per
model and seed: AP(0) from the clean predictions of the drawn steps; AP(rho) = mean over realisations of the
pooled AP on the drawn steps; RDA_s = AP(0) - sum_j w_j AP(rho_j) (nominal weights 0.10/0.25/0.40/0.25); RDA =
mean over seeds. The PF7 statistic is -(RDA_A - RDA_B): positive values favour A (smaller degradation).

* The nominal RDA is not estimable if any P2 condition is FAILED_REWIRING (SAP §6.1); the wrapper then returns
  status NOT_ESTIMABLE_NOMINAL without a p-value (its Holm bookkeeping value is p = 1, ``holm_family``).
* All prediction sets must cover the same (step, node) population; perturbations never change the node set.
* The companion effects of the interpretation rule (Delta clean AP, Delta mean perturbed AP) are returned as
  point estimates with their own bootstrap intervals from the same draws.
* p-values: SAP percentile form and the centred-null candidate (``statistics.bootstrap``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import (
    _ap,
    _split_by_step,
    _StepRows,
    centered_p_value,
    draw_valid_steps,
    sap_p_value,
)
from elliptic_gnn.statistics.robustness import NOMINAL_LEVELS, NOMINAL_WEIGHTS

__all__ = ["RDABootstrapResult", "RobustnessPredictions", "paired_rda_bootstrap"]

PERTURBED_LEVELS = NOMINAL_LEVELS[1:]


@dataclass(frozen=True)
class RobustnessPredictions:
    """clean[seed] and perturbed[seed][level][realisation index] prediction sets of one model."""

    clean: dict[int, PredictionSet]
    perturbed: dict[int, dict[float, list[PredictionSet]]]


@dataclass(frozen=True)
class RDABootstrapResult:
    status: Literal["OK", "NOT_ESTIMABLE_NOMINAL", "INSUFFICIENT_VALID_REPLICATES"]
    statistic: float | None  # -(RDA_A - RDA_B)
    rda_a: float | None
    rda_b: float | None
    ci_low: float | None
    ci_high: float | None
    p_value_sap: float | None
    p_value_centered: float | None
    delta_clean_ap: float | None
    delta_clean_ap_ci: tuple[float, float] | None
    delta_mean_perturbed_ap: float | None
    delta_mean_perturbed_ap_ci: tuple[float, float] | None
    replicates: int
    invalid_replicates: int
    rejection_rate: float
    n_steps: int


class _Rows:
    def __init__(self, preds: RobustnessPredictions, seeds: list[int]) -> None:
        self.clean = {s: _split_by_step(preds.clean[s]) for s in seeds}
        self.pert: dict[int, dict[float, list[_StepRows]]] = {
            s: {lv: [_split_by_step(p) for p in preds.perturbed[s][lv]] for lv in PERTURBED_LEVELS}
            for s in seeds
        }

    def seed_values(self, seed: int, steps: list[int], idx: np.ndarray) -> tuple[float, float, float]:
        """(RDA, clean AP, mean perturbed AP) of one seed on the drawn steps."""
        ap = {0.0: _ap(self.clean[seed], steps, idx)}
        for lv in PERTURBED_LEVELS:
            ap[lv] = float(np.mean([_ap(r, steps, idx) for r in self.pert[seed][lv]]))
        aupc = sum(w * ap[lv] for lv, w in zip(NOMINAL_LEVELS, NOMINAL_WEIGHTS, strict=True))
        return ap[0.0] - aupc, ap[0.0], float(np.mean([ap[lv] for lv in PERTURBED_LEVELS]))

    def model_values(self, seeds: list[int], steps: list[int], idx: np.ndarray) -> np.ndarray:
        return np.mean([self.seed_values(s, steps, idx) for s in seeds], axis=0)


def _validate(a: RobustnessPredictions, b: RobustnessPredictions, realisations: int | None) -> list[int]:
    seeds = sorted(a.clean)
    if not seeds or sorted(b.clean) != seeds or sorted(a.perturbed) != seeds or sorted(b.perturbed) != seeds:
        raise IntegrityError("both models need clean and perturbed predictions for the same seeds")
    ref = a.clean[seeds[0]].key_set()
    counts = set()
    for preds in (a, b):
        for s in seeds:
            if sorted(preds.perturbed[s]) != list(PERTURBED_LEVELS):
                raise IntegrityError(
                    f"perturbed predictions must cover exactly the levels {PERTURBED_LEVELS}"
                )
            sets = [preds.clean[s]] + [p for lv in PERTURBED_LEVELS for p in preds.perturbed[s][lv]]
            counts |= {len(preds.perturbed[s][lv]) for lv in PERTURBED_LEVELS}
            if any(p.key_set() != ref for p in sets):
                raise IntegrityError("all prediction sets must cover the same (step, node) population")
    if len(counts) != 1 or (realisations is not None and counts != {realisations}):
        raise IntegrityError(
            f"every (model, seed, level) needs the same number of realisations; found {counts}"
        )
    return seeds


def paired_rda_bootstrap(
    a: RobustnessPredictions,
    b: RobustnessPredictions,
    *,
    condition_status: dict[float, str],
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    block_length: int | None = None,
    expected_n_steps: int | None = None,
    realisations: int | None = 3,
    max_attempts_factor: int = 10,
) -> RDABootstrapResult:
    seeds = _validate(a, b, realisations)
    ra, rb = _Rows(a, seeds), _Rows(b, seeds)
    first = ra.clean[seeds[0]]
    steps = sorted(first.labels)
    n = len(steps)
    if expected_n_steps is not None and n != expected_n_steps:
        raise IntegrityError(f"expected {expected_n_steps} evaluation steps, found {n}")
    none: dict[str, None] = dict.fromkeys(("statistic", "rda_a", "rda_b", "ci_low", "ci_high"))
    if any(st == "FAILED_REWIRING" for st in condition_status.values()):
        return RDABootstrapResult(
            "NOT_ESTIMABLE_NOMINAL", **none, p_value_sap=None, p_value_centered=None, delta_clean_ap=None,
            delta_clean_ap_ci=None, delta_mean_perturbed_ap=None, delta_mean_perturbed_ap_ci=None,
            replicates=0, invalid_replicates=0, rejection_rate=0.0, n_steps=n,
        )  # fmt: skip
    all_idx = np.arange(n)
    va, vb = ra.model_values(seeds, steps, all_idx), rb.model_values(seeds, steps, all_idx)
    estimate = -(va[0] - vb[0])
    pos = np.array([int((first.labels[t] == 1).sum()) for t in steps])
    neg = np.array([int((first.labels[t] == 0).sum()) for t in steps])
    rep = draw_valid_steps(
        n, n_resamples, np.random.default_rng(seed), pos=pos, neg=neg, block_length=block_length,
        max_attempts_factor=max_attempts_factor,
    )  # fmt: skip
    if rep.status != "OK":
        return RDABootstrapResult(
            "INSUFFICIENT_VALID_REPLICATES", float(estimate), float(va[0]), float(vb[0]),
            None, None, None, None, float(va[1] - vb[1]), None, float(va[2] - vb[2]), None,
            rep.valid, rep.invalid, rep.rejection_rate, n,
        )  # fmt: skip
    reps = np.array([ra.model_values(seeds, steps, d) - rb.model_values(seeds, steps, d) for d in rep.draws])
    stat = -reps[:, 0]
    alpha = 1 - confidence

    def ci(v: np.ndarray) -> tuple[float, float]:
        lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
        return float(lo), float(hi)

    lo, hi = ci(stat)
    return RDABootstrapResult(
        "OK",
        float(estimate),
        float(va[0]),
        float(vb[0]),
        lo,
        hi,
        sap_p_value(stat),
        centered_p_value(stat, float(estimate)),
        float(va[1] - vb[1]),
        ci(reps[:, 1]),
        float(va[2] - vb[2]),
        ci(reps[:, 2]),
        n_resamples,
        rep.invalid,
        rep.rejection_rate,
        n,
    )
