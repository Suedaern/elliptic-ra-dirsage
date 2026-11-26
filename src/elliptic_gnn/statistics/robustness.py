"""Structural robustness metrics (STATISTICAL_ANALYSIS_PLAN §6.1; D-30, D-48).

Order of aggregation (pre-registered): for each model seed, AP at each level is the mean over the 3
perturbation
realisations; RDA and the companion metrics are computed per seed from those values; the reported value is the
mean
over seeds. Nominal grid: rho in {0, 0.10, 0.25, 0.50}; RDA = AP(0) - AUPC with normalised trapezoid weights
(0.10, 0.25, 0.40, 0.25), i.e. 0.25*dAP(0.10) + 0.40*dAP(0.25) + 0.25*dAP(0.50). RDA may be negative.
If any condition is FAILED_REWIRING, the nominal RDA is not reported; the realised-ratio RDA is a separately
labelled
sensitivity value and is never compared with a nominal RDA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from elliptic_gnn.errors import IntegrityError

__all__ = [
    "NOMINAL_LEVELS",
    "NOMINAL_WEIGHTS",
    "RobustnessSummary",
    "aggregate_realisations",
    "compare_rda",
    "rda_nominal",
    "rda_realised",
    "robustness_summary",
    "seed_mean_summary",
]

NOMINAL_LEVELS = (0.0, 0.10, 0.25, 0.50)
NOMINAL_WEIGHTS = (0.10, 0.25, 0.40, 0.25)


def _check_grid(ap: dict[float, float]) -> None:
    if tuple(sorted(ap)) != NOMINAL_LEVELS:
        raise IntegrityError(
            f"AP must be given exactly at the nominal levels {NOMINAL_LEVELS}; got {sorted(ap)}"
        )
    if not all(np.isfinite(v) for v in ap.values()):
        raise IntegrityError("AP values must be finite")


def rda_nominal(ap: dict[float, float]) -> float:
    _check_grid(ap)
    aupc = sum(w * ap[lv] for lv, w in zip(NOMINAL_LEVELS, NOMINAL_WEIGHTS, strict=True))
    return float(ap[0.0] - aupc)


def rda_realised(points: list[tuple[float, float]]) -> float:
    """Trapezoidal RDA over realised ratios (x, AP); x[0] = 0 (clean); normalised by the realised range."""
    pts = sorted(points)
    if len(pts) < 2 or pts[0][0] != 0.0 or len({x for x, _ in pts}) != len(pts):
        raise IntegrityError("realised grid needs the clean point (0, AP) and distinct ratios")
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    return float(y[0] - area / (x[-1] - x[0]))


def aggregate_realisations(ap_by_realisation: dict[float, list[float]]) -> dict[float, float]:
    """Mean AP over realisations per level (fixed Monte-Carlo replicates, not independent data)."""
    out = {}
    for lv, vals in ap_by_realisation.items():
        if not vals:
            raise IntegrityError(f"no realisations at level {lv}")
        out[lv] = float(np.mean(vals))
    return out


@dataclass(frozen=True)
class RobustnessSummary:
    clean_ap: float
    ap_per_level: dict[float, float]
    mean_perturbed_ap: float
    worst_perturbed_ap: float
    absolute_degradation: dict[float, float]
    rda: float | None
    rda_status: str


def robustness_summary(
    ap: dict[float, float], *, condition_status: dict[float, str] | None = None
) -> RobustnessSummary:
    _check_grid(ap)
    perturbed = {lv: ap[lv] for lv in NOMINAL_LEVELS[1:]}
    failed = any(s == "FAILED_REWIRING" for s in (condition_status or {}).values())
    return RobustnessSummary(
        clean_ap=ap[0.0],
        ap_per_level=dict(perturbed),
        mean_perturbed_ap=float(np.mean(list(perturbed.values()))),
        worst_perturbed_ap=float(min(perturbed.values())),
        absolute_degradation={lv: ap[0.0] - v for lv, v in perturbed.items()},
        rda=None if failed else rda_nominal(ap),
        rda_status="NOT_ESTIMABLE_NOMINAL" if failed else "NOMINAL",
    )


def seed_mean_summary(per_seed: dict[int, dict[float, float]]) -> dict[str, float | None]:
    """RDA etc. computed per seed (from realisation-averaged AP), then averaged over seeds."""
    summaries = [robustness_summary(v) for v in per_seed.values()]
    rdas = [s.rda for s in summaries if s.rda is not None]
    return {
        "clean_ap": float(np.mean([s.clean_ap for s in summaries])),
        "mean_perturbed_ap": float(np.mean([s.mean_perturbed_ap for s in summaries])),
        "worst_perturbed_ap": float(np.mean([s.worst_perturbed_ap for s in summaries])),
        "rda": float(np.mean(rdas)) if len(rdas) == len(summaries) else None,
    }


def compare_rda(a: tuple[float, str], b: tuple[float, str]) -> float:
    """Difference of two RDA values; refused if they come from different grids (nominal vs realised)."""
    if a[1] != b[1]:
        raise IntegrityError("nominal and realised-ratio RDA values are not directly comparable (D-48)")
    return a[0] - b[0]
