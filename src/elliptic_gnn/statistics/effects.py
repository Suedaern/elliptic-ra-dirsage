"""Seed-level summaries, paired per-seed effects and Holm correction (STATISTICAL_ANALYSIS_PLAN §4, §7-§8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from elliptic_gnn.errors import IntegrityError

__all__ = [
    "NOT_ESTIMABLE",
    "PRIMARY_FAMILY",
    "FamilyResult",
    "PairedEffect",
    "SeedSummary",
    "holm_adjust",
    "holm_family",
    "paired_effect",
    "seed_summary",
]

NOT_ESTIMABLE = "NOT_ESTIMABLE"

PRIMARY_FAMILY = tuple(f"PF{i}" for i in range(1, 9))


@dataclass(frozen=True)
class SeedSummary:
    n: int
    mean: float
    sd: float
    median: float
    minimum: float
    maximum: float


def seed_summary(values: dict[int, float]) -> SeedSummary:
    v = np.array([x for x in values.values() if not math.isnan(x)], dtype=float)
    if v.size == 0:
        raise IntegrityError("no defined seed-level values")
    sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    return SeedSummary(int(v.size), float(v.mean()), sd, float(np.median(v)), float(v.min()), float(v.max()))


@dataclass(frozen=True)
class PairedEffect:
    per_seed: dict[int, float]
    mean: float
    sd: float
    median: float
    sign_agreement: float


def paired_effect(a: dict[int, float], b: dict[int, float]) -> PairedEffect:
    """Per-seed differences A - B (seed s of A vs seed s of B; the pairing shares the seed value only)."""
    if sorted(a) != sorted(b):
        raise IntegrityError("paired effects need identical seed lists")
    d = {s: a[s] - b[s] for s in sorted(a)}
    v = np.array(list(d.values()))
    sign = float(max((v > 0).mean(), (v < 0).mean())) if v.size else float("nan")
    sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    return PairedEffect(d, float(v.mean()), sd, float(np.median(v)), sign)


def holm_adjust(
    p_values: dict[str, float], *, family: tuple[str, ...] | None = PRIMARY_FAMILY
) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1). Raw values are not modified."""
    if family is not None and set(p_values) != set(family):
        raise IntegrityError(f"the pre-registered family is {list(family)}; got {sorted(p_values)}")
    for k, p in p_values.items():
        if not 0.0 <= p <= 1.0 or math.isnan(p):
            raise IntegrityError(f"invalid p-value for {k}: {p}")
    items = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    return adjusted


@dataclass(frozen=True)
class FamilyResult:
    """Holm over the full pre-registered family (O-STAT-3, D-66).

    A non-estimable hypothesis keeps ``raw[k] == "NOT_ESTIMABLE"``; for the multiplicity bookkeeping only it
    is represented by p = 1 (conservative: the family size stays 8 and that hypothesis is never rejected).
    """

    raw: dict[str, float | str]
    bookkeeping: dict[str, float]
    adjusted: dict[str, float]
    rejected: dict[str, bool]
    non_estimable: tuple[str, ...]
    family_size: int
    alpha: float


def holm_family(
    p_values: dict[str, float | None], *, alpha: float = 0.05, family: tuple[str, ...] = PRIMARY_FAMILY
) -> FamilyResult:
    if set(p_values) != set(family):
        raise IntegrityError(f"the pre-registered family is {list(family)}; got {sorted(p_values)}")
    non_est = tuple(
        sorted(k for k, v in p_values.items() if v is None or (isinstance(v, float) and math.isnan(v)))
    )
    book = {k: (1.0 if k in non_est else float(v)) for k, v in p_values.items()}  # type: ignore[arg-type]
    adjusted = holm_adjust(book, family=family)
    return FamilyResult(
        raw={k: (NOT_ESTIMABLE if k in non_est else float(v)) for k, v in p_values.items()},  # type: ignore[arg-type]
        bookkeeping=book,
        adjusted=adjusted,
        rejected={k: (k not in non_est and adjusted[k] <= alpha) for k in family},
        non_estimable=non_est,
        family_size=len(family),
        alpha=alpha,
    )
