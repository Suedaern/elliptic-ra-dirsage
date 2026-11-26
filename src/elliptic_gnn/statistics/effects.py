"""Seed-level summaries, paired per-seed effects and Holm correction (STATISTICAL_ANALYSIS_PLAN §4, §7-§8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from elliptic_gnn.errors import IntegrityError

__all__ = ["PRIMARY_FAMILY", "PairedEffect", "SeedSummary", "holm_adjust", "paired_effect", "seed_summary"]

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
