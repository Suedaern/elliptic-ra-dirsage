"""Phase 6A synthetic calibration campaign (STATISTICAL_CALIBRATION_REPORT §4–§6). Synthetic data only.

Per repetition and scenario: Method A (step-level randomization, Monte-Carlo R patterns), Method B (exhaustive
contiguous-block randomization, L = 2, 3, 5), Method C (paired block bootstrap, L = 1, 2, 3, 5: percentile CI,
SAP and centred p-values). Aggregates: rejection rates at alpha and alpha/8 with Wilson 95 % Monte-Carlo
intervals, interval coverage of the true Delta and mean width, invalid replicates, p-value resolution and
runtime.
"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.statistics.randomization import (
    BLOCK_LENGTHS,
    fast_block_bootstrap,
    fast_rda_bootstrap,
    min_attainable_p,
    randomization_test,
    randomization_test_rda,
)
from elliptic_gnn.statistics.scenarios import SCENARIOS, generate, generate_rda, true_delta

__all__ = ["ALPHA", "HOLM_FIRST", "aggregate", "run_rda_scenario", "run_scenario", "wilson"]

ALPHA = 0.05
HOLM_FIRST = ALPHA / 8
BOOT_LENGTHS = (1, 2, 3, 5)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(centre - half), float(centre + half)


def _one_rep(data: Any, rep_seed: int, n_random: int, n_boot: int) -> dict[str, Any]:
    out: dict[str, Any] = {"p": {}, "ci": {}, "invalid": {}}
    r = randomization_test(data, exhaustive=False, n_random=n_random, seed=rep_seed)
    out["p"]["A_step_randomization"] = r.p_value
    out["observed"] = r.observed
    for bl in BLOCK_LENGTHS:
        out["p"][f"B_block{bl}_randomization"] = randomization_test(
            data, block_length=bl, exhaustive=True
        ).p_value
    for bl in BOOT_LENGTHS:
        bi = fast_block_bootstrap(data, block_length=bl, n_resamples=n_boot, seed=rep_seed + 7)
        out["ci"][f"C_block{bl}_bootstrap"] = (bi.ci_low, bi.ci_high)
        out["p"][f"C_block{bl}_sap_percentile"] = bi.p_value_sap
        out["p"][f"C_block{bl}_centered"] = bi.p_value_centered
        out["invalid"][f"C_block{bl}"] = bi.invalid_replicates
    return out


def aggregate(reps: list[dict[str, Any]], truth: float, seconds: float) -> dict[str, Any]:
    n = len(reps)
    res: dict[str, Any] = {
        "repetitions": n,
        "true_delta": truth,
        "seconds": seconds,
        "seconds_per_rep": seconds / n,
    }
    tests = {}
    for key in reps[0]["p"]:
        p = np.array([r["p"][key] for r in reps], dtype=float)
        valid = ~np.isnan(p)
        k = int((p[valid] <= ALPHA).sum())
        kh = int((p[valid] <= HOLM_FIRST).sum())
        tests[key] = {
            "reject_rate": k / max(valid.sum(), 1),
            "reject_wilson95": wilson(k, int(valid.sum())),
            "reject_rate_holm_first_step": kh / max(valid.sum(), 1),
            "mean_p": float(np.mean(p[valid])) if valid.any() else None,
            "min_observed_p": float(np.min(p[valid])) if valid.any() else None,
            "not_estimable": int((~valid).sum()),
        }
    res["tests"] = tests
    intervals = {}
    for key in reps[0]["ci"]:
        lo = np.array([r["ci"][key][0] for r in reps], dtype=float)
        hi = np.array([r["ci"][key][1] for r in reps], dtype=float)
        valid = ~(np.isnan(lo) | np.isnan(hi))
        cov = int(((lo[valid] <= truth) & (truth <= hi[valid])).sum())
        n_valid = int(valid.sum())
        intervals[key] = {
            "coverage": cov / max(n_valid, 1),
            "coverage_wilson95": wilson(cov, int(valid.sum())),
            "mean_width": float(np.mean(hi[valid] - lo[valid])) if valid.any() else None,
            "insufficient": int((~valid).sum()),
        }
    res["intervals"] = intervals
    res["invalid_replicates_total"] = {k: int(sum(r["invalid"][k] for r in reps)) for k in reps[0]["invalid"]}
    res["p_value_resolution"] = {
        "A_step_randomization (Monte-Carlo R)": None,
        **{f"B_block{bl}_randomization": min_attainable_p(int(np.ceil(15 / bl))) for bl in BLOCK_LENGTHS},
        "A_step_randomization (exhaustive)": min_attainable_p(15),
    }
    return res


def run_scenario(
    name: str,
    *,
    null_reps: int,
    alt_reps: int,
    effect: float = 0.3,
    seed: int = 2026,
    n_random: int = 999,
    n_boot: int = 999,
    boost_a: float | None = None,
    out: Path | None = None,
) -> dict[str, Any]:
    spec = SCENARIOS[name]
    if boost_a is not None:
        spec = replace(spec, boost_a=boost_a)
    result: dict[str, Any] = {"scenario": name, "spec": spec.__dict__, "effect": effect, "synthetic": True}
    for label, reps, eff in (("null", null_reps, 0.0), ("alternative", alt_reps, effect)):
        if reps == 0:
            continue
        truth = 0.0 if (eff == 0.0 and spec.offsets_sd_a == 0.0) else true_delta(spec, eff)[0]
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()) % 10_000, int(eff * 1000)])
        t0 = time.perf_counter()
        rows = [_one_rep(generate(rng, spec, eff), seed * 1000 + i, n_random, n_boot) for i in range(reps)]
        result[label] = aggregate(rows, truth, time.perf_counter() - t0)
    if out is not None:
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_rda_scenario(
    *,
    null_reps: int,
    alt_reps: int,
    seed: int = 2027,
    n_random: int = 499,
    n_boot: int = 499,
    out: Path | None = None,
) -> dict[str, Any]:
    """R1: PF7 representative scenario (base S3 structure)."""
    spec = SCENARIOS["S3"]
    result: dict[str, Any] = {"scenario": "R1", "spec": spec.__dict__, "synthetic": True}
    for label, reps, kappa_a in (("null", null_reps, 1.0), ("alternative", alt_reps, 0.5)):
        if reps == 0:
            continue
        rng = np.random.default_rng([seed, int(kappa_a * 100)])
        truth_rng = np.random.default_rng([seed + 1, int(kappa_a * 100)])
        truth = 0.0
        if kappa_a != 1.0:
            vals = []
            for _ in range(400):
                y, st, a, b = generate_rda(truth_rng, replace(spec, seeds=1), kappa_a, 1.0)
                vals.append(fast_rda_bootstrap(y, st, a, b, n_resamples=1, seed=0).estimate)
            truth = float(np.mean(vals))
        rows = []
        t0 = time.perf_counter()
        for i in range(reps):
            y, st, a, b = generate_rda(rng, spec, kappa_a, 1.0)
            row: dict[str, Any] = {"p": {}, "ci": {}, "invalid": {}}
            r = randomization_test_rda(
                y, st, a, b, condition_status={}, exhaustive=False, n_random=n_random, seed=i
            )
            row["p"]["A_step_randomization"] = r.p_value
            row["p"]["B_block2_randomization"] = randomization_test_rda(
                y, st, a, b, condition_status={}, block_length=2, exhaustive=True
            ).p_value
            for bl in (1, 3):
                bi = fast_rda_bootstrap(y, st, a, b, block_length=bl, n_resamples=n_boot, seed=i + 11)
                row["ci"][f"C_block{bl}_bootstrap"] = (bi.ci_low, bi.ci_high)
                row["p"][f"C_block{bl}_sap_percentile"] = bi.p_value_sap
                row["p"][f"C_block{bl}_centered"] = bi.p_value_centered
                row["invalid"][f"C_block{bl}"] = bi.invalid_replicates
            rows.append(row)
        result[label] = aggregate(rows, truth, time.perf_counter() - t0)
    if out is not None:
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
