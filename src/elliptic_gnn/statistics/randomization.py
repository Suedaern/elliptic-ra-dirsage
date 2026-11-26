"""Paired randomization tests and a fast paired block bootstrap (Methods A, B, C; calibration report).

Estimand (unchanged; SAP §5): Delta = mean_s [AP_pooled(A, s) - AP_pooled(B, s)] over the labelled nodes of
the evaluation steps. PF7: -(RDA_A - RDA_B) on the nominal grid with realisation-averaged AP per level.

* **Method A (step-level)** and **Method B (contiguous blocks)**: a swap pattern selects units (steps or
  blocks); in the selected units the two models' prediction vectors are exchanged, with the **same** pattern
  for every seed and, for PF7, for the clean and every perturbed condition. Delta is recomputed with the same
  estimand. Two-sided p = share of patterns with |Delta_pi| >= |Delta_obs| (the identity pattern is one of
  them, so p >= 1/#patterns). Exhaustive enumeration uses the complement symmetry Delta(complement) =
  -Delta(pattern), so only patterns with the first unit unswapped are evaluated; |Delta| is identical for both
  halves. A Monte-Carlo variant draws R random patterns and reports p = (1 + #)/(R + 1), a valid test of the
  same sharp null.
* **Validity:** exact for the sharp null that the paired predictions are exchangeable within each unit. It is
  not a test of "equal expected AP"; exact enumeration only removes Monte-Carlo error.
* **Method C:** paired moving-block bootstrap (L = 1 is the iid step bootstrap) with draws from
  ``bootstrap.draw_valid_steps`` (same draws as ``paired_bootstrap``); AP recomputed with step weights (a step
  drawn k times has weight k), which equals ``paired_bootstrap`` on the same draws (tested).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import centered_p_value, draw_valid_steps, sap_p_value
from elliptic_gnn.statistics.fast_ap import PresortedScores, batch_ap
from elliptic_gnn.statistics.robustness import NOMINAL_LEVELS, NOMINAL_WEIGHTS

__all__ = [
    "BLOCK_LENGTHS",
    "BootstrapInterval",
    "PairedArrays",
    "RandomizationResult",
    "block_units",
    "fast_block_bootstrap",
    "fast_rda_bootstrap",
    "min_attainable_p",
    "paired_arrays",
    "randomization_test",
    "randomization_test_rda",
    "swap_patterns",
]

BLOCK_LENGTHS = (2, 3, 5)
FArr = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PairedArrays:
    """Labelled rows shared by both models; scores per seed. ``step`` is the step index 0..T-1 of each row."""

    labels: npt.NDArray[np.int8]
    step: npt.NDArray[np.int64]
    steps: tuple[int, ...]
    a: dict[int, FArr]
    b: dict[int, FArr]

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def seeds(self) -> list[int]:
        return sorted(self.a)


def paired_arrays(a: dict[int, PredictionSet], b: dict[int, PredictionSet]) -> PairedArrays:
    """Align two models' per-seed predictions on the same (step, node) population; unknown labels dropped."""
    seeds = sorted(a)
    if not seeds or sorted(b) != seeds:
        raise IntegrityError("both models need predictions for the same, non-empty seed list")
    ref = a[seeds[0]]
    order = np.lexsort((ref.node_ids, ref.steps))
    key = (ref.steps[order], ref.node_ids[order])
    out_a: dict[int, FArr] = {}
    out_b: dict[int, FArr] = {}
    for preds, out in ((a, out_a), (b, out_b)):
        for s in seeds:
            p = preds[s]
            o = np.lexsort((p.node_ids, p.steps))
            if not (np.array_equal(p.steps[o], key[0]) and np.array_equal(p.node_ids[o], key[1])):
                raise IntegrityError("all models and seeds must cover the same evaluation population")
            if not np.array_equal(p.labels[o], ref.labels[order]):
                raise IntegrityError("labels differ between prediction sets")
            out[s] = p.scores[o].astype(np.float64)
    labels = ref.labels[order]
    keep = labels >= 0
    steps = tuple(int(t) for t in np.unique(key[0][keep]))
    step_idx = np.searchsorted(np.array(steps), key[0][keep])
    return PairedArrays(
        labels[keep],
        step_idx.astype(np.int64),
        steps,
        {s: v[keep] for s, v in out_a.items()},
        {s: v[keep] for s, v in out_b.items()},
    )


def block_units(n_steps: int, block_length: int | None) -> npt.NDArray[np.int64]:
    """Unit per step: contiguous blocks from the first step; the remainder is one shorter final block."""
    if block_length is None or block_length == 1:
        return np.arange(n_steps, dtype=np.int64)
    if not 1 <= block_length <= n_steps:
        raise ValueError("block length must be in [1, n_steps]")
    return (np.arange(n_steps) // block_length).astype(np.int64)


def min_attainable_p(n_units: int) -> float:
    """Smallest two-sided p of an exhaustive swap test (identity and complement are always as extreme)."""
    return 2.0 / 2.0**n_units


def swap_patterns(
    n_units: int, *, exhaustive: bool, n_random: int = 999, rng: np.random.Generator | None = None
) -> npt.NDArray[np.bool_]:
    """Exhaustive: all patterns with unit 0 unswapped (complement symmetry). Random: identity + R draws."""
    if exhaustive:
        rest = np.array(list(itertools.product([False, True], repeat=n_units - 1)), dtype=bool)
        return np.hstack([np.zeros((rest.shape[0], 1), dtype=bool), rest.reshape(-1, n_units - 1)])
    if rng is None:
        raise ValueError("a random pattern set needs a generator")
    draws = rng.random((n_random, n_units)) < 0.5
    return np.vstack([np.zeros((1, n_units), dtype=bool), draws])


def _chunks(patterns: npt.NDArray[np.bool_], size: int) -> Iterator[npt.NDArray[np.bool_]]:
    for i in range(0, patterns.shape[0], size):
        yield patterns[i : i + size]


def _delta_for_patterns(
    labels: npt.NDArray[np.int8],
    row_units: npt.NDArray[np.int64],
    a: dict[int, FArr],
    b: dict[int, FArr],
    patterns: npt.NDArray[np.bool_],
    chunk: int,
) -> FArr:
    out = np.empty(patterns.shape[0])
    pos = 0
    for part in _chunks(patterns, chunk):
        swap = part[:, row_units]  # (r, N)
        acc = np.zeros(part.shape[0])
        for s in a:
            sa, sb = a[s][None, :], b[s][None, :]
            acc += batch_ap(np.where(swap, sb, sa), labels) - batch_ap(np.where(swap, sa, sb), labels)
        out[pos : pos + part.shape[0]] = acc / len(a)
        pos += part.shape[0]
    return out


@dataclass(frozen=True)
class RandomizationResult:
    observed: float
    p_value: float
    n_patterns: int
    exhaustive: bool
    block_length: int
    n_units: int
    min_attainable_p: float
    status: Literal["OK", "NOT_ESTIMABLE"] = "OK"
    null_quantiles: dict[str, float] = field(default_factory=dict)


def _p(null: FArr, observed: float, exhaustive: bool) -> float:
    extreme = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    if exhaustive:
        return extreme / null.size  # identity pattern included in ``null``
    return (1 + extreme - 1) / null.size  # identity is row 0 of the random set: (1 + #random) / (R + 1)


def randomization_test(
    data: PairedArrays,
    *,
    block_length: int | None = None,
    exhaustive: bool = True,
    n_random: int = 999,
    seed: int = 0,
    chunk: int = 512,
) -> RandomizationResult:
    """Method A (``block_length`` None/1) or Method B (contiguous blocks) for the pooled-AP contrast."""
    if len(np.unique(data.labels)) < 2:
        nan = float("nan")
        return RandomizationResult(nan, nan, 0, exhaustive, block_length or 1, 0, nan, "NOT_ESTIMABLE")
    units = block_units(data.n_steps, block_length)
    n_units = int(units.max()) + 1
    pats = swap_patterns(n_units, exhaustive=exhaustive, n_random=n_random, rng=np.random.default_rng(seed))
    null = _delta_for_patterns(data.labels, units[data.step], data.a, data.b, pats, chunk)
    observed = float(null[0])  # pattern 0 is the identity in both modes
    q = np.quantile(np.abs(null), [0.5, 0.95, 0.99])
    return RandomizationResult(
        observed,
        _p(null, observed, exhaustive),
        int(pats.shape[0] * (2 if exhaustive else 1)),
        exhaustive,
        block_length or 1,
        n_units,
        min_attainable_p(n_units) if exhaustive else 1.0 / (n_random + 1),
        null_quantiles={"abs_median": float(q[0]), "abs_q95": float(q[1]), "abs_q99": float(q[2])},
    )


# ---------------------------------------------------------------- PF7 (robustness) randomization
def _rda_from_aps(ap: dict[float, FArr]) -> FArr:
    aupc = sum(w * ap[lv] for lv, w in zip(NOMINAL_LEVELS, NOMINAL_WEIGHTS, strict=True))
    out: FArr = ap[0.0] - aupc
    return out


def randomization_test_rda(
    labels: npt.NDArray[np.int8],
    step: npt.NDArray[np.int64],
    a: dict[int, dict[float, list[FArr]]],
    b: dict[int, dict[float, list[FArr]]],
    *,
    condition_status: dict[float, str],
    block_length: int | None = None,
    exhaustive: bool = True,
    n_random: int = 999,
    seed: int = 0,
    chunk: int = 256,
) -> RandomizationResult:
    """PF7: one swap pattern applied jointly to clean (level 0.0, one entry) and every perturbed condition.

    ``a[seed][level]`` is a list of score vectors (one per realisation; one for the clean level 0.0), all on
    the same labelled rows. Statistic: -(mean_s RDA_A,s - mean_s RDA_B,s). Not estimable under
    FAILED_REWIRING.
    """
    n_steps = int(step.max()) + 1
    if any(st == "FAILED_REWIRING" for st in condition_status.values()):
        nan = float("nan")
        return RandomizationResult(nan, nan, 0, exhaustive, block_length or 1, 0, nan, "NOT_ESTIMABLE")
    units = block_units(n_steps, block_length)
    n_units = int(units.max()) + 1
    pats = swap_patterns(n_units, exhaustive=exhaustive, n_random=n_random, rng=np.random.default_rng(seed))
    rows = units[step]
    null = np.empty(pats.shape[0])
    pos = 0
    for part in _chunks(pats, chunk):
        swap = part[:, rows]
        rda_a = np.zeros(part.shape[0])
        rda_b = np.zeros(part.shape[0])
        for s in a:
            ap_a: dict[float, FArr] = {}
            ap_b: dict[float, FArr] = {}
            for lv in NOMINAL_LEVELS:
                if len(a[s][lv]) != len(b[s][lv]):
                    raise IntegrityError("both models need the same realisations per level")
                pa, pb = [], []
                for va, vb in zip(a[s][lv], b[s][lv], strict=True):
                    pa.append(batch_ap(np.where(swap, vb[None, :], va[None, :]), labels))
                    pb.append(batch_ap(np.where(swap, va[None, :], vb[None, :]), labels))
                ap_a[lv], ap_b[lv] = np.mean(pa, axis=0), np.mean(pb, axis=0)
            rda_a += _rda_from_aps(ap_a)
            rda_b += _rda_from_aps(ap_b)
        null[pos : pos + part.shape[0]] = -(rda_a - rda_b) / len(a)
        pos += part.shape[0]
    observed = float(null[0])
    return RandomizationResult(
        observed,
        _p(null, observed, exhaustive),
        int(pats.shape[0] * (2 if exhaustive else 1)),
        exhaustive,
        block_length or 1,
        n_units,
        min_attainable_p(n_units) if exhaustive else 1.0 / (n_random + 1),
    )


# ---------------------------------------------------------------- Method C: fast paired block bootstrap
@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    ci_low: float
    ci_high: float
    p_value_sap: float
    p_value_centered: float
    block_length: int
    replicates: int
    invalid_replicates: int
    status: str
    seed_effects: dict[int, float]
    seed_sd: float


def fast_block_bootstrap(
    data: PairedArrays,
    *,
    block_length: int = 1,
    n_resamples: int = 999,
    seed: int = 0,
    confidence: float = 0.95,
    max_attempts_factor: int = 10,
) -> BootstrapInterval:
    """Paired moving-block bootstrap of Delta (temporal uncertainty); seed variability reported separately."""
    n = data.n_steps
    pos = np.bincount(data.step, weights=(data.labels == 1), minlength=n).astype(np.int64)
    neg = np.bincount(data.step, weights=(data.labels == 0), minlength=n).astype(np.int64)
    rep = draw_valid_steps(
        n,
        n_resamples,
        np.random.default_rng(seed),
        pos=pos,
        neg=neg,
        block_length=None if block_length == 1 else block_length,
        max_attempts_factor=max_attempts_factor,
    )
    pa = {s: PresortedScores(v, data.labels) for s, v in data.a.items()}
    pb = {s: PresortedScores(v, data.labels) for s, v in data.b.items()}
    ones = np.ones((1, data.labels.size))
    seed_eff = {s: float(pa[s].ap(ones)[0] - pb[s].ap(ones)[0]) for s in data.seeds}
    estimate = float(np.mean(list(seed_eff.values())))
    sd = float(np.std(list(seed_eff.values()), ddof=1)) if len(seed_eff) > 1 else float("nan")
    nan = float("nan")
    if rep.status != "OK":
        return BootstrapInterval(
            estimate, nan, nan, nan, nan, block_length, rep.valid, rep.invalid, rep.status, seed_eff, sd
        )
    counts = np.stack([np.bincount(d, minlength=n) for d in rep.draws]).astype(np.float64)  # (B, T)
    weights = counts[:, data.step]  # (B, N)
    deltas = np.zeros(rep.draws.shape[0])
    for s in data.seeds:
        deltas += pa[s].ap(weights) - pb[s].ap(weights)
    deltas /= len(data.seeds)
    alpha = 1 - confidence
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return BootstrapInterval(
        estimate,
        float(lo),
        float(hi),
        sap_p_value(deltas),
        centered_p_value(deltas, estimate),
        block_length,
        n_resamples,
        rep.invalid,
        "OK",
        seed_eff,
        sd,
    )


def fast_rda_bootstrap(
    labels: npt.NDArray[np.int8],
    step: npt.NDArray[np.int64],
    a: dict[int, dict[float, list[FArr]]],
    b: dict[int, dict[float, list[FArr]]],
    *,
    block_length: int = 1,
    n_resamples: int = 999,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapInterval:
    """PF7 paired block bootstrap of -(RDA_A - RDA_B); one draw shared by models, seeds and conditions."""
    n = int(step.max()) + 1
    pos = np.bincount(step, weights=(labels == 1), minlength=n).astype(np.int64)
    neg = np.bincount(step, weights=(labels == 0), minlength=n).astype(np.int64)
    rep = draw_valid_steps(
        n, n_resamples, np.random.default_rng(seed), pos=pos, neg=neg,
        block_length=None if block_length == 1 else block_length,
    )  # fmt: skip
    counts = np.stack([np.bincount(d, minlength=n) for d in rep.draws]).astype(np.float64)
    weights = np.vstack([np.ones((1, labels.size)), counts[:, step]])  # row 0 = observed data

    def rda(model: dict[int, dict[float, list[FArr]]], s: int) -> FArr:
        ap = {lv: np.mean([PresortedScores(v, labels).ap(weights) for v in model[s][lv]], axis=0)
              for lv in NOMINAL_LEVELS}  # fmt: skip
        return _rda_from_aps(ap)

    seed_eff = {s: -(rda(a, s) - rda(b, s)) for s in a}
    stat = np.mean(list(seed_eff.values()), axis=0)
    estimate, deltas = float(stat[0]), stat[1:]
    alpha = 1 - confidence
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    per_seed = {s: float(v[0]) for s, v in seed_eff.items()}
    sd = float(np.std(list(per_seed.values()), ddof=1)) if len(per_seed) > 1 else float("nan")
    return BootstrapInterval(
        estimate, float(lo), float(hi), sap_p_value(deltas), centered_p_value(deltas, estimate), block_length,
        n_resamples, rep.invalid, rep.status, per_seed, sd,
    )  # fmt: skip
