"""Phase 5 statistical-protocol utilities (O-STAT-1..5); synthetic inputs with known behaviour only."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import (
    FINAL_TEST_STEPS,
    PairedBundle,
    centered_p_value,
    draw_valid_steps,
    paired_bootstrap,
    sap_p_value,
)
from elliptic_gnn.statistics.calibration import simulate_calibration, synthetic_pair
from elliptic_gnn.statistics.effects import NOT_ESTIMABLE, PRIMARY_FAMILY, holm_adjust, holm_family
from elliptic_gnn.statistics.rda_bootstrap import RobustnessPredictions, paired_rda_bootstrap
from elliptic_gnn.statistics.robustness import rda_nominal


def _ps(
    scores: np.ndarray, labels: np.ndarray, steps: np.ndarray, model: str = "m", seed: int = 42
) -> PredictionSet:
    ids = np.arange(labels.size, dtype=np.int64)
    return PredictionSet(
        model, seed, "SYN", "TX", "probability", steps, ids, labels, scores.astype(np.float64)
    )


def _base(
    n_steps: int = 6, per: int = 20, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(35, 35 + n_steps), per).astype(np.int64)
    labels = np.zeros(steps.size, np.int8)
    for t in range(n_steps):
        labels[t * per : t * per + 4] = 1
    labels[1::7] = -1
    return steps, labels, rng


# ---------------------------------------------------------------- O-STAT-1
def test_centered_and_sap_p_values_known_values() -> None:
    d = np.array([-0.1, 0.0, 0.1, 0.2, 0.3])
    assert sap_p_value(d) == pytest.approx(min(1.0, 2 * min(2 / 5, 4 / 5)))
    # centred: |d - 0.1| >= 0.1 -> [-0.1, 0.0, 0.2, 0.3] -> 4 extreme; (1 + 4) / 6
    assert centered_p_value(d, 0.1) == pytest.approx(5 / 6)
    assert centered_p_value(np.full(9, 0.5), 0.5) == pytest.approx(
        1 / 10
    )  # finite-replicate correction: p > 0
    assert centered_p_value(np.array([0.0, 0.2, -0.2]), 0.0) == 1.0


def test_paired_bootstrap_reports_both_p_values_and_accounting() -> None:
    steps, labels, rng = _base()
    a = _ps(np.clip(labels * 0.5 + rng.random(labels.size) * 0.5, 0, 1), labels, steps, "a")
    b = _ps(rng.random(labels.size), labels, steps, "b")
    r = paired_bootstrap(PairedBundle({42: a}, {42: b}, expected_n_steps=6), n_resamples=99, seed=1)
    assert r.status == "OK" and r.n_steps == 6 and r.attempts >= 99 and r.invalid_replicates == r.redraws
    assert 0 < r.p_value_centered <= 1 and r.p_value_centered >= 1 / 100
    assert r.estimate > 0 and r.p_value_centered < 0.05 and r.p_value_sap < 0.05
    same = paired_bootstrap(PairedBundle({42: a}, {42: a}), n_resamples=20, seed=0)
    assert same.p_value_centered == 1.0 and same.p_value_sap == 1.0


# ---------------------------------------------------------------- O-STAT-2
def test_draw_valid_steps_accounting_and_bound() -> None:
    pos = np.array([1, 0, 0, 0, 0])
    neg = np.array([5, 5, 5, 5, 5])
    rep = draw_valid_steps(5, 100, np.random.default_rng(0), pos=pos, neg=neg)
    assert rep.status == "OK" and rep.valid == 100 and rep.invalid > 0
    assert rep.attempts == rep.valid + rep.invalid and rep.rejection_rate == rep.invalid / rep.attempts
    assert all(0 in d for d in rep.draws)  # every valid draw contains the only positive step
    no_licit = draw_valid_steps(
        3, 10, np.random.default_rng(0), pos=np.array([1, 1, 1]), neg=np.array([0, 0, 1])
    )
    assert all(2 in d for d in no_licit.draws)  # a draw without licit nodes is invalid too
    low = draw_valid_steps(
        15,
        50,
        np.random.default_rng(0),
        pos=np.eye(15, dtype=np.int64)[0],
        neg=np.ones(15, np.int64),
        max_attempts_factor=1,
    )
    assert low.status == "INSUFFICIENT_VALID_REPLICATES" and low.attempts == 50 and low.valid < 50
    blocks = draw_valid_steps(
        6, 5, np.random.default_rng(1), pos=np.ones(6, np.int64), neg=np.ones(6, np.int64), block_length=3
    )
    assert blocks.draws.shape == (5, 6)
    with pytest.raises(ValueError, match="block length"):
        draw_valid_steps(
            3, 1, np.random.default_rng(0), pos=np.ones(3, np.int64), neg=np.ones(3, np.int64), block_length=5
        )


def test_insufficient_valid_replicates_policy() -> None:
    steps = np.repeat(np.arange(35, 50), 10).astype(np.int64)
    labels = np.zeros(steps.size, np.int8)
    labels[0] = 1  # only step 35 has an illicit node
    a = _ps(np.linspace(0, 1, steps.size), labels, steps, "a")
    b = _ps(np.linspace(1, 0, steps.size), labels, steps, "b")
    r = paired_bootstrap(PairedBundle({42: a}, {42: b}), n_resamples=200, seed=0, max_attempts_factor=1)
    assert r.status == "INSUFFICIENT_VALID_REPLICATES"
    assert math.isnan(r.p_value_sap) and math.isnan(r.p_value_centered) and math.isnan(r.ci_low)
    assert r.rejection_rate > 0.2 and not math.isnan(r.estimate)  # P(miss step 35) = (14/15)^15 = 0.355


# ---------------------------------------------------------------- O-STAT-3
def test_holm_family_with_non_estimable() -> None:
    p = {k: 0.001 * (i + 1) for i, k in enumerate(PRIMARY_FAMILY)}
    p["PF7"] = None
    res = holm_family(p)
    assert res.raw["PF7"] == NOT_ESTIMABLE and res.bookkeeping["PF7"] == 1.0
    assert res.family_size == 8 and res.non_estimable == ("PF7",) and res.rejected["PF7"] is False
    full = dict(res.bookkeeping)
    assert res.adjusted == holm_adjust(full)  # the family is not shrunk
    assert res.adjusted["PF1"] == pytest.approx(8 * 0.001)  # m = 8, not 7
    assert all(res.rejected[k] for k in PRIMARY_FAMILY if k != "PF7")
    nan_case = holm_family({**dict.fromkeys(PRIMARY_FAMILY, 0.5), "PF2": float("nan")})
    assert nan_case.non_estimable == ("PF2",)
    with pytest.raises(IntegrityError):
        holm_family({"PF1": 0.01})


# ---------------------------------------------------------------- O-STAT-4
def _robustness(
    labels: np.ndarray, steps: np.ndarray, clean: np.ndarray, drop: float, seeds: tuple[int, ...]
) -> RobustnessPredictions:
    """Perturbed scores = clean scores mixed with noise in proportion to level * drop (deterministic)."""
    noise = np.random.default_rng(99).random(labels.size)
    pert = {}
    for s in seeds:
        pert[s] = {
            lv: [_ps((1 - min(1.0, lv * drop)) * clean + min(1.0, lv * drop) * noise, labels, steps, seed=s)]
            * 3
            for lv in (0.1, 0.25, 0.5)
        }
    return RobustnessPredictions({s: _ps(clean, labels, steps, seed=s) for s in seeds}, pert)


def test_rda_bootstrap_known_point_estimate_and_direction() -> None:
    steps, labels, rng = _base(n_steps=8)
    clean = np.clip(labels * 0.6 + rng.random(labels.size) * 0.4, 0, 1)
    a = _robustness(labels, steps, clean, 0.2, (1, 2))  # degrades little
    b = _robustness(labels, steps, clean, 2.0, (1, 2))  # degrades a lot
    status = {0.1: "ACHIEVED", 0.25: "ACHIEVED", 0.5: "PARTIAL"}
    r = paired_rda_bootstrap(a, b, condition_status=status, n_resamples=60, seed=0, expected_n_steps=8)
    assert r.status == "OK" and r.n_steps == 8 and r.replicates == 60

    from elliptic_gnn.evaluation.metrics import average_precision

    def rda(m: RobustnessPredictions, s: int) -> float:
        ap = {0.0: average_precision(m.clean[s].labels, m.clean[s].scores)}
        for lv in (0.1, 0.25, 0.5):
            ap[lv] = float(np.mean([average_precision(p.labels, p.scores) for p in m.perturbed[s][lv]]))
        return rda_nominal(ap)

    expected = -(np.mean([rda(a, s) for s in (1, 2)]) - np.mean([rda(b, s) for s in (1, 2)]))
    assert (
        r.statistic == pytest.approx(expected) and r.statistic > 0
    )  # A degrades less -> positive PF7 statistic
    assert r.delta_clean_ap == pytest.approx(0.0) and r.delta_mean_perturbed_ap is not None
    assert r.delta_mean_perturbed_ap > 0 and r.ci_low is not None and r.ci_low <= r.statistic <= r.ci_high  # type: ignore[operator]
    assert r.p_value_centered is not None and r.p_value_sap is not None
    blk = paired_rda_bootstrap(a, b, condition_status=status, n_resamples=20, seed=0, block_length=2)
    assert blk.status == "OK"


def test_rda_bootstrap_not_estimable_and_validation() -> None:
    steps, labels, rng = _base(n_steps=4)
    clean = rng.random(labels.size)
    a = _robustness(labels, steps, clean, 0.5, (1,))
    b = _robustness(labels, steps, clean, 1.0, (1,))
    r = paired_rda_bootstrap(a, b, condition_status={0.25: "FAILED_REWIRING"}, n_resamples=10)
    assert r.status == "NOT_ESTIMABLE_NOMINAL" and r.statistic is None and r.p_value_centered is None
    with pytest.raises(IntegrityError, match="evaluation steps"):
        paired_rda_bootstrap(a, b, condition_status={}, n_resamples=10, expected_n_steps=15)
    with pytest.raises(IntegrityError, match="same seeds"):
        paired_rda_bootstrap(
            a, _robustness(labels, steps, clean, 1.0, (2,)), condition_status={}, n_resamples=5
        )
    short = RobustnessPredictions(a.clean, {1: {0.1: a.perturbed[1][0.1], 0.25: a.perturbed[1][0.25]}})
    with pytest.raises(IntegrityError, match="levels"):
        paired_rda_bootstrap(short, b, condition_status={}, n_resamples=5)
    two = RobustnessPredictions(a.clean, {1: {lv: v[:2] for lv, v in a.perturbed[1].items()}})
    with pytest.raises(IntegrityError, match="realisations"):
        paired_rda_bootstrap(two, b, condition_status={}, n_resamples=5)
    other = replace(a.clean[1], node_ids=a.clean[1].node_ids + 1)
    with pytest.raises(IntegrityError, match="population"):
        paired_rda_bootstrap(
            RobustnessPredictions({1: other}, a.perturbed), b, condition_status={}, n_resamples=5
        )
    sparse = labels.copy()
    sparse[sparse == 1] = 0
    sparse[0] = 1
    sa = _robustness(sparse, steps, clean, 0.5, (1,))
    sb = _robustness(sparse, steps, clean, 1.0, (1,))
    ins = paired_rda_bootstrap(sa, sb, condition_status={}, n_resamples=50, max_attempts_factor=1)
    assert ins.status == "INSUFFICIENT_VALID_REPLICATES" and ins.ci_low is None and ins.statistic is not None


# ---------------------------------------------------------------- O-STAT-5
def test_test_step_count_is_explicit() -> None:
    assert tuple(range(35, 50)) == FINAL_TEST_STEPS and len(FINAL_TEST_STEPS) == 15
    steps, labels, rng = _base(n_steps=6)
    a = _ps(rng.random(labels.size), labels, steps)
    with pytest.raises(IntegrityError, match="expected 15 evaluation steps"):
        PairedBundle({42: a}, {42: a}, expected_n_steps=15)


def test_calibration_small_run() -> None:
    a, b = synthetic_pair(np.random.default_rng(0), n_steps=15, nodes=30, effect=0.0)
    assert a.key_set() == b.key_set() and len(np.unique(a.steps)) == 15
    null = simulate_calibration(trials=6, n_resamples=49, effect=0.0, seed=3, nodes=30)
    alt = simulate_calibration(trials=6, n_resamples=49, effect=2.0, seed=3, nodes=30)
    assert null.trials == alt.trials == 6 and 0 <= null.reject_centered <= 1
    assert alt.mean_p_centered < null.mean_p_centered and alt.reject_centered >= 0.5
    assert set(null.as_dict()) >= {"reject_sap", "reject_centered", "monte_carlo_se"}
