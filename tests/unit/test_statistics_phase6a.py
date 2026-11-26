"""Phase 6A statistical methods: fast AP, randomization (Methods A/B), block bootstrap (C), PF7 variants,
scenarios and the calibration campaign. Synthetic data only."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import PairedBundle, paired_bootstrap
from elliptic_gnn.statistics.campaign import aggregate, run_rda_scenario, run_scenario, wilson
from elliptic_gnn.statistics.fast_ap import PresortedScores, batch_ap, single_ap, weighted_ap_presorted
from elliptic_gnn.statistics.randomization import (
    PairedArrays,
    block_units,
    fast_block_bootstrap,
    fast_rda_bootstrap,
    min_attainable_p,
    paired_arrays,
    randomization_test,
    randomization_test_rda,
    swap_patterns,
)
from elliptic_gnn.statistics.robustness import rda_nominal
from elliptic_gnn.statistics.scenarios import SCENARIOS, generate, generate_rda, true_delta, tune_s11


def test_fast_ap_matches_sklearn_with_ties_and_weights() -> None:
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(4, 120))
        y = (rng.random(n) < 0.3).astype(int)
        y[0], y[1] = 1, 0
        s = np.round(rng.random((2, n)), int(rng.integers(1, 3)))
        assert np.allclose(batch_ap(s, y), [average_precision_score(y, r) for r in s], atol=1e-12)
        w = rng.integers(0, 3, (2, n)).astype(float)
        w[:, :2] = 1
        got = weighted_ap_presorted(s[0], y, w)
        assert np.allclose(got, [average_precision_score(y, s[0], sample_weight=r) for r in w], atol=1e-12)
    assert single_ap(np.array([0.9, 0.1]), np.array([1, 0])) == 1.0
    with pytest.raises(IntegrityError):
        batch_ap(np.ones((1, 3)), np.array([1, 1, 1]))
    with pytest.raises(IntegrityError):
        batch_ap(np.ones((1, 3)), np.array([1, 2, 0]))
    with pytest.raises(IntegrityError, match="lacks one of the classes"):
        PresortedScores(np.array([0.2, 0.8]), np.array([1, 0])).ap(np.array([[1.0, 0.0]]))


def _paired(seed: int = 0, effect: float = 0.3, steps: int = 6, seeds: int = 2) -> PairedArrays:
    spec = replace(SCENARIOS["S3"], n_steps=steps, seeds=seeds, nodes=30)
    return generate(np.random.default_rng(seed), spec, effect)


def test_patterns_units_and_resolution() -> None:
    assert block_units(15, 2).max() == 7 and block_units(15, 3).max() == 4 and block_units(15, 5).max() == 2
    assert list(block_units(5, None)) == [0, 1, 2, 3, 4] and list(block_units(5, 1)) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="block length"):
        block_units(3, 4)
    assert min_attainable_p(15) == 2 / 2**15 and min_attainable_p(3) == 0.25
    ex = swap_patterns(4, exhaustive=True)
    assert ex.shape == (8, 4) and not ex[:, 0].any() and not ex[0].any()
    mc = swap_patterns(4, exhaustive=False, n_random=10, rng=np.random.default_rng(0))
    assert mc.shape == (11, 4) and not mc[0].any()
    with pytest.raises(ValueError, match="generator"):
        swap_patterns(3, exhaustive=False)


def test_randomization_matches_brute_force_enumeration() -> None:
    d = _paired(steps=5)
    res = randomization_test(d, exhaustive=True)
    vals = []
    for pat in itertools.product([False, True], repeat=5):
        swap = np.array(pat)[d.step]
        delta = np.mean([
            average_precision_score(d.labels, np.where(swap, d.b[s], d.a[s]))
            - average_precision_score(d.labels, np.where(swap, d.a[s], d.b[s]))
            for s in d.seeds
        ])  # fmt: skip
        vals.append(delta)
    vals_arr = np.array(vals)
    assert res.observed == pytest.approx(vals_arr[0])
    assert res.p_value == pytest.approx(np.mean(np.abs(vals_arr) >= abs(vals_arr[0]) - 1e-12))
    assert res.n_patterns == 32 and res.min_attainable_p == 2 / 32
    mc = randomization_test(d, exhaustive=False, n_random=99, seed=1)
    assert 1 / 100 <= mc.p_value <= 1 and mc.observed == pytest.approx(res.observed)
    blk = randomization_test(d, block_length=2, exhaustive=True)
    assert blk.n_units == 3 and blk.n_patterns == 8


def test_randomization_identical_models_and_not_estimable() -> None:
    d = _paired()
    same = replace(d, b=d.a)
    r = randomization_test(same)
    assert r.observed == 0.0 and r.p_value == 1.0
    one = replace(d, labels=np.zeros_like(d.labels))
    assert randomization_test(one).status == "NOT_ESTIMABLE"


def test_paired_arrays_alignment() -> None:
    rng = np.random.default_rng(3)
    steps = np.repeat(np.arange(35, 38), 5).astype(np.int64)
    ids = np.arange(15, dtype=np.int64)
    y = np.tile(np.array([1, 0, 0, -1, 1], dtype=np.int8), 3)

    def ps(scores: np.ndarray, order: np.ndarray) -> PredictionSet:
        return PredictionSet(
            "m", 1, "F3", "TX", "probability", steps[order], ids[order], y[order], scores[order]
        )

    perm = rng.permutation(15)
    sa, sb = rng.random(15), rng.random(15)
    d = paired_arrays({1: ps(sa, perm)}, {1: ps(sb, np.arange(15))})
    assert d.n_steps == 3 and d.labels.size == 12 and d.seeds == [1]
    assert np.allclose(np.sort(d.a[1]), np.sort(sa[y >= 0]))
    with pytest.raises(IntegrityError, match="same, non-empty"):
        paired_arrays({1: ps(sa, perm)}, {2: ps(sb, perm)})
    other = replace(ps(sb, perm), node_ids=ids[perm] + 100)
    with pytest.raises(IntegrityError, match="same evaluation population"):
        paired_arrays({1: ps(sa, perm)}, {1: other})
    y2 = y.copy()
    y2[0] = 0
    bad = PredictionSet("m", 1, "F3", "TX", "probability", steps, ids, y2, sb)
    with pytest.raises(IntegrityError, match="labels differ"):
        paired_arrays({1: ps(sa, np.arange(15))}, {1: bad})


def test_fast_bootstrap_equals_production_bootstrap() -> None:
    d = _paired(steps=8)
    sets = {}
    for name, scores in (("a", d.a), ("b", d.b)):
        sets[name] = {
            s: PredictionSet(
                name, s, "F3", "TX", "logit", 35 + d.step, np.arange(d.labels.size, dtype=np.int64), d.labels,
                scores[s],
            )
            for s in d.seeds
        }  # fmt: skip
    for bl, variant in ((1, "iid"), (3, "block")):
        fb = fast_block_bootstrap(d, block_length=bl, n_resamples=120, seed=4)
        pb = paired_bootstrap(
            PairedBundle(sets["a"], sets["b"]), n_resamples=120, seed=4, variant=variant, block_length=bl
        )  # type: ignore[arg-type]
        assert fb.estimate == pytest.approx(pb.estimate, abs=1e-12)
        assert (fb.ci_low, fb.ci_high) == pytest.approx((pb.ci_low, pb.ci_high), abs=1e-12)
        assert fb.p_value_sap == pytest.approx(pb.p_value_sap)
        assert fb.status == "OK" and len(fb.seed_effects) == 2
    sparse = replace(d, labels=np.where(d.step == 0, d.labels, 0).astype(np.int8))
    ins = fast_block_bootstrap(sparse, n_resamples=50, max_attempts_factor=1)
    assert ins.status == "INSUFFICIENT_VALID_REPLICATES" and np.isnan(ins.ci_low)


def test_pf7_randomization_and_bootstrap() -> None:
    spec = replace(SCENARIOS["S3"], n_steps=5, nodes=30, seeds=2)
    y, st, a, b = generate_rda(np.random.default_rng(2), spec, 0.5, 1.0)

    def direct(model: dict, s: int) -> float:  # type: ignore[type-arg]
        ap = {lv: float(np.mean([average_precision_score(y, v) for v in model[s][lv]])) for lv in model[s]}
        return rda_nominal(ap)

    expected = -np.mean([direct(a, s) - direct(b, s) for s in a])
    r = randomization_test_rda(y, st, a, b, condition_status={0.5: "PARTIAL"})
    assert r.observed == pytest.approx(expected) and r.n_patterns == 32 and 0 < r.p_value <= 1
    fb = fast_rda_bootstrap(y, st, a, b, n_resamples=60, seed=1)
    assert fb.estimate == pytest.approx(expected) and fb.ci_low <= fb.ci_high
    assert (
        randomization_test_rda(y, st, a, b, condition_status={0.25: "FAILED_REWIRING"}).status
        == "NOT_ESTIMABLE"
    )
    mc = randomization_test_rda(
        y, st, a, b, condition_status={}, exhaustive=False, n_random=19, block_length=2
    )
    assert mc.observed == pytest.approx(expected)
    bad = {s: {**a[s], 0.1: a[s][0.1][:2]} for s in a}
    with pytest.raises(IntegrityError, match="same realisations"):
        randomization_test_rda(y, st, bad, b, condition_status={})


def test_scenarios_and_campaign_small() -> None:
    for name, spec in SCENARIOS.items():
        g = generate(np.random.default_rng(1), replace(spec, nodes=20) if not spec.lognormal_sizes else spec)
        assert len(g.a) == spec.seeds and g.labels.size == g.step.size and g.n_steps == 15, name
    m, se = true_delta(SCENARIOS["S1"], 0.0, draws=200)
    assert abs(m) < 5 * se + 1e-3
    tuned = tune_s11(draws=200, iters=4, check_draws=200)
    assert 0.0 <= tuned["boost_a"] <= 2.0
    res = run_scenario("S2", null_reps=3, alt_reps=2, n_random=19, n_boot=29)
    assert res["null"]["repetitions"] == 3 and "A_step_randomization" in res["null"]["tests"]
    assert res["alternative"]["true_delta"] > 0 and "C_block3_bootstrap" in res["alternative"]["intervals"]
    s11 = run_scenario("S11", null_reps=2, alt_reps=0, n_random=19, n_boot=29, boost_a=tuned["boost_a"])
    assert "alternative" not in s11
    rda = run_rda_scenario(null_reps=1, alt_reps=1, n_random=9, n_boot=19)
    assert rda["alternative"]["true_delta"] != 0.0
    lo, hi = wilson(5, 100)
    assert lo < 0.05 < hi and np.isnan(wilson(0, 0)[0])
    agg = aggregate(
        [{"p": {"x": float("nan")}, "ci": {"c": (float("nan"), float("nan"))}, "invalid": {"c": 0}}], 0.0, 1.0
    )
    assert agg["tests"]["x"]["not_estimable"] == 1 and agg["intervals"]["c"]["insufficient"] == 1
