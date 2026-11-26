"""Phase 4 statistical utilities: seed summaries, paired effects, Holm, paired temporal bootstrap, RDA."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics import bootstrap as bs
from elliptic_gnn.statistics.bootstrap import PairedBundle, draw_steps, paired_bootstrap
from elliptic_gnn.statistics.effects import PRIMARY_FAMILY, holm_adjust, paired_effect, seed_summary
from elliptic_gnn.statistics.robustness import (
    aggregate_realisations,
    compare_rda,
    rda_nominal,
    rda_realised,
    robustness_summary,
    seed_mean_summary,
)

N_STEPS, PER_STEP = 6, 30


def preds(seed: int, shift: float, labels: np.ndarray | None = None) -> PredictionSet:
    steps = np.repeat(np.arange(1, N_STEPS + 1), PER_STEP).astype(np.int64)
    y = (
        labels
        if labels is not None
        else np.random.default_rng(99).choice(np.array([0, 1, -1], np.int8), steps.size, p=[0.6, 0.3, 0.1])
    )
    y[::PER_STEP] = 1
    r = np.random.default_rng(seed)
    s = np.clip((y == 1) * shift + r.random(steps.size) * 0.5, 0, 1)
    return PredictionSet(
        "m", seed, "F", "TX", "probability", steps, np.arange(steps.size, dtype=np.int64), y, s
    )


def test_seed_summary_and_paired_effect() -> None:
    s = seed_summary({1: 0.5, 2: 0.7, 3: float("nan")})
    assert (s.n, s.mean, s.minimum, s.maximum) == (2, pytest.approx(0.6), 0.5, 0.7)
    assert math.isnan(seed_summary({1: 0.4}).sd)
    with pytest.raises(IntegrityError):
        seed_summary({1: float("nan")})
    e = paired_effect({1: 0.5, 2: 0.6, 3: 0.4}, {1: 0.4, 2: 0.4, 3: 0.5})
    assert e.per_seed == {1: pytest.approx(0.1), 2: pytest.approx(0.2), 3: pytest.approx(-0.1)}
    assert e.sign_agreement == pytest.approx(2 / 3) and e.median == pytest.approx(0.1)
    assert math.isnan(paired_effect({1: 0.5}, {1: 0.4}).sd)
    with pytest.raises(IntegrityError, match="identical seed lists"):
        paired_effect({1: 0.5}, {2: 0.4})


def test_holm() -> None:
    raw = {f"PF{i}": p for i, p in enumerate([0.01, 0.04, 0.03, 0.005, 0.5, 0.2, 0.02, 0.001], start=1)}
    adj = holm_adjust(raw)
    assert adj["PF8"] == pytest.approx(0.008) and adj["PF5"] == pytest.approx(0.5)
    ordered = [adj[k] for k, _ in sorted(raw.items(), key=lambda kv: kv[1])]
    assert ordered == sorted(ordered) and all(adj[k] >= raw[k] for k in raw)
    assert raw["PF1"] == 0.01  # raw values untouched
    assert holm_adjust({"a": 0.6, "b": 0.6}, family=None) == {"a": 1.0, "b": 1.0}
    with pytest.raises(IntegrityError, match="pre-registered family"):
        holm_adjust({"PF1": 0.1})
    with pytest.raises(IntegrityError, match="invalid p-value"):
        holm_adjust({k: (1.5 if k == "PF1" else 0.1) for k in PRIMARY_FAMILY})


def test_bootstrap_identical_models_and_reproducibility() -> None:
    same = PairedBundle({1: preds(1, 0.3), 2: preds(2, 0.3)}, {1: preds(1, 0.3), 2: preds(2, 0.3)})
    r = paired_bootstrap(same, n_resamples=50, seed=0)
    assert (r.estimate, r.ci_low, r.ci_high, r.p_value_sap) == (0.0, 0.0, 0.0, 1.0)
    better = PairedBundle({1: preds(1, 0.5), 2: preds(2, 0.5)}, {1: preds(11, 0.0), 2: preds(12, 0.0)})
    a = paired_bootstrap(better, n_resamples=100, seed=4)
    b = paired_bootstrap(better, n_resamples=100, seed=4)
    assert a == b and a.ci_low > 0 and a.p_value_sap < 0.05 and a.replicates == 100
    assert paired_bootstrap(better, n_resamples=100, seed=5) != a
    assert a.estimate == pytest.approx(np.mean(list(a.per_seed_estimates.values())))
    for variant in ("block", "hierarchical"):
        v = paired_bootstrap(better, n_resamples=50, seed=1, variant=variant, block_length=2)  # type: ignore[arg-type]
        assert v.variant == variant and v.ci_low <= v.estimate <= v.ci_high


def test_bundle_requires_common_population_and_seeds() -> None:
    with pytest.raises(IntegrityError, match="same, non-empty seed list"):
        PairedBundle({1: preds(1, 0.3)}, {2: preds(2, 0.3)})
    with pytest.raises(IntegrityError, match="same, non-empty seed list"):
        PairedBundle({}, {})
    other = preds(1, 0.3)
    smaller = PredictionSet(
        "m",
        1,
        "F",
        "TX",
        "probability",
        other.steps[:-1],
        other.node_ids[:-1],
        other.labels[:-1],
        other.scores[:-1],
    )
    with pytest.raises(IntegrityError, match="same evaluation population"):
        PairedBundle({1: preds(1, 0.3)}, {1: smaller})


def test_draws_redraw_single_class_and_are_shared() -> None:
    valid = np.array([1, 0, 0, 0, 0], dtype=np.int64)  # only step 0 contains illicit nodes
    neg = np.ones(5, dtype=np.int64)
    draws, redraws = draw_steps(5, 200, np.random.default_rng(0), valid=valid, neg=neg)
    assert redraws > 0 and all(0 in d for d in draws)
    d2, r2 = draw_steps(5, 200, np.random.default_rng(0), valid=valid, neg=neg)
    assert np.array_equal(draws, d2) and r2 == redraws  # deterministic for a fixed seed
    with pytest.raises(IntegrityError, match="both classes"):
        draw_steps(3, 1, np.random.default_rng(0), valid=np.zeros(3, np.int64), max_redraws=5)
    blocks, _ = draw_steps(6, 20, np.random.default_rng(1), block_length=3)
    assert all(np.all(np.diff(b[:3]) == 1) for b in blocks)  # first block is contiguous
    with pytest.raises(ValueError, match="block length"):
        draw_steps(3, 1, np.random.default_rng(0), block_length=4)


def test_repeated_steps_count_with_multiplicity() -> None:
    p = preds(1, 0.2)
    rows = bs._split_by_step(p)
    steps = sorted(rows.labels)
    got = bs._ap(rows, steps, np.array([0, 0, 2]))
    y = np.concatenate([rows.labels[1], rows.labels[1], rows.labels[3]])
    s = np.concatenate([rows.scores[1], rows.scores[1], rows.scores[3]])
    assert got == pytest.approx(average_precision_score(y, s))
    assert all((rows.labels[t] >= 0).all() for t in steps)  # unknown rows dropped before resampling


def test_rda_metrics() -> None:
    ap = {0.0: 0.8, 0.10: 0.7, 0.25: 0.6, 0.50: 0.5}
    assert rda_nominal(ap) == pytest.approx(0.18)
    # trapezoid over the nominal grid with range normalisation reproduces the nominal weights
    assert rda_realised(list(ap.items())) == pytest.approx(rda_nominal(ap))
    assert rda_nominal({0.0: 0.5, 0.10: 0.5, 0.25: 0.5, 0.50: 0.5}) == pytest.approx(0.0)
    assert rda_nominal({0.0: 0.5, 0.10: 0.6, 0.25: 0.6, 0.50: 0.6}) < 0
    with pytest.raises(IntegrityError, match="nominal levels"):
        rda_nominal({0.0: 0.8, 0.5: 0.5})
    with pytest.raises(IntegrityError, match="finite"):
        rda_nominal({**ap, 0.25: float("nan")})
    with pytest.raises(IntegrityError, match="clean point"):
        rda_realised([(0.1, 0.7), (0.2, 0.6)])
    with pytest.raises(IntegrityError, match="clean point"):
        rda_realised([(0.0, 0.7)])
    s = robustness_summary(ap)
    assert (s.rda_status, s.worst_perturbed_ap, s.mean_perturbed_ap) == ("NOMINAL", 0.5, pytest.approx(0.6))
    assert s.absolute_degradation[0.5] == pytest.approx(0.3)
    failed = robustness_summary(ap, condition_status={0.5: "FAILED_REWIRING", 0.1: "ACHIEVED"})
    assert failed.rda is None and failed.rda_status == "NOT_ESTIMABLE_NOMINAL"
    assert aggregate_realisations({0.1: [0.6, 0.7, 0.8]}) == {0.1: pytest.approx(0.7)}
    with pytest.raises(IntegrityError, match="no realisations"):
        aggregate_realisations({0.1: []})
    per_seed = {1: ap, 2: {0.0: 0.9, 0.10: 0.9, 0.25: 0.9, 0.50: 0.9}}
    sm = seed_mean_summary(per_seed)
    assert sm["rda"] == pytest.approx(0.09) and sm["clean_ap"] == pytest.approx(0.85)
    assert compare_rda((0.2, "nominal"), (0.1, "nominal")) == pytest.approx(0.1)
    with pytest.raises(IntegrityError, match="not directly comparable"):
        compare_rda((0.2, "nominal"), (0.1, "realised"))
