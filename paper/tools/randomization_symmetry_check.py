# ruff: noqa: E501, N812, C408  -- preserved evidence script (output in paper/tools/evidence/)
"""Synthetic check: complement-symmetry half enumeration == full 2^n enumeration (frozen code, synthetic data)."""

import itertools
import json

import numpy as np

import elliptic_gnn.statistics.randomization as R
from elliptic_gnn.statistics.robustness import NOMINAL_LEVELS


def full_patterns(n):
    return np.array(list(itertools.product([False, True], repeat=n)), dtype=bool)


out = []
for case, (n_steps, n_per, seeds, shift) in enumerate(
    [(8, 60, 5, 0.3), (10, 40, 5, 0.0), (12, 30, 3, 0.6), (9, 50, 5, -0.2)]
):
    rng = np.random.default_rng(100 + case)
    step = np.repeat(np.arange(n_steps), n_per)
    labels = (rng.random(step.size) < 0.15).astype(np.int8)
    labels[::n_per] = 1
    labels[1::n_per] = 0
    a = {s: rng.random(step.size) + shift * labels for s in range(seeds)}
    b = {s: np.round(rng.random(step.size) + 0.2 * labels, 2) for s in range(seeds)}  # rounding creates ties
    data = R.PairedArrays(labels, step.astype(np.int64), tuple(range(n_steps)), a, b)
    half = R.randomization_test(data, exhaustive=True)
    fp = full_patterns(n_steps)
    null_full = R._delta_for_patterns(labels, step, a, b, fp, 512)
    # complement of row i is row (2^n-1-i) in itertools.product order
    anti = float(np.max(np.abs(null_full + null_full[::-1])))
    obs = float(null_full[0])
    k_full = int(np.sum(np.abs(null_full) >= abs(obs) - 1e-12))
    p_full = k_full / null_full.size
    # PF7-type statistic
    ra = {
        s: {
            lv: (
                [rng.random(step.size) + 0.3 * labels]
                if lv == 0.0
                else [rng.random(step.size) + 0.2 * labels for _ in range(2)]
            )
            for lv in NOMINAL_LEVELS
        }
        for s in range(seeds)
    }
    rb = {
        s: {
            lv: (
                [rng.random(step.size) + 0.3 * labels]
                if lv == 0.0
                else [rng.random(step.size) + 0.25 * labels for _ in range(2)]
            )
            for lv in NOMINAL_LEVELS
        }
        for s in range(seeds)
    }
    st = dict.fromkeys(NOMINAL_LEVELS, "OK")
    h7 = R.randomization_test_rda(labels, step.astype(np.int64), ra, rb, condition_status=st, exhaustive=True)
    orig = R.swap_patterns
    R.swap_patterns = lambda n, **k: full_patterns(n)
    try:
        f7 = R.randomization_test_rda(
            labels, step.astype(np.int64), ra, rb, condition_status=st, exhaustive=True
        )
    finally:
        R.swap_patterns = orig
    out.append(
        dict(
            n_steps=n_steps,
            half_patterns=half.n_patterns // 2,
            full_patterns=int(null_full.size),
            observed_equal=half.observed == obs,
            p_half=half.p_value,
            p_full=p_full,
            k_full=k_full,
            max_abs_delta_plus_complement=anti,
            pf7_obs_equal=h7.observed == f7.observed,
            pf7_p_half=h7.p_value,
            pf7_p_full=f7.p_value * 1.0,
        )
    )
print(json.dumps(out, indent=1))
assert all(
    o["p_half"] == o["p_full"]
    and o["observed_equal"]
    and o["max_abs_delta_plus_complement"] == 0.0
    and o["pf7_obs_equal"]
    and o["pf7_p_half"] == o["pf7_p_full"]
    for o in out
)
print("ALL EQUAL")
