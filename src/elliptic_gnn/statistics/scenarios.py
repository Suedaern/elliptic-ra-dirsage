"""Synthetic scenarios of the Phase 6A calibration campaign (STATISTICAL_CALIBRATION_REPORT §4).

Score of node i in step t, model m, seed k:
    (s_t + delta_m + c_m d_t + boost_m) y_i + sigma_sh e_i + sigma_id e_im + sigma_seed e_imk + o_{m,t}
with s_t = 1 + AR(1)(phi_s, SD 0.4), d_t = AR(1)(phi_d, SD tau), c_A = +1/2, c_B = -1/2, o_{m,t} per-step
offsets (scenario S11 only). Under the null (delta_A = delta_B, boost_A = boost_B) the two models have equal
expected pooled AP by symmetry; S11 equalises it by tuning boost_A numerically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from elliptic_gnn.statistics.fast_ap import single_ap
from elliptic_gnn.statistics.randomization import PairedArrays

__all__ = ["SCENARIOS", "ScenarioSpec", "generate", "generate_rda", "true_delta", "tune_s11"]

FArr = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    n_steps: int = 15
    nodes: int = 60
    lognormal_sizes: bool = False
    prev_low: float = 0.03
    prev_high: float = 0.20
    prev_trend: bool = False
    tau: float = 0.6
    phi_d: float = 0.0
    phi_s: float = 0.3
    sigma_sh: float = 0.5
    sigma_id: float = 0.5
    sigma_seed: float = 0.15
    seeds: int = 3
    offsets_sd_a: float = 0.0
    boost_a: float = 0.0
    null_type: str = "equal expected AP (symmetry)"


SCENARIOS: dict[str, ScenarioSpec] = {
    "S1": ScenarioSpec(
        "S1", "independent steps, sharp null", tau=0.0, phi_s=0.0, null_type="sharp (exchangeable)"
    ),
    "S2": ScenarioSpec("S2", "non-exchangeable, independent per-step advantages", phi_d=0.0),
    "S3": ScenarioSpec("S3", "weak temporal dependence", phi_d=0.3),
    "S4": ScenarioSpec("S4", "moderate temporal dependence", phi_d=0.6, phi_s=0.6),
    "S5": ScenarioSpec("S5", "strong temporal dependence", phi_d=0.9, phi_s=0.9),
    "S6": ScenarioSpec("S6", "nonstationary prevalence 0.20 -> 0.02", phi_d=0.3, prev_trend=True),
    "S7": ScenarioSpec("S7", "unequal snapshot sizes (log-normal)", phi_d=0.3, lognormal_sizes=True),
    "S8": ScenarioSpec("S8", "rare positives", phi_d=0.3, prev_low=0.005, prev_high=0.03, nodes=150),
    "S9": ScenarioSpec("S9", "strongly correlated predictions", phi_d=0.3, sigma_sh=1.0, sigma_id=0.25),
    "S10": ScenarioSpec("S10", "five noisier seeds", phi_d=0.3, seeds=5, sigma_seed=0.3),
    "S11": ScenarioSpec(
        "S11",
        "different score laws with equal expected AP (A: per-step offsets + tuned signal)",
        tau=0.0,
        offsets_sd_a=0.6,
        null_type="equal expected AP (tuned), non-exchangeable",
    ),
}


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> FArr:
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    innov = sd * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, innov)
    return x


def _structure(
    rng: np.random.Generator, spec: ScenarioSpec
) -> tuple[FArr, FArr, npt.NDArray[np.int64], FArr]:
    t = spec.n_steps
    prev = np.linspace(0.20, 0.02, t) if spec.prev_trend else rng.uniform(spec.prev_low, spec.prev_high, t)
    if spec.lognormal_sizes:
        sizes = np.clip(np.round(spec.nodes * np.exp(rng.normal(0, 0.6, t))), 15, 300).astype(np.int64)
    else:
        sizes = np.full(t, spec.nodes, dtype=np.int64)
    s = 1.0 + _ar1(rng, t, spec.phi_s, 0.4)
    d = _ar1(rng, t, spec.phi_d, spec.tau) if spec.tau > 0 else np.zeros(t)
    return prev, s, sizes, d


def generate(rng: np.random.Generator, spec: ScenarioSpec, effect: float = 0.0) -> PairedArrays:
    prev, s, sizes, d = _structure(rng, spec)
    step = np.repeat(np.arange(spec.n_steps), sizes)
    y = (rng.random(step.size) < prev[step]).astype(np.int8)
    if y.sum() == 0:
        y[0] = 1
    if y.sum() == y.size:
        y[0] = 0
    shared = rng.normal(size=step.size)
    offsets = (
        rng.normal(0, spec.offsets_sd_a, spec.n_steps) if spec.offsets_sd_a > 0 else np.zeros(spec.n_steps)
    )
    sig_a = s[step] + effect + 0.5 * d[step] + spec.boost_a
    sig_b = s[step] - 0.5 * d[step]
    base_a = sig_a * y + spec.sigma_sh * shared + spec.sigma_id * rng.normal(size=step.size) + offsets[step]
    base_b = sig_b * y + spec.sigma_sh * shared + spec.sigma_id * rng.normal(size=step.size)
    a = {k: base_a + spec.sigma_seed * rng.normal(size=step.size) for k in range(spec.seeds)}
    b = {k: base_b + spec.sigma_seed * rng.normal(size=step.size) for k in range(spec.seeds)}
    return PairedArrays(y, step.astype(np.int64), tuple(range(35, 35 + spec.n_steps)), a, b)


def true_delta(
    spec: ScenarioSpec, effect: float, draws: int = 20_000, seed: int = 123
) -> tuple[float, float]:
    """Monte-Carlo estimate (and its SE) of E[Delta] for the scenario."""
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        g = generate(rng, replace(spec, seeds=1), effect)
        vals[i] = single_ap(g.a[0], g.labels) - single_ap(g.b[0], g.labels)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(draws))


def tune_s11(draws: int = 3000, iters: int = 14, seed: int = 99, check_draws: int = 20_000) -> dict[str, Any]:
    """Bisection on boost_A so that E[AP_A] = E[AP_B] (common random numbers across iterations)."""
    spec = SCENARIOS["S11"]
    lo, hi = 0.0, 2.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        m, _ = true_delta(replace(spec, boost_a=mid), 0.0, draws, seed)
        lo, hi = (mid, hi) if m < 0 else (lo, mid)
    boost = (lo + hi) / 2
    check, se = true_delta(replace(spec, boost_a=boost), 0.0, check_draws, seed + 1)
    return {"boost_a": boost, "residual_mean_delta": check, "residual_se": se}


def generate_rda(
    rng: np.random.Generator, spec: ScenarioSpec, kappa_a: float = 1.0, kappa_b: float = 1.0
) -> tuple[
    npt.NDArray[np.int8],
    npt.NDArray[np.int64],
    dict[int, dict[float, list[FArr]]],
    dict[int, dict[float, list[FArr]]],
]:
    """PF7 scenario R1: clean + 3 levels x 3 realisations; the signal is scaled by (1 - kappa_m rho g_t),
    g_t a per-step degradation heterogeneity (AR(1), phi 0.3, mean 1); realisations add independent noise."""
    prev, s, sizes, _ = _structure(rng, spec)
    step = np.repeat(np.arange(spec.n_steps), sizes)
    y = (rng.random(step.size) < prev[step]).astype(np.int8)
    y[0], y[1] = 1, 0
    g = np.clip(1.0 + _ar1(rng, spec.n_steps, 0.3, 0.3), 0.2, 2.0)
    shared = rng.normal(size=step.size)
    ida, idb = rng.normal(size=step.size), rng.normal(size=step.size)
    out_a: dict[int, dict[float, list[FArr]]] = {}
    out_b: dict[int, dict[float, list[FArr]]] = {}
    for k in range(spec.seeds):
        sa, sb = spec.sigma_seed * rng.normal(size=step.size), spec.sigma_seed * rng.normal(size=step.size)
        out_a[k], out_b[k] = {}, {}
        for lv in (0.0, 0.10, 0.25, 0.50):
            reals = 1 if lv == 0.0 else 3
            la, lb = [], []
            for _ in range(reals):
                noise = 0.0 if lv == 0.0 else 0.3 * rng.normal(size=step.size)
                fa = np.clip(1 - kappa_a * lv * g[step], 0, None)
                fb = np.clip(1 - kappa_b * lv * g[step], 0, None)
                la.append(s[step] * fa * y + spec.sigma_sh * shared + spec.sigma_id * ida + sa + noise)
                lb.append(s[step] * fb * y + spec.sigma_sh * shared + spec.sigma_id * idb + sb + noise)
            out_a[k][lv], out_b[k][lv] = la, lb
    return y, step.astype(np.int64), out_a, out_b
