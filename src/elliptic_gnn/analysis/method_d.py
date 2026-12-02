"""Method D orchestration over the frozen statistics functions (SAP §15-§17; amendment v1.0.6, T8/T9).

Estimators are the frozen ones and are not redesigned:

* draws: :func:`statistics.bootstrap.draw_valid_steps` (non-circular moving blocks, starts uniform in [0, n -
  L], ceil(n / L) blocks truncated to n; L = 1 is the iid step draw), one generator ``default_rng(42)`` per
  block length, shared by every model, seed and contrast (common draws), at most 10 x B attempts;
* replicate AP: :class:`statistics.fast_ap.PresortedScores` with step weights (a step drawn k times has weight
  k), i.e. the computation of :func:`statistics.randomization.fast_block_bootstrap` / ``fast_rda_bootstrap``,
  evaluated in row chunks so that 10,000 x 16,670 weights never sit in memory at once (rows are independent,
  so chunking does not change any value; equality with the frozen functions is tested);
* contrast inside a replicate: per-seed pooled-AP difference, then the mean over the five seeds (PF7: per-seed
  RDA from realisation-averaged AP per level with the frozen weights, ``-(RDA_A - RDA_B)``, then the seed
  mean);
* interval: percentile ``numpy.quantile`` at 0.025 / 0.975, labelled "nominal 95 % bootstrap uncertainty
  interval";
* exploratory randomization: :func:`statistics.randomization.randomization_test` / ``randomization_test_rda``
  (exhaustive 2^15 step-level swap patterns, sharp null, two-sided |Delta|);
* Holm: :func:`statistics.effects.holm_family` over PF1-PF8 (non-estimable -> bookkeeping p = 1).

Seeds are never resampled; seed variability is reported separately (per-seed effects, SD, range, sign counts).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import kendalltau, wilcoxon  # type: ignore[import-untyped]

from elliptic_gnn.analysis.contrasts import Contrast
from elliptic_gnn.analysis.inputs import MODEL_SEEDS, AnalysisInputs, EntryKey
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.statistics.bootstrap import DrawReport, draw_valid_steps
from elliptic_gnn.statistics.effects import holm_family, paired_effect
from elliptic_gnn.statistics.fast_ap import PresortedScores, single_ap
from elliptic_gnn.statistics.randomization import (
    PairedArrays,
    _rda_from_aps,
    randomization_test,
    randomization_test_rda,
)
from elliptic_gnn.statistics.robustness import NOMINAL_LEVELS

__all__ = [
    "FROZEN_SETTINGS",
    "INTERVAL_LABEL",
    "MethodDSettings",
    "ReplicateBank",
    "common_draws",
    "dap_contrast",
    "descriptive_extras",
    "holm_bookkeeping",
    "kendall_tau_bootstrap",
    "paired_summary",
    "randomization",
    "rda_contrast",
    "replay_rejections",
    "settings_from_policy",
]

FArr = npt.NDArray[np.float64]
INTERVAL_LABEL = (
    "nominal 95 % bootstrap uncertainty interval (paired time-step bootstrap); Phase 6A synthetic coverage "
    "0.84-0.92 without strong dependence and lower with dependence; no validated 95 % coverage is claimed"
)
PRE_STEPS = tuple(range(35, 43))
POST_STEPS = tuple(range(43, 50))


@dataclass(frozen=True)
class MethodDSettings:
    resamples: int = 10_000
    seed: int = 42
    primary_block_length: int = 1
    sensitivity_block_lengths: tuple[int, ...] = (2, 3)
    confidence: float = 0.95
    max_attempts_factor: int = 10
    randomization: str = "exhaustive_step_level_swap"
    holm: str = "descriptive_bookkeeping_pf1_pf8"
    quantile_method: str = "numpy.quantile linear"

    @property
    def block_lengths(self) -> tuple[int, ...]:
        return (self.primary_block_length, *self.sensitivity_block_lengths)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FROZEN_SETTINGS = MethodDSettings()


def settings_from_policy(policies: dict[str, Any]) -> MethodDSettings:
    """Frozen settings read from ``protocol_policies_v1.0.0.yaml`` (statistical_analysis); refuses any
    deviation.
    """
    sa = policies["statistical_analysis"]
    bs = sa["bootstrap"]
    ok = (
        sa["primary"] == "method_d_estimation_focused"
        and bs["unit"] == "test_snapshot"
        and int(bs["resamples"]) == FROZEN_SETTINGS.resamples
        and int(bs["seed"]) == FROZEN_SETTINGS.seed
        and int(bs["primary_interval"]["block_length"]) == FROZEN_SETTINGS.primary_block_length
        and float(bs["primary_interval"]["nominal_level"]) == FROZEN_SETTINGS.confidence
        and tuple(bs["sensitivity_block_lengths"]) == FROZEN_SETTINGS.sensitivity_block_lengths
        and "10 x B" in bs["invalid_replicates"]
        and "non-circular" in bs["block_construction"]
        and bs["validated_coverage_claim"] is False
        and sa["exploratory_randomization"]["method"] == FROZEN_SETTINGS.randomization
        and sa["exploratory_randomization"]["holm"] == FROZEN_SETTINGS.holm
        and sa["exploratory_randomization"]["confirmatory_claims"] is False
        and sa["significance_language"] == "none"
        and sa["seed_variability"] == "reported_separately_from_temporal_uncertainty"
    )
    if not ok:
        raise IntegrityError(
            "the frozen statistical_analysis policy does not match the implemented Method D settings"
        )
    return FROZEN_SETTINGS


def check_settings(s: MethodDSettings, *, synthetic: bool) -> None:
    """Real analyses use exactly the frozen settings; synthetic validation may only lower B (never other
    settings).
    """
    base = asdict(FROZEN_SETTINGS) | {"resamples": s.resamples}
    if asdict(s) != base or (not synthetic and s.resamples != FROZEN_SETTINGS.resamples) or s.resamples < 1:
        raise IntegrityError(f"changed statistical settings refused: {asdict(s)}")


def common_draws(inputs: AnalysisInputs, settings: MethodDSettings, block_length: int) -> DrawReport:
    """The single draw sequence of one block length (shared by all models, seeds and contrasts)."""
    n = len(inputs.steps)
    return draw_valid_steps(
        n,
        settings.resamples,
        np.random.default_rng(settings.seed),
        pos=inputs.pos_per_step,
        neg=inputs.neg_per_step,
        block_length=None if block_length == 1 else block_length,
        max_attempts_factor=settings.max_attempts_factor,
    )


def replay_rejections(
    pos: npt.NDArray[np.int64],
    neg: npt.NDArray[np.int64],
    settings: MethodDSettings,
    block_length: int,
    report: DrawReport,
) -> dict[str, int]:
    """Replay the generator of :func:`draw_valid_steps` to classify every invalid attempt by reason.

    The replay consumes random numbers exactly as the frozen function does and must reproduce its valid
    draws; a mismatch is an integrity failure (so the reasons belong to the reported draw sequence).
    """
    n = pos.size
    rng = np.random.default_rng(settings.seed)
    reasons = {"no_illicit": 0, "no_licit": 0, "neither_class": 0}
    valid: list[npt.NDArray[np.int64]] = []
    attempts = 0
    max_attempts = settings.max_attempts_factor * settings.resamples
    while len(valid) < settings.resamples and attempts < max_attempts:
        attempts += 1
        if block_length == 1:
            idx = rng.integers(0, n, size=n)
        else:
            starts = rng.integers(0, n - block_length + 1, size=int(np.ceil(n / block_length)))
            idx = np.concatenate([np.arange(st, st + block_length) for st in starts])[:n]
        p, q = pos[idx].sum() > 0, neg[idx].sum() > 0
        if p and q:
            valid.append(idx)
        else:
            reasons["neither_class" if not (p or q) else ("no_illicit" if not p else "no_licit")] += 1
    if attempts != report.attempts or not np.array_equal(
        np.array(valid).reshape(report.draws.shape), report.draws
    ):
        raise IntegrityError("rejection replay does not reproduce the frozen draw sequence")
    return reasons


def draw_summary(report: DrawReport, reasons: dict[str, int], block_length: int) -> dict[str, Any]:
    return {
        "block_length": block_length,
        "construction": "iid steps"
        if block_length == 1
        else f"moving blocks of {block_length}, starts uniform in [0, n - {block_length}], non-circular, "
        "truncated to n",
        "requested": report.requested,
        "valid": report.valid,
        "invalid": report.invalid,
        "attempted": report.attempts,
        "max_attempts": report.max_attempts,
        "rejection_rate": report.rejection_rate,
        "rejection_reasons": reasons,
        "status": report.status,
        "draws_sha256": hashlib.sha256(np.ascontiguousarray(report.draws).tobytes()).hexdigest(),
    }


class ReplicateBank:
    """Pooled AP of every needed score vector on [observed data] + [valid draws] of one block length
    (cached).
    """

    def __init__(self, inputs: AnalysisInputs, report: DrawReport, *, chunk: int = 400) -> None:
        self.inputs = inputs
        self.report = report
        n = len(inputs.steps)
        self.counts = (
            np.stack([np.bincount(d, minlength=n) for d in report.draws]).astype(np.float64)
            if report.draws.size
            else np.zeros((0, n))
        )
        self.chunk = chunk
        self._cache: dict[int, FArr] = {}

    def _rows(self, scores: FArr) -> FArr:
        ps = PresortedScores(scores, self.inputs.labels)
        ones = np.ones((1, self.inputs.labels.size))
        out = np.empty(1 + self.counts.shape[0])
        out[0] = ps.ap(ones)[0]
        for i in range(0, self.counts.shape[0], self.chunk):
            w = self.counts[i : i + self.chunk][:, self.inputs.step]
            out[1 + i : 1 + i + w.shape[0]] = ps.ap(w)
        return out

    def ap(self, scores: FArr) -> FArr:
        """Row 0: observed pooled AP; rows 1..B: replicate pooled AP (same draws for every vector)."""
        k = id(scores)
        if k not in self._cache:
            self._cache[k] = self._rows(scores)
        return self._cache[k]

    def warm(self, vectors: Iterable[FArr]) -> None:
        for v in vectors:
            self.ap(v)


def _interval(values: FArr, confidence: float) -> tuple[float, float]:
    alpha = 1 - confidence
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_summary(a: dict[int, float], b: dict[int, float]) -> dict[str, Any]:
    """Per-seed paired differences A - B and their seed-level description (seeds are not independent data)."""
    pe = paired_effect(a, b)
    v = np.array([pe.per_seed[s] for s in sorted(pe.per_seed)])
    return {
        "per_seed": {str(s): pe.per_seed[s] for s in sorted(pe.per_seed)},
        "mean": pe.mean,
        "sd": pe.sd,
        "median": pe.median,
        "min": float(v.min()),
        "max": float(v.max()),
        "positive": int((v > 0).sum()),
        "negative": int((v < 0).sum()),
        "tied": int((v == 0).sum()),
        "sign_agreement": pe.sign_agreement,
    }


def _arm_vectors(inputs: AnalysisInputs, c: Contrast) -> tuple[dict[int, FArr], dict[int, FArr]]:
    return (
        inputs.arm(c.a.model, c.a.feature_set, c.a.condition),
        inputs.arm(c.b.model, c.b.feature_set, c.b.condition),
    )


def dap_contrast(
    inputs: AnalysisInputs, c: Contrast, bank: ReplicateBank, settings: MethodDSettings
) -> dict[str, Any]:
    """Pooled-AP contrast of one block length (the arithmetic order of ``fast_block_bootstrap``)."""
    if c.statistic != "dAP":
        raise IntegrityError(f"{c.cid}: not a dAP contrast")
    a, b = _arm_vectors(inputs, c)
    seeds = sorted(a)
    obs_a = {s: float(bank.ap(a[s])[0]) for s in seeds}
    obs_b = {s: float(bank.ap(b[s])[0]) for s in seeds}
    seed_eff = {s: float(bank.ap(a[s])[0] - bank.ap(b[s])[0]) for s in seeds}
    estimate = float(np.mean(list(seed_eff.values())))
    out: dict[str, Any] = {
        "estimate": estimate,
        "mean_ap_a": float(np.mean(list(obs_a.values()))),
        "mean_ap_b": float(np.mean(list(obs_b.values()))),
        "per_seed_ap_a": {str(s): obs_a[s] for s in seeds},
        "per_seed_ap_b": {str(s): obs_b[s] for s in seeds},
        "seed_level": paired_summary(obs_a, obs_b),
        "status": bank.report.status,
        "replicates": bank.report.valid,
    }
    if bank.report.status != "OK":
        return out | {"ci_low": None, "ci_high": None, "interval_status": "INSUFFICIENT_VALID_REPLICATES"}
    deltas = np.zeros(bank.counts.shape[0])
    for s in seeds:
        deltas += bank.ap(a[s])[1:] - bank.ap(b[s])[1:]
    deltas /= len(seeds)
    lo, hi = _interval(deltas, settings.confidence)
    return out | {
        "ci_low": lo,
        "ci_high": hi,
        "width": hi - lo,
        "interval_label": INTERVAL_LABEL,
        "interval_excludes_zero": bool(lo > 0 or hi < 0),
        "replicate_mean": float(deltas.mean()),
        "replicate_sd": float(deltas.std(ddof=1)),
        "deltas_sha256": hashlib.sha256(deltas.tobytes()).hexdigest(),
    }


def condition_status(inputs: AnalysisInputs, models: Iterable[str], ptype: str) -> dict[float, str]:
    """Worst status per nominal level over the realisations of both models (FAILED > PARTIAL > ACHIEVED)."""
    rank = {"ACHIEVED": 0, "PARTIAL": 1, "FAILED_REWIRING": 2}
    out: dict[float, str] = {}
    for k, e in inputs.entries.items():
        if k.model in models and k.condition.startswith(ptype + "-"):
            lv = {"100": 0.10, "250": 0.25, "500": 0.50}[k.condition.split("-")[1]]
            st = str(e["condition_status"])
            if lv not in out or rank[st] > rank[out[lv]]:
                out[lv] = st
    if sorted(out) != [0.10, 0.25, 0.50]:
        raise IntegrityError(f"{ptype}: perturbation statuses missing for some levels")
    return out


def rda_contrast(
    inputs: AnalysisInputs, c: Contrast, bank: ReplicateBank, settings: MethodDSettings
) -> dict[str, Any]:
    """-(RDA_A - RDA_B) with the companions Delta clean AP and Delta mean perturbed AP (same draws)."""
    if c.statistic != "-dRDA" or c.perturbation is None:
        raise IntegrityError(f"{c.cid}: not an RDA contrast")
    status = condition_status(inputs, (c.a.model, c.b.model), c.perturbation)
    ra, rb = (
        inputs.robustness_arm(c.a.model, c.perturbation),
        inputs.robustness_arm(c.b.model, c.perturbation),
    )
    base: dict[str, Any] = {"condition_status": {str(k): v for k, v in status.items()}}
    if any(v == "FAILED_REWIRING" for v in status.values()):
        return base | {"status": "NOT_ESTIMABLE_NOMINAL", "estimate": None, "ci_low": None, "ci_high": None}
    seeds = sorted(ra)

    def per_seed(model: dict[int, dict[float, list[FArr]]], s: int) -> tuple[FArr, FArr, FArr]:
        ap = {lv: np.mean([bank.ap(v) for v in model[s][lv]], axis=0) for lv in NOMINAL_LEVELS}
        mean_pert = np.mean([ap[lv] for lv in NOMINAL_LEVELS[1:]], axis=0)
        return _rda_from_aps(ap), ap[0.0], mean_pert

    va = {s: per_seed(ra, s) for s in seeds}
    vb = {s: per_seed(rb, s) for s in seeds}
    seed_eff = {s: -(va[s][0] - vb[s][0]) for s in seeds}
    stat = np.mean(list(seed_eff.values()), axis=0)
    d_clean = np.mean([va[s][1] - vb[s][1] for s in seeds], axis=0)
    d_mp = np.mean([va[s][2] - vb[s][2] for s in seeds], axis=0)
    rda_a = {s: float(va[s][0][0]) for s in seeds}
    rda_b = {s: float(vb[s][0][0]) for s in seeds}
    mp_a = {s: float(va[s][2][0]) for s in seeds}
    mp_b = {s: float(vb[s][2][0]) for s in seeds}
    estimate = float(stat[0])
    joint = bool(
        np.mean(list(rda_a.values())) < np.mean(list(rda_b.values()))
        and np.mean(list(mp_a.values())) >= np.mean(list(mp_b.values()))
    )
    out = base | {
        "status": bank.report.status,
        "estimate": estimate,
        "rda_a": float(np.mean(list(rda_a.values()))),
        "rda_b": float(np.mean(list(rda_b.values()))),
        "per_seed_rda_a": {str(s): rda_a[s] for s in seeds},
        "per_seed_rda_b": {str(s): rda_b[s] for s in seeds},
        "seed_level_minus_delta_rda": paired_summary(rda_b, rda_a),
        "delta_clean_ap": float(d_clean[0]),
        "delta_mean_perturbed_ap": float(d_mp[0]),
        "seed_level_delta_mean_perturbed_ap": paired_summary(mp_a, mp_b),
        "joint_descriptive_criterion": {
            "lower_rda": bool(np.mean(list(rda_a.values())) < np.mean(list(rda_b.values()))),
            "mean_perturbed_ap_not_lower": bool(np.mean(list(mp_a.values())) >= np.mean(list(mp_b.values()))),
            "met": joint,
            "note": "descriptive point-estimate rule (SAP §6.1); not a statistical non-inferiority test",
        },
        "replicates": bank.report.valid,
    }
    if bank.report.status != "OK":
        return out | {"ci_low": None, "ci_high": None, "interval_status": "INSUFFICIENT_VALID_REPLICATES"}
    lo, hi = _interval(stat[1:], settings.confidence)
    return out | {
        "ci_low": lo,
        "ci_high": hi,
        "width": hi - lo,
        "interval_label": INTERVAL_LABEL,
        "interval_excludes_zero": bool(lo > 0 or hi < 0),
        "delta_clean_ap_interval": list(_interval(d_clean[1:], settings.confidence)),
        "delta_mean_perturbed_ap_interval": list(_interval(d_mp[1:], settings.confidence)),
        "deltas_sha256": hashlib.sha256(np.ascontiguousarray(stat[1:]).tobytes()).hexdigest(),
    }


def randomization(inputs: AnalysisInputs, c: Contrast, *, chunk: int = 512) -> dict[str, Any]:
    """Exhaustive step-level swap test (frozen Method A), sharp-null interpretation only."""
    if c.statistic == "dAP":
        a, b = _arm_vectors(inputs, c)
        data = PairedArrays(inputs.labels, inputs.step, inputs.steps, a, b)
        r = randomization_test(data, exhaustive=True, chunk=chunk)
    else:
        assert c.perturbation is not None
        status = condition_status(inputs, (c.a.model, c.b.model), c.perturbation)
        r = randomization_test_rda(
            inputs.labels,
            inputs.step,
            inputs.robustness_arm(c.a.model, c.perturbation),
            inputs.robustness_arm(c.b.model, c.perturbation),
            condition_status=status,
            exhaustive=True,
            chunk=max(1, chunk // 2),
        )
    return {
        "status": r.status,
        "observed": None if math.isnan(r.observed) else r.observed,
        "p_value": None if math.isnan(r.p_value) else r.p_value,
        "n_patterns": r.n_patterns,
        "patterns_evaluated": r.n_patterns // 2,
        "enumeration": "exhaustive 2^15 patterns via complement symmetry (unit 0 unswapped evaluated)",
        "n_units": r.n_units,
        "min_attainable_p": r.min_attainable_p,
        "tail": "two-sided, |Delta_pi| >= |Delta_obs| (identity pattern included)",
        "null_quantiles": r.null_quantiles,
        "interpretation": "exact only for the sharp null that the paired predictions are exchangeable within "
        "each "
        "test step; exchangeability is an assumption, not established; not a test of equal expected AP; "
        "exploratory",
    }


def holm_bookkeeping(p_values: dict[str, float | None]) -> dict[str, Any]:
    fam = holm_family(p_values)
    return {
        "family": list(fam.raw),
        "family_size": fam.family_size,
        "raw": fam.raw,
        "bookkeeping_p": fam.bookkeeping,
        "adjusted": fam.adjusted,
        "non_estimable": list(fam.non_estimable),
        "placeholder_note": "a non-estimable contrast keeps raw = NOT_ESTIMABLE; bookkeeping p = 1 is a "
        "placeholder, "
        "not an estimated p-value",
        "interpretation": "descriptive bookkeeping of exploratory randomization p-values; no rejection, "
        "significance or superiority claim",
    }


def _per_step_ap(
    scores: FArr, inputs: AnalysisInputs, steps: Iterable[int] | None = None
) -> dict[int, float]:
    out = {}
    for i, t in enumerate(inputs.steps):
        if steps is not None and t not in steps:
            continue
        m = inputs.step == i
        y = inputs.labels[m]
        out[t] = float("nan") if len(np.unique(y)) < 2 else single_ap(scores[m], y)
    return out


def _stratum_ap(scores: FArr, inputs: AnalysisInputs, steps: tuple[int, ...]) -> float:
    idx = [i for i, t in enumerate(inputs.steps) if t in steps]
    m = np.isin(inputs.step, idx)
    y = inputs.labels[m]
    return float("nan") if len(np.unique(y)) < 2 else single_ap(scores[m], y)


def _cliffs_delta(x: FArr, y: FArr) -> float:
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (x.size * y.size))


def descriptive_extras(inputs: AnalysisInputs, c: Contrast) -> dict[str, Any]:
    """Per-step curves, macro AP, pre/post-43 strata, ensemble, relative effect and step-level effect
    sizes.
    """
    if c.statistic != "dAP":
        return {"note": "per-step and strata summaries of RDA contrasts are in the robustness analysis"}
    a, b = _arm_vectors(inputs, c)
    seeds = sorted(a)
    ps_a = {s: _per_step_ap(a[s], inputs) for s in seeds}
    ps_b = {s: _per_step_ap(b[s], inputs) for s in seeds}
    steps = list(inputs.steps)
    mean_a = np.array([np.nanmean([ps_a[s][t] for s in seeds]) for t in steps])
    mean_b = np.array([np.nanmean([ps_b[s][t] for s in seeds]) for t in steps])
    diff = mean_a - mean_b
    undefined = sorted({t for s in seeds for t in steps if math.isnan(ps_a[s][t]) or math.isnan(ps_b[s][t])})
    macro_a = {s: float(np.nanmean([ps_a[s][t] for t in steps])) for s in seeds}
    macro_b = {s: float(np.nanmean([ps_b[s][t] for t in steps])) for s in seeds}
    strata = {}
    for name, st in (("pre_35_42", PRE_STEPS), ("post_43_49", POST_STEPS)):
        sa = {s: _stratum_ap(a[s], inputs, st) for s in seeds}
        sb = {s: _stratum_ap(b[s], inputs, st) for s in seeds}
        strata[name] = {
            "mean_ap_a": float(np.mean(list(sa.values()))),
            "mean_ap_b": float(np.mean(list(sb.values()))),
            "seed_level": paired_summary(sa, sb),
        }
    ens_a = np.mean([a[s] for s in seeds], axis=0)
    ens_b = np.mean([b[s] for s in seeds], axis=0)
    ens = {"ap_a": single_ap(ens_a, inputs.labels), "ap_b": single_ap(ens_b, inputs.labels)}
    ens["delta"] = ens["ap_a"] - ens["ap_b"]
    mb = float(np.mean([single_ap(b[s], inputs.labels) for s in seeds]))
    ma = float(np.mean([single_ap(a[s], inputs.labels) for s in seeds]))
    defined = ~np.isnan(diff)
    w = wilcoxon(diff[defined]) if defined.sum() > 0 and np.any(diff[defined] != 0) else None
    return {
        "per_step_mean_ap_a": {str(t): float(v) for t, v in zip(steps, mean_a, strict=True)},
        "per_step_mean_ap_b": {str(t): float(v) for t, v in zip(steps, mean_b, strict=True)},
        "per_step_difference": {str(t): float(v) for t, v in zip(steps, diff, strict=True)},
        "steps_favouring_a": int((diff > 0).sum()),
        "steps_favouring_b": int((diff < 0).sum()),
        "undefined_steps": undefined,
        "median_per_step_difference": float(np.nanmedian(diff)),
        "cliffs_delta_over_steps": _cliffs_delta(mean_a[defined], mean_b[defined]),
        "wilcoxon_signed_rank_per_step": None
        if w is None
        else {
            "statistic": float(w.statistic),
            "p_value": float(w.pvalue),
            "n_steps": int(defined.sum()),
            "label": "support only (SAP §7 secondary); exploratory; not part of the Holm family",
        },
        "macro_ap": {
            "mean_a": float(np.mean(list(macro_a.values()))),
            "mean_b": float(np.mean(list(macro_b.values()))),
            "seed_level": paired_summary(macro_a, macro_b),
            "label": "time-step macro AP (labelled; never substituted for pooled AP)",
        },
        "strata_pre_post_43": strata
        | {
            "boundary": "pre = 35-42, post = 43-49 (pre-registered; no other boundary)",
            "label": "point estimates and seed-level effects only; descriptive",
        },
        "seed_ensemble": ens
        | {
            "label": "probability-averaged five-seed ensemble (secondary; SAP §4); "
            "inference cost of five forward passes not re-measured"
        },
        "relative_delta_ap": (ma - mb) / mb if mb > 0 else None,
    }


def kendall_tau_bootstrap(
    inputs: AnalysisInputs, bank: ReplicateBank, models: tuple[str, ...], confidence: float
) -> dict[str, Any]:
    """Kendall tau-b (scipy) of seed-mean AP rankings between feature sets, observed and over the L = 1
    draws.
    """
    fss = ("TX", "LOCAL", "FULL")
    rows = {
        fs: np.vstack(
            [
                np.mean([bank.ap(v) for v in (inputs.arm(m, fs, "clean")[s] for s in MODEL_SEEDS)], axis=0)
                for m in models
            ]
        )
        for fs in fss
    }
    out: dict[str, Any] = {
        "models": list(models),
        "variant": "scipy.stats.kendalltau (tau-b; ties handled by tau-b)",
    }
    for x, y in (("TX", "LOCAL"), ("TX", "FULL"), ("LOCAL", "FULL")):
        obs = float(kendalltau(rows[x][:, 0], rows[y][:, 0]).statistic)
        taus = np.array(
            [kendalltau(rows[x][:, j], rows[y][:, j]).statistic for j in range(1, rows[x].shape[1])]
        )
        lo, hi = _interval(taus, confidence)
        out[f"{x}-{y}"] = {
            "tau": obs,
            "ranking_" + x: [models[i] for i in np.argsort(-rows[x][:, 0], kind="stable")],
            "ranking_" + y: [models[i] for i in np.argsort(-rows[y][:, 0], kind="stable")],
            "bootstrap_mean": float(np.nanmean(taus)),
            "bootstrap_interval": [lo, hi],
            "bootstrap_distribution": {
                str(v): int(n) for v, n in zip(*np.unique(np.round(taus, 6), return_counts=True), strict=True)
            },
            "label": "descriptive (SAP §8a); bootstrap distribution over time-step draws (L = 1)",
        }
    return out


def vectors_for(inputs: AnalysisInputs, contrasts: Iterable[Contrast]) -> list[FArr]:
    vecs: list[FArr] = []
    for c in contrasts:
        if c.statistic == "dAP":
            a, b = _arm_vectors(inputs, c)
            vecs += [a[s] for s in sorted(a)] + [b[s] for s in sorted(b)]
        else:
            assert c.perturbation is not None
            for m in (c.a.model, c.b.model):
                rob = inputs.robustness_arm(m, c.perturbation)
                vecs += [v for s in sorted(rob) for lv in NOMINAL_LEVELS for v in rob[s][lv]]
    return vecs


def entry_vectors(inputs: AnalysisInputs, keys: Iterable[EntryKey]) -> list[FArr]:
    return [inputs.scores[k] for k in keys]
