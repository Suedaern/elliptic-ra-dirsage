"""FAZ 10 analysis orchestration (amendment v1.0.6): synthetic validation and negative integration tests.

Only synthetic artifacts in temporary directories are analysed; the real repository is read (protocol files,
validation summary) but never written. No model is executed and no test data are accessed.
"""

from __future__ import annotations

import ast
import itertools
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from elliptic_gnn.analysis import consistency, contrasts, descriptive, inputs, method_d, plan, report, runner
from elliptic_gnn.analysis.contrasts import Arm, Contrast
from elliptic_gnn.analysis.method_d import FROZEN_SETTINGS, MethodDSettings, ReplicateBank
from elliptic_gnn.analysis.synthetic import build_synthetic_repository, seal
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.data import PredictionSet
from elliptic_gnn.statistics.bootstrap import DrawReport, paired_bootstrap
from elliptic_gnn.statistics.randomization import fast_block_bootstrap, fast_rda_bootstrap, paired_arrays
from elliptic_gnn.statistics.rda_bootstrap import RobustnessPredictions, paired_rda_bootstrap

REPO = Path(__file__).resolve().parents[2]
SMALL = MethodDSettings(resamples=99)


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def syn_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("faz10") / "repo"
    build_synthetic_repository(root, REPO, nodes_per_step=16, unknown_per_step=2)
    return root


@pytest.fixture(scope="module")
def syn_inputs(syn_repo: Path) -> inputs.AnalysisInputs:
    man = json.loads((syn_repo / inputs.INPUT_MANIFEST).read_text(encoding="utf-8"))
    return inputs.load_inputs(syn_repo, expected_manifest_sha256=man["manifest_sha256"])


@pytest.fixture(scope="module")
def syn_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    root = tmp_path_factory.mktemp("faz10run") / "repo"
    build_synthetic_repository(root, REPO, nodes_per_step=16, unknown_per_step=2)
    p = plan.build_plan(root, synthetic=True, settings=SMALL)
    plan.write_plan(root, p)
    plan.create_authorization(
        root, p, "SYN-RUN", approval_statement="synthetic end-to-end validation", approval_reference="test"
    )
    out = runner.run_analysis(root, "SYN-RUN", randomization_chunk=4096)
    return root, out


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _reseal_manifest(root: Path, edit) -> None:  # type: ignore[no-untyped-def]
    p = root / inputs.INPUT_MANIFEST
    man = json.loads(p.read_text(encoding="utf-8"))
    edit(man)
    p.write_text(json.dumps(seal(man)), encoding="utf-8")


# ---------------------------------------------------------------- settings and policy
def test_frozen_settings_match_policy() -> None:
    import yaml

    pol = yaml.safe_load(
        (REPO / "configs/protocols/protocol_policies_v1.0.0.yaml").read_text(encoding="utf-8")
    )
    s = method_d.settings_from_policy(pol)
    assert (s.resamples, s.seed, s.block_lengths, s.confidence, s.max_attempts_factor) == (
        10_000,
        42,
        (1, 2, 3),
        0.95,
        10,
    )
    pol["statistical_analysis"]["bootstrap"]["seed"] = 7
    with pytest.raises(IntegrityError):
        method_d.settings_from_policy(pol)


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 1},
        {"confidence": 0.9},
        {"sensitivity_block_lengths": (2,)},
        {"max_attempts_factor": 5},
        {"primary_block_length": 2},
    ],
)
def test_changed_statistical_settings_refused(change: dict) -> None:
    with pytest.raises(IntegrityError, match="changed statistical settings"):
        method_d.check_settings(MethodDSettings(**{**FROZEN_SETTINGS.to_dict(), **change}), synthetic=True)
    with pytest.raises(IntegrityError):
        method_d.check_settings(SMALL, synthetic=False)
    method_d.check_settings(SMALL, synthetic=True)
    method_d.check_settings(FROZEN_SETTINGS, synthetic=False)


# ---------------------------------------------------------------- PF resolution (real validation summary,
# read-only)
def test_pf1_resolved_from_validation_only() -> None:
    pf1 = contrasts.load_pf1(REPO)
    assert (pf1["gnn"], pf1["tabular"]) == ("dirsage", "xgb")
    assert (
        round(pf1["means"]["gnn"]["dirsage"], 4) == 0.7978
        and round(pf1["means"]["tabular"]["xgb"], 4) == 0.6371
    )
    fam = contrasts.primary_family(pf1)
    assert contrasts.verify_family_against_protocol(REPO, fam, pf1)["passed"]


def test_test_selected_comparator_refused() -> None:
    test_like = {"schema_id": "final-metric-manifest/v1", "label": "LOCKED TEST", "slots": []}
    with pytest.raises(IntegrityError, match="test-selected comparator"):
        contrasts.resolve_pf1(test_like)
    pf1 = contrasts.load_pf1(REPO)
    swapped = dict(pf1, tabular="rf")  # e.g. the best tabular model on test
    fam = contrasts.primary_family(swapped)
    rep = contrasts.verify_family_against_protocol(REPO, fam, pf1)
    assert not rep["passed"] and any("PF1" in p for p in rep["problems"])


def test_pf1_tie_and_missing_seed_refused() -> None:
    slots = [
        {
            "model_id": m,
            "feature_set": "TX",
            "fold": "F3",
            "eligible": True,
            "seed": s,
            "metrics": {"pooled_ap": 0.5},
        }
        for m in ("sage", "dirsage", "dirsage_g", "ra_dirsage", "rf", "xgb")
        for s in inputs.MODEL_SEEDS
    ]
    summary = {
        "schema_id": "main-development-summary/v1",
        "label": "DEVELOPMENT / VALIDATION",
        "development_only": True,
        "slots": slots,
    }
    with pytest.raises(IntegrityError, match="tie"):
        contrasts.resolve_pf1(summary)
    summary["slots"] = slots[1:]
    with pytest.raises(IntegrityError, match="five validation seeds"):
        contrasts.resolve_pf1(summary)


@pytest.mark.parametrize(
    "bad",
    [
        Contrast("X", "secondary", "RQ", "q", Arm("sage", "BOGUS"), Arm("dirsage"), "dAP"),
        Contrast("X", "secondary", "RQ", "q", Arm("rf", "TX", "p2_max_rewired"), Arm("rf"), "dAP"),
        Contrast("X", "secondary", "RQ", "q", Arm("rf"), Arm("xgb"), "-dRDA", "P2"),
        Contrast("X", "secondary", "RQ", "q", Arm("ra_dirsage"), Arm("dirsage_g"), "-dRDA", "P3"),
        Contrast("X", "secondary", "RQ", "q", Arm("ra_dirsage"), Arm("dirsage_g"), "dAP", "P2"),
        Contrast("X", "secondary", "RQ", "q", Arm("ra_dirsage"), Arm("ra_dirsage"), "dAP"),
        Contrast("X", "secondary", "RQ", "q", Arm("sage", "TX", "P2-100-s101"), Arm("sage"), "dAP"),
    ],
)
def test_contrast_outside_design_refused(bad: Contrast) -> None:
    with pytest.raises(IntegrityError):
        contrasts.validate_contrast(bad)


def test_family_with_wrong_feature_set_or_pairing_refused() -> None:
    pf1 = contrasts.load_pf1(REPO)
    fam = contrasts.primary_family(pf1)
    fam[2] = Contrast("PF3", "primary", "RQ2(a)", "q", Arm("dirsage", "LOCAL"), Arm("sage", "LOCAL"), "dAP")
    assert not contrasts.verify_family_against_protocol(REPO, fam, pf1)["passed"]
    fam = contrasts.primary_family(pf1)[:7]
    assert not contrasts.verify_family_against_protocol(REPO, fam, pf1)["passed"]


# ---------------------------------------------------------------- equality with the frozen statistics
# functions
def _paired_sets(si: inputs.AnalysisInputs, model: str, cond: str = "clean") -> dict[int, PredictionSet]:
    out = {}
    order = np.arange(si.labels.size)
    for s, v in si.arm(model, "TX", cond).items():
        out[s] = PredictionSet(
            model,
            s,
            "F3",
            "TX",
            "probability",
            np.array(si.steps)[si.step],
            order,
            si.labels.copy(),
            v.copy(),
        )
    return out


@pytest.mark.parametrize("bl", [1, 2, 3])
def test_replicate_bank_equals_frozen_fast_bootstrap(syn_inputs: inputs.AnalysisInputs, bl: int) -> None:
    c = contrasts.primary_family(contrasts.load_pf1(REPO))[4]  # PF5
    rep = method_d.common_draws(syn_inputs, SMALL, bl)
    bank = ReplicateBank(syn_inputs, rep, chunk=7)  # chunking must not change any value
    mine = method_d.dap_contrast(syn_inputs, c, bank, SMALL)
    data = paired_arrays(_paired_sets(syn_inputs, "ra_dirsage"), _paired_sets(syn_inputs, "dirsage_g"))
    ref = fast_block_bootstrap(data, block_length=bl, n_resamples=SMALL.resamples, seed=SMALL.seed)
    # same draws and the same weighted AP; equal up to floating-point summation order (alignment-dependent
    # SIMD)
    assert abs(mine["estimate"] - ref.estimate) < 1e-12
    assert abs(mine["ci_low"] - ref.ci_low) < 1e-12 and abs(mine["ci_high"] - ref.ci_high) < 1e-12


def test_replicate_bank_equals_sklearn_paired_bootstrap(syn_inputs: inputs.AnalysisInputs) -> None:
    from elliptic_gnn.statistics.bootstrap import PairedBundle

    c = contrasts.primary_family(contrasts.load_pf1(REPO))[2]  # PF3
    s = MethodDSettings(resamples=40)
    bank = ReplicateBank(syn_inputs, method_d.common_draws(syn_inputs, s, 1))
    mine = method_d.dap_contrast(syn_inputs, c, bank, s)
    ref = paired_bootstrap(
        PairedBundle(_paired_sets(syn_inputs, "dirsage"), _paired_sets(syn_inputs, "sage")),
        n_resamples=40,
        seed=42,
    )
    assert abs(mine["estimate"] - ref.estimate) < 1e-12
    assert abs(mine["ci_low"] - ref.ci_low) < 1e-12 and abs(mine["ci_high"] - ref.ci_high) < 1e-12


def test_rda_contrast_equals_frozen_rda_bootstraps(syn_inputs: inputs.AnalysisInputs) -> None:
    c = contrasts.primary_family(contrasts.load_pf1(REPO))[6]  # PF7
    s = MethodDSettings(resamples=30)
    bank = ReplicateBank(syn_inputs, method_d.common_draws(syn_inputs, s, 1))
    mine = method_d.rda_contrast(syn_inputs, c, bank, s)
    a, b = syn_inputs.robustness_arm("ra_dirsage", "P2"), syn_inputs.robustness_arm("dirsage_g", "P2")
    fast = fast_rda_bootstrap(syn_inputs.labels, syn_inputs.step, a, b, n_resamples=30, seed=42)
    assert abs(mine["estimate"] - fast.estimate) < 1e-12
    assert abs(mine["ci_low"] - fast.ci_low) < 1e-12 and abs(mine["ci_high"] - fast.ci_high) < 1e-12

    def rp(model: str) -> RobustnessPredictions:
        cl = _paired_sets(syn_inputs, model)
        pert = {}
        for sd in inputs.MODEL_SEEDS:
            pert[sd] = {}
            for code, lv in inputs.LEVEL_CODES.items():
                pert[sd][lv] = [
                    _paired_sets(syn_inputs, model, f"P2-{code}-s{ps}")[sd] for ps in (101, 202, 303)
                ]
        return RobustnessPredictions(cl, pert)

    slow = paired_rda_bootstrap(
        rp("ra_dirsage"), rp("dirsage_g"), condition_status={0.1: "ACHIEVED"}, n_resamples=30, seed=42
    )
    assert abs(mine["estimate"] - slow.statistic) < 1e-12
    assert abs(mine["ci_low"] - slow.ci_low) < 1e-12 and abs(mine["ci_high"] - slow.ci_high) < 1e-12
    assert abs(mine["delta_clean_ap"] - slow.delta_clean_ap) < 1e-12
    assert abs(mine["delta_mean_perturbed_ap"] - slow.delta_mean_perturbed_ap) < 1e-12


# ---------------------------------------------------------------- tiny independent reference values
def _tiny(
    step_labels: list[list[int]], a: dict[int, list[float]], b: dict[int, list[float]]
) -> inputs.AnalysisInputs:
    labels = np.array([y for st in step_labels for y in st], dtype=np.int8)
    step = np.array([i for i, st in enumerate(step_labels) for _ in st], dtype=np.int64)
    scores = {}
    for s in a:
        scores[inputs.EntryKey("A", "TX", "clean", s)] = np.array(a[s], dtype=float)
        scores[inputs.EntryKey("B", "TX", "clean", s)] = np.array(b[s], dtype=float)
    return inputs.AnalysisInputs(
        "0" * 64, labels, step, tuple(range(35, 35 + len(step_labels))), scores, {}, {}, 0, {}
    )


def test_pooled_ap_with_repeated_snapshots_matches_row_duplication() -> None:
    ti = _tiny(
        [[1, 0, 0], [0, 1], [1, 0, 0, 0]],
        {1: [0.9, 0.2, 0.6, 0.3, 0.8, 0.7, 0.1, 0.4, 0.5]},
        {1: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
    )
    draws = np.array([[0, 0, 2], [1, 2, 2]])
    rep = DrawReport(draws, 2, 2, 0, 2, 20, "OK")
    bank = ReplicateBank(ti, rep)
    v = ti.scores[inputs.EntryKey("A", "TX", "clean", 1)]
    out = bank.ap(v)
    for j, d in enumerate(draws):
        rows = np.concatenate([np.where(ti.step == k)[0] for k in d])
        assert abs(out[1 + j] - average_precision_score(ti.labels[rows], v[rows])) < 1e-12
    assert abs(out[0] - average_precision_score(ti.labels, v)) < 1e-12


def test_exact_small_case_randomization_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    step_labels = [[1, 0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1, 1]]
    n = sum(map(len, step_labels))
    a = {s: rng.random(n).tolist() for s in (1, 2)}
    b = {s: rng.random(n).tolist() for s in (1, 2)}
    ti = _tiny(step_labels, a, b)
    data = method_d.PairedArrays(
        ti.labels, ti.step, ti.steps, {s: np.array(a[s]) for s in a}, {s: np.array(b[s]) for s in b}
    )
    from elliptic_gnn.statistics.randomization import randomization_test

    res = randomization_test(data, exhaustive=True)
    deltas = []
    for pat in itertools.product([False, True], repeat=4):
        sw = np.array(pat)[ti.step]
        d = np.mean(
            [
                average_precision_score(ti.labels, np.where(sw, b[s], a[s]))
                - average_precision_score(ti.labels, np.where(sw, a[s], b[s]))
                for s in a
            ]
        )
        deltas.append(d)
    obs = deltas[0]
    p = np.mean(np.abs(deltas) >= abs(obs) - 1e-12)
    assert abs(res.observed - obs) < 1e-12 and abs(res.p_value - p) < 1e-12 and res.n_patterns == 16


def test_holm_bookkeeping_known_values_and_placeholder() -> None:
    p = {f"PF{i}": v for i, v in enumerate([0.01, 0.04, 0.03, 0.2, 0.5, 0.005, None, 0.9], start=1)}
    h = method_d.holm_bookkeeping(p)
    # sorted: PF6 .005*8=.04, PF1 .01*7=.07, PF3 .03*6=.18, PF2 .04*5=.2, PF4 .2*4=.8, PF5 .5*3=1, PF8 .9*2,
    # PF7 1
    assert abs(h["adjusted"]["PF6"] - 0.04) < 1e-12 and abs(h["adjusted"]["PF1"] - 0.07) < 1e-12
    assert abs(h["adjusted"]["PF3"] - 0.18) < 1e-12 and abs(h["adjusted"]["PF2"] - 0.2) < 1e-12
    assert (
        h["raw"]["PF7"] == "NOT_ESTIMABLE"
        and h["bookkeeping_p"]["PF7"] == 1.0
        and h["non_estimable"] == ["PF7"]
    )
    with pytest.raises(IntegrityError):
        method_d.holm_bookkeeping({"PF1": 0.1})


def test_invalid_draw_replay_and_insufficient_replicates() -> None:
    pos = np.array([0, 0, 5, 0], dtype=np.int64)
    neg = np.array([3, 4, 0, 2], dtype=np.int64)
    s = MethodDSettings(resamples=50)
    ti = _tiny(
        [[0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0]],
        {1: list(np.linspace(0, 1, 14))},
        {1: list(np.linspace(1, 0, 14))},
    )
    rep = method_d.common_draws(ti, s, 1)
    assert rep.invalid > 0 and rep.valid == 50
    reasons = method_d.replay_rejections(pos, neg, s, 1, rep)
    assert sum(reasons.values()) == rep.invalid and reasons["no_illicit"] > 0 and reasons["no_licit"] > 0
    rep2 = method_d.common_draws(ti, s, 2)
    assert sum(method_d.replay_rejections(pos, neg, s, 2, rep2).values()) == rep2.invalid
    with pytest.raises(IntegrityError, match="replay"):
        method_d.replay_rejections(pos, neg, MethodDSettings(resamples=49), 1, rep)
    bad = DrawReport(np.zeros((3, 4), dtype=np.int64), 50, 3, 497, 500, 500, "INSUFFICIENT_VALID_REPLICATES")
    c = Contrast("T", "secondary", "RQ", "q", Arm("A"), Arm("B"), "dAP")
    ti.entries.update(
        {inputs.EntryKey("A", "TX", "clean", 1): {}, inputs.EntryKey("B", "TX", "clean", 1): {}}
    )
    ti2 = _tiny(
        [[1, 0], [0, 1]],
        {s0: [0.9, 0.1, 0.2, 0.8] for s0 in inputs.MODEL_SEEDS},
        {s0: [0.4, 0.5, 0.6, 0.3] for s0 in inputs.MODEL_SEEDS},
    )
    res = method_d.dap_contrast(ti2, c, ReplicateBank(ti2, bad), s)
    assert res["interval_status"] == "INSUFFICIENT_VALID_REPLICATES" and res["ci_low"] is None


def test_undefined_step_metrics_are_nan_excluded_and_counted() -> None:
    seeds = inputs.MODEL_SEEDS
    ti = _tiny(
        [[1, 0, 0], [0, 0], [1, 0, 1]],
        {s: [0.9, 0.1, 0.4, 0.3, 0.2, 0.8, 0.2, 0.7] for s in seeds},
        {s: [0.2, 0.5, 0.4, 0.6, 0.1, 0.3, 0.9, 0.2] for s in seeds},
    )
    c = Contrast("T", "secondary", "RQ", "q", Arm("A"), Arm("B"), "dAP")
    ex = method_d.descriptive_extras(ti, c)
    assert ex["undefined_steps"] == [36]
    assert ex["per_step_difference"]["36"] != ex["per_step_difference"]["36"]  # NaN, never 0
    assert runner.sanitize({"x": float("nan")}) == {"x": None}


def test_rda_negative_kept_and_failed_rewiring_not_estimable(syn_inputs: inputs.AnalysisInputs) -> None:
    from elliptic_gnn.statistics.robustness import robustness_summary

    sm = robustness_summary({0.0: 0.3, 0.1: 0.32, 0.25: 0.35, 0.5: 0.31})
    assert sm.rda is not None and sm.rda < 0
    c = contrasts.primary_family(contrasts.load_pf1(REPO))[6]
    broken = inputs.AnalysisInputs(
        **{
            **syn_inputs.__dict__,
            "entries": {
                k: (dict(v, condition_status="FAILED_REWIRING") if k.condition == "P2-500-s202" else v)
                for k, v in syn_inputs.entries.items()
            },
        }
    )
    bank = ReplicateBank(broken, method_d.common_draws(broken, MethodDSettings(resamples=5), 1))
    res = method_d.rda_contrast(broken, c, bank, MethodDSettings(resamples=5))
    assert res["status"] == "NOT_ESTIMABLE_NOMINAL" and res["estimate"] is None
    rnd = method_d.randomization(broken, c)
    assert rnd["status"] == "NOT_ESTIMABLE" and rnd["p_value"] is None
    with pytest.raises(IntegrityError):
        method_d.rda_contrast(broken, contrasts.primary_family(contrasts.load_pf1(REPO))[0], bank, SMALL)
    with pytest.raises(IntegrityError):
        method_d.dap_contrast(broken, c, bank, SMALL)


# ---------------------------------------------------------------- input boundary (negative tests)
def test_inputs_load_and_validate(syn_inputs: inputs.AnalysisInputs) -> None:
    assert len(syn_inputs.entries) == 670 and syn_inputs.steps == inputs.TEST_STEPS
    assert syn_inputs.recomputation["records_recomputed"] == 670
    assert syn_inputs.recomputation["max_abs_difference"] <= 1e-12
    assert len(syn_inputs.robustness_arm("sage", "P1")[42][0.25]) == 3


@pytest.mark.parametrize(
    "case",
    [
        "hash",
        "missing_seed",
        "duplicate",
        "feature_set",
        "condition",
        "threshold",
        "self_hash",
        "expected_sha",
        "misaligned",
        "labels",
        "missing_file",
        "count",
        "ineligible",
        "pert_seed",
        "metric",
    ],
)
def test_corrupted_inputs_rejected(syn_repo: Path, tmp_path: Path, case: str) -> None:
    root = _copy(syn_repo, tmp_path / "r")
    man_path = root / inputs.INPUT_MANIFEST
    expected: str | None = None
    if case == "hash":
        _reseal_manifest(root, lambda m: m["entries"][3].update(predictions_sha256="0" * 64))
    elif case == "missing_seed":
        _reseal_manifest(root, lambda m: m["entries"].pop(5))
    elif case == "duplicate":
        _reseal_manifest(root, lambda m: m["entries"].append(dict(m["entries"][0])))
    elif case == "feature_set":
        _reseal_manifest(root, lambda m: m["entries"][0].update(feature_set="LOCAL_T"))
    elif case == "condition":
        _reseal_manifest(root, lambda m: m["entries"][-1].update(graph_condition="P3-100-s101"))
    elif case == "threshold":
        _reseal_manifest(
            root, lambda m: m["entries"][7]["threshold_provenance"].update(bound_checkpoint_sha256="1" * 64)
        )
    elif case == "self_hash":
        m = json.loads(man_path.read_text(encoding="utf-8"))
        m["entries"][0]["model_seed"] = 43
        man_path.write_text(json.dumps(m), encoding="utf-8")
    elif case == "expected_sha":
        expected = "f" * 64
    elif case in ("misaligned", "labels"):
        from elliptic_gnn.evaluation.predictions import load_predictions, save_predictions

        m = json.loads(man_path.read_text(encoding="utf-8"))
        e = m["entries"][10]
        pred, meta = load_predictions(root / e["predictions_file"], expected_sha256=e["predictions_sha256"])
        if case == "misaligned":
            pred.node_ids[0] = 999_999
        else:
            pred.labels[np.where(pred.labels >= 0)[0][0]] ^= 1
        (root / e["predictions_file"]).unlink()
        sha = save_predictions(root / e["predictions_file"], pred, meta)
        _reseal_manifest(root, lambda mm: mm["entries"][10].update(predictions_sha256=sha))
        pm = root / inputs.FINAL_DIR / "final_prediction_manifest_SYN-A1.json"
        body = json.loads(pm.read_text(encoding="utf-8"))
        next(x for x in body["entries"] if x["op_id"] == e["op_id"])["predictions_sha256"] = sha
        pm.write_text(json.dumps(seal(body)), encoding="utf-8")
        _reseal_manifest(
            root, lambda mm: mm.update(final_prediction_manifest_sha256=seal(body)["manifest_sha256"])
        )
    elif case == "missing_file":
        m = json.loads(man_path.read_text(encoding="utf-8"))
        (root / m["entries"][2]["predictions_file"]).unlink()
    elif case == "count":
        expected = None
        _reseal_manifest(root, lambda m: m.update(entries=m["entries"][:-5]))
    elif case == "ineligible":
        _reseal_manifest(root, lambda m: m["entries"][1].update(eligible=False))
    elif case == "pert_seed":
        _reseal_manifest(root, lambda m: m["entries"][-1].update(perturbation_seed=999))
    elif case == "metric":
        mp = root / inputs.FINAL_DIR / "final_metric_manifest_SYN-A1.json"
        body = json.loads(mp.read_text(encoding="utf-8"))
        body["rows"][0]["metrics"]["pooled_ap"] += 1e-6
        body = seal(body)
        mp.write_text(json.dumps(body), encoding="utf-8")
        _reseal_manifest(root, lambda mm: mm.update(final_metric_manifest_sha256=body["manifest_sha256"]))
    with pytest.raises((IntegrityError, FileNotFoundError)):
        inputs.load_inputs(root, expected_manifest_sha256=expected)


def test_missing_manifest_rejected(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="missing"):
        inputs.load_inputs(tmp_path, expected_manifest_sha256=None)
    (tmp_path / inputs.INPUT_MANIFEST).parent.mkdir(parents=True)
    (tmp_path / inputs.INPUT_MANIFEST).write_text("{not json", encoding="utf-8")
    with pytest.raises(IntegrityError, match="JSON"):
        inputs.load_inputs(tmp_path, expected_manifest_sha256=None)


# ---------------------------------------------------------------- plan, authorisation, boundary
def test_plan_forbidden_operations_and_tampering(syn_repo: Path, tmp_path: Path) -> None:
    root = _copy(syn_repo, tmp_path / "r")
    p = plan.build_plan(root, synthetic=True, settings=SMALL)
    assert plan.validate_plan(root, p)["passed"]
    for kind in ("train", "inference", "graph_build", "test_access", "threshold_selection", "perturbation"):
        bad = json.loads(json.dumps(p))
        bad["operations"][0]["kind"] = kind
        bad.pop("plan_sha256")
        from elliptic_gnn.config.hashing import config_hash

        bad["plan_sha256"] = config_hash(bad)
        v = plan.validate_plan(root, bad)
        assert not v["passed"] and "outside the analysis scope" in v["problems"][0]
    t = dict(p, random_seed=7)
    assert not plan.validate_plan(root, t)["passed"]
    g = json.loads(json.dumps(p))
    g["grants"]["model_execution"] = True
    assert not plan.validate_plan(root, g)["passed"]
    s = json.loads(json.dumps(p))
    s["method_d_settings"]["resamples"] = 10_000
    s["synthetic"] = False
    assert not plan.validate_plan(root, s)["passed"]
    plan.write_plan(root, p)
    with pytest.raises(IntegrityError, match="never overwritten"):
        plan.write_plan(root, p)
    with pytest.raises(IntegrityError, match="changed statistical settings"):
        plan.build_plan(root, synthetic=False, settings=SMALL)


def test_unapproved_contrast_in_plan_refused(syn_repo: Path) -> None:
    p = plan.build_plan(syn_repo, synthetic=True, settings=SMALL)
    runner.contrasts_from_plan(syn_repo, p)
    edited = json.loads(json.dumps(p))
    edited["primary_family"][0]["b"]["model"] = "rf"
    with pytest.raises(IntegrityError, match="unapproved contrast"):
        runner.contrasts_from_plan(syn_repo, edited)
    edited = json.loads(json.dumps(p))
    edited["secondary_contrasts"].append(dict(edited["secondary_contrasts"][0], cid="S-NEW"))
    with pytest.raises(IntegrityError, match="pre-specified"):
        runner.contrasts_from_plan(syn_repo, edited)


def test_authorization_lifecycle_and_refusals(syn_repo: Path, tmp_path: Path) -> None:
    root = _copy(syn_repo, tmp_path / "r")
    p = plan.build_plan(root, synthetic=True, settings=SMALL)
    with pytest.raises(plan.AnalysisNotAuthorized, match="no analysis authorisation"):
        plan.check_authorization(root, "NONE", p)
    assert plan.dry_run(root, p, None)["operations"][0]["decision"] == "REFUSED"
    plan.create_authorization(
        root, p, "A1", approval_statement="synthetic analysis approval", approval_reference="test"
    )
    with pytest.raises(IntegrityError, match="written once"):
        plan.create_authorization(
            root, p, "A1", approval_statement="synthetic analysis approval", approval_reference="test"
        )
    auth = plan.check_authorization(root, "A1", p)
    assert not auth.grants_model_execution and not auth.grants_test_access and auth.max_model_inference == 0
    d = plan.dry_run(root, p, "A1")
    assert {o["decision"] for o in d["operations"]} == {"WOULD_EXECUTE"} and not d["executes_models"]
    with pytest.raises(plan.AnalysisNotAuthorized, match="validity"):
        plan.check_authorization(root, "A1", p, now=datetime.now(tz=UTC) + timedelta(days=4))
    other = dict(p, plan_sha256="e" * 64)
    with pytest.raises(plan.AnalysisNotAuthorized, match="another plan"):
        plan.check_authorization(root, "A1", other)
    path = root / plan.AUTH_DIR / "A1.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(raw, approval_reference="edited")), encoding="utf-8")
    with pytest.raises(plan.AnalysisNotAuthorized, match="unsealed"):
        plan.check_authorization(root, "A1", p)
    path.write_text(json.dumps(raw), encoding="utf-8")
    closed = plan.close_authorization(root, "A1")
    assert closed.revoked and plan.close_authorization(root, "A1").revoked
    with pytest.raises(plan.AnalysisNotAuthorized, match="revoked"):
        plan.check_authorization(root, "A1", p)
    foreign = root / plan.AUTH_DIR / "F.json"
    foreign.write_text(json.dumps({"schema_id": "final-test-campaign-authorization/v1"}), encoding="utf-8")
    with pytest.raises(plan.AnalysisNotAuthorized, match="not an analysis"):
        plan.load_authorization(root, "F")
    with pytest.raises(ValueError, match="grants_model_execution"):
        plan.AnalysisAuthorization.model_validate(dict(raw, grants_model_execution=True))
    with pytest.raises(ValueError, match="planned analysis operations"):
        plan.AnalysisAuthorization.model_validate(dict(raw, operations=["A01"]))


def test_real_mode_requires_verified_freeze_binding_the_plan(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError):
        plan._current_freeze_sha(tmp_path, synthetic=False)  # no (valid) freeze record / compatibility chain
    assert plan._current_freeze_sha(tmp_path, synthetic=True) is None


def test_analysis_boundary_blocks_execution_paths() -> None:
    import elliptic_gnn.finaltest.data as fdata
    import elliptic_gnn.graphs.perturb as gp
    import elliptic_gnn.infrastructure.test_access as ta
    import elliptic_gnn.models.baselines as mb
    import elliptic_gnn.training.checkpoints as ck

    before = (
        fdata.load_test_view,
        gp.rewire_edges,
        ck.load_checkpoint,
        mb.assert_fold_allowed,
        ta.TestAccessGuard.request_access,
    )
    with plan.analysis_boundary() as blocked:
        assert len(blocked) >= 20
        for fn in (
            lambda: fdata.load_test_view(Path(), None, purpose="x"),  # raw test loader
            lambda: fdata.build_test_graphs(Path(), "C", None),  # graph generation
            lambda: gp.rewire_edges(None, 0.1, None),  # perturbation generation
            lambda: gp.delete_edges(None, 0.1, None),
            lambda: ck.load_checkpoint(Path("x")),  # model loading
            lambda: mb.assert_fold_allowed(None),  # training / inference
            lambda: ta.TestAccessGuard.request_access(None, None),  # lock reopening
            lambda: ta.TestAccessGuard.close_campaign(None, "C", "r"),
        ):
            with pytest.raises(plan.AnalysisBoundaryError):
                fn()
    after = (
        fdata.load_test_view,
        gp.rewire_edges,
        ck.load_checkpoint,
        mb.assert_fold_allowed,
        ta.TestAccessGuard.request_access,
    )
    assert before == after


def test_analysis_modules_do_not_import_execution_code() -> None:
    forbidden = (
        "torch",
        "elliptic_gnn.training",
        "elliptic_gnn.finaltest.data",
        "elliptic_gnn.finaltest.campaign",
        "elliptic_gnn.graphs",
        "elliptic_gnn.infrastructure.test_access",
        "elliptic_gnn.models.proposed",
        "elliptic_gnn.models.baselines",
        "elliptic_gnn.models.gnn",
    )
    allowed_in = {"plan.py"}  # the boundary imports these modules only to block them (importlib, by name)
    for py in sorted((REPO / "src/elliptic_gnn/analysis").glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        bad = [m for m in names if any(m == f or m.startswith(f + ".") for f in forbidden)]
        assert not bad or py.name in allowed_in, (py.name, bad)
        if py.name in allowed_in:
            assert not bad


# ---------------------------------------------------------------- end-to-end production entry point
def test_end_to_end_synthetic_run(syn_run: tuple[Path, dict]) -> None:
    root, out = syn_run
    r = out["results"]
    assert list(r["primary"]) == list(contrasts.PF_FAMILY)
    assert r["holm"]["family_size"] == 8 and not r["holm"]["non_estimable"]
    for blk in r["primary"].values():
        assert {"L1", "L2", "L3", "randomization", "descriptive", "holm_adjusted_p"} <= set(blk)
        assert blk["randomization"]["n_patterns"] == 2**15
        assert blk["L1"]["interval_label"].startswith("nominal 95 %")
        sl = blk["L1"].get("seed_level") or blk["L1"]["seed_level_minus_delta_rda"]
        assert sl["positive"] + sl["negative"] + sl["tied"] == 5
    assert {v["requested"] for v in r["draws"].values()} == {99}
    assert r["descriptive"]["robustness"]["nominal_rda_records"] == 60
    assert len(r["secondary"]) == 42
    man = out["manifest"]
    assert man["additional_model_inference"] == 0 and not man["test_loader_opened"]
    assert sum(p.endswith(".tex") for p in man["files"]) == 17
    assert (
        sum(p.endswith(".svg") for p in man["files"]) == 16
        and sum(p.endswith(".png") for p in man["files"]) == 16
    )
    v = runner.verify_outputs(root, recompute=True)
    assert v["passed"], v
    t12 = (root / plan.OUTPUT_DIR / "tables/T12_pf1_pf8.tex").read_text(encoding="utf-8")
    assert "statistically significant" not in t12 and "No significance" in t12
    assert r"\textbf" not in "".join(
        p.read_text(encoding="utf-8") for p in (root / plan.OUTPUT_DIR / "tables").glob("*.tex")
    )
    with pytest.raises(IntegrityError):
        runner.run_analysis(root, "SYN-RUN")  # outputs exist: never overwritten


def test_run_refused_without_authorization_or_with_tampered_outputs(
    syn_run: tuple[Path, dict], tmp_path: Path
) -> None:
    root, _ = syn_run
    t = _copy(root, tmp_path / "t")
    f = t / plan.OUTPUT_DIR / "tables/T04_tx_primary.json"
    body = json.loads(f.read_text(encoding="utf-8"))
    body["data"][0]["ap_mean"] = 0.99
    f.write_text(json.dumps(body), encoding="utf-8")
    v = runner.verify_outputs(t)
    assert not v["passed"] and not v["checks"]["file_hashes"]["passed"]
    assert not v["checks"]["tables_match_results"]["passed"]
    fresh = tmp_path / "fresh"
    build_synthetic_repository(fresh, REPO, nodes_per_step=8, unknown_per_step=0)
    p = plan.build_plan(fresh, synthetic=True, settings=SMALL)
    with pytest.raises(IntegrityError, match="no FAZ 10 analysis plan"):
        runner.run_analysis(fresh, "X")
    plan.write_plan(fresh, p)
    with pytest.raises(plan.AnalysisNotAuthorized):
        runner.run_analysis(fresh, "X")


def test_reports_tables_and_latex(syn_run: tuple[Path, dict]) -> None:
    _, out = syn_run
    tables = report.build_tables(out["results"])
    assert len(tables) == 17 and len(report.FIGURES) == 16
    tex = report.to_latex("T12_pf1_pf8", tables["T12_pf1_pf8"])
    assert (
        r"\begin{tabular}" in tex
        and "nominal 95" in tex
        and "*" not in tex.split(r"\midrule")[1].split(r"\bottomrule")[0]
    )
    assert (
        report._fmt(None, 3) == "--" and report._fmt(-0.5, 2) == "$-$0.50" and report._fmt(1234, 0) == "1,234"
    )


def test_descriptive_and_consistency_on_synthetic(syn_run: tuple[Path, dict]) -> None:
    _root, out = syn_run
    d = out["results"]["descriptive"]
    assert d["robustness"]["worst_condition_definition"].startswith("SAP")
    assert d["gates"]["records"] == 405 and d["gates"]["sp_records_with_verified_permutations"] == 95
    assert d["validation_vs_test"]["TX"]["validation_ranking"][0] == "dirsage"
    assert descriptive.seed_stats({1: None, 2: 0.5})["n_undefined"] == 1
    audit = out["audit"]
    assert audit["faz9b_table_checks"] == 0 and len(audit["document_claims"]) == len(
        consistency.DOCUMENT_CLAIMS
    )
    assert audit["pf7"]["outcome"].endswith("(descriptive)")


# ---------------------------------------------------------------- additional fail-closed paths
def _rewrite_pred(root: Path, idx: int, mutate) -> None:  # type: ignore[no-untyped-def]
    from elliptic_gnn.evaluation.predictions import load_predictions, save_predictions

    man = json.loads((root / inputs.INPUT_MANIFEST).read_text(encoding="utf-8"))
    e = man["entries"][idx]
    pred, meta = load_predictions(root / e["predictions_file"], expected_sha256=e["predictions_sha256"])
    pred, meta = mutate(pred, meta)
    (root / e["predictions_file"]).unlink()
    sha = save_predictions(root / e["predictions_file"], pred, meta)
    pm = root / inputs.FINAL_DIR / "final_prediction_manifest_SYN-A1.json"
    body = json.loads(pm.read_text(encoding="utf-8"))
    next(x for x in body["entries"] if x["op_id"] == e["op_id"])["predictions_sha256"] = sha
    body = seal(body)
    pm.write_text(json.dumps(body), encoding="utf-8")

    def edit(mm: dict) -> None:
        mm["entries"][idx]["predictions_sha256"] = sha
        mm["final_prediction_manifest_sha256"] = body["manifest_sha256"]

    _reseal_manifest(root, edit)


def _drop_step(pred, meta):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    keep = pred.steps != 49
    p = replace(
        pred,
        steps=pred.steps[keep],
        node_ids=pred.node_ids[keep],
        labels=pred.labels[keep],
        scores=pred.scores[keep],
    )
    return p, meta.model_copy(update={"n_rows": int(keep.sum())})


def _dup_row(pred, meta):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    ids = pred.node_ids.copy()
    ids[1] = ids[0]
    return replace(pred, node_ids=ids), meta


def _meta_ck(pred, meta):  # type: ignore[no-untyped-def]
    return pred, meta.model_copy(update={"checkpoint_sha256": "9" * 64})


def _edit_checkpoint(m: dict) -> None:
    m["entries"][0]["checkpoint_sha256"] = "b" * 64
    m["entries"][0]["threshold_provenance"]["bound_checkpoint_sha256"] = "b" * 64


@pytest.mark.parametrize(
    "case",
    [
        "seed",
        "status",
        "cond_status",
        "clean_pert_seed",
        "undefined",
        "schema",
        "reference",
        "dup_key",
        "checkpoint",
        "no_metric_row",
        "design",
        "steps",
        "dup_rows",
        "meta",
    ],
)
def test_more_corrupted_inputs_rejected(syn_repo: Path, tmp_path: Path, case: str) -> None:
    root = _copy(syn_repo, tmp_path / "r")
    expected_entries: int | None = inputs.EXPECTED_ENTRIES
    if case == "seed":
        _reseal_manifest(root, lambda m: m["entries"][0].update(model_seed=43))
    elif case == "status":
        _reseal_manifest(root, lambda m: m["entries"][0].update(status="FAILED"))
    elif case == "cond_status":
        _reseal_manifest(root, lambda m: m["entries"][-1].update(condition_status=None))
    elif case == "clean_pert_seed":
        _reseal_manifest(root, lambda m: m["entries"][0].update(perturbation_seed=101))
    elif case == "undefined":
        _reseal_manifest(root, lambda m: m["entries"][0].update(undefined_snapshots={"36": "single class"}))
    elif case == "schema":
        _reseal_manifest(root, lambda m: m.update(schema_id="other/v1"))
    elif case == "reference":
        _reseal_manifest(root, lambda m: m.update(final_test_plan_sha256="a" * 64))
    elif case == "dup_key":
        _reseal_manifest(root, lambda m: m["entries"].append(dict(m["entries"][0], op_id="NEW-OP")))
        expected_entries = None
    elif case == "checkpoint":
        _reseal_manifest(root, _edit_checkpoint)
    elif case == "no_metric_row":
        mp = root / inputs.FINAL_DIR / "final_metric_manifest_SYN-A1.json"
        body = json.loads(mp.read_text(encoding="utf-8"))
        body["rows"][0]["op_id"] = "RENAMED"
        body = seal(body)
        mp.write_text(json.dumps(body), encoding="utf-8")
        _reseal_manifest(root, lambda m: m.update(final_metric_manifest_sha256=body["manifest_sha256"]))
    elif case == "design":
        _reseal_manifest(
            root,
            lambda m: m.update(
                entries=[
                    e for e in m["entries"] if not (e["model_id"] == "mlp" and e["feature_set"] == "FULL")
                ]
            ),
        )
        expected_entries = None
    elif case == "steps":
        _rewrite_pred(root, 3, _drop_step)
    elif case == "dup_rows":  # refused already when the prediction set is built (defence in depth)
        with pytest.raises(IntegrityError, match="duplicate"):
            _rewrite_pred(root, 3, _dup_row)
        return
    elif case == "meta":
        _rewrite_pred(root, 3, _meta_ck)
    with pytest.raises(IntegrityError):
        inputs.load_inputs(
            root,
            expected_manifest_sha256=None,
            expected_entries=expected_entries,
            recompute_metrics=case != "steps",
        )


def test_plan_build_and_validate_refusals(
    syn_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from elliptic_gnn.config.hashing import config_hash

    root = _copy(syn_repo, tmp_path / "r")
    p = plan.build_plan(root, synthetic=True, settings=SMALL)
    edited = dict(p, label="edited")
    edited["plan_sha256"] = config_hash({k: v for k, v in edited.items() if k != "plan_sha256"})
    v = plan.validate_plan(root, edited)
    assert any("label" in x for x in v["problems"])
    bad = json.loads(json.dumps(p))
    bad["method_d_settings"]["unknown"] = 1
    assert not plan.validate_plan(root, bad)["passed"]
    with pytest.raises(plan.AnalysisNotAuthorized, match="does not validate"):
        plan.create_authorization(root, edited, "Z", approval_statement="x" * 12, approval_reference="t")
    assert plan.dry_run(root, edited, None)["reason"]
    man_path = root / inputs.INPUT_MANIFEST
    man_path.write_text(
        man_path.read_text(encoding="utf-8").replace('"SYNTHETIC"', '"EDITED"'), encoding="utf-8"
    )
    with pytest.raises(IntegrityError, match="self-hash"):
        plan.build_plan(root, synthetic=True, settings=SMALL)
    assert not plan.validate_plan(root, p)["passed"]
    man_path.unlink()
    with pytest.raises(IntegrityError, match="missing"):
        plan.build_plan(root, synthetic=True, settings=SMALL)
    root2 = _copy(syn_repo, tmp_path / "r2")
    proto = root2 / "configs/protocols/research_protocol_v1.0.0.yaml"
    proto.write_text(proto.read_text(encoding="utf-8").replace("PF7, PF8]", "PF8, PF7]"), encoding="utf-8")
    with pytest.raises(IntegrityError, match="PF family"):
        plan.build_plan(root2, synthetic=True, settings=SMALL)
    import elliptic_gnn.config.freeze as fz

    monkeypatch.setattr(fz, "verify_freeze_manifest", lambda r: {"passed": True, "manifest_sha256": "c" * 64})
    (root / fz.FREEZE_MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / fz.FREEZE_MANIFEST).write_text(json.dumps({"bound_artifacts": {}}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="does not bind"):
        plan._current_freeze_sha(root, synthetic=False)
    plan.write_plan(root, p)
    (root / fz.FREEZE_MANIFEST).write_text(
        json.dumps({"bound_artifacts": {"final_analysis_plan": {"sha256": "d" * 64}}}), encoding="utf-8"
    )
    assert plan._current_freeze_sha(root, synthetic=False) == "c" * 64


def test_authorization_binding_mismatches(
    syn_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _copy(syn_repo, tmp_path / "r")
    p = plan.build_plan(root, synthetic=True, settings=SMALL)
    plan.create_authorization(
        root, p, "B1", approval_statement="synthetic analysis approval", approval_reference="test"
    )
    other = json.loads(json.dumps(p))
    other["analysis_input_manifest"]["manifest_sha256"] = "1" * 64
    other["synthetic"] = False
    with pytest.raises(plan.AnalysisNotAuthorized, match="analysis-input manifest") as ei:
        plan.check_authorization(root, "B1", other)
    assert "synthetic/real" in str(ei.value)
    monkeypatch.setattr(plan, "_implementation_fingerprint", lambda r: {"analysis": "x", "statistics": "y"})
    with pytest.raises(plan.AnalysisNotAuthorized, match="implementation changed"):
        plan.check_authorization(root, "B1", p)
    monkeypatch.undo()

    def boom(r: Path, *, synthetic: bool) -> str:
        raise IntegrityError("freeze record does not verify")

    monkeypatch.setattr(plan, "_current_freeze_sha", boom)
    with pytest.raises(plan.AnalysisNotAuthorized, match="does not verify"):
        plan.check_authorization(root, "B1", p)
    monkeypatch.setattr(plan, "_current_freeze_sha", lambda r, *, synthetic: "2" * 64)
    with pytest.raises(plan.AnalysisNotAuthorized, match="another freeze record"):
        plan.check_authorization(root, "B1", p)
    raw = json.loads((root / plan.AUTH_DIR / "B1.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="expiry"):
        plan.AnalysisAuthorization.model_validate(dict(raw, expires_at=raw["issued_at"]))


def test_runner_guards(syn_run: tuple[Path, dict], tmp_path: Path) -> None:
    root, _ = syn_run
    got = runner.sanitize({"a": np.int64(3), "b": np.bool_(True), "c": (np.float64(np.inf),)})
    assert got == {"a": 3, "b": True, "c": [None]}
    target = tmp_path / "x.json"
    runner._write_json(target, {"a": 1})
    with pytest.raises(IntegrityError, match="never overwritten"):
        runner._write_json(target, {"a": 1})
    t = _copy(root, tmp_path / "t")
    pp = t / plan.PLAN_PATH
    body = json.loads(pp.read_text(encoding="utf-8"))
    pp.write_text(json.dumps(dict(body, label="tampered")), encoding="utf-8")
    with pytest.raises(IntegrityError, match="does not validate"):
        runner.run_analysis(t, "SYN-RUN")
    pp.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(IntegrityError, match="differ from the plan"):
        runner.run_analysis(t, "SYN-RUN", settings=MethodDSettings(resamples=98))


def _faz9b_style_tables(r: dict) -> dict:
    d = r["descriptive"]

    def est(cid: str) -> dict:
        blk = r["primary"].get(cid) or r["secondary"][cid]
        return {"mean": blk["L1"]["estimate"], "positive_seeds": blk["L1"]["seed_level"]["positive"]}

    pmap = {
        "dirsage-sage": "PF3",
        "dirsage_g-dirsage": "PF4",
        "dirsage_g-dirsage_uniform": "S-UNIFORM",
        "ra_dirsage-dirsage_g": "PF5",
        "ra_dirsage-ri_dirsage_g": "PF6",
        "ra_dirsage-sp_dirsage": "PF8",
        "dirsage-xgb": "PF1",
    }
    e2 = d["e2_topology"]["test"]
    t9: dict = {
        "clean_results": {
            a: {k: {"mean": b[k]["mean"]} for k in ("pooled_ap", "macro_snapshot_ap", "roc_auc")}
            for a, b in d["clean"]["by_arm"].items()
        },
        "kendall_tau": {k: d["kendall_tau"][k]["tau"] for k in ("TX-LOCAL", "TX-FULL", "LOCAL-FULL")},
        "e2_topology": {
            m: {
                "real_minus_rewired": {
                    "mean": e2[m]["real_minus_rewired"]["mean"],
                    "positive_seeds": e2[m]["real_minus_rewired"]["positive"],
                }
            }
            for m in ("sage", "dirsage")
        },
        "paired_clean": {k: est(c) for k, c in pmap.items()},
        "robustness_summary": {
            k: {
                "rda": {"mean": v["rda"]["mean"]},
                "mean_perturbed_ap": {"mean": v["mean_perturbed_ap"]["mean"]},
                "clean_ap": {"mean": v["clean_ap"]["mean"]},
                "worst_perturbed_ap": {"mean": v["worst_level_ap_within_type"]["mean"]},
            }
            for k, v in d["robustness"]["summary"].items()
            if "/P" in k
        },
        "paired_robustness": {},
        "temporal": {
            a: {"degradation_pre_minus_post": {"mean": v["degradation_pre_minus_post"]["mean"]}}
            for a, v in d["temporal"]["arms"].items()
        },
    }
    for fs in ("TX", "LOCAL", "FULL"):
        t9[f"ranking_{fs}"] = d["clean"]["rankings"][fs]
    for o in ("sage", "dirsage", "dirsage_g", "ri_dirsage_g", "sp_dirsage"):
        for pt in ("P1", "P2"):
            if (o, pt) == ("dirsage_g", "P2"):
                cid = "PF7"
            elif o == "dirsage_g":
                cid = "S-PF7-P1"
            else:
                cid = f"S-RDA-{pt}-RA-{o}"
            blk = r["primary"].get(cid) or r["secondary"][cid]
            t9["paired_robustness"][f"{pt}/ra_dirsage-{o}"] = {
                "joint_descriptive_criterion": blk["L1"]["joint_descriptive_criterion"]["met"]
            }
    return t9


def test_consistency_audit_against_faz9b_style_tables(syn_run: tuple[Path, dict], tmp_path: Path) -> None:
    root, out = syn_run
    t = _copy(root, tmp_path / "t")
    r = out["results"]
    t9 = _faz9b_style_tables(r)
    path = t / consistency.FAZ9B_TABLES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(t9), encoding="utf-8")
    a = consistency.audit(t, r)
    assert a["faz9b_table_checks"] > 100
    assert a["faz9b_table_discrepancies"] == []
    t9["kendall_tau"]["TX-FULL"] += 0.5
    t9["ranking_TX"] = t9["ranking_TX"][::-1]
    t9["e2_topology"]["sage"]["real_minus_rewired"]["positive_seeds"] = None
    path.write_text(json.dumps(t9), encoding="utf-8")
    bad = consistency.audit(t, r)["faz9b_table_discrepancies"]
    items = {x["item"].split(" (")[0] for x in bad}
    assert {"kendall TX-FULL", "ranking TX", "E2 sage positive seeds"} <= items
