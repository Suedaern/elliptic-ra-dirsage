"""Phase 6A execution readiness: plan, pilot plan, pilot authorisation, executor, HPO candidates, adapters and
readiness sentinels. Synthetic fixtures only (no real authorisation is created)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from elliptic_gnn.config.loader import load_matrix
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import plan as plan_mod
from elliptic_gnn.experiments.executor import dry_run, execute_synthetic, gpu_diagnostics
from elliptic_gnn.experiments.hpo_candidates import (
    APPROVED_COUNTS,
    NEURAL_LEVELS,
    candidate_lists,
    differences_from_current,
)
from elliptic_gnn.experiments.pilot import PilotPlan, load_pilot_plan
from elliptic_gnn.experiments.plan import build_plan, load_plan, reuse_allowed
from elliptic_gnn.models.adapter import AdapterRequest, ExpectedIdentity, SyntheticArtifactSource, build_fold
from elliptic_gnn.models.pipeline_source import rebuild_feature_scaler, rebuild_proxy_scaler
from elliptic_gnn.training.architecture_sentinels import synthetic_proxy_fold
from elliptic_gnn.training.authorization import (
    AUTHORIZED_REQUESTS,
    TrainingNotAuthorizedError,
    active_grant,
    assert_fold_allowed,
)
from elliptic_gnn.training.engine import TrainingFailureError
from elliptic_gnn.training.pilot_authorization import PilotAuthorization, PilotAuthorizationError, PilotGuard
from elliptic_gnn.training.readiness_sentinels import (
    FIXED_NOW,
    fixture_authorization,
    fixture_context,
    readiness_sentinels,
)

MATRIX = Path("configs/experiments/experiment_matrix_draft.yaml")


@pytest.fixture(scope="module")
def plan():  # type: ignore[no-untyped-def]
    return load_plan(Path(__file__).resolve().parents[2])


def test_plan_counts_and_identities(plan) -> None:  # type: ignore[no-untyped-def]
    s = plan.summary()
    assert (s["training_jobs"], s["reuse_jobs"], s["inference_jobs_development"]) == (265, 7, 549)
    assert s["training_by_experiment"]["E-UNI"] == 5 and s["training_by_stage"] == {
        "pilot": 10,
        "hpo": 132,
        "dev": 123,
    }
    assert s["final_eligible_checkpoints"] == 130 and s["inference_only_test_phase9_locked"] == 670
    train = plan.by_operation("train")
    assert all(j.device == ("cpu" if j.model_id in ("rf", "xgb") else "cuda") for j in train)
    uni = [j for j in train if j.model_id == "dirsage_uniform"]
    assert {j.config_ref for j in uni} == {"inherits:dirsage_g"} and {j.seed for j in uni} == {
        42,
        123,
        2026,
        3407,
        5678,
    }
    assert all(j.depends_on == ("selection:dirsage_g",) for j in uni)
    topo = [j for j in train if j.experiment_id == "E2-TOPO"]
    assert all(any("D-61" in d for d in j.depends_on) for j in topo)
    assert plan.plan_sha256 == load_plan(Path(__file__).resolve().parents[2]).plan_sha256  # deterministic
    assert plan.job(train[0].job_id) is train[0]
    with pytest.raises(KeyError):
        plan.job("nope")
    assert {j.required_authorization for j in train} == {"pilot", "hpo", "main_experiment"}


def test_plan_duplicate_and_count_checks(repo_root: Path) -> None:
    m = load_matrix(repo_root / MATRIX)
    bad = m.model_copy(update={"totals": m.totals.model_copy(update={"training_runs": 264})})
    with pytest.raises(IntegrityError, match="training jobs"):
        build_plan(bad)
    p = build_plan(m)
    j = p.by_operation("train")[0]
    p.jobs.append(replace(j, job_id=j.job_id + "-copy"))
    with pytest.raises(IntegrityError, match="duplicate training jobs"):
        plan_mod._validate(
            p, m.model_copy(update={"totals": m.totals.model_copy(update={"training_runs": 266})})
        )
    p.jobs.append(j)
    with pytest.raises(IntegrityError, match="duplicate job IDs"):
        plan_mod._validate(
            p, m.model_copy(update={"totals": m.totals.model_copy(update={"training_runs": 267})})
        )


def test_reuse_requires_exact_provenance() -> None:
    keys = ("model_id", "feature_set", "fold", "config_hash", "graph_variant", "dataset_manifest_sha256",
            "graph_artifact_root")  # fmt: skip
    a = dict.fromkeys(keys, "x") | {"seed": 42}
    assert reuse_allowed(a, dict(a))
    assert not reuse_allowed(a, {**a, "config_hash": "y"})
    assert not reuse_allowed({**a, "dataset_manifest_sha256": None}, {**a, "dataset_manifest_sha256": None})


def test_pilot_plan_validation(repo_root: Path, plan) -> None:  # type: ignore[no-untyped-def]
    p = load_pilot_plan(repo_root)
    assert p.check_against(plan) == [] and len(p.runs) == 10 and p.data_scope.validation_steps[1] == 34
    raw = yaml.safe_load(
        (repo_root / "configs/experiments/pilot_plan_draft.yaml").read_text(encoding="utf-8")
    )
    for mutate, msg in (
        (lambda d: d.update(training_budget=9), "budgets"),
        (lambda d: d["data_scope"].update(validation_steps=[29, 35]), "locked test"),
        (lambda d: d["runs"][0].update(device="cuda"), "CPU"),
        (lambda d: d["limits"].update(retries=1), "retried"),
    ):
        d = copy.deepcopy(raw)
        mutate(d)
        with pytest.raises(ValidationError, match=msg):
            PilotPlan.model_validate(d)
    d = copy.deepcopy(raw)
    d["runs"][9]["model"] = "sage"
    assert PilotPlan.model_validate(d).check_against(plan)
    assert PilotPlan.model_validate(d).plan_sha256 != p.plan_sha256


def test_pilot_guard_all_paths(repo_root: Path, plan) -> None:  # type: ignore[no-untyped-def]
    pilot = load_pilot_plan(repo_root)
    sha = pilot.plan_sha256
    auth = fixture_authorization(sha, pilot.allowed_models())
    pil = next(j for j in plan.jobs if j.experiment_id == "PIL")
    g = PilotGuard(auth, fixture_context(sha), clock=lambda: FIXED_NOW)
    grant = g.authorize_job(pil)
    assert grant.job_id == pil.job_id and grant.authorization_sha256 == auth.authorization_sha256

    def code(guard: PilotGuard, job=pil) -> str:  # type: ignore[no-untyped-def]
        with pytest.raises(PilotAuthorizationError) as e:
            guard.authorize_job(job)
        return e.value.code

    assert code(PilotGuard(None, fixture_context(sha))) == "NO_PILOT_AUTHORIZATION"
    revoked = fixture_authorization(sha, pilot.allowed_models(), revoked=True)
    assert code(PilotGuard(revoked, fixture_context(sha), clock=lambda: FIXED_NOW)) == "REVOKED"
    assert (
        code(PilotGuard(auth, fixture_context(sha), clock=lambda: FIXED_NOW - timedelta(days=1))) == "EXPIRED"
    )
    tampered = PilotAuthorization.model_validate({**auth.model_dump(), "allowed_seeds": [42, 7]})
    assert code(PilotGuard(tampered, fixture_context(sha), clock=lambda: FIXED_NOW)) == "TAMPERED"
    assert code(PilotGuard(auth, fixture_context("0" * 64), clock=lambda: FIXED_NOW)) == "PLAN_HASH"
    narrow = fixture_authorization(sha, ["rf"])
    assert (
        code(PilotGuard(narrow, fixture_context(sha), clock=lambda: FIXED_NOW), replace(pil, model_id="mlp"))
        == "MODEL"
    )
    inf = replace(pil, operation="inference")
    assert code(
        PilotGuard(auth, fixture_context(sha, consumed_inference_evals=2), clock=lambda: FIXED_NOW), inf
    ) == ("INFERENCE_COUNT")
    with pytest.raises(PilotAuthorizationError, match="SCOPE"):
        g.authorize_request("hpo")
    g.authorize_request("pilot")
    with pytest.raises(ValidationError):
        fixture_authorization(sha, pilot.allowed_models(), approved_by_user=False)


def test_active_grant_controls_development_folds(repo_root: Path, plan) -> None:  # type: ignore[no-untyped-def]
    pilot = load_pilot_plan(repo_root)
    auth = fixture_authorization(pilot.plan_sha256, pilot.allowed_models())
    pil = next(j for j in plan.jobs if j.experiment_id == "PIL")
    grant = PilotGuard(auth, fixture_context(pilot.plan_sha256), clock=lambda: FIXED_NOW).authorize_job(pil)
    f = synthetic_proxy_fold(seed=8)
    dev = replace(f, provenance="development", provenance_id="dev-fixture", dataset_manifest_sha256="d" * 64,
                  graph_artifact_root="artifacts/graphs/synthetic")  # fmt: skip
    with pytest.raises(TrainingNotAuthorizedError):
        assert_fold_allowed(dev)
    with active_grant(grant):
        assert_fold_allowed(dev)  # matching grant: allowed (synthetic fixture fold only)
        assert_fold_allowed(dev, inference=True)
        with pytest.raises(TrainingNotAuthorizedError):
            assert_fold_allowed(replace(dev, dataset_manifest_sha256="f" * 64))
        with pytest.raises(TrainingNotAuthorizedError):
            assert_fold_allowed(
                replace(
                    dev,
                    fold="F1",
                    proxy_scaler=None,
                    snapshots=tuple(
                        replace(s, proxies=None, proxy_source_sha256=None) for s in dev.snapshots
                    ),
                )
            )
    with pytest.raises(TrainingNotAuthorizedError):
        assert_fold_allowed(dev)
    assert frozenset({"synthetic_test", "adapter_validation"}) == AUTHORIZED_REQUESTS


def test_executor_dry_run_and_failures(plan, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    d = dry_run(plan, stage="hpo")
    assert (
        d["jobs"] == 132
        and d["decisions"] == {"HPO_NOT_AUTHORIZED": 132}
        and d["ledger_records_written"] == 0
    )
    pil = [j for j in plan.jobs if j.experiment_id == "PIL"]
    out = execute_synthetic(pil[:2], tmp_path)
    assert [r["status"] for r in out] == ["COMPLETED", "COMPLETED"]

    def fail(model, fold):  # type: ignore[no-untyped-def]
        raise TrainingFailureError("non-finite loss (synthetic injection)")

    def oom(model, fold):  # type: ignore[no-untyped-def]
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic injection)")

    r1 = execute_synthetic([pil[2]], tmp_path / "f", fit_hook=fail)[0]
    r2 = execute_synthetic([pil[3]], tmp_path / "o", fit_hook=oom)[0]
    assert (r1["status"], r1["failure"], r2["failure"]) == ("FAILED", "TRAINING_FAILURE", "OUT_OF_MEMORY")
    assert not r1["retried"] and not r2["retried"]
    failure_files = list((tmp_path / "o").glob("*/failure.txt"))
    assert failure_files and "OUT_OF_MEMORY" in failure_files[0].read_text(encoding="utf-8")
    assert "cuda" in gpu_diagnostics()
    guard = PilotGuard(
        fixture_authorization("0" * 64, ["rf"]), fixture_context("0" * 64), clock=lambda: FIXED_NOW
    )
    d2 = dry_run(plan, stage="pilot", guard=guard)
    assert d2["decisions"] == {"AUTHORIZED_PILOT": 1, "MODEL": 9}


def test_hpo_candidates() -> None:
    c = candidate_lists()
    assert c == candidate_lists() and c["candidates_sha256"] != candidate_lists(seed=7)["candidates_sha256"]
    for key in ("gnn_shared", "mlp"):
        rows = c[key]
        assert len(rows) == APPROVED_COUNTS[key if key == "mlp" else "gnn_shared"]
        assert len({tuple(r.values()) for r in rows}) == len(rows)
        for dim, levels in NEURAL_LEVELS.items():
            assert sorted([r[dim] for r in rows], key=str) == sorted(levels * 2, key=str)
    assert len(c["rf"]) == 6 and len(c["xgb"]) == 8
    assert len({json.dumps(x, sort_keys=True) for x in c["xgb"]}) == 8
    assert any("AdamW" in d for d in differences_from_current())


def test_adapter_purposes_and_float64_path() -> None:
    f = synthetic_proxy_fold(seed=9)
    exp = ExpectedIdentity(None, f.preprocessing_hash, f.proxy_scaler_hash)

    class F64(SyntheticArtifactSource):
        def standardized_features64(self, fold: str, fs: str, step: int) -> np.ndarray:
            return self._snap(step).x.astype(np.float64)

    out = build_fold(F64(f), AdapterRequest("F3", "TX", perturbation=("P2", 0.25, 101)), exp)
    assert all(np.isfinite(s.proxies).all() for s in out.snapshots)  # type: ignore[union-attr]
    dev = F64(f, dataset_manifest_sha256="d" * 64, graph_artifact_root="artifacts/graphs/x")
    dev.provenance = "development"
    with pytest.raises(TrainingNotAuthorizedError):
        build_fold(dev, AdapterRequest("F3", "TX"), replace(exp, dataset_manifest_sha256="d" * 64))
    fd = build_fold(
        dev,
        AdapterRequest("F3", "TX", purpose="adapter_validation"),
        replace(exp, dataset_manifest_sha256="d" * 64),
    )
    assert not fd.synthetic and fd.dataset_manifest_sha256 == "d" * 64


def test_scaler_rebuild_refuses_wrong_hash() -> None:
    f = synthetic_proxy_fold(seed=1)
    ps = f.proxy_scaler
    assert ps is not None
    summary = ps.summary()
    assert rebuild_proxy_scaler(summary).scaler_hash == ps.scaler_hash
    with pytest.raises(IntegrityError, match="does not reproduce"):
        rebuild_proxy_scaler({**summary, "proxy_scaler_hash": "0" * 64})
    from elliptic_gnn.graphs.preprocessing import fit_feature_scaler

    blocks = {t: (np.arange(5) + 10 * t, np.random.default_rng(t).normal(size=(5, 3))) for t in (1, 2)}
    sc = fit_feature_scaler(blocks, fold="F3", feature_set="TX", columns=(2, 3, 4), train_steps=(1, 2),
                            dataset_manifest_sha256="d" * 64)  # fmt: skip
    rec = sc.full_record()
    assert rebuild_feature_scaler(rec).scaler_hash == sc.scaler_hash
    with pytest.raises(IntegrityError, match="does not reproduce"):
        rebuild_feature_scaler({**rec, "mean": [0.0, 0.0, 0.0]})


def test_readiness_sentinels_all_pass(repo_root: Path) -> None:
    res = readiness_sentinels(repo_root)
    assert len(res) == 14
    failed = {k: v for k, v in res.items() if not v["passed"]}
    assert not failed, failed


def test_device_transfer_measurement_without_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from elliptic_gnn.models import adapter_validation as av

    f = synthetic_proxy_fold(seed=12)
    if torch.cuda.is_available():
        r = av._device_transfer(f)
        assert r["cuda"] and r["allocated_bytes"] > 0 and r["device_total_bytes"] > r["allocated_bytes"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert av._device_transfer(f) == {"cuda": False}
