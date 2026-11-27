"""FAZ 6C coverage remediation: failure, refusal and accounting paths of the pilot runner, audit and analysis,
the freeze sentinels and the determinism benchmark. Synthetic fixtures only (fake development source from the
Phase 6B rehearsal; temporary repository, ledger and authorisation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import elliptic_gnn.experiments.pilot_runner as pr
from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity
from elliptic_gnn.training.engine import TrainingFailureError
from tests.integration.test_phase6b_pilot import make_fake_repo

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_fake_repo(tmp_path, monkeypatch)


AUTH = "SYNTHETIC TEST FIXTURE - coverage only"


def _authorize(root: Path) -> None:
    pr.create_authorization(root, AUTH, expected_plan_prefix="")


@pytest.mark.parametrize(
    ("exc", "kind", "code"),
    [
        (torch.cuda.OutOfMemoryError("synthetic OOM"), "OUT_OF_MEMORY", pr.EXIT_JOB_FAILURE),
        (TrainingFailureError("non-finite loss"), "TRAINING_FAILURE", pr.EXIT_JOB_FAILURE),
        (IntegrityError("bad hash"), "INTEGRITY_FAILURE", pr.EXIT_SYSTEMIC),
        (RuntimeError("unexpected"), "EXECUTION_ERROR", pr.EXIT_SYSTEMIC),
    ],
)
def test_failures_are_recorded_and_never_retried(
    fake_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    kind: str,
    code: int,
) -> None:
    root = fake_repo
    _authorize(root)

    def boom(*a: Any, **k: Any) -> Any:
        raise exc

    monkeypatch.setattr(pr, "_train_body", boom)
    rc, out = pr.run_job(root, "run-03")
    assert rc == code and out["status"] == "FAILED" and out["kind"] == kind
    failure = json.loads(
        next((root / pr.PILOT_ROOT / "run-03_mlp").glob("*/failure.json")).read_text("utf-8")
    )
    assert failure["failure_kind"] == kind and failure["retried"] is False and "gpu" in failure
    with Ledger(root / pr.LEDGER_FILE) as led:
        assert [a.status.value for a in led.attempts()] == ["FAILED"]
    rc2, out2 = pr.run_job(root, "run-03")
    assert rc2 == pr.EXIT_SYSTEMIC and out2["code"] == "NOT_RETRIED"
    assert not (root / pr.PILOT_ROOT / pr.LOCK_NAME).exists()


def test_preflight_failure_writes_no_ledger_record(fake_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo
    _authorize(root)
    monkeypatch.setitem(pr.PREFLIGHT_MIN, "ram_available_bytes", 1 << 60)
    monkeypatch.setitem(pr.PREFLIGHT_MIN, "disk_free_bytes", 1 << 60)
    monkeypatch.setitem(pr.PREFLIGHT_MIN, "vram_free_bytes", 1 << 60)
    rc, out = pr.run_job(root, "run-04")
    assert rc == pr.EXIT_SYSTEMIC and out["status"] == "PREFLIGHT_FAILED"
    assert {
        "available RAM below the minimum",
        "free disk below the minimum",
        "free VRAM below the minimum",
    } <= set(out["preflight"]["problems"])
    assert not (root / pr.LEDGER_FILE).exists() or Ledger(root / pr.LEDGER_FILE).attempts() == []


def test_preflight_without_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = pr.pilot_jobs(ROOT)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = pr.preflight(tmp_path, jobs[2], tmp_path / "x")
    assert "CUDA required but not available (no CPU fallback)" in out["problems"]


def test_unknown_job_and_concurrent_execution(fake_repo: Path) -> None:
    root = fake_repo
    with pytest.raises(IntegrityError, match="unknown pilot job"):
        pr.run_job(root, "run-99")
    _authorize(root)
    lock = root / pr.PILOT_ROOT / pr.LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("1", encoding="utf-8")
    with pytest.raises(IntegrityError, match="another pilot job"):
        pr.run_job(root, "run-01")


def test_campaign_exit_codes(fake_repo: Path) -> None:
    root = fake_repo
    _authorize(root)
    job_fail = [sys.executable, "-c", "import sys; sys.exit(10)"]
    res = pr.execute_pilot(root, command=job_fail, log=lambda m: None)
    assert [r["status"] for r in res[:10]] == ["FAILED_JOB"] * 10
    assert all(r["status"] == "SKIPPED_DEPENDENCY_NOT_COMPLETED" for r in res[10:])
    systemic = [sys.executable, "-c", "import sys; sys.exit(20)"]
    res2 = pr.execute_pilot(root, command=systemic, log=lambda m: None)
    assert res2[0]["status"] == "FAILED_SYSTEMIC" and len(res2) == 1
    progress = (root / pr.PILOT_ROOT / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(progress) == 11


def test_campaign_skips_completed_and_failed_jobs(fake_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo
    _authorize(root)
    assert pr.run_job(root, "run-01")[0] == pr.EXIT_COMPLETED
    monkeypatch.setattr(pr, "_train_body", lambda *a, **k: (_ for _ in ()).throw(TrainingFailureError("x")))
    assert pr.run_job(root, "run-02")[0] == pr.EXIT_JOB_FAILURE
    ok = [sys.executable, "-c", "import sys; sys.exit(0)"]
    res = pr.execute_pilot(root, command=ok, log=lambda m: None)
    assert res[0]["status"] == "ALREADY_COMPLETED"
    assert res[1]["status"] == "NOT_RETRIED" and res[1]["prior"] == ["FAILED"]
    summary = pr.summarise_pilot(root)
    assert summary["consumed_training_runs"] == 2 and summary["completed_jobs"] == [
        pr.pilot_jobs(root)[0].job.job_id
    ]


def test_authorisation_closure_errors(fake_repo: Path) -> None:
    root = fake_repo
    with pytest.raises(IntegrityError, match="no pilot authorisation"):
        pr.close_authorization(root, "nothing to close")
    with pytest.raises(IntegrityError, match="approved prefix"):
        pr.create_authorization(root, AUTH, expected_plan_prefix="ffff")
    _authorize(root)
    path = root / pr.AUTH_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["max_training_runs"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IntegrityError, match="re-sealing"):
        pr.close_authorization(root, "tampered")


def test_ledger_context_rejects_foreign_pilot_attempts(fake_repo: Path) -> None:
    root = fake_repo
    jobs = pr.pilot_jobs(root)
    assert pr.current_context(root, jobs).consumed_training_runs == 0  # no ledger -> nothing consumed
    with Ledger(root / pr.LEDGER_FILE) as led:
        dev = {"stage": Stage.DEV, "model_id": "rf", "feature_set": "TX", "fold": "F3", "seed": 42}
        led.plan(RunIdentity(experiment_id="DEV-X", config_hash="c" * 64, **dev))
        assert (
            pr.ledger_context(root, led, jobs).consumed_training_runs == 0
        )  # non-pilot stages are not counted
        led.plan(RunIdentity(experiment_id="PIL", config_hash="c" * 64, **(dev | {"stage": Stage.PILOT})))
        with pytest.raises(IntegrityError, match="not an approved pilot job"):
            pr.ledger_context(root, led, jobs)
    from elliptic_gnn.experiments.pilot_audit import audit_pilot

    rep = audit_pilot(root)
    assert not rep["passed"] and not rep["checks"]["ledger_integrity"]["passed"]
    assert not rep["checks"]["authorization"]["passed"]  # no authorisation file


def test_perturbation_requires_completed_source(fake_repo: Path) -> None:
    root = fake_repo
    _authorize(root)
    rc, out = pr.run_job(root, "eval-1")
    assert rc == pr.EXIT_SYSTEMIC and out["kind"] == "INTEGRITY_FAILURE"


def test_pilot_plan_integrity_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from elliptic_gnn.experiments.pilot import load_pilot_plan

    plan = load_pilot_plan(ROOT)
    bad_device = plan.model_copy(update={"runs": [r.model_copy(update={"device": "cpu"}) if r.run == 3 else r
                                                  for r in plan.runs]})  # fmt: skip
    monkeypatch.setattr(pr, "load_pilot_plan", lambda root: bad_device)
    with pytest.raises(IntegrityError):
        pr.pilot_jobs(ROOT)
    bad_inf = plan.model_copy(
        update={"inference": [i.model_copy(update={"model": "sage"}) for i in plan.inference]}
    )
    monkeypatch.setattr(pr, "load_pilot_plan", lambda root: bad_inf)
    with pytest.raises(IntegrityError, match="model differs"):
        pr.pilot_jobs(ROOT)


def test_git_state_and_clean_helpers() -> None:
    g = pr._git(ROOT)
    assert g["available"] and isinstance(g["porcelain"], list)
    assert pr._clean({"p": Path("a"), "t": (1,)}) == {"p": "a", "t": [1]}


def test_analysis_handles_unattempted_and_failed_jobs(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import elliptic_gnn.experiments.pilot_analysis as pa

    root = fake_repo
    _authorize(root)
    monkeypatch.setattr(pr, "_train_body", lambda *a, **k: (_ for _ in ()).throw(TrainingFailureError("nan")))
    pr.run_job(root, "run-01")
    recs = pa.load_records(root)
    assert recs["run-01"]["ledger_status"] == "FAILED" and recs["run-02"]["status"] == "NOT_ATTEMPTED"
    table = pa.run_table(recs)
    assert table[0]["failure"] and table[0]["status"] == "FAILED"
    assert pa.determinism(recs)["status"] == "NOT_ASSESSABLE"


def test_freeze_sentinels_pass() -> None:
    from elliptic_gnn.training.freeze_sentinels import run_freeze_sentinels

    res = run_freeze_sentinels(ROOT)
    assert len(res) == 13 and all(v["passed"] for v in res.values()), res


def test_determinism_benchmark_small(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import elliptic_gnn.experiments.determinism as dt

    monkeypatch.setattr(dt, "SIZE", {"n_train": 3, "n_val": 2, "nodes": 60, "dim": 21})
    rep = dt.run_mode("default", epochs=2, hiddens=(8,), models=("mlp", "ra_dirsage"))
    assert rep["results"]["mlp/h8"]["supported"] and "median_wall_s" in rep["results"]["ra_dirsage/h8"]
    det = dt.run_mode("deterministic", epochs=2, hiddens=(8,), models=("mlp",))
    r = det["results"]["mlp/h8"]
    # in-process the cuBLAS workspace variable may be missing (assess() runs each mode in a fresh process)
    assert det["deterministic_algorithms"] and (
        r.get("params_identical") or "CUBLAS" in (r.get("error") or "")
    )
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    broken = dt.run_mode("default", epochs=2, hiddens=(8,), models=("not_a_model",))
    assert broken["results"]["not_a_model/h8"]["supported"] is False

    def fake_run(cmd: list[str], env: dict[str, str], check: bool) -> None:
        mode = cmd[cmd.index("--mode") + 1]
        out = Path(cmd[cmd.index("--out") + 1])
        payload = {"results": {"m/h8": {"supported": True, "params_identical": mode == "deterministic",
                                        "max_abs_prediction_diff": 0.0 if mode == "deterministic" else 1e-6,
                                        "median_wall_s": 1.0, "peak_reserved_bytes": 10}}}  # fmt: skip
        assert (env.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8") == (mode == "deterministic")
        out.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(dt.subprocess, "run", fake_run)
    res = dt.assess(tmp_path, epochs=1)
    assert res["decision"]["decision"] == "ENABLE_DETERMINISTIC_MODE"
    assert (tmp_path / "determinism_assessment.json").is_file()


def test_freeze_sentinel_without_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.config.freeze as fz
    from elliptic_gnn.training.freeze_sentinels import run_freeze_sentinels

    monkeypatch.setattr(fz, "FREEZE_MANIFEST", tmp_path / "absent.json")
    res = run_freeze_sentinels(ROOT)
    assert (
        res["F1_freeze_manifest_verifies"]["passed"]
        and "no freeze manifest" in res["F1_freeze_manifest_verifies"]["detail"]
    )


def test_projection_parameters(fake_repo: Path) -> None:
    import elliptic_gnn.experiments.pilot_analysis as pa

    root = fake_repo
    _authorize(root)
    for number in [f"run-{i:02d}" for i in range(1, 11)] + ["eval-1", "eval-2"]:
        assert pr.run_job(root, number)[0] == pr.EXIT_COMPLETED
    recs = pa.load_records(root)
    base = pa.projection(root, recs)
    ratios = {"ra_dirsage": 1.5}
    p300 = pa.projection(root, recs, max_epochs=300, h128_runtime_ratio=ratios)
    det = pa.projection(root, recs, max_epochs=300, h128_runtime_ratio=ratios, neural_training_factor=4.0)
    assert p300["total_s"]["central_s"] == pytest.approx(base["total_s"]["central_s"])
    assert det["total_s"]["central_s"] > p300["total_s"]["central_s"]
    assert det["total_s"]["conservative_s"] > p300["total_s"]["conservative_s"]
    assert det["total_s"]["lower_s"] >= p300["total_s"]["lower_s"]
