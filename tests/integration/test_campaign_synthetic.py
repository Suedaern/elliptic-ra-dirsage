"""Amendment v1.0.1 acceptance: a complete synthetic HPO campaign through the actual CLI and the
production campaign runner, plus negative end-to-end paths.

The synthetic repository is built by the real Phase 2 / Phase 3 pipelines from a synthetic raw dataset
(49 steps x 4 transactions), gets its own protocol freeze record (`research freeze-build`) and its own git
history, so every production check (freeze verification, provenance, authorisation, ledger, audited adapter,
fold checks) runs unmodified. Real Elliptic data and the real repository's ledger, artifacts and
authorisations are never touched. Synthetic jobs do not count toward the 265-run research budget.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK, main
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = "SYNTH-HPO"


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def commit(root: Path, msg: str) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", msg)


def cli(root: Path, *args: str) -> int:
    return main(["--root", str(root), "research", *args])


@pytest.fixture
def campaign_repo(graph_repo: Path) -> Path:  # noqa: F811
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    GraphPipeline(graph_repo).build()
    shutil.copytree(REPO / "docs", graph_repo / "docs", dirs_exist_ok=True)
    shutil.copy2(REPO / ".gitignore", graph_repo / ".gitignore")
    assert cli(graph_repo, "freeze-build") == EXIT_OK
    git(graph_repo, "init", "-q")
    commit(graph_repo, "synthetic repository")
    return graph_repo


def authorize(root: Path, max_candidates: int) -> None:
    code = cli(
        root,
        "campaign-authorize",
        "--campaign",
        CAMPAIGN,
        "--statement",
        "SYNTHETIC TEST FIXTURE - amendment acceptance",
        "--reference",
        "synthetic",
        "--max-candidates",
        str(max_candidates),
    )
    assert code == EXIT_OK
    commit(root, "authorisation")


@pytest.mark.gpu
def test_synthetic_hpo_campaign_end_to_end(campaign_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = campaign_repo
    assert cli(root, "campaign-plan-validate", "--campaign", CAMPAIGN) == EXIT_OK
    authorize(root, 2)
    assert cli(root, "campaign-dry-run", "--campaign", CAMPAIGN) == EXIT_OK
    assert "'WOULD_EXECUTE': 42" in capsys.readouterr().out
    assert cli(root, "campaign-execute", "--campaign", CAMPAIGN) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 42, out[-3000:]
    assert cli(root, "campaign-status", "--campaign", CAMPAIGN, "--json") == EXIT_OK
    st = json.loads(capsys.readouterr().out)
    assert st["counts"] == {
        "authorized": 42,
        "attempted": 42,
        "completed": 42,
        "failed": 0,
        "aborted": 0,
        "never_attempted": 0,
    }
    # records: devices, fold checks, round trip
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (root / "artifacts/campaigns" / CAMPAIGN).glob("*/*/run_record.json")
    ]
    assert len(recs) == 42
    assert {(r["model_id"], r["device_actual"]) for r in recs} == {
        ("rf", "cpu"),
        ("xgb", "cpu"),
        ("mlp", "cuda"),
        ("sage", "cuda"),
        ("dirsage", "cuda"),
        ("dirsage_g", "cuda"),
        ("ra_dirsage", "cuda"),
    }
    assert {r["fold"] for r in recs} == {"F1", "F2", "F3"}
    assert all(
        r["fold_checks"]["steps_match_frozen_policy"] and r["fold_checks"]["train_val_disjoint"] for r in recs
    )
    assert all(r["roundtrip"]["max_abs_score_diff"] <= 1e-6 for r in recs)
    assert all(r["header"]["context"]["campaign_id"] == CAMPAIGN for r in recs)
    # selection, reuse audit, audit, closure
    assert cli(root, "hpo-select", "--campaign", CAMPAIGN, "--json") == EXIT_OK
    sel = json.loads(capsys.readouterr().out)
    assert set(sel["models"]) == {"rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"}
    assert all(m["status"] == "SELECTED" and len(m["candidates"]) == 2 for m in sel["models"].values())
    assert sel["grants_execution_authorization"] is False
    assert cli(root, "hpo-select", "--campaign", CAMPAIGN) == EXIT_FAILED  # never overwritten
    capsys.readouterr()
    assert cli(root, "reuse-audit", "--campaign", CAMPAIGN, "--json") == EXIT_OK
    reuse = json.loads(capsys.readouterr().out)
    assert reuse["eligible"] == 7, reuse
    commit(root, "selection")
    assert cli(root, "campaign-audit", "--campaign", CAMPAIGN) == EXIT_OK, capsys.readouterr().out
    capsys.readouterr()
    assert (
        cli(root, "campaign-close", "--campaign", CAMPAIGN, "--reason", "synthetic campaign complete")
        == EXIT_OK
    )
    capsys.readouterr()
    assert cli(root, "campaign-dry-run", "--campaign", CAMPAIGN) == EXIT_OK
    assert "REVOKED" in capsys.readouterr().out


# ---------------------------------------------------------------- negative end-to-end paths
def reseal(root: Path, **changes: Any) -> None:
    from elliptic_gnn.experiments.campaign_runner import authorization_path, load_campaign_authorization
    from elliptic_gnn.training.campaign_authorization import seal_campaign

    auth = load_campaign_authorization(root, CAMPAIGN)
    assert auth is not None
    new = seal_campaign(auth.model_dump(mode="python") | changes)
    authorization_path(root, CAMPAIGN).write_text(json.dumps(new.model_dump(mode="json")), encoding="utf-8")


@pytest.mark.gpu
def test_negative_campaign_paths(campaign_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from datetime import UTC, datetime, timedelta

    import elliptic_gnn.experiments.campaign_runner as cr
    from elliptic_gnn.experiments.hpo_campaign import (
        aggregate,
        hpo_specs,
        reuse_audit,
        write_selection_manifest,
    )
    from elliptic_gnn.training.engine import TrainingFailureError

    root = campaign_repo
    calls: list[str] = []

    def spy(*a: Any, **k: Any) -> Any:
        calls.append("called")
        raise AssertionError("an unauthorised request reached the training body")

    rf = [s for s in hpo_specs(root, CAMPAIGN) if s.job.model_id == "rf" and s.candidate_id == "RF-C1"]
    job0, job1 = rf[0].job.job_id, rf[1].job.job_id  # F1 and F2 of the first candidate
    code, out = cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)
    assert out["code"] == "NO_CAMPAIGN_AUTHORIZATION" and not calls
    authorize(root, 1)
    with pytest.raises(ValueError, match="schema v2 requires"):
        reseal(root, source_fingerprint=None)
    future = datetime.now(tz=UTC) + timedelta(days=1)
    cases = {
        "PROTOCOL_HASH": {"protocol_freeze_sha256": "a" * 64},
        "MATRIX_HASH": {"matrix_sha256": "b" * 64},
        "SOURCE_FINGERPRINT": {"source_fingerprint": "c" * 64},
        "ENVIRONMENT": {"environment_fingerprint": "d" * 64},
        "CONFIG_HASH": {"job_config_hashes": None},
        "FOLD": {"allowed_folds": ["F9"]},
        "FEATURE_SET": {"allowed_feature_sets": ["FULL"]},
        "SEED": {"allowed_seeds": [7]},
        "DEVICE": {"job_devices": None},
        "EXPIRED": {"issued_at": future, "expires_at": future + timedelta(hours=1)},
        "LEGACY_SCHEMA": {"schema_id": "campaign-authorization/v1"},
    }
    from elliptic_gnn.experiments.campaign_runner import authorization_path, load_campaign_authorization

    original = authorization_path(root, CAMPAIGN).read_text(encoding="utf-8")
    auth = load_campaign_authorization(root, CAMPAIGN)
    assert auth is not None
    for code_expected, change in cases.items():
        if change.get("job_config_hashes", 1) is None:
            change = {"job_config_hashes": dict.fromkeys(auth.job_config_hashes, "e" * 64)}
        if change.get("job_devices", 1) is None:
            change = {
                "job_devices": {k: ("cuda" if v == "cpu" else "cpu") for k, v in auth.job_devices.items()}
            }
        reseal(root, **change)
        commit(root, f"negative {code_expected}")
        _, out = cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)
        assert out.get("code") == code_expected, (code_expected, out)
        authorization_path(root, CAMPAIGN).write_text(original, encoding="utf-8")
        commit(root, "restore")
    _, out = cr.run_campaign_job(root, CAMPAIGN, "HPO-B:rf:TX:F1:s42:not-a-job:clean:hpo", body=spy)
    assert out["code"] == "JOB" and not calls
    # tampered on disk without re-sealing
    data = json.loads(original)
    data["max_training_runs"] = 999
    authorization_path(root, CAMPAIGN).write_text(json.dumps(data), encoding="utf-8")
    commit(root, "tamper")
    assert cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)[1]["code"] == "TAMPERED"
    authorization_path(root, CAMPAIGN).write_text(original, encoding="utf-8")
    commit(root, "restore")
    # dirty source: refused by the guard (fingerprint) or by provenance, before any ledger record
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "dirty.py").write_text("x = 1\n", encoding="utf-8")
    _, out = cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)
    assert out["code"] == "SOURCE_FINGERPRINT"
    git(root, "add", "-A")  # staged but uncommitted: still dirty for provenance
    (root / "src" / "dirty.py").unlink()
    git(root, "add", "-A")
    (root / "configs" / "extra.yaml").write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(Exception, match="configuration changes"):
        cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)
    (root / "configs" / "extra.yaml").unlink()
    assert not calls
    # completed job, duplicate, failed job, no retry
    assert cr.run_campaign_job(root, CAMPAIGN, job0)[0] == cr.EXIT_COMPLETED
    assert cr.run_campaign_job(root, CAMPAIGN, job0, body=spy)[1]["code"] == "DUPLICATE"

    def fail(*a: Any, **k: Any) -> Any:
        raise TrainingFailureError("synthetic non-finite loss")

    code, out = cr.run_campaign_job(root, CAMPAIGN, job1, body=fail)
    assert code == cr.EXIT_JOB_FAILURE and out["kind"] == "TRAINING_FAILURE"
    assert cr.run_campaign_job(root, CAMPAIGN, job1, body=spy)[1]["code"] == "NOT_RETRIED"
    # interrupted campaign: only never-attempted jobs are started
    fake = [sys.executable, "-c", "import sys; sys.exit(0)"]
    res = cr.execute_campaign(root, CAMPAIGN, command=fake, log=lambda m: None)
    st = {r["job_id"]: r["status"] for r in res}
    assert st[job0] == "ALREADY_COMPLETED" and st[job1] == "NOT_RETRIED"
    # the fake child exits 0 without a ledger record: exit code and ledger disagree -> systemic stop
    assert len(res) == 3 and res[2]["status"] == "FAILED_SYSTEMIC"
    # job-count overflow
    reseal(root, max_training_runs=2)
    commit(root, "limit")
    job2 = next(
        s.job.job_id
        for s in hpo_specs(root, CAMPAIGN)
        if s.job.model_id == "xgb" and s.candidate_id == "XGB-C1"
    )
    assert cr.run_campaign_job(root, CAMPAIGN, job2, body=spy)[1]["code"] == "TRAINING_COUNT"
    authorization_path(root, CAMPAIGN).write_text(original, encoding="utf-8")
    commit(root, "restore")
    # incomplete candidate folds and corrupted artifact -> ineligible, never averaged
    agg = aggregate(root, CAMPAIGN)
    assert agg["jobs"][job0]["status"] == "COMPLETED" and agg["jobs"][job1]["status"] == "FAILED"
    run_dir = next((root / "artifacts/campaigns" / CAMPAIGN).glob(f"*_rf_{rf[0].job.fold}_*/*"))
    ck = next(run_dir.glob("model.pkl"))
    ck.write_bytes(b"corrupted")
    assert aggregate(root, CAMPAIGN)["jobs"][job0]["status"] == "INTEGRITY_FAILED"
    _, body = write_selection_manifest(root, CAMPAIGN)
    assert (
        body["models"]["rf"]["status"] == "SELECTION_FAILED"
        and body["models"]["rf"]["selected_candidate"] is None
    )
    reuse = reuse_audit(root, CAMPAIGN)
    assert reuse["models"]["rf"]["status"] == "INELIGIBLE" and reuse["eligible"] == 0
    # final test is never a campaign scope
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError, CampaignGuard

    a = load_campaign_authorization(root, CAMPAIGN)
    with pytest.raises(CampaignAuthorizationError, match="SCOPE"):
        CampaignGuard(
            a, cr.campaign_context(root, _ledger(root), hpo_specs(root, CAMPAIGN), cr.campaign_hashes(root))
        ).authorize_request("final_test")
    assert not calls


def _ledger(root: Path) -> Any:
    from elliptic_gnn.infrastructure.ledger import Ledger

    return Ledger(root / "artifacts/manifests/ledger.sqlite")


@pytest.mark.gpu
def test_in_process_jobs_all_families(campaign_repo: Path) -> None:
    """One job per model family through the production child function in-process (job-body coverage)."""
    import elliptic_gnn.experiments.campaign_runner as cr
    from elliptic_gnn.experiments.hpo_campaign import audit_campaign, hpo_specs, plan_readiness

    root = campaign_repo
    rep = plan_readiness(root, CAMPAIGN)
    assert rep["passed"] and rep["freeze_record"] == "present"
    authorize(root, 1)
    seen = set()
    for s in hpo_specs(root, CAMPAIGN):
        if (
            s.candidate_id
            and s.candidate_id.endswith("-C1")
            and s.job.fold == "F2"
            and s.job.model_id not in seen
        ):
            code, out = cr.run_campaign_job(root, CAMPAIGN, s.job.job_id)
            assert code == cr.EXIT_COMPLETED, out
            seen.add(s.job.model_id)
    assert seen == {"rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"}
    st = cr.campaign_status(root, CAMPAIGN)
    assert st["counts"]["completed"] == 7 and st["counts"]["never_attempted"] == 14
    rep = audit_campaign(root, CAMPAIGN)
    assert rep["checks"]["artifacts"]["passed"] and rep["checks"]["ledger"]["passed"], rep
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (root / "artifacts/campaigns" / CAMPAIGN).glob("*/*/run_record.json")
    ]
    xgb = next(r for r in recs if r["model_id"] == "xgb")
    assert xgb["extra"]["xgb"]["passed"] and xgb["device_actual"] == "cpu"
    ra = next(r for r in recs if r["model_id"] == "ra_dirsage")
    assert (
        ra["gates"]["validation"]["passed"]
        and ra["fold_checks"]["proxy_scaler_fitted_on_training_snapshots_only"]
    )
