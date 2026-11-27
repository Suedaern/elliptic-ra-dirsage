"""Amendment v1.0.2 acceptance: a synthetic continuation campaign through the production runner and the CLI.

Simulated sequence (synthetic graphs only; the real repository, ledger and authorisations are never touched):

1. an initial "v1.0.1" campaign under its own freeze record with completed jobs, one failed numerical
   validation attempt (artifacts written, run record absent: the J125 pattern) and never-attempted jobs;
2. revocation of the initial authorisation;
3. an implementation version transition (non-semantic source change, a new freeze record that supersedes the
   first, a cross-version compatibility record);
4. a restricted continuation authorisation; recovery assessment or replacement; the never-attempted jobs;
5. cross-version aggregation, the selection manifest, the checkpoint reuse audit and closure.

The synthetic repository copies the real ``src/`` tree so that the compatibility record compares real
scientific-semantics files. Synthetic jobs do not count toward the 265-run research budget.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

import elliptic_gnn.config.freeze as fz
from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import campaign_runner as cr
from tests.integration.test_campaign_synthetic import REPO, cli, commit, git
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

CAMPAIGN = "SYNTH-HPO"
CONT = "SYNTH-HPO-R2"
V102 = fz.FREEZE_MANIFEST
V101 = fz.FREEZE_DIR / "protocol_freeze_v1.0.1.json"
V102_SUPERSEDED = dict(fz.SUPERSEDED_MANIFESTS)
V101_SUPERSEDED = {k: v for k, v in V102_SUPERSEDED.items() if k != V101.name}


@pytest.fixture
def v101_repo(graph_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    root = graph_repo
    GraphPipeline(root).build()
    shutil.copytree(REPO / "docs", root / "docs", dirs_exist_ok=True)
    shutil.copy2(REPO / ".gitignore", root / ".gitignore")
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", V101)  # the "v1.0.1" era of this synthetic repository
    monkeypatch.setattr(fz, "SUPERSEDED_MANIFESTS", V101_SUPERSEDED)  # a record never supersedes itself
    assert cli(root, "freeze-build") == EXIT_OK
    git(root, "init", "-q")
    commit(root, "synthetic repository at v1.0.1")
    return root


def job_ids(root: Path, models: tuple[str, ...] | None = None) -> list[str]:
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs

    return [
        s.job.job_id
        for s in hpo_specs(root, CAMPAIGN)
        if int(s.job.config_ref.split(":")[2]) < 1 and (models is None or s.job.model_id in models)
    ]


def strict_failure(root: Path, spec: Any, run_dir: Path, attempt_id: str, env: Any, git_: Any) -> Any:
    """The J125 pattern: the production body runs and writes its artifacts, then the v1.0.1-era strict
    round-trip check raises before the run record is written."""
    cr.train_job_body(root, spec, run_dir, attempt_id, env, git_)
    raise IntegrityError(
        f"{spec.job.job_id}: checkpoint round trip outside tolerance (simulated v1.0.1 policy)"
    )


def initial_campaign(root: Path, ids: list[str], fail_at: str) -> list[str]:
    from elliptic_gnn.experiments.campaign_runner import create_campaign_authorization

    create_campaign_authorization(
        root,
        CAMPAIGN,
        "FAZ_7A",
        approval_statement="SYNTHETIC TEST FIXTURE - continuation acceptance",
        approval_reference="synthetic",
        job_ids=ids,
    )
    commit(root, "authorisation")
    done = []
    for jid in ids:
        if jid == fail_at:
            code, out = cr.run_campaign_job(root, CAMPAIGN, jid, body=strict_failure)
            assert code == cr.EXIT_SYSTEMIC and out["kind"] == "INTEGRITY_FAILURE"
            break
        code, out = cr.run_campaign_job(root, CAMPAIGN, jid)
        assert code == cr.EXIT_COMPLETED, out
        done.append(jid)
    return done


def transition(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Revoke, change the code (non-semantic), freeze the new version, write the compatibility record."""
    assert cli(root, "campaign-close", "--campaign", CAMPAIGN, "--reason", "synthetic revocation") == EXIT_OK
    commit(root, "revocation")
    marker = root / "src" / "elliptic_gnn" / "experiments" / "campaign_runner.py"
    marker.write_text(
        marker.read_text(encoding="utf-8") + "\n# synthetic v1.0.2 implementation change\n", "utf-8"
    )
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", V102)
    monkeypatch.setattr(fz, "SUPERSEDED_MANIFESTS", V102_SUPERSEDED)
    assert cli(root, "freeze-build") == EXIT_OK
    commit(root, "v1.0.2 freeze")
    assert cli(root, "compatibility-build") == EXIT_OK
    assert cli(root, "compatibility-build") == EXIT_FAILED  # never overwritten
    commit(root, "compatibility record")
    assert cli(root, "compatibility-verify") == EXIT_OK


def authorize_continuation(root: Path, recovery_job: str) -> None:
    code = cli(
        root,
        "continuation-authorize",
        "--continuation",
        CONT,
        "--parent",
        CAMPAIGN,
        "--recovery-job",
        recovery_job,
        "--statement",
        "SYNTHETIC TEST FIXTURE - continuation acceptance",
        "--reference",
        "synthetic",
    )
    assert code == EXIT_OK
    commit(root, "continuation authorisation")


@pytest.mark.gpu
def test_synthetic_continuation_recovery_path(
    v101_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from elliptic_gnn.experiments.cross_version import historical_inventory

    root = v101_repo
    ids = job_ids(root)  # one candidate per model: 21 jobs, RA-DirSAGE F1/F2/F3 last
    assert len(ids) == 21
    ra_f2, ra_f3 = ids[19], ids[20]
    assert ":ra_dirsage:TX:F2:" in ra_f2 and ":ra_dirsage:TX:F3:" in ra_f3
    done = initial_campaign(root, ids, fail_at=ra_f2)
    assert len(done) == 19
    capsys.readouterr()
    # a continuation cannot be issued while the parent is active
    from elliptic_gnn.experiments.hpo_continuation import create_continuation_authorization

    monkeypatch.setattr(fz, "FREEZE_MANIFEST", V101)
    with pytest.raises(IntegrityError):
        create_continuation_authorization(
            root, CAMPAIGN, CONT, approval_statement="x" * 12, approval_reference="s", recovery_job_id=ra_f2
        )
    transition(root, monkeypatch)
    before = historical_inventory(root)
    authorize_continuation(root, ra_f2)
    capsys.readouterr()
    assert cli(root, "continuation-dry-run", "--continuation", CONT, "--json") == EXIT_OK
    dry = json.loads(capsys.readouterr().out)
    assert dry["decisions"] == {
        "recovery:J020": "WOULD_EXECUTE",
        "replacement:J020": "RECOVERY_PENDING",
        "train:J021": "WOULD_EXECUTE",
    }
    assert dry["other_jobs_refused"] == dry["other_jobs"] == 20  # completed jobs and the failed one
    assert cli(root, "continuation-execute", "--continuation", CONT) == EXIT_FAILED  # recovery first
    capsys.readouterr()
    assert cli(root, "campaign-recover", "--continuation", CONT, "--json") == EXIT_OK
    rec = json.loads(capsys.readouterr().out)
    assert rec["status"] == "RECOVERED_VALIDATED" and rec["counts_as_training_fit"] is False
    v = rec["validation"]
    assert v["max_abs_diff_any_comparison"] <= 1e-5 and v["tolerance"] == 1e-5
    assert all(v["integrity_checks"].values())
    assert set(v["comparisons"]) == {
        "canonical_vs_reloaded",
        "canonical_vs_first_load",
        "repeat_without_reload",
        "first_load_vs_second_load",
    }
    assert rec["original_attempt_status"] == "FAILED"
    assert cli(root, "campaign-recover", "--continuation", CONT) == cr.EXIT_SYSTEMIC  # one assessment only
    capsys.readouterr()
    assert cli(root, "continuation-execute", "--continuation", CONT) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 1 and "replacement" not in out.split("\n")[-2]
    # no replacement after a successful recovery; no rerun of completed or failed jobs
    from elliptic_gnn.experiments.hpo_continuation import run_continuation_job

    assert run_continuation_job(root, CONT, ra_f2, replacement=True)[1]["code"] == "RECOVERY_SUCCEEDED"
    assert run_continuation_job(root, CONT, ra_f2)[1]["code"] == "JOB"
    assert run_continuation_job(root, CONT, ids[0])[1]["code"] == "JOB"
    assert run_continuation_job(root, CONT, ra_f3)[1]["code"] == "DUPLICATE"
    assert cr.run_campaign_job(root, CAMPAIGN, ids[0])[1]["code"] == "REVOKED"
    assert cli(root, "continuation-status", "--continuation", CONT, "--json") == EXIT_OK
    st = json.loads(capsys.readouterr().out)
    assert (
        st["completed"] == 1
        and st["consumed_training_runs"] == 1
        and st["recovery_status"] == ("RECOVERED_VALIDATED")
    )
    # cross-version selection: exactly one result per logical job; the recovered job counts once
    assert cli(root, "hpo-select", "--campaign", CAMPAIGN, "--json") == EXIT_OK
    sel = json.loads(capsys.readouterr().out)
    assert all(m["status"] == "SELECTED" for m in sel["models"].values())
    assert sel["exactly_one_result_per_logical_job"] is True
    assert sel["logical_result_sources"] == {"original": 20, "recovered": 1}
    j = sel["jobs"][ra_f2]
    assert j["result_source"] == "recovered" and j["historical_attempts"] == ["FAILED"]
    assert j["pooled_ap"] == rec["validation"]["metrics_from_canonical_predictions"]["pooled_ap"]
    assert sel["continuation_authorizations"][0]["continuation_id"] == CONT
    assert cli(root, "reuse-audit", "--campaign", CAMPAIGN, "--json") == EXIT_OK
    reuse = json.loads(capsys.readouterr().out)
    assert reuse["eligible"] == 7, reuse  # v1.0.1-era and v1.0.2-era F3 checkpoints alike
    commit(root, "selection")
    assert cli(root, "campaign-audit", "--campaign", CAMPAIGN) == EXIT_OK, capsys.readouterr().out
    capsys.readouterr()
    assert cli(root, "continuation-close", "--continuation", CONT) == EXIT_OK
    commit(root, "closure")
    assert cli(root, "campaign-audit", "--campaign", CAMPAIGN) == EXIT_OK, capsys.readouterr().out
    capsys.readouterr()
    assert run_continuation_job(root, CONT, ra_f3)[1]["code"] == "REVOKED"
    # historical artifacts unchanged (new files only)
    after = historical_inventory(root)
    changed = [k for k, h in before["files"].items() if after["files"].get(k) != h]
    assert changed == [], changed
    assert all(after["ledger"]["attempts"][a] == s for a, s in before["ledger"]["attempts"].items())


@pytest.mark.gpu
def test_synthetic_continuation_replacement_and_systemic_paths(
    v101_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from elliptic_gnn.experiments.hpo_campaign import aggregate, audit_campaign
    from elliptic_gnn.experiments.hpo_continuation import assess_recovery, run_continuation_job

    root = v101_repo
    ids = job_ids(root, ("ra_dirsage",))
    assert len(ids) == 3
    initial_campaign(root, ids, fail_at=ids[1])
    # incomplete artifacts: the failed attempt lost its saved predictions
    failed_dir = next((root / "artifacts" / "campaigns" / CAMPAIGN).glob("J002_*/*"))
    (failed_dir / "predictions_val.npz").unlink()
    transition(root, monkeypatch)
    authorize_continuation(root, ids[1])
    capsys.readouterr()
    code, body = assess_recovery(root, CONT)
    assert code == cr.EXIT_JOB_FAILURE and body["status"] == "RECOVERY_FAILED"
    assert "incomplete artifacts" in body["validation"]["reason"]
    assert cli(root, "continuation-execute", "--continuation", CONT) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 2 and '"kind": "replacement"' in out
    assert run_continuation_job(root, CONT, ids[1], replacement=True)[1]["code"] == "REPLACEMENT_LIMIT"
    agg = aggregate(root, CAMPAIGN)
    j = agg["jobs"][ids[1]]
    assert j["result_source"] == "replacement" and j["attempt_no"] == 2
    assert j["historical_attempts"] == ["FAILED", "COMPLETED"] and j["run_dir"].endswith(j["attempt_id"])
    assert "_replacement1/" in j["run_dir"]
    rep = audit_campaign(root, CAMPAIGN)
    assert rep["checks"]["ledger"]["passed"] and rep["checks"]["attempt_provenance"]["passed"], rep
    assert rep["checks"]["artifacts"]["passed"] and rep["checks"]["compatibility"]["passed"]


@pytest.mark.gpu
def test_synthetic_recovery_systemic_finding_forbids_replacement(
    v101_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from elliptic_gnn.experiments.hpo_continuation import assess_recovery, run_continuation_job

    root = v101_repo
    ids = job_ids(root, ("ra_dirsage",))
    initial_campaign(root, ids, fail_at=ids[1])
    transition(root, monkeypatch)
    authorize_continuation(root, ids[1])
    failed_dir = next((root / "artifacts" / "campaigns" / CAMPAIGN).glob("J002_*/*"))
    ck = failed_dir / "model.pt"
    raw = bytearray(ck.read_bytes())
    raw[-1] ^= 0x01
    ck.write_bytes(bytes(raw))  # corrupted after authorisation: a checkpoint hash mismatch is systemic
    code, body = assess_recovery(root, CONT)
    assert code == cr.EXIT_SYSTEMIC and body["status"] == "RECOVERY_SYSTEMIC_FAILURE"
    assert "checkpoint hash mismatch" in body["validation"]["reason"]
    assert run_continuation_job(root, CONT, ids[1], replacement=True)[1]["code"] == "RECOVERY_SYSTEMIC"
    capsys.readouterr()
    assert cli(root, "continuation-dry-run", "--continuation", CONT, "--json") == EXIT_OK
    dry = json.loads(capsys.readouterr().out)
    assert dry["decisions"]["recovery:J002"] == "DUPLICATE_RECOVERY"
    assert dry["decisions"]["replacement:J002"] == "RECOVERY_SYSTEMIC"
