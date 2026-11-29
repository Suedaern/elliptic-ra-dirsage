"""Amendment v1.0.1: fail-closed branches of the campaign runner and readiness checks that need no data
(the real repository is only read)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import elliptic_gnn.config.freeze as fz
import elliptic_gnn.experiments.campaign_runner as cr
import elliptic_gnn.experiments.hpo_campaign as hcmp
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import hpo_candidates as hc
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.freeze_sentinels import campaign_fixture

ROOT = Path(__file__).resolve().parents[2]
STATEMENT = "SYNTHETIC TEST FIXTURE - refusal paths"


def test_spec_and_hash_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(IntegrityError, match="no campaign runner"):
        cr.load_specs(ROOT, "FAZ_10", "X")  # FAZ_8 / FAZ_9 are registered (v1.0.4 / v1.0.5); FAZ 10 is not
    with pytest.raises(IntegrityError, match="not in the FAZ_7A plan"):
        cr.load_specs(ROOT, "FAZ_7A", "X", ["nope"])
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", tmp_path / "absent.json")
    with pytest.raises(IntegrityError, match="no authoritative"):
        cr.campaign_hashes(ROOT)
    assert cr.campaign_hashes(ROOT, require_freeze=False)["protocol_freeze_sha256"] == cr.PENDING_FREEZE


def test_authorisation_lifecycle_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", tmp_path / "absent.json")
    monkeypatch.setattr(cr, "AUTH_DIR", tmp_path / "auth")
    with pytest.raises(IntegrityError, match="does not verify"):
        cr.create_campaign_authorization(
            ROOT, "X", "FAZ_7A", approval_statement=STATEMENT, approval_reference="t"
        )
    (tmp_path / "auth").mkdir()
    (tmp_path / "auth" / "X.json").write_text("{}", encoding="utf-8")
    with pytest.raises(IntegrityError, match="never overwritten"):
        cr.create_campaign_authorization(
            ROOT, "X", "FAZ_7A", approval_statement=STATEMENT, approval_reference="t"
        )
    with pytest.raises(IntegrityError, match="no authorisation"):
        cr.close_campaign_authorization(ROOT, "Y", "r")
    spec = hcmp.hpo_specs(ROOT, "X")[0]
    other = campaign_fixture(spec.job, spec.config_hash, campaign_id="OTHER")
    (tmp_path / "auth" / "Z.json").write_text(other.model_dump_json(), encoding="utf-8")
    with pytest.raises(CampaignAuthorizationError, match="CAMPAIGN_ID"):
        cr._authorized_specs(ROOT, "Z")
    tampered = json.loads(other.model_dump_json()) | {"max_training_runs": 9}
    (tmp_path / "auth" / "Z.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(IntegrityError, match="re-sealing"):
        cr.close_campaign_authorization(ROOT, "Z", "r")
    code, out = cr.run_campaign_job(ROOT, "NO-SUCH", spec.job.job_id)
    assert code == cr.EXIT_SYSTEMIC and out["code"] == "NO_CAMPAIGN_AUTHORIZATION"


def test_sp_jobs_refused_before_loading(tmp_path: Path) -> None:
    """v1.0.4: SP-DirSAGE has a training path (FAZ 8); without an active grant no data is loaded."""
    from elliptic_gnn.training.authorization import TrainingNotAuthorizedError

    ra = next(s for s in hcmp.hpo_specs(ROOT, "X") if s.job.model_id == "ra_dirsage")
    sp = cr.CampaignJobSpec("X", "J1", ra.job, "C", hc.candidate_config("sp_dirsage", hc.ANCHOR))
    assert sp.slug == f"J1_ra_dirsage_{ra.job.fold}_C"
    with pytest.raises(TrainingNotAuthorizedError, match="no active pilot grant"):
        cr.train_job_body(ROOT, sp, tmp_path, "a", {"fingerprint": "f"}, {})
    rewired = cr.CampaignJobSpec("X", "J2", replace(ra.job, graph_variant="p1_rewired"), "C", ra.config)
    with pytest.raises(IntegrityError, match="has no training path"):
        cr.train_job_body(ROOT, rewired, tmp_path, "a", {"fingerprint": "f"}, {})
    assert hcmp._verified_record(ROOT, tmp_path / "missing") == (None, "run record missing")


def test_plan_readiness_reports_problems(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # isolated ledger: the real research ledger holds FAZ 7A attempts (ERRATA E-10)
    monkeypatch.setattr(hcmp, "LEDGER_FILE", tmp_path / "ledger.sqlite")
    real = hcmp.hpo_specs(ROOT, "X")
    bad = real[0]
    broken = [
        replace(
            bad, job=replace(bad.job, seed=7, device="cuda", feature_set="FULL", job_id=bad.job.job_id + "x")
        ),
        *real[1:],
    ]
    monkeypatch.setattr(hcmp, "hpo_specs", lambda root, cid: broken)
    rep = hcmp.plan_readiness(ROOT, "X")
    assert not rep["passed"]
    text = " ".join(rep["problems"])
    assert "outside TX" in text and "wrong device" in text and "no feature scaler" in text


def test_fold_checks_fail_closed(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from elliptic_gnn.models.data import make_synthetic_fold

    fold = make_synthetic_fold(seed=2)
    spec = hcmp.hpo_specs(ROOT, "X")[0]
    src = SimpleNamespace(feature_scaler=lambda f, fs: SimpleNamespace(columns=(0, 1), train_steps=(1, 2)))
    with pytest.raises(IntegrityError, match="fold integrity checks failed"):
        cr._fold_checks(ROOT, src, fold, spec)
