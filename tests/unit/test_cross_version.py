"""Amendment v1.0.2 cross-version provenance: authorities, provenance, ledger classification, inventory."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import cross_version as cv
from elliptic_gnn.experiments.plan import load_plan
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity
from elliptic_gnn.training.campaign_authorization import seal_campaign
from elliptic_gnn.training.freeze_sentinels import FIX, NOW, campaign_fixture, continuation_fixture

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def jobs() -> list[Any]:
    return [j for j in load_plan(ROOT).jobs if j.stage == "hpo" and j.operation == "train"][:3]


def write(root: Path, name: str, auth: Any) -> None:
    d = root / "configs" / "authorizations"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")


def ctx(job: Any, auth_sha: str, **kw: Any) -> dict[str, Any]:
    return {
        "authorization_sha256": auth_sha,
        "job_id": job.job_id,
        "freeze_record_sha256": FIX["protocol"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        **kw,
    }


def test_load_authorities_uses_issued_hash(tmp_path: Path, jobs: list[Any]) -> None:
    a = campaign_fixture(jobs[0], "c" * 64)
    revoked = seal_campaign(a.model_dump(mode="python") | {"revoked": True, "closed_at": NOW})
    write(tmp_path, "SYNTH-CAMPAIGN.json", revoked)
    cont = continuation_fixture([jobs[1]], recovery_job=jobs[2])
    write(tmp_path, "SYNTH-CONTINUATION.json", cont)
    (tmp_path / "configs" / "authorizations" / "pilot_authorization.json").write_text(
        json.dumps({"schema_id": "pilot-authorization/v1"}), encoding="utf-8"
    )
    auths = {x.kind: x for x in cv.load_authorities(tmp_path)}
    assert set(auths) == {"campaign", "continuation"}
    assert auths["campaign"].issued_sha256 == a.authorization_sha256  # the hash historical records carry
    assert auths["campaign"].closed_at == NOW and auths["campaign"].sealed
    assert auths["continuation"].replacement_job == jobs[2].job_id
    assert cv.load_authorities(tmp_path / "nowhere") == []


def test_job_provenance(jobs: list[Any]) -> None:
    a = campaign_fixture(jobs[0], "c" * 64)
    cont = continuation_fixture([jobs[1]], recovery_job=jobs[2])
    auths = [
        cv.Authority(
            "campaign",
            "SYNTH",
            "SYNTH",
            a.authorization_sha256,
            True,
            FIX["protocol"],
            FIX["source"],
            FIX["env"],
            NOW - timedelta(hours=1),
            NOW + timedelta(days=1),
            NOW + timedelta(hours=1),
            frozenset({jobs[0].job_id}),
        ),
        cv.Authority(
            "continuation",
            "SYNTH-R",
            "SYNTH",
            cont.authorization_sha256,
            True,
            FIX["protocol"],
            FIX["source"],
            FIX["env"],
            NOW - timedelta(hours=1),
            NOW + timedelta(days=1),
            None,
            frozenset({jobs[1].job_id}),
            jobs[2].job_id,
        ),
    ]
    ok, why, auth = cv.job_provenance(auths, ctx(jobs[0], a.authorization_sha256), NOW)
    assert ok and not why and auth is auths[0]
    assert cv.job_provenance(auths, ctx(jobs[0], a.authorization_sha256), NOW.isoformat())[0]
    late = cv.job_provenance(auths, ctx(jobs[0], a.authorization_sha256), NOW + timedelta(hours=2))
    assert not late[0] and "started after the authority was revoked" in late[1]
    early = cv.job_provenance(auths, ctx(jobs[0], a.authorization_sha256), NOW - timedelta(hours=2))
    assert "started outside the authority's validity window" in early[1]
    for field, want in (
        ("freeze_record_sha256", "freeze record differs from the authority's"),
        ("source_fingerprint", "source fingerprint differs from the authority's"),
        ("environment_fingerprint", "environment fingerprint differs from the authority's"),
    ):
        bad = cv.job_provenance(auths, ctx(jobs[0], a.authorization_sha256, **{field: "9" * 64}), NOW)
        assert want in bad[1]
    other = cv.job_provenance(auths, ctx(jobs[1], a.authorization_sha256), NOW)
    assert "job not in the authority's allowlist" in other[1]
    assert cv.job_provenance(auths, ctx(jobs[0], "0" * 64), NOW)[2] is None
    # the single replacement: attempt 2, marked as a replacement, of the bound job only
    rep = ctx(jobs[2], cont.authorization_sha256, attempt_kind="replacement")
    assert cv.job_provenance(auths, rep, NOW, attempt_no=2)[0]
    assert not cv.job_provenance(auths, rep, NOW, attempt_no=1)[0]
    assert not cv.job_provenance(auths, ctx(jobs[2], cont.authorization_sha256), NOW, attempt_no=2)[0]
    unsealed = [auths[0].__class__(**{**auths[0].__dict__, "sealed": False})]
    assert (
        "authority record was edited without re-sealing"
        in cv.job_provenance(unsealed, ctx(jobs[0], a.authorization_sha256), NOW)[1]
    )


def identity(job: Any, stage: Stage = Stage.HPO, cfg: str = "c" * 64) -> RunIdentity:
    return RunIdentity(
        experiment_id=job.experiment_id,
        stage=stage,
        model_id=job.model_id,
        feature_set=job.feature_set,
        fold=job.fold,
        seed=job.seed,
        config_hash=cfg,
        dataset_hash="d" * 64,
        split_manifest_hash="5" * 64,
        graph_variant="clean",
    )


def test_classify_ledger_attempts_mixed(tmp_path: Path, jobs: list[Any]) -> None:
    a = campaign_fixture(jobs[0], "c" * 64)
    write(tmp_path, "SYNTH-CAMPAIGN.json", a)
    db = tmp_path / "artifacts" / "manifests" / "ledger.sqlite"
    assert cv.classify_ledger_attempts(tmp_path)["counts"]["AUTHORIZED_HPO"] == 0  # no ledger yet
    db.parent.mkdir(parents=True)
    keys = {
        jobs[0].job_id: identity(jobs[0]).run_key(),
        jobs[1].job_id: identity(jobs[1], cfg="a" * 64).run_key(),
    }
    with Ledger(db, clock=lambda: NOW) as ledger:
        pilot = ledger.plan(identity(jobs[0], Stage.PILOT))
        good = ledger.plan(identity(jobs[0]))
        ledger.record_context(good.attempt_id, ctx(jobs[0], a.authorization_sha256))
        ledger.start(good.attempt_id)
        ledger.complete(good.attempt_id, [])
        bare = ledger.plan(identity(jobs[1], cfg="a" * 64))  # HPO attempt without a campaign context
        ledger.abort(bare.attempt_id, "fixture")
        forged = ledger.plan(identity(jobs[1], cfg="e" * 64))
        ledger.record_context(forged.attempt_id, ctx(jobs[1], "0" * 64))
        ledger.abort(forged.attempt_id, "fixture")
        mismatch = ledger.plan(identity(jobs[1], cfg="f" * 64))  # valid authority, wrong frozen identity
        ledger.record_context(mismatch.attempt_id, ctx(jobs[0], a.authorization_sha256))
        ledger.abort(mismatch.attempt_id, "fixture")
        ledger.plan(identity(jobs[0], Stage.DEV))
        del pilot
    rep = cv.classify_ledger_attempts(tmp_path, job_keys=keys)
    # v1.0.3: DEV attempts can be authorised by a main campaign; one without a campaign context is UNKNOWN
    assert rep["counts"] == {
        "PILOT": 1,
        "AUTHORIZED_HPO": 1,
        "AUTHORIZED_MAIN": 0,
        "AUTHORIZED_OPERATIONS": 0,
        "AUTHORIZED_TEST": 0,
        "UNAUTHORIZED": 2,
        "UNKNOWN": 2,
    }
    assert any("not the job's frozen identity" in p for p in rep["problems"])
    assert any("dev attempt without a campaign context" in p for p in rep["problems"])


def test_historical_inventory(tmp_path: Path, jobs: list[Any]) -> None:
    run = tmp_path / "artifacts" / "campaigns" / "X" / "J001" / "a1"
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")
    (run.parent.parent / "progress.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "artifacts" / "manifests").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts" / "manifests" / "test_access_audit.jsonl").write_text("x", encoding="utf-8")
    with Ledger(tmp_path / "artifacts" / "manifests" / "ledger.sqlite", clock=lambda: NOW) as ledger:
        att = ledger.plan(identity(jobs[0]))
    inv = cv.historical_inventory(tmp_path)
    assert list(inv["files"]) == ["artifacts/campaigns/X/J001/a1/model.pt"]  # volatile files excluded
    assert inv["ledger"]["attempts"] == {att.attempt_id: "PLANNED"}
    assert inv["ledger"]["event_counts"][att.attempt_id] == 1


def test_compatibility_requires_records(tmp_path: Path) -> None:
    assert cv.compatibility_sha256(tmp_path) is None
    rep = cv.verify_compatibility(tmp_path)
    assert not rep["passed"] and rep["mismatches"] == ["current freeze record missing"]
    with pytest.raises(IntegrityError, match="does not verify"):
        cv.build_compatibility_record(tmp_path)
    with pytest.raises(IntegrityError):
        cv.freeze_commit(tmp_path, cv.FREEZE_DIR / "protocol_freeze_v1.0.1.json")
    path = tmp_path / cv.compatibility_record_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"record_sha256": "0" * 64, "compatible": True}), encoding="utf-8")
    assert cv.compatibility_sha256(tmp_path) == "0" * 64
    bad = cv.verify_compatibility(tmp_path)
    assert not bad["passed"] and bad["mismatches"] == ["current freeze record missing"]
    with pytest.raises(IntegrityError, match="never overwritten"):
        cv.write_compatibility_record(tmp_path)
