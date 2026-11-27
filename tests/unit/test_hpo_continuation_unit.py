"""Amendment v1.0.2 continuation lifecycle: refusal and error branches on temporary roots (no real data)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import elliptic_gnn.experiments.hpo_continuation as hc
from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.plan import load_plan
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity
from elliptic_gnn.training.campaign_authorization import seal_campaign
from elliptic_gnn.training.freeze_sentinels import NOW, campaign_fixture, continuation_fixture

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def jobs() -> list[Any]:
    return [j for j in load_plan(ROOT).jobs if j.stage == "hpo" and j.operation == "train"][:3]


def spec_of(job: Any, number: str = "J002", cfg: str = "c" * 64) -> Any:
    return SimpleNamespace(
        job=job,
        number=number,
        candidate_id="RF-C2",
        slug=f"{number}_{job.model_id}_{job.fold}_RF-C2",
        config_hash=cfg,
        campaign_id="SYNTH-CAMPAIGN",
        config=SimpleNamespace(uses_proxies=False),
    )


def write_auth(root: Path, name: str, auth: Any) -> None:
    d = root / "configs" / "authorizations"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")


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
    )


def test_lookups_and_lifecycle_refusals(tmp_path: Path, jobs: list[Any]) -> None:
    assert hc.load_continuation(tmp_path, "nope") is None
    assert hc.continuations_for(tmp_path, "SYNTH-CAMPAIGN") == []
    with pytest.raises(IntegrityError, match="no continuation authorisation"):
        hc.close_continuation(tmp_path, "nope")
    cont = continuation_fixture([jobs[0]], recovery_job=jobs[1])
    write_auth(
        tmp_path, "SYNTH-CONTINUATION", cont.model_copy(update={"approval_statement": "edited after sealing"})
    )
    with pytest.raises(IntegrityError, match="without re-sealing"):
        hc.close_continuation(tmp_path, "SYNTH-CONTINUATION")
    with pytest.raises(IntegrityError, match="does not verify"):
        hc._require_versions(tmp_path)
    with pytest.raises(IntegrityError, match="never overwritten"):
        hc.create_continuation_authorization(
            tmp_path,
            "SYNTH-CAMPAIGN",
            "SYNTH-CONTINUATION",
            approval_statement="x" * 12,
            approval_reference="r",
            recovery_job_id=None,
        )
    assert hc._json_default(np.float32(1.5)) == 1.5 and hc._json_default(np.arange(2)) == [0, 1]
    with pytest.raises(TypeError):
        hc._json_default(object())
    assert hc._finite({"a": [1.0, float("nan")], "b": float("inf"), "c": "x"}) == {
        "a": [1.0, None],
        "b": None,
        "c": "x",
    }


def test_assess_recovery_denials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[Any]) -> None:
    monkeypatch.setattr(hc, "_require_versions", lambda root: None)
    code, out = hc.assess_recovery(tmp_path, "nope")
    assert code == hc.EXIT_SYSTEMIC and out["code"] == "NO_CAMPAIGN_AUTHORIZATION"
    no_rec = continuation_fixture([jobs[0]], recovery_job=None)
    monkeypatch.setattr(hc, "_setup", lambda root, cid: (no_rec, [], {}))
    code, out = hc.assess_recovery(tmp_path, "x")
    assert out["code"] == "RECOVERY_SCOPE"


def fake_parent(jobs: list[Any], **kw: Any) -> Any:
    a = campaign_fixture(jobs[0], "c" * 64)
    return seal_campaign(a.model_dump(mode="python") | kw)


def test_create_continuation_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[Any]
) -> None:
    import elliptic_gnn.infrastructure.provenance as prov

    monkeypatch.setattr(hc, "_require_versions", lambda root: None)
    monkeypatch.setattr(prov, "require_clean_for_campaign", lambda root, paths: None)
    specs = [spec_of(j, f"J00{i + 1}", cfg=str(i + 1) * 64) for i, j in enumerate(jobs)]
    active = fake_parent(jobs)
    monkeypatch.setattr(hc, "_authorized_specs", lambda root, cid: (active, specs))

    def create(**kw: Any) -> Any:
        return hc.create_continuation_authorization(
            tmp_path, "SYNTH-CAMPAIGN", "SYNTH-R", approval_statement="x" * 12, approval_reference="r", **kw
        )

    with pytest.raises(IntegrityError, match="must be revoked"):
        create(recovery_job_id=None)
    revoked = fake_parent(jobs, revoked=True, closed_at=NOW)
    tampered = revoked.model_copy(update={"max_training_runs": 5})
    monkeypatch.setattr(hc, "_authorized_specs", lambda root, cid: (tampered, specs))
    with pytest.raises(IntegrityError, match="without re-sealing"):
        create(recovery_job_id=None)
    monkeypatch.setattr(hc, "_authorized_specs", lambda root, cid: (revoked, specs))
    order = tmp_path / "artifacts" / "metrics" / "phase7a" / "hpo_job_order.json"
    order.parent.mkdir(parents=True)
    order.write_text(json.dumps({"jobs": [{"job_id": "other"}]}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="execution order"):
        hc.create_continuation_authorization(
            tmp_path,
            "FAZ7A-HPO",
            "SYNTH-R",
            approval_statement="x" * 12,
            approval_reference="r",
            recovery_job_id=None,
        )
    hashes = {"compatibility_record_sha256": None}
    monkeypatch.setattr(hc, "live_hashes", lambda root, cid: hashes)
    with pytest.raises(IntegrityError, match="no cross-version compatibility record"):
        create(recovery_job_id=None)
    hashes["compatibility_record_sha256"] = "4" * 64
    hashes |= dict.fromkeys(("dataset_manifest_sha256", "partition_manifest_sha256"), "1" * 64)
    monkeypatch.setattr(hc, "run_identity", lambda s, h: identity(s.job, cfg=s.config_hash))
    db = tmp_path / "artifacts" / "manifests" / "ledger.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    Ledger(db).close()
    with pytest.raises(IntegrityError, match="is not a job of"):
        create(recovery_job_id="not-a-job")
    with pytest.raises(IntegrityError, match="exactly one FAILED attempt"):
        create(recovery_job_id=jobs[1].job_id)


def test_continuation_context_maps_every_hpo_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[Any]
) -> None:
    cont = continuation_fixture([jobs[0]], recovery_job=jobs[1])
    monkeypatch.setattr(hc, "run_identity", lambda s, h: identity(s.job))
    with Ledger(tmp_path / "ledger.sqlite", clock=lambda: NOW) as ledger:
        ledger.plan(identity(jobs[0], Stage.PILOT))  # other stages are ignored
        ledger.plan(identity(jobs[2], cfg="9" * 64))  # an HPO attempt that is no job of the campaign
        with pytest.raises(IntegrityError, match="is not a job of campaign"):
            hc.continuation_context(tmp_path, ledger, cont, [spec_of(jobs[0], "J001")], {})


def make_attempt_dir(tmp_path: Path, files: dict[str, bytes]) -> Path:
    d = tmp_path / "attempt"
    d.mkdir(parents=True)
    for name, data in files.items():
        (d / name).write_bytes(data)
    return d


def test_recovery_body_early_findings(tmp_path: Path, jobs: list[Any]) -> None:
    job = jobs[1]
    spec = spec_of(job, cfg="c" * 64)
    ck = b"checkpoint-bytes"
    preds = b"prediction-bytes"
    meta = {
        "artifact_file": "model.pt",
        "artifact_sha256": hashlib.sha256(ck).hexdigest(),
        "config_hash": "c" * 64,
        "model_id": job.model_id,
        "fold": job.fold,
        "feature_set": job.feature_set,
        "seed": job.seed,
    }
    base = {"failure.json": b"{}", "job_header.json": b"{}", "predictions_val.npz": preds}
    rec = {
        "job_id": job.job_id,
        "original_attempt_id": "orig-attempt",
        "checkpoint_sha256": meta["artifact_sha256"],
        "predictions_sha256": hashlib.sha256(preds).hexdigest(),
        "config_hash": "c" * 64,
        "original_failure_reason": "synthetic",
    }
    cont = continuation_fixture([jobs[0]], recovery_job=job, recovery=rec)
    # metadata present, checkpoint file missing -> incomplete (non-systemic)
    d = make_attempt_dir(tmp_path / "a", {**base, "model.meta.json": json.dumps(meta).encode()})
    out = hc._recovery_body(tmp_path, cont, spec, d)
    assert out["status"] == "RECOVERY_FAILED" and "model.pt" in out["missing_artifacts"]
    # prediction artifact changed after authorisation -> systemic
    d = make_attempt_dir(
        tmp_path / "b",
        {
            **base,
            "predictions_val.npz": b"changed",
            "model.pt": ck,
            "model.meta.json": json.dumps(meta).encode(),
        },
    )
    out = hc._recovery_body(tmp_path, cont, spec, d)
    assert out["status"] == "RECOVERY_SYSTEMIC_FAILURE"
    assert "prediction artifact differs from the hash bound at authorisation" in out["reason"]
    # checkpoint metadata of another job -> systemic
    other = meta | {"seed": 7}
    d = make_attempt_dir(
        tmp_path / "c", {**base, "model.pt": ck, "model.meta.json": json.dumps(other).encode()}
    )
    out = hc._recovery_body(tmp_path, cont, spec, d)
    assert out["reason"] == ["checkpoint metadata differs from the frozen job"]


def test_validated_recovery_refusals(tmp_path: Path, jobs: list[Any]) -> None:
    job = jobs[1]
    spec = spec_of(job)
    path = hc.recovery_record_path(tmp_path, "SYNTH-CAMPAIGN", spec)
    assert hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec) == (None, None)
    path.parent.mkdir(parents=True)

    def write(body: dict[str, Any], *, seal: bool = True) -> None:
        body = dict(body)
        body["record_sha256"] = config_hash(body) if seal else "0" * 64
        path.write_text(json.dumps(body), encoding="utf-8")

    db = tmp_path / "artifacts" / "manifests" / "ledger.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    with Ledger(db, clock=lambda: datetime.now(tz=UTC)) as ledger:
        att = ledger.plan(identity(job))
        ledger.start(att.attempt_id)
        ledger.fail(att.attempt_id, "synthetic")
    rec = {
        "job_id": job.job_id,
        "original_attempt_id": att.attempt_id,
        "checkpoint_sha256": "e" * 64,
        "predictions_sha256": "f" * 64,
        "config_hash": "c" * 64,
        "original_failure_reason": "synthetic",
    }
    cont = continuation_fixture([jobs[0]], recovery_job=job, recovery=rec, replacement=None)
    body = {
        "status": "RECOVERED_VALIDATED",
        "continuation_id": "SYNTH-CONTINUATION",
        "original_attempt_id": att.attempt_id,
        "recovery_authorization_sha256": cont.authorization_sha256,
        "original_predictions_sha256": "f" * 64,
        "original_checkpoint_sha256": "e" * 64,
    }
    write(body, seal=False)
    assert hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec)[1] == "recovery record self-hash mismatch"
    write(body | {"status": "RECOVERY_FAILED"})
    assert hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec)[1] == "recovery status RECOVERY_FAILED"
    write(body)
    assert "not backed" in str(hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec)[1])
    write_auth(tmp_path, "SYNTH-CONTINUATION", cont)
    write(body | {"recovery_authorization_sha256": "9" * 64})
    assert hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec)[1] == "recovery authorisation hash differs"
    write(body)  # no matching ledger recovery event
    reason = hc.validated_recovery(tmp_path, "SYNTH-CAMPAIGN", spec)[1]
    assert reason == "ledger does not hold exactly this recovery for a FAILED attempt"
