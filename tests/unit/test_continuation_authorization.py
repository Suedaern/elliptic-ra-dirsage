"""Continuation authorisation and guard (amendment v1.0.2): synthetic fixtures only."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

from elliptic_gnn.experiments.plan import load_plan
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.continuation_authorization import ContinuationGuard
from elliptic_gnn.training.freeze_sentinels import (
    NOW,
    continuation_fixture,
    fixture_continuation_context,
)

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def jobs() -> list[Any]:
    return [j for j in load_plan(ROOT).jobs if j.stage == "hpo" and j.operation == "train"][:3]


def code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


def g(auth: Any, **ctx: Any) -> ContinuationGuard:
    return ContinuationGuard(auth, fixture_continuation_context(**ctx), clock=lambda: NOW)


def test_train_only_never_attempted(jobs: list[Any]) -> None:
    new, failed, done = jobs
    a = continuation_fixture([new], recovery_job=failed)
    assert code(lambda: g(a).authorize_train(new, "c" * 64)) == "ALLOWED"
    assert code(lambda: g(a).authorize_train(done, "c" * 64)) == "JOB"
    assert (
        code(lambda: g(a, job_attempts={new.job_id: (("x", "COMPLETED"),)}).authorize_train(new, "c" * 64))
        == "DUPLICATE"
    )
    assert (
        code(lambda: g(a, job_attempts={new.job_id: (("x", "FAILED"),)}).authorize_train(new, "c" * 64))
        == "NOT_RETRIED"
    )
    assert code(lambda: g(a, consumed_training_runs=2).authorize_train(new, "c" * 64)) == "TRAINING_COUNT"
    assert code(lambda: g(a).authorize_train(new, "f" * 64)) == "CONFIG_HASH"
    assert (
        code(
            lambda: g(a).authorize_train(
                replace(new, device="cpu" if new.device == "cuda" else "cuda"), "c" * 64
            )
        )
        == "DEVICE"
    )
    assert code(lambda: g(a).authorize_train(replace(new, seed=7), "c" * 64)) == "JOB_BINDING"
    assert code(lambda: g(a).authorize_train(replace(new, operation="inference"), "c" * 64)) == "SCOPE"


def test_common_bindings(jobs: list[Any]) -> None:
    new, failed, _ = jobs
    a = continuation_fixture([new], recovery_job=failed)
    for field, value, want in (
        ("protocol_freeze_sha256", "9" * 64, "PROTOCOL_HASH"),
        ("plan_sha256", "9" * 64, "PLAN_HASH"),
        ("matrix_sha256", "9" * 64, "MATRIX_HASH"),
        ("candidates_sha256", "9" * 64, "CANDIDATES_HASH"),
        ("execution_order_sha256", "9" * 64, "EXECUTION_ORDER"),
        ("source_fingerprint", "9" * 64, "SOURCE_FINGERPRINT"),
        ("environment_fingerprint", "9" * 64, "ENVIRONMENT"),
        ("dataset_manifest_sha256", "9" * 64, "DATASET_HASH"),
        ("graph_index_sha256", "9" * 64, "GRAPH_HASH"),
        ("compatibility_record_sha256", None, "COMPATIBILITY"),
        ("parent_issued_sha256", "9" * 64, "PARENT_HASH"),
        ("parent_revoked", False, "PARENT_NOT_REVOKED"),
    ):
        assert code(lambda f=field, v=value: g(a, **{f: v}).authorize_train(new, "c" * 64)) == want, field
    assert (
        code(lambda: ContinuationGuard(None, fixture_continuation_context()).authorize_train(new, "c" * 64))
        == "NO_CAMPAIGN_AUTHORIZATION"
    )
    tampered = a.model_copy(update={"max_training_runs": 5})
    assert code(lambda: g(tampered).authorize_train(new, "c" * 64)) == "TAMPERED"
    revoked = continuation_fixture([new], recovery_job=failed, revoked=True)
    assert code(lambda: g(revoked).authorize_train(new, "c" * 64)) == "REVOKED"
    closed = continuation_fixture([new], recovery_job=failed, closed_at=NOW)
    assert code(lambda: g(closed).authorize_train(new, "c" * 64)) == "CLOSED"
    expired = continuation_fixture(
        [new], recovery_job=failed, expires_at=NOW - timedelta(minutes=1), issued_at=NOW - timedelta(hours=2)
    )
    assert code(lambda: g(expired).authorize_train(new, "c" * 64)) == "EXPIRED"


def test_recovery_once_and_replacement_conditions(jobs: list[Any]) -> None:
    new, failed, _ = jobs
    a = continuation_fixture([new], recovery_job=failed)
    orig = {failed.job_id: (("orig-attempt", "FAILED"),)}
    assert code(lambda: g(a, job_attempts=orig).authorize_recovery(failed, "c" * 64)) == "ALLOWED"
    assert g(a, job_attempts=orig).authorize_recovery(failed, "c" * 64).operation == "inference"
    grant = g(a, job_attempts=orig, recovery_status="RECOVERY_FAILED").authorize_replacement(failed, "c" * 64)
    assert grant.operation == "train" and grant.allows_fold(
        failed.fold, failed.feature_set, "d" * 64, "artifacts/graphs/synthetic"
    )
    assert code(lambda: g(a, job_attempts=orig).authorize_recovery(new, "c" * 64)) == "RECOVERY_SCOPE"
    assert (
        code(
            lambda: g(a, job_attempts=orig, recovery_status="RECOVERY_FAILED").authorize_recovery(
                failed, "c" * 64
            )
        )
        == "DUPLICATE_RECOVERY"
    )
    assert code(lambda: g(a, job_attempts={}).authorize_recovery(failed, "c" * 64)) == "ATTEMPT_STATE"
    rep = lambda **kw: g(a, job_attempts=orig, **kw).authorize_replacement(failed, "c" * 64)  # noqa: E731
    assert code(lambda: rep()) == "RECOVERY_PENDING"
    assert code(lambda: rep(recovery_status="RECOVERED_VALIDATED")) == "RECOVERY_SUCCEEDED"
    assert code(lambda: rep(recovery_status="RECOVERY_SYSTEMIC_FAILURE")) == "RECOVERY_SYSTEMIC"
    assert code(lambda: rep(recovery_status="RECOVERY_FAILED")) == "ALLOWED"
    assert code(lambda: rep(recovery_status="RECOVERY_FAILED", replacement_attempts=1)) == "REPLACEMENT_LIMIT"
    assert code(lambda: rep(recovery_status="RECOVERY_FAILED", consumed_training_runs=2)) == "TRAINING_COUNT"
    two = {failed.job_id: (("orig-attempt", "FAILED"), ("r", "FAILED"))}
    assert (
        code(
            lambda: g(a, job_attempts=two, recovery_status="RECOVERY_FAILED").authorize_replacement(
                failed, "c" * 64
            )
        )
        == "ATTEMPT_STATE"
    )
    assert (
        code(
            lambda: g(a, job_attempts=orig, recovery_status="RECOVERY_FAILED").authorize_replacement(
                new, "c" * 64
            )
        )
        == "REPLACEMENT_SCOPE"
    )
    no_rep = continuation_fixture([new], recovery_job=failed, replacement=None, max_training_runs=1)
    assert (
        code(
            lambda: g(no_rep, job_attempts=orig, recovery_status="RECOVERY_FAILED").authorize_replacement(
                failed, "c" * 64
            )
        )
        == "REPLACEMENT_SCOPE"
    )


def test_schema_consistency(jobs: list[Any]) -> None:
    new, failed, _ = jobs
    a = continuation_fixture([new], recovery_job=failed)
    assert a.issued_hash() == a.authorization_sha256
    assert (
        continuation_fixture([new], recovery_job=failed, revoked=True).issued_hash() == a.authorization_sha256
    )
    with pytest.raises(ValueError, match="max_training_runs"):
        continuation_fixture([new], recovery_job=failed, max_training_runs=8)
    with pytest.raises(ValueError, match="cannot also be"):
        continuation_fixture([new, failed], recovery_job=failed)
    orphan = {
        "job_id": failed.job_id,
        "original_attempt_id": "orig-attempt",
        "condition": "synthetic fixture",
    }
    with pytest.raises(ValueError, match="needs a recovery"):
        continuation_fixture([new], recovery_job=None, replacement=orphan, max_training_runs=2)
    with pytest.raises(ValueError, match="cover exactly"):
        continuation_fixture([new], recovery_job=failed, job_seeds={new.job_id: 42})
    with pytest.raises(ValueError, match="duplicate"):
        continuation_fixture([new, new], recovery_job=failed, max_training_runs=3)
    with pytest.raises(ValueError, match="at least one job"):
        continuation_fixture([], recovery_job=None, replacement=None, max_training_runs=0)
    with pytest.raises(ValueError, match="recovery configuration"):
        continuation_fixture([new], recovery_job=failed, recovery_config_hash="9" * 64)
    with pytest.raises(ValueError, match="expiry"):
        continuation_fixture([new], recovery_job=failed, expires_at=NOW - timedelta(days=3))
