"""Amendment v1.0.4: operations-campaign-authorization/v1 schema and guard (synthetic fixtures only)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.freeze_sentinels import (
    NOW,
    OPS_LIVE,
    _ops,
    fixture_operations_context,
    operations_fixture,
)
from elliptic_gnn.training.operations_authorization import OperationsGuard, seal_operations


def bind(a: Any, op_id: str, **kw: Any) -> dict[str, Any]:
    o = a.operation(op_id)
    keys = (
        "operation",
        "experiment_id",
        "model_id",
        "feature_set",
        "fold",
        "seed",
        "device",
        "config_hash",
        "graph_variant",
        "destination",
    )
    return (
        {k: getattr(o, k) for k in keys}
        | {"perturbation": o.perturbation, "checkpoint_sha256": o.checkpoint_sha256}
        | kw
    )


def code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


def guard(a: Any = None, *, clock: Any = None, **ctx: Any) -> OperationsGuard:
    a = operations_fixture() if a is None else a
    return OperationsGuard(a, fixture_operations_context(**ctx), clock=clock or (lambda: NOW))


def test_schema_validation() -> None:
    a = operations_fixture()
    assert a.body_hash() == a.authorization_sha256
    assert (a.max_graph_builds, a.max_training_runs, a.max_inference_evals) == (1, 1, 1)
    ops = _ops()
    with pytest.raises(ValueError, match="duplicate"):
        operations_fixture(operations=[*ops, dict(ops[0], destination="x")])
    with pytest.raises(ValueError, match="destinations"):
        operations_fixture(operations=[ops[0], dict(ops[1], destination=ops[0]["destination"])])
    with pytest.raises(ValueError, match="limits"):
        operations_fixture(max_training_runs=2)
    with pytest.raises(ValueError, match="checkpoint reference"):
        operations_fixture(operations=[dict(ops[2], checkpoint_ref=None)])
    with pytest.raises(ValueError, match="TX / F3"):
        operations_fixture(operations=[dict(ops[1], feature_set="LOCAL")])
    with pytest.raises(ValueError, match="TX / F3"):
        operations_fixture(operations=[dict(ops[1], fold="F1")])
    with pytest.raises(ValueError, match="at least one"):
        operations_fixture(operations=[])
    with pytest.raises(ValueError, match="expiry"):
        operations_fixture(expires_at=NOW - timedelta(days=2))


def test_issued_hash_stable_after_close() -> None:
    a = operations_fixture()
    closed = seal_operations(a.model_dump(mode="python") | {"revoked": True, "closed_at": NOW})
    assert closed.issued_hash() == a.issued_hash() == a.authorization_sha256
    assert closed.authorization_sha256 != a.authorization_sha256


def test_guard_allows_exact_operation_and_maps_grant() -> None:
    a = operations_fixture()
    deps = frozenset({"artifact:e2"})
    op, grant = guard(a, satisfied_dependencies=deps).authorize("T", binding=bind(a, "T"))
    assert op.op_id == "T" and grant.operation == "train" and grant.fold == "F3"
    _, grant = guard(a).authorize("I", binding=bind(a, "I"))
    assert grant.operation == "inference" and grant.authorization_sha256 == a.authorization_sha256
    _, grant = guard(a).authorize("G", binding=bind(a, "G"))
    assert grant.operation == "inference"  # graph construction never receives a training grant


@pytest.mark.parametrize(
    ("field", "code_"),
    [
        ("operation", "JOB_BINDING"),
        ("model_id", "JOB_BINDING"),
        ("seed", "JOB_BINDING"),
        ("device", "JOB_BINDING"),
        ("config_hash", "JOB_BINDING"),
        ("destination", "JOB_BINDING"),
        ("graph_variant", "JOB_BINDING"),
        ("perturbation", "PERTURBATION"),
        ("checkpoint_sha256", "CHECKPOINT"),
    ],
)
def test_binding_mismatch_refused(field: str, code_: str) -> None:
    a = operations_fixture()
    wrong = {"seed": 7, "perturbation": ["P1", 0.25, 101]}.get(field, "0" * 64)
    assert code(lambda: guard(a).authorize("I", binding=bind(a, "I", **{field: wrong}))) == code_


@pytest.mark.parametrize("name", sorted(OPS_LIVE))
def test_every_live_binding_is_checked(name: str) -> None:
    a = operations_fixture()
    assert code(lambda: guard(a, live={name: "0" * 64}).authorize("I", binding=bind(a, "I"))) not in (
        "ALLOWED",
    )


def test_lifecycle_and_scope_refusals() -> None:
    a = operations_fixture()
    assert code(lambda: guard(a).authorize("nope", binding={})) == "JOB"
    assert code(lambda: guard(a).authorize("T", binding=bind(a, "T"))) == "DEPENDENCY"
    assert (
        code(lambda: guard(a, completed_ops=frozenset({"G"})).authorize("G", binding=bind(a, "G")))
        == "DUPLICATE"
    )
    assert (
        code(lambda: guard(a, attempted_ops=frozenset({"G"})).authorize("G", binding=bind(a, "G")))
        == "NOT_RETRIED"
    )
    assert code(lambda: guard(a, consumed={"graph_build": 1}).authorize("G", binding=bind(a, "G"))) == "COUNT"
    assert code(lambda: guard(a).authorize_request("final_test")) == "SCOPE"
    guard(a).authorize_request("main_experiment")
    late = guard(a, clock=lambda: NOW + timedelta(days=3))
    assert code(lambda: late.authorize("G", binding=bind(a, "G"))) == "EXPIRED"
    revoked = seal_operations(a.model_dump(mode="python") | {"revoked": True})
    assert code(lambda: guard(revoked).authorize("G", binding=bind(a, "G"))) == "REVOKED"
    closed = seal_operations(a.model_dump(mode="python") | {"closed_at": NOW})
    assert code(lambda: guard(closed).authorize("G", binding=bind(a, "G"))) == "CLOSED"
    tampered = a.model_copy(update={"approval_reference": "edited"})
    assert code(lambda: guard(tampered).authorize("G", binding=bind(a, "G"))) == "TAMPERED"
    none = OperationsGuard(None, fixture_operations_context())
    assert code(lambda: none.authorize("G", binding={})) == "NO_CAMPAIGN_AUTHORIZATION"
