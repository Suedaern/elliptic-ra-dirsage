"""Amendment v1.0.5: final-test-campaign-authorization/v1 schema and guard (synthetic fixtures only)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.final_test_authorization import FinalTestContext, FinalTestGuard, seal_final
from elliptic_gnn.training.freeze_sentinels import FIX, NOW

LIVE = {
    "protocol_freeze_sha256": FIX["protocol"],
    "compatibility_chain_head_sha256": FIX["compat"],
    "plan_sha256": FIX["plan"],
    "matrix_sha256": FIX["matrix"],
    "final_test_plan_sha256": FIX["candidates"],
    "final_checkpoint_manifest_sha256": FIX["order"],
    "main_threshold_manifest_sha256": FIX["parent"],
    "controlled_threshold_manifest_sha256": FIX["parent_revoked"],
    "policy_sections_sha256": FIX["parent_freeze"],
    "source_fingerprint": FIX["source"],
    "environment_fingerprint": FIX["env"],
    "dataset_manifest_sha256": FIX["dataset"],
    "test_access_authorization_sha256": FIX["index"],
}
GROOT = "artifacts/finaltest/T/graphs"


def ops() -> list[dict[str, Any]]:
    base = {"feature_set": "TX", "fold": "F3", "seed": 42, "config_hash": "c" * 64}
    return [
        base
        | {
            "op_id": "TEST-GRAPH:clean",
            "operation": "test_graph_build",
            "experiment_id": "TEST-GRAPH",
            "model_id": "clean",
            "seed": 0,
            "device": "cpu",
            "graph_condition": "graphs",
            "destination": "d/g",
        },
        base
        | {
            "op_id": "TEST-CLEAN:s",
            "operation": "test_inference",
            "experiment_id": "TEST-CLEAN",
            "model_id": "sage",
            "device": "cuda",
            "graph_condition": "clean",
            "slot_id": "s",
            "checkpoint_sha256": "f" * 64,
            "depends_on": ["test_graph:TEST-GRAPH:clean"],
            "destination": "d/c",
        },
        base
        | {
            "op_id": "TEST-ROB:x",
            "operation": "test_inference",
            "experiment_id": "TEST-ROB",
            "model_id": "sage",
            "device": "cuda",
            "graph_condition": "P1-100-s101",
            "perturbation": ["P1", 0.1, 101],
            "slot_id": "s",
            "checkpoint_sha256": "f" * 64,
            "destination": "d/r",
        },
    ]


def auth(**kw: Any) -> Any:
    o = kw.pop("operations", ops())
    return seal_final(
        {
            "authorization_id": "FT-1",
            "test_campaign_id": "T",
            "approved_phase": "FAZ_9",
            "scope": "final_test",
            **LIVE,
            "test_steps": list(range(35, 50)),
            "operations": o,
            "max_graph_builds": sum(x["operation"] == "test_graph_build" for x in o),
            "max_inference_evals": sum(x["operation"] == "test_inference" for x in o),
            "issued_at": NOW - timedelta(hours=1),
            "expires_at": NOW + timedelta(days=1),
            "approved_by_user": True,
            "approval_statement": "SYNTHETIC TEST FIXTURE - final test",
            "approval_reference": "synthetic",
        }
        | kw
    )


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
        "graph_condition",
        "slot_id",
        "destination",
        "checkpoint_sha256",
    )
    return (
        {k: getattr(o, k) for k in keys} | {"perturbation": o.perturbation, "graph_artifact_root": GROOT} | kw
    )


def guard(
    a: Any, *, lock: str = "OPEN", campaign: str | None = "T", clock: Any = None, **kw: Any
) -> FinalTestGuard:
    deps = kw.pop("deps", frozenset({"test_graph:TEST-GRAPH:clean"}))
    ctx = FinalTestContext(LIVE | kw.pop("live", {}), deps, lock_state=lock, lock_campaign=campaign, **kw)
    return FinalTestGuard(a, ctx, clock=clock or (lambda: NOW))


def code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


def test_schema() -> None:
    a = auth()
    assert a.max_training_runs == 0 and a.body_hash() == a.authorization_sha256
    o = ops()
    with pytest.raises(ValueError, match="duplicate"):
        auth(operations=[*o, dict(o[0], destination="x")])
    with pytest.raises(ValueError, match="destinations"):
        auth(operations=[o[0], dict(o[1], destination="d/g")])
    with pytest.raises(ValueError, match="limits"):
        auth(max_inference_evals=5)
    with pytest.raises(ValueError, match="checkpoint slot"):
        auth(operations=[dict(o[1], checkpoint_sha256=None)])
    with pytest.raises(ValueError, match="35-49"):
        auth(test_steps=list(range(29, 35)))
    with pytest.raises(ValueError, match="expiry"):
        auth(expires_at=NOW - timedelta(days=2))
    with pytest.raises(ValueError, match="predecessor"):
        auth(continuation_of="FT-1")
    with pytest.raises(ValueError, match="at least one"):
        auth(operations=[])
    with pytest.raises(ValueError, match="max_training_runs"):
        auth(max_training_runs=1)  # training is not representable
    with pytest.raises(ValueError, match="operation"):
        auth(operations=[dict(o[1], operation="train")])
    assert auth(revoked=True).issued_hash() == a.issued_hash()


def test_guard_allows_exact_operation() -> None:
    a = auth()
    op, grant = guard(a).authorize("TEST-CLEAN:s", binding=bind(a, "TEST-CLEAN:s"))
    assert op.slot_id == "s" and grant.operation == "inference" and grant.graph_artifact_root == GROOT
    guard(a).authorize_request("final_test")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"feature_set": "LOCAL"}, "JOB_BINDING"),
        ({"seed": 7}, "JOB_BINDING"),
        ({"graph_condition": "p2_max_rewired"}, "JOB_BINDING"),
        ({"slot_id": "other"}, "JOB_BINDING"),
        ({"model_id": "rf"}, "JOB_BINDING"),
        ({"checkpoint_sha256": "0" * 64}, "CHECKPOINT"),
        ({"checkpoint_sha256": None}, "CHECKPOINT"),
    ],
)
def test_binding_refusals(change: dict[str, Any], expected: str) -> None:
    a = auth()
    assert (
        code(lambda: guard(a).authorize("TEST-CLEAN:s", binding=bind(a, "TEST-CLEAN:s", **change)))
        == expected
    )


def test_perturbation_and_lifecycle_refusals() -> None:
    a = auth()
    b = bind(a, "TEST-ROB:x")
    assert (
        code(lambda: guard(a).authorize("TEST-ROB:x", binding=b | {"perturbation": ["P1", 0.25, 101]}))
        == "PERTURBATION"
    )
    assert (
        code(lambda: guard(a).authorize("TEST-ROB:x", binding=b | {"perturbation": ["P1", 0.1, 202]}))
        == "PERTURBATION"
    )
    c = bind(a, "TEST-CLEAN:s")
    assert code(lambda: guard(a, deps=frozenset()).authorize("TEST-CLEAN:s", binding=c)) == "DEPENDENCY"
    assert (
        code(lambda: guard(a, completed_ops=frozenset({"TEST-CLEAN:s"})).authorize("TEST-CLEAN:s", binding=c))
        == "DUPLICATE"
    )
    assert (
        code(lambda: guard(a, attempted_ops=frozenset({"TEST-CLEAN:s"})).authorize("TEST-CLEAN:s", binding=c))
        == "NOT_RETRIED"
    )
    assert (
        code(lambda: guard(a, consumed={"test_inference": 2}).authorize("TEST-CLEAN:s", binding=c)) == "COUNT"
    )
    assert code(lambda: guard(a).authorize("nope", binding=c)) == "JOB"
    assert (
        code(lambda: guard(a, lock="LOCKED", campaign=None).authorize("TEST-CLEAN:s", binding=c))
        == "LOCK_NOT_OPEN"
    )
    assert (
        code(lambda: guard(a, campaign="OTHER").authorize("TEST-CLEAN:s", binding=c)) == "CAMPAIGN_IDENTITY"
    )
    assert (
        code(
            lambda: guard(a, lock="LOCKED_CAMPAIGN_LIMIT_REACHED", campaign=None).authorize_request(
                "final_test"
            )
        )
        == "LOCK_CLOSED"
    )
    assert code(lambda: guard(a).authorize_request("main_experiment")) == "SCOPE"
    assert (
        code(lambda: guard(a, clock=lambda: NOW + timedelta(days=3)).authorize("TEST-CLEAN:s", binding=c))
        == "EXPIRED"
    )
    assert code(lambda: guard(auth(revoked=True)).authorize("TEST-CLEAN:s", binding=c)) == "REVOKED"
    assert code(lambda: guard(auth(closed_at=NOW)).authorize("TEST-CLEAN:s", binding=c)) == "CLOSED"
    assert (
        code(
            lambda: guard(a.model_copy(update={"approval_reference": "x"})).authorize(
                "TEST-CLEAN:s", binding=c
            )
        )
        == "TAMPERED"
    )
    assert (
        code(lambda: FinalTestGuard(None, FinalTestContext(LIVE)).authorize_request("final_test"))
        == "NO_CAMPAIGN_AUTHORIZATION"
    )
    for name in LIVE:
        assert code(lambda n=name: guard(a, live={n: "0" * 64}).authorize("TEST-CLEAN:s", binding=c)) not in (
            "ALLOWED",
        )


def test_continuation_keeps_identity_and_allowlist() -> None:
    o = ops()
    cont = auth(authorization_id="FT-1-C1", continuation_of="FT-1", operations=o[1:])
    c = bind(cont, "TEST-CLEAN:s")
    pred = frozenset(x["op_id"] for x in o)
    assert code(lambda: guard(cont, predecessor_ops=pred).authorize("TEST-CLEAN:s", binding=c)) == "ALLOWED"
    assert code(lambda: guard(cont).authorize("TEST-CLEAN:s", binding=c)) == "CONTINUATION"
    assert (
        code(
            lambda: guard(cont, predecessor_ops=frozenset({"TEST-ROB:x"})).authorize(
                "TEST-CLEAN:s", binding=c
            )
        )
        == "CONTINUATION"
    )
