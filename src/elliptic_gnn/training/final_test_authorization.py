"""Final-test campaign authorisation (amendment v1.0.5; FINAL_TEST_AUTHORIZATION_POLICY.md).

A sealed ``final-test-campaign-authorization/v1`` record authorises operations of the single locked-test
campaign:
test graph construction (``test_graph_build``) and inference (``test_inference``). It is separate from, and in
addition to, the HMAC-signed test-access authorisation of :mod:`infrastructure.test_access` (which opens the
single-campaign lock); both are required. It binds the freeze record, the compatibility-chain head, plan and
matrix,
the final test plan and final checkpoint manifest, the FAZ 7B and FAZ 8 threshold manifests, the
perturbation policy,
source, environment and dataset, the SHA-256 of the signed test-access authorisation file, the test campaign
identity,
every operation (model, feature set, seed, device, configuration and checkpoint hash, graph condition,
perturbation,
destination, dependencies) and a limit per operation type.

Continuation: an authorisation with ``continuation_of`` keeps the test campaign identity, the final test
plan and
scope, and may list only operations of its predecessor (the runner additionally refuses every attempted
operation).
No training operation exists in this schema; there is no retry. :class:`FinalTestGuard` refuses before any
model or
data code runs; historical authorisations of other schemas never open test access.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError, CampaignGrant

__all__ = [
    "FINAL_TEST_SCHEMA",
    "FinalOperation",
    "FinalTestAuthorization",
    "FinalTestContext",
    "FinalTestGuard",
    "seal_final",
]

FINAL_TEST_SCHEMA = "final-test-campaign-authorization/v1"
TEST_STEPS = tuple(range(35, 50))


class FinalOperation(StrictModel):
    op_id: str
    operation: Literal["test_graph_build", "test_inference"]
    experiment_id: str
    model_id: str
    feature_set: Literal["TX", "LOCAL", "FULL"]
    fold: Literal["F3"]
    seed: int
    device: Literal["cpu", "cuda"]
    config_hash: Hex64
    graph_condition: str
    perturbation: list[Any] | None = None
    slot_id: str | None = None
    checkpoint_sha256: Hex64 | None = None
    depends_on: list[str] = Field(default_factory=list)
    destination: str


class FinalTestAuthorization(StrictModel):
    schema_id: Literal["final-test-campaign-authorization/v1"] = "final-test-campaign-authorization/v1"
    authorization_id: str = Field(min_length=1)
    test_campaign_id: str = Field(min_length=1)
    approved_phase: Literal["FAZ_9"]
    scope: Literal["final_test"]
    continuation_of: str | None = None
    protocol_freeze_sha256: Hex64
    compatibility_chain_head_sha256: Hex64 | None
    plan_sha256: Hex64
    matrix_sha256: Hex64
    final_test_plan_sha256: Hex64
    final_checkpoint_manifest_sha256: Hex64
    main_threshold_manifest_sha256: Hex64
    controlled_threshold_manifest_sha256: Hex64
    policy_sections_sha256: Hex64
    source_fingerprint: Hex64
    environment_fingerprint: Hex64
    dataset_manifest_sha256: Hex64
    test_access_authorization_sha256: Hex64
    test_steps: list[int]
    operations: list[FinalOperation]
    max_graph_builds: int = Field(ge=0)
    max_inference_evals: int = Field(ge=0)
    max_training_runs: Literal[0] = 0
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    approval_reference: str = Field(min_length=1)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> FinalTestAuthorization:
        ids = [o.op_id for o in self.operations]
        if not ids:
            raise ValueError("a final-test authorisation must cover at least one operation")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate operation IDs")
        dests = [o.destination for o in self.operations]
        if len(set(dests)) != len(dests):
            raise ValueError("artifact destinations must be unique")
        counts = (
            sum(o.operation == "test_graph_build" for o in self.operations),
            sum(o.operation == "test_inference" for o in self.operations),
        )
        if counts != (self.max_graph_builds, self.max_inference_evals):
            raise ValueError("limits must equal the number of authorised operations of each type")
        for o in self.operations:
            if o.operation == "test_inference" and not (o.slot_id and o.checkpoint_sha256):
                raise ValueError(f"{o.op_id}: an inference operation needs its checkpoint slot and hash")
        if tuple(self.test_steps) != TEST_STEPS:
            raise ValueError("the final test covers exactly steps 35-49")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        if self.continuation_of is not None and self.continuation_of == self.authorization_id:
            raise ValueError("a continuation names its predecessor")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))

    def issued_hash(self) -> str:
        return seal_final(
            self.model_dump(mode="python") | {"revoked": False, "closed_at": None}
        ).authorization_sha256

    def operation(self, op_id: str) -> FinalOperation | None:
        return next((o for o in self.operations if o.op_id == op_id), None)


def seal_final(fields: dict[str, Any]) -> FinalTestAuthorization:
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = FinalTestAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return FinalTestAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


BINDINGS = (
    ("PROTOCOL_HASH", "protocol_freeze_sha256"),
    ("COMPATIBILITY", "compatibility_chain_head_sha256"),
    ("PLAN_HASH", "plan_sha256"),
    ("MATRIX_HASH", "matrix_sha256"),
    ("FINAL_TEST_PLAN", "final_test_plan_sha256"),
    ("CHECKPOINT_MANIFEST", "final_checkpoint_manifest_sha256"),
    ("THRESHOLD_MANIFEST", "main_threshold_manifest_sha256"),
    ("THRESHOLD_MANIFEST", "controlled_threshold_manifest_sha256"),
    ("POLICY", "policy_sections_sha256"),
    ("SOURCE_FINGERPRINT", "source_fingerprint"),
    ("ENVIRONMENT", "environment_fingerprint"),
    ("DATASET_HASH", "dataset_manifest_sha256"),
    ("TEST_ACCESS_AUTHORIZATION", "test_access_authorization_sha256"),
)


@dataclass(frozen=True)
class FinalTestContext:
    live: dict[str, Any]
    satisfied_dependencies: frozenset[str] = frozenset()
    attempted_ops: frozenset[str] = frozenset()
    completed_ops: frozenset[str] = frozenset()
    consumed: dict[str, int] = field(default_factory=dict)
    lock_state: str = "LOCKED"
    lock_campaign: str | None = None
    predecessor_ops: frozenset[str] | None = None


class FinalTestGuard:
    def __init__(
        self,
        auth: FinalTestAuthorization | None,
        context: FinalTestContext,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.auth = auth
        self.context = context
        self.clock = clock or (lambda: datetime.now(tz=UTC))

    @staticmethod
    def _deny(code: str, detail: str) -> None:
        raise CampaignAuthorizationError(code, detail)

    def _common(self) -> FinalTestAuthorization:
        a = self.auth
        if a is None:
            raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", "no final-test authorisation")
        if a.body_hash() != a.authorization_sha256:
            self._deny("TAMPERED", "authorisation content does not match its hash")
        if a.revoked:
            self._deny("REVOKED", "authorisation was revoked")
        if a.closed_at is not None:
            self._deny("CLOSED", f"authorisation closed at {a.closed_at}")
        if not (a.issued_at <= self.clock() < a.expires_at):
            self._deny("EXPIRED", f"authorisation valid {a.issued_at}..{a.expires_at}")
        for code, name in BINDINGS:
            if getattr(a, name) != self.context.live.get(name):
                self._deny(code, f"bound {name} differs from the live value")
        if self.context.lock_state not in ("LOCKED", "OPEN"):
            self._deny("LOCK_CLOSED", f"the final test lock is {self.context.lock_state}")
        if self.context.lock_state == "OPEN" and self.context.lock_campaign != a.test_campaign_id:
            self._deny("CAMPAIGN_IDENTITY", "another test campaign holds the lock")
        if a.continuation_of is not None:
            pred = self.context.predecessor_ops
            if pred is None:
                self._deny("CONTINUATION", f"predecessor {a.continuation_of} missing or of another campaign")
            assert pred is not None
            extra = [o.op_id for o in a.operations if o.op_id not in pred]
            if extra:
                self._deny("CONTINUATION", f"operations outside the predecessor's allowlist: {extra[:3]}")
        return a

    def authorize_request(self, request: str) -> None:
        a = self._common()
        if request != a.scope:
            self._deny("SCOPE", f"a {a.scope} authorisation cannot authorise {request}")

    def authorize(self, op_id: str, *, binding: dict[str, Any]) -> tuple[FinalOperation, CampaignGrant]:
        a, c = self._common(), self.context
        if c.lock_state != "OPEN":
            self._deny("LOCK_NOT_OPEN", "the final test lock is not open for this campaign")
        op = a.operation(op_id)
        if op is None:
            self._deny("JOB", f"{op_id} is not an authorised operation")
        assert op is not None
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
        )
        for key in keys:
            if binding.get(key) != getattr(op, key):
                self._deny("JOB_BINDING", f"{op_id}: {key} differs from the authorised operation")
        if list(binding.get("perturbation") or []) != list(op.perturbation or []):
            self._deny("PERTURBATION", f"{op_id}: perturbation differs from the authorised one")
        if op.checkpoint_sha256 is not None and binding.get("checkpoint_sha256") != op.checkpoint_sha256:
            self._deny("CHECKPOINT", f"{op_id}: checkpoint differs from the authorised one")
        missing = [d for d in op.depends_on if d not in c.satisfied_dependencies]
        if missing:
            self._deny("DEPENDENCY", f"{op_id}: unmet dependencies {missing}")
        if op_id in c.completed_ops:
            self._deny("DUPLICATE", f"{op_id} already completed")
        if op_id in c.attempted_ops:
            self._deny("NOT_RETRIED", f"{op_id} already has an attempt; it is not retried")
        limit = a.max_graph_builds if op.operation == "test_graph_build" else a.max_inference_evals
        if c.consumed.get(op.operation, 0) >= limit:
            self._deny("COUNT", f"{op.operation} limit {limit} reached")
        grant = CampaignGrant(
            op_id,
            "inference",
            "F3",
            op.feature_set,
            op.model_id,
            op.seed,
            a.dataset_manifest_sha256,
            binding["graph_artifact_root"],
            a.authorization_sha256,
        )
        return op, grant
