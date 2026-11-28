"""Operations campaign authorisation (amendment v1.0.4; FAZ 8).

A sealed ``operations-campaign-authorization/v1`` record authorises one campaign of typed operations: graph
construction (``graph_build``), training (``train``) and inference (``inference``). Each operation is bound
to its job,
model, feature set, fold, seed, device, configuration hash, graph variant, perturbation, checkpoint
reference (and the
checkpoint hash when the checkpoint exists at authorisation time), threshold reference and artifact
destination; each
type has its own limit. The record also binds the freeze record, the compatibility-chain head, plan, matrix,
the HPO
selection manifest, the main checkpoint and threshold manifests, the perturbation and SP manifests, source,
environment,
dataset, graph and scaler identities. Historical authorisation schemas are untouched.

:class:`OperationsGuard` refuses an operation before any model or graph code runs: tampered, revoked, closed
or expired
records, any binding mismatch, operations outside the allowlist, wrong job binding or destination, unmet
dependencies,
duplicates, attempted operations (no retry), exhausted limits and the final test.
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
    "OPERATIONS_SCHEMA",
    "Operation",
    "OperationsAuthorization",
    "OperationsContext",
    "OperationsGuard",
    "seal_operations",
]

OPERATIONS_SCHEMA = "operations-campaign-authorization/v1"
OP_TYPES = ("graph_build", "train", "inference")


class Operation(StrictModel):
    op_id: str
    operation: Literal["graph_build", "train", "inference"]
    experiment_id: str
    model_id: str
    feature_set: Literal["TX", "LOCAL", "FULL"]
    fold: str
    seed: int
    device: Literal["cpu", "cuda"]
    config_hash: Hex64
    graph_variant: str
    perturbation: list[Any] | None = None
    checkpoint_ref: str | None = None
    checkpoint_sha256: Hex64 | None = None
    threshold_ref: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    destination: str


class OperationsAuthorization(StrictModel):
    schema_id: Literal["operations-campaign-authorization/v1"] = "operations-campaign-authorization/v1"
    campaign_id: str = Field(min_length=1)
    approved_phase: Literal["FAZ_8"]
    scope: Literal["main_experiment"]
    protocol_freeze_sha256: Hex64
    compatibility_chain_head_sha256: Hex64 | None
    plan_sha256: Hex64
    matrix_sha256: Hex64
    selection_manifest_sha256: Hex64
    main_checkpoint_manifest_sha256: Hex64
    main_threshold_manifest_sha256: Hex64
    perturbation_manifest_sha256: Hex64
    sp_manifest_sha256: Hex64
    source_fingerprint: Hex64
    environment_fingerprint: Hex64
    dataset_manifest_sha256: Hex64
    graph_artifact_root: str
    graph_index_sha256: Hex64
    scaler_manifest_sha256: Hex64
    proxy_scaler_manifest_sha256: Hex64
    operations: list[Operation]
    max_graph_builds: int = Field(ge=0)
    max_training_runs: int = Field(ge=0)
    max_inference_evals: int = Field(ge=0)
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    approval_reference: str = Field(min_length=1)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> OperationsAuthorization:
        ids = [o.op_id for o in self.operations]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate operation IDs")
        if not ids:
            raise ValueError("an operations campaign must cover at least one operation")
        dests = [o.destination for o in self.operations]
        if len(set(dests)) != len(dests):
            raise ValueError("artifact destinations must be unique")
        counts = {t: sum(o.operation == t for o in self.operations) for t in OP_TYPES}
        if (counts["graph_build"], counts["train"], counts["inference"]) != (
            self.max_graph_builds,
            self.max_training_runs,
            self.max_inference_evals,
        ):
            raise ValueError("limits must equal the number of authorised operations of each type")
        for o in self.operations:
            if o.operation == "inference" and not o.checkpoint_ref:
                raise ValueError(f"{o.op_id}: an inference operation needs a checkpoint reference")
            if o.feature_set != "TX" or o.fold != "F3":
                raise ValueError(f"{o.op_id}: FAZ 8 operations are TX / F3 only")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))

    def issued_hash(self) -> str:
        body = self.model_dump(mode="python") | {"revoked": False, "closed_at": None}
        return seal_operations(body).authorization_sha256

    def operation(self, op_id: str) -> Operation | None:
        return next((o for o in self.operations if o.op_id == op_id), None)


def seal_operations(fields: dict[str, Any]) -> OperationsAuthorization:
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = OperationsAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return OperationsAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


BINDINGS = (
    ("PROTOCOL_HASH", "protocol_freeze_sha256"),
    ("COMPATIBILITY", "compatibility_chain_head_sha256"),
    ("PLAN_HASH", "plan_sha256"),
    ("MATRIX_HASH", "matrix_sha256"),
    ("SELECTION_MANIFEST", "selection_manifest_sha256"),
    ("MAIN_MANIFEST", "main_checkpoint_manifest_sha256"),
    ("MAIN_MANIFEST", "main_threshold_manifest_sha256"),
    ("PERTURBATION_MANIFEST", "perturbation_manifest_sha256"),
    ("SP_MANIFEST", "sp_manifest_sha256"),
    ("SOURCE_FINGERPRINT", "source_fingerprint"),
    ("ENVIRONMENT", "environment_fingerprint"),
    ("DATASET_HASH", "dataset_manifest_sha256"),
    ("GRAPH_HASH", "graph_artifact_root"),
    ("GRAPH_HASH", "graph_index_sha256"),
    ("SCALER_MANIFEST", "scaler_manifest_sha256"),
    ("SCALER_MANIFEST", "proxy_scaler_manifest_sha256"),
)


@dataclass(frozen=True)
class OperationsContext:
    live: dict[str, Any]
    satisfied_dependencies: frozenset[str] = frozenset()
    attempted_ops: frozenset[str] = frozenset()
    completed_ops: frozenset[str] = frozenset()
    consumed: dict[str, int] = field(default_factory=dict)


class OperationsGuard:
    def __init__(
        self,
        auth: OperationsAuthorization | None,
        context: OperationsContext,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.auth = auth
        self.context = context
        self.clock = clock or (lambda: datetime.now(tz=UTC))

    @staticmethod
    def _deny(code: str, detail: str) -> None:
        raise CampaignAuthorizationError(code, detail)

    def _common(self) -> OperationsAuthorization:
        a = self.auth
        if a is None:
            raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", "no operations authorisation")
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
        return a

    def authorize_request(self, request: str) -> None:
        a = self._common()
        if request != a.scope:
            self._deny("SCOPE", f"a {a.scope} authorisation cannot authorise {request}")

    def authorize(self, op_id: str, *, binding: dict[str, Any]) -> tuple[Operation, CampaignGrant]:
        """One authorised operation; ``binding`` is the live job identity (model, seed, config hash, ...)."""
        a, c = self._common(), self.context
        op = a.operation(op_id)
        if op is None:
            self._deny("JOB", f"{op_id} is not an authorised operation")
        assert op is not None
        for key in (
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
        ):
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
        limit = {
            "graph_build": a.max_graph_builds,
            "train": a.max_training_runs,
            "inference": a.max_inference_evals,
        }[op.operation]
        if c.consumed.get(op.operation, 0) >= limit:
            self._deny("COUNT", f"{op.operation} limit {limit} reached")
        grant = CampaignGrant(
            op_id,
            "train" if op.operation == "train" else "inference",
            op.fold,
            op.feature_set,
            op.model_id,
            op.seed,
            a.dataset_manifest_sha256,
            a.graph_artifact_root,
            a.authorization_sha256,
        )
        return op, grant
