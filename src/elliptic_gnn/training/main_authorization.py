"""Main-development campaign authorisation (amendment v1.0.3; MAIN_CAMPAIGN_EXECUTION_GUIDE.md).

A sealed ``main-campaign-authorization/v1`` record authorises one main-development campaign (FAZ 7B): an exact
list of new training jobs and an exact list of historical checkpoint-reuse slots. It is a separate schema; the
historical ``campaign-authorization/v1|v2`` and ``campaign-continuation/v1`` records and their hashes are
untouched.
Besides every binding of a v2 record it binds the HPO selection manifest (self-hash and file hash), the
selected
configuration hash of every model, the compatibility-chain head, the scaler and proxy-scaler manifests, a
per-job artifact destination, the reuse slots with their source checkpoint and prediction hashes, the clean
validation operations and separate limits for training runs and reuse registrations.

:class:`MainCampaignGuard` checks a training request or a reuse registration against the record and the live
context and returns a :class:`CampaignGrant` (same ``allows_fold`` contract as every other grant). Completed
or
attempted jobs, unregistered or already registered reuse slots, the final test and every binding mismatch are
refused before any model code runs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.experiments.plan import Job
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError, CampaignGrant

__all__ = [
    "MAIN_SCHEMA",
    "VALIDATION_OPERATIONS",
    "MainCampaignAuthorization",
    "MainCampaignContext",
    "MainCampaignGuard",
    "ReuseSlot",
    "seal_main",
]

MAIN_SCHEMA = "main-campaign-authorization/v1"
VALIDATION_OPERATIONS = ("clean_validation_inference", "validation_threshold_selection")


class ReuseSlot(StrictModel):
    slot_id: str
    model_id: str
    feature_set: Literal["TX", "LOCAL", "FULL"]
    fold: str
    seed: int
    config_hash: Hex64
    source_campaign_id: str
    source_job_id: str
    source_attempt_id: str
    source_checkpoint_sha256: Hex64
    source_predictions_sha256: Hex64
    source_freeze_record_sha256: Hex64
    source_authorization_sha256: Hex64


class MainCampaignAuthorization(StrictModel):
    schema_id: Literal["main-campaign-authorization/v1"] = "main-campaign-authorization/v1"
    campaign_id: str = Field(min_length=1)
    approved_phase: Literal["FAZ_7B"]
    scope: Literal["main_experiment"]
    protocol_freeze_sha256: Hex64
    compatibility_chain_head_sha256: Hex64 | None
    plan_sha256: Hex64
    matrix_sha256: Hex64
    selection_campaign_id: str
    selection_manifest_sha256: Hex64
    selection_manifest_file_sha256: Hex64
    selected_config_hashes: dict[str, Hex64]
    source_fingerprint: Hex64
    environment_fingerprint: Hex64
    dataset_manifest_sha256: Hex64
    graph_artifact_root: str
    graph_index_sha256: Hex64
    scaler_manifest_sha256: Hex64
    proxy_scaler_manifest_sha256: Hex64
    allowed_job_ids: list[str]
    job_config_hashes: dict[str, Hex64]
    job_devices: dict[str, Literal["cpu", "cuda"]]
    job_models: dict[str, str]
    job_folds: dict[str, str]
    job_feature_sets: dict[str, str]
    job_seeds: dict[str, int]
    job_destinations: dict[str, str]
    reuse_slots: list[ReuseSlot]
    validation_operations: list[str]
    max_training_runs: int = Field(ge=0)
    max_reuse_registrations: int = Field(ge=0)
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    approval_reference: str = Field(min_length=1)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> MainCampaignAuthorization:
        ids = set(self.allowed_job_ids)
        if len(ids) != len(self.allowed_job_ids):
            raise ValueError("duplicate job IDs in the allowlist")
        for name in (
            "job_config_hashes",
            "job_devices",
            "job_models",
            "job_folds",
            "job_feature_sets",
            "job_seeds",
            "job_destinations",
        ):
            if set(getattr(self, name)) != ids:
                raise ValueError(f"{name} must cover exactly the allowed jobs")
        if len(set(self.job_destinations.values())) != len(self.job_destinations):
            raise ValueError("artifact destinations must be unique")
        slots = [s.slot_id for s in self.reuse_slots]
        if len(set(slots)) != len(slots) or set(slots) & ids:
            raise ValueError("reuse slots must be unique and distinct from training jobs")
        if self.max_training_runs != len(ids):
            raise ValueError("max_training_runs must equal the number of authorised training jobs")
        if self.max_reuse_registrations != len(slots):
            raise ValueError("max_reuse_registrations must equal the number of authorised reuse slots")
        if not ids and not slots:
            raise ValueError("a main campaign must cover at least one job or reuse slot")
        if set(self.validation_operations) - set(VALIDATION_OPERATIONS):
            raise ValueError("unknown validation operation")
        for s in self.reuse_slots:
            if self.selected_config_hashes.get(s.model_id) != s.config_hash:
                raise ValueError(f"{s.slot_id}: reuse configuration differs from the selected configuration")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))

    def issued_hash(self) -> str:
        body = self.model_dump(mode="python") | {"revoked": False, "closed_at": None}
        return seal_main(body).authorization_sha256


def seal_main(fields: dict[str, Any]) -> MainCampaignAuthorization:
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = MainCampaignAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return MainCampaignAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


@dataclass(frozen=True)
class MainCampaignContext:
    protocol_freeze_sha256: str
    compatibility_chain_head_sha256: str | None
    plan_sha256: str
    matrix_sha256: str
    selection_manifest_sha256: str | None
    selection_manifest_file_sha256: str | None
    source_fingerprint: str
    environment_fingerprint: str
    dataset_manifest_sha256: str
    graph_artifact_root: str
    graph_index_sha256: str
    scaler_manifest_sha256: str
    proxy_scaler_manifest_sha256: str
    satisfied_dependencies: frozenset[str] = frozenset()
    attempted_job_ids: frozenset[str] = frozenset()
    completed_job_ids: frozenset[str] = frozenset()
    registered_reuse_slots: frozenset[str] = frozenset()
    consumed_training_runs: int = 0
    selected_config_hashes: dict[str, str] = field(default_factory=dict)


class MainCampaignGuard:
    def __init__(
        self,
        auth: MainCampaignAuthorization | None,
        context: MainCampaignContext,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.auth = auth
        self.context = context
        self.clock = clock or (lambda: datetime.now(tz=UTC))

    @staticmethod
    def _deny(code: str, detail: str) -> None:
        raise CampaignAuthorizationError(code, detail)

    def authorize_request(self, request: str) -> None:
        """The final test is never covered by a main-campaign authorisation."""
        a = self._common()
        if request != a.scope:
            self._deny("SCOPE", f"a {a.scope} authorisation cannot authorise {request}")

    def _common(self) -> MainCampaignAuthorization:
        a, c = self.auth, self.context
        if a is None:
            raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", "no main-campaign authorisation")
        if a.body_hash() != a.authorization_sha256:
            self._deny("TAMPERED", "authorisation content does not match its hash")
        if a.revoked:
            self._deny("REVOKED", "authorisation was revoked")
        if a.closed_at is not None:
            self._deny("CLOSED", f"authorisation closed at {a.closed_at}")
        if not (a.issued_at <= self.clock() < a.expires_at):
            self._deny("EXPIRED", f"authorisation valid {a.issued_at}..{a.expires_at}")
        pairs = (
            ("PROTOCOL_HASH", a.protocol_freeze_sha256, c.protocol_freeze_sha256),
            ("COMPATIBILITY", a.compatibility_chain_head_sha256, c.compatibility_chain_head_sha256),
            ("PLAN_HASH", a.plan_sha256, c.plan_sha256),
            ("MATRIX_HASH", a.matrix_sha256, c.matrix_sha256),
            ("SELECTION_MANIFEST", a.selection_manifest_sha256, c.selection_manifest_sha256),
            ("SELECTION_MANIFEST", a.selection_manifest_file_sha256, c.selection_manifest_file_sha256),
            ("SOURCE_FINGERPRINT", a.source_fingerprint, c.source_fingerprint),
            ("ENVIRONMENT", a.environment_fingerprint, c.environment_fingerprint),
            ("DATASET_HASH", a.dataset_manifest_sha256, c.dataset_manifest_sha256),
            ("GRAPH_HASH", a.graph_artifact_root, c.graph_artifact_root),
            ("GRAPH_HASH", a.graph_index_sha256, c.graph_index_sha256),
            ("SCALER_MANIFEST", a.scaler_manifest_sha256, c.scaler_manifest_sha256),
            ("SCALER_MANIFEST", a.proxy_scaler_manifest_sha256, c.proxy_scaler_manifest_sha256),
        )
        for code, bound, live in pairs:
            if bound != live:
                self._deny(code, f"bound {code.lower()} differs from the live value")
        for model, h in a.selected_config_hashes.items():
            if c.selected_config_hashes.get(model) != h:
                self._deny(
                    "SELECTED_CONFIG", f"{model}: selected configuration differs from the authorised one"
                )
        return a

    def _grant(self, a: MainCampaignAuthorization, job: Any, operation: str) -> CampaignGrant:
        return CampaignGrant(
            job.job_id if hasattr(job, "job_id") else job.slot_id,
            operation,
            job.fold,
            job.feature_set,
            job.model_id,
            job.seed,
            a.dataset_manifest_sha256,
            a.graph_artifact_root,
            a.authorization_sha256,
        )

    def authorize_train(self, job: Job, cfg_hash: str, destination: str) -> CampaignGrant:
        a, c = self._common(), self.context
        jid = job.job_id
        if job.stage != "dev" or job.required_authorization != a.scope or job.operation != "train":
            self._deny("SCOPE", f"{a.approved_phase} cannot authorise {jid} ({job.stage}/{job.operation})")
        if jid not in a.allowed_job_ids:
            self._deny("JOB", f"{jid} is not in the allowlist")
        if a.job_devices[jid] != job.device:
            self._deny("DEVICE", f"{jid}: device {job.device} not authorised")
        if a.job_config_hashes[jid] != cfg_hash:
            self._deny("CONFIG_HASH", f"{jid}: configuration hash differs from the authorised one")
        if (a.job_models[jid], a.job_folds[jid], a.job_feature_sets[jid], a.job_seeds[jid]) != (
            job.model_id,
            job.fold,
            job.feature_set,
            job.seed,
        ):
            self._deny("JOB_BINDING", f"{jid}: model/fold/feature set/seed differ from the authorised job")
        if a.job_destinations[jid] != destination:
            self._deny("DESTINATION", f"{jid}: artifact destination differs from the authorised one")
        missing = [d for d in job.depends_on if d not in c.satisfied_dependencies]
        if missing:
            self._deny("DEPENDENCY", f"{jid}: unmet dependencies {missing}")
        if jid in c.completed_job_ids:
            self._deny("DUPLICATE", f"{jid} already completed")
        if jid in c.attempted_job_ids:
            self._deny("NOT_RETRIED", f"{jid} already has an attempt; it is not retried")
        if c.consumed_training_runs >= a.max_training_runs:
            self._deny("TRAINING_COUNT", f"{c.consumed_training_runs}/{a.max_training_runs} runs consumed")
        return self._grant(a, job, "train")

    def authorize_reuse(self, slot_id: str) -> tuple[ReuseSlot, CampaignGrant]:
        a, c = self._common(), self.context
        slot = next((s for s in a.reuse_slots if s.slot_id == slot_id), None)
        if slot is None:
            self._deny("REUSE_SLOT", f"{slot_id} is not an authorised reuse slot")
        assert slot is not None
        if slot_id in c.registered_reuse_slots:
            self._deny("DUPLICATE_REUSE", f"{slot_id} is already registered")
        if len(c.registered_reuse_slots) >= a.max_reuse_registrations:
            self._deny("REUSE_COUNT", "reuse registrations exhausted")
        if f"selection:{slot.model_id}" not in c.satisfied_dependencies:
            self._deny("DEPENDENCY", f"{slot_id}: selection:{slot.model_id} is not satisfied")
        return slot, self._grant(a, slot, "inference")
