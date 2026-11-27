"""Restricted campaign continuation authorisation (amendment v1.0.2; CAMPAIGN_EXECUTION_GUIDE.md,
continuation).

A ``campaign-continuation/v1`` record continues a partially executed, **revoked**
``campaign-authorization/v2`` campaign under a newer freeze record. It is a separate schema (the v2 record
and its hash stay untouched) and binds, besides everything a v2 record binds:

* the parent campaign, the parent's issued hash (as recorded in the historical job records) and its revoked
  hash, the parent freeze record and the cross-version compatibility record;
* the original plan, matrix, candidate-list and execution-order hashes;
* an allowlist of **never-attempted** jobs only, each with its configuration hash, device, model, fold,
  feature set and seed;
* at most one artifact-recovery assessment of one historical FAILED attempt (checkpoint and prediction hashes,
  configuration hash and failure reason of that attempt), and at most one replacement training attempt of the
  same job, allowed only after a recovery assessment that failed without a systemic finding.

:class:`ContinuationGuard` checks a request against the record and the live context and returns a
:class:`CampaignGrant` (same ``allows_fold`` contract as every other grant). A completed job, an attempted
job, a second recovery and a second replacement are always refused.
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
    "CONTINUATION_SCHEMA",
    "ContinuationAuthorization",
    "ContinuationContext",
    "ContinuationGuard",
    "RecoverySpec",
    "ReplacementSpec",
    "seal_continuation",
]

CONTINUATION_SCHEMA = "campaign-continuation/v1"
RECOVERY_STATUSES = ("RECOVERED_VALIDATED", "RECOVERY_FAILED", "RECOVERY_SYSTEMIC_FAILURE")


class RecoverySpec(StrictModel):
    job_id: str
    original_attempt_id: str
    checkpoint_sha256: Hex64
    predictions_sha256: Hex64
    config_hash: Hex64
    original_failure_reason: str = Field(min_length=1)
    max_assessments: Literal[1] = 1


class ReplacementSpec(StrictModel):
    job_id: str
    original_attempt_id: str
    max_attempts: Literal[1] = 1
    condition: str = Field(min_length=10)


class ContinuationAuthorization(StrictModel):
    schema_id: Literal["campaign-continuation/v1"] = "campaign-continuation/v1"
    continuation_id: str = Field(min_length=1)
    parent_campaign_id: str = Field(min_length=1)
    approved_phase: Literal["FAZ_7A"]
    scope: Literal["hpo"]
    parent_authorization_sha256: Hex64
    parent_revoked_authorization_sha256: Hex64
    parent_protocol_freeze_sha256: Hex64
    protocol_freeze_sha256: Hex64
    compatibility_record_sha256: Hex64
    plan_sha256: Hex64
    matrix_sha256: Hex64
    candidates_sha256: Hex64
    execution_order_sha256: Hex64
    source_fingerprint: Hex64
    environment_fingerprint: Hex64
    dataset_manifest_sha256: Hex64
    graph_artifact_root: str
    graph_index_sha256: Hex64
    allowed_job_ids: list[str]
    job_config_hashes: dict[str, Hex64]
    job_devices: dict[str, Literal["cpu", "cuda"]]
    job_models: dict[str, str]
    job_folds: dict[str, str]
    job_feature_sets: dict[str, str]
    job_seeds: dict[str, int]
    recovery: RecoverySpec | None = None
    replacement: ReplacementSpec | None = None
    max_training_runs: int = Field(ge=0)
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    approval_reference: str = Field(min_length=1)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> ContinuationAuthorization:
        bound = set(self.allowed_job_ids)
        if self.recovery is not None:
            if self.recovery.job_id in bound:
                raise ValueError("the recovery job cannot also be a never-attempted job")
            bound.add(self.recovery.job_id)
        if self.replacement is not None and (
            self.recovery is None
            or (self.replacement.job_id, self.replacement.original_attempt_id)
            != (self.recovery.job_id, self.recovery.original_attempt_id)
        ):
            raise ValueError("a replacement needs a recovery assessment of the same attempt")
        for name in (
            "job_config_hashes",
            "job_devices",
            "job_models",
            "job_folds",
            "job_feature_sets",
            "job_seeds",
        ):
            if set(getattr(self, name)) != bound:
                raise ValueError(f"{name} must cover exactly the allowed and recovery jobs")
        if len(set(self.allowed_job_ids)) != len(self.allowed_job_ids):
            raise ValueError("duplicate job IDs in the allowlist")
        if not bound:
            raise ValueError("a continuation must cover at least one job")
        if self.max_training_runs != len(self.allowed_job_ids) + (1 if self.replacement else 0):
            raise ValueError("max_training_runs must equal the allowed jobs plus the conditional replacement")
        if (
            self.recovery is not None
            and self.recovery.config_hash != self.job_config_hashes[self.recovery.job_id]
        ):
            raise ValueError("recovery configuration hash differs from the job binding")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))

    def issued_hash(self) -> str:
        """Hash of the record as issued (before revocation or closure)."""
        body = self.model_dump(mode="python") | {"revoked": False, "closed_at": None}
        return seal_continuation(body).authorization_sha256


def seal_continuation(fields: dict[str, Any]) -> ContinuationAuthorization:
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = ContinuationAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return ContinuationAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


@dataclass(frozen=True)
class ContinuationContext:
    """Live state the guard compares with the record (hashes, parent state and the ledger)."""

    protocol_freeze_sha256: str
    compatibility_record_sha256: str | None
    plan_sha256: str
    matrix_sha256: str
    candidates_sha256: str
    execution_order_sha256: str
    source_fingerprint: str
    environment_fingerprint: str
    dataset_manifest_sha256: str
    graph_artifact_root: str
    graph_index_sha256: str
    parent_issued_sha256: str | None
    parent_current_sha256: str | None
    parent_revoked: bool
    #: job_id -> ((attempt_id, status), ...) over every version of the campaign
    job_attempts: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    consumed_training_runs: int = 0
    replacement_attempts: int = 0
    recovery_status: str | None = None


class ContinuationGuard:
    def __init__(
        self,
        auth: ContinuationAuthorization | None,
        context: ContinuationContext,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.auth = auth
        self.context = context
        self.clock = clock or (lambda: datetime.now(tz=UTC))

    @staticmethod
    def _deny(code: str, detail: str) -> None:
        raise CampaignAuthorizationError(code, detail)

    def _common(self) -> ContinuationAuthorization:
        a, c = self.auth, self.context
        if a is None:
            raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", "no continuation authorisation")
        if a.body_hash() != a.authorization_sha256:
            self._deny("TAMPERED", "authorisation content does not match its hash")
        if a.revoked:
            self._deny("REVOKED", "authorisation was revoked")
        if a.closed_at is not None:
            self._deny("CLOSED", f"authorisation closed at {a.closed_at}")
        if not (a.issued_at <= self.clock() < a.expires_at):
            self._deny("EXPIRED", f"authorisation valid {a.issued_at}..{a.expires_at}")
        if not c.parent_revoked or c.parent_current_sha256 != a.parent_revoked_authorization_sha256:
            self._deny("PARENT_NOT_REVOKED", "the parent authorisation must be revoked (bound revoked hash)")
        if c.parent_issued_sha256 != a.parent_authorization_sha256:
            self._deny("PARENT_HASH", "the parent authorisation differs from the bound one")
        if (
            c.compatibility_record_sha256 is None
            or c.compatibility_record_sha256 != a.compatibility_record_sha256
        ):
            self._deny("COMPATIBILITY", "the cross-version compatibility record is missing or differs")
        pairs = (
            ("PROTOCOL_HASH", a.protocol_freeze_sha256, c.protocol_freeze_sha256),
            ("PLAN_HASH", a.plan_sha256, c.plan_sha256),
            ("MATRIX_HASH", a.matrix_sha256, c.matrix_sha256),
            ("CANDIDATES_HASH", a.candidates_sha256, c.candidates_sha256),
            ("EXECUTION_ORDER", a.execution_order_sha256, c.execution_order_sha256),
            ("SOURCE_FINGERPRINT", a.source_fingerprint, c.source_fingerprint),
            ("ENVIRONMENT", a.environment_fingerprint, c.environment_fingerprint),
            ("DATASET_HASH", a.dataset_manifest_sha256, c.dataset_manifest_sha256),
            ("GRAPH_HASH", a.graph_artifact_root, c.graph_artifact_root),
            ("GRAPH_HASH", a.graph_index_sha256, c.graph_index_sha256),
        )
        for code, bound, live in pairs:
            if bound != live:
                self._deny(code, f"bound {code.lower()} differs from the live value")
        return a

    def _binding(self, a: ContinuationAuthorization, job: Job, cfg_hash: str) -> None:
        jid = job.job_id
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
        if job.required_authorization != a.scope or job.stage != "hpo" or job.operation != "train":
            self._deny("SCOPE", f"{a.approved_phase} continuation cannot authorise {job.job_id}")

    def _grant(self, a: ContinuationAuthorization, job: Job, operation: str) -> CampaignGrant:
        return CampaignGrant(
            job.job_id,
            operation,
            job.fold,
            job.feature_set,
            job.model_id,
            job.seed,
            a.dataset_manifest_sha256,
            a.graph_artifact_root,
            a.authorization_sha256,
        )

    def _original_failed_only(self, job_id: str, attempt_id: str) -> None:
        atts = self.context.job_attempts.get(job_id, ())
        if atts != ((attempt_id, "FAILED"),):
            self._deny(
                "ATTEMPT_STATE", f"{job_id}: expected exactly the original FAILED attempt, found {atts}"
            )

    def authorize_train(self, job: Job, cfg_hash: str) -> CampaignGrant:
        """A never-attempted job of the allowlist."""
        a = self._common()
        if job.job_id not in a.allowed_job_ids:
            self._deny("JOB", f"{job.job_id} is not a never-attempted job of this continuation")
        self._binding(a, job, cfg_hash)
        atts = self.context.job_attempts.get(job.job_id, ())
        if any(s == "COMPLETED" for _, s in atts):
            self._deny("DUPLICATE", f"{job.job_id} already completed")
        if atts:
            self._deny("NOT_RETRIED", f"{job.job_id} already has an attempt; it is not retried")
        if self.context.consumed_training_runs >= a.max_training_runs:
            self._deny(
                "TRAINING_COUNT", f"{self.context.consumed_training_runs}/{a.max_training_runs} consumed"
            )
        return self._grant(a, job, "train")

    def authorize_recovery(self, job: Job, cfg_hash: str) -> CampaignGrant:
        """The single artifact-recovery assessment (validation inference only; no training)."""
        a = self._common()
        if a.recovery is None or job.job_id != a.recovery.job_id:
            self._deny("RECOVERY_SCOPE", f"{job.job_id}: no recovery assessment is authorised")
        assert a.recovery is not None
        self._binding(a, job, cfg_hash)
        self._original_failed_only(job.job_id, a.recovery.original_attempt_id)
        if self.context.recovery_status is not None:
            self._deny("DUPLICATE_RECOVERY", f"{job.job_id}: recovery already assessed")
        return self._grant(a, job, "inference")  # validation inference only (no training)

    def authorize_replacement(self, job: Job, cfg_hash: str) -> CampaignGrant:
        """The single conditional replacement attempt (only after a non-systemic recovery failure)."""
        a = self._common()
        if a.replacement is None or job.job_id != a.replacement.job_id:
            self._deny("REPLACEMENT_SCOPE", f"{job.job_id}: no replacement attempt is authorised")
        assert a.replacement is not None
        self._binding(a, job, cfg_hash)
        status = self.context.recovery_status
        if status is None:
            self._deny("RECOVERY_PENDING", "a replacement needs a completed recovery assessment first")
        if status == "RECOVERED_VALIDATED":
            self._deny("RECOVERY_SUCCEEDED", "the original attempt was recovered; no replacement")
        if status == "RECOVERY_SYSTEMIC_FAILURE":
            self._deny("RECOVERY_SYSTEMIC", "a systemic recovery finding forbids a replacement")
        if self.context.replacement_attempts >= a.replacement.max_attempts:
            self._deny("REPLACEMENT_LIMIT", "the single replacement attempt was used")
        self._original_failed_only(job.job_id, a.replacement.original_attempt_id)
        if self.context.consumed_training_runs >= a.max_training_runs:
            self._deny(
                "TRAINING_COUNT", f"{self.context.consumed_training_runs}/{a.max_training_runs} consumed"
            )
        return self._grant(a, job, "train")  # the single replacement training attempt
