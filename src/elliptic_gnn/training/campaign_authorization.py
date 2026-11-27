"""Main-experiment campaign authorisation (FAZ 7 infrastructure; RESEARCH_EXECUTION_POLICY §9).

Prepared in FAZ 6C and tested with synthetic fixtures only; **no real authorisation is created**. A
:class:`CampaignAuthorization` binds one explicit user approval to:

* phase (``FAZ_7A`` HPO, ``FAZ_7B`` selected-configuration development training, ``FAZ_8`` controlled
  ablations and robustness inference) and scope (``hpo`` or ``main_experiment``; the final test is never
  a scope);
* the frozen protocol manifest hash and the research plan hash;
* an exact job allowlist with the configuration hash and device of every job;
* allowed folds, feature sets, models and seeds;
* job-count limits (training and inference), dataset manifest hash, graph artifact root and index hash;
* expiry, revocation and closure; a self-hash over every other field.

:class:`CampaignGuard` checks a job against it and against the current context (protocol hash, plan hash,
consumed counts and completed jobs from the ledger, satisfied dependencies). It returns a grant compatible
with :func:`elliptic_gnn.training.authorization.active_grant` (same ``allows_fold`` contract as a pilot
grant).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.errors import EllipticGNNError
from elliptic_gnn.experiments.plan import Job

__all__ = [
    "PHASE_SCOPE",
    "CampaignAuthorization",
    "CampaignAuthorizationError",
    "CampaignContext",
    "CampaignGrant",
    "CampaignGuard",
    "seal_campaign",
]

#: Which plan stage / required authorisation each phase may cover.
PHASE_SCOPE = {
    "FAZ_7A": ("hpo", "hpo"),
    "FAZ_7B": ("main_experiment", "dev"),
    "FAZ_8": ("main_experiment", "dev"),
}


class CampaignAuthorizationError(EllipticGNNError, PermissionError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


class CampaignAuthorization(StrictModel):
    schema_id: Literal["campaign-authorization/v1"] = "campaign-authorization/v1"
    approved_phase: Literal["FAZ_7A", "FAZ_7B", "FAZ_8"]
    scope: Literal["hpo", "main_experiment"]
    protocol_freeze_sha256: Hex64
    plan_sha256: Hex64
    allowed_job_ids: list[str] = Field(min_length=1)
    job_config_hashes: dict[str, Hex64]
    job_devices: dict[str, Literal["cpu", "cuda"]]
    allowed_folds: list[str] = Field(min_length=1)
    allowed_feature_sets: list[str] = Field(min_length=1)
    allowed_models: list[str] = Field(min_length=1)
    allowed_seeds: list[int] = Field(min_length=1)
    max_training_runs: int = Field(ge=0)
    max_inference_evals: int = Field(ge=0)
    dataset_manifest_sha256: Hex64
    graph_artifact_root: str
    graph_index_sha256: Hex64
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> CampaignAuthorization:
        if PHASE_SCOPE[self.approved_phase][0] != self.scope:
            raise ValueError(f"{self.approved_phase} cannot carry scope {self.scope}")
        if set(self.job_config_hashes) != set(self.allowed_job_ids) or set(self.job_devices) != set(
            self.allowed_job_ids
        ):
            raise ValueError("every allowed job needs exactly one configuration hash and one device")
        if len(set(self.allowed_job_ids)) != len(self.allowed_job_ids):
            raise ValueError("duplicate job IDs in the allowlist")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))


def seal_campaign(fields: dict[str, Any]) -> CampaignAuthorization:
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = CampaignAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return CampaignAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


@dataclass(frozen=True)
class CampaignContext:
    protocol_freeze_sha256: str
    plan_sha256: str
    dataset_manifest_sha256: str
    graph_artifact_root: str
    graph_index_sha256: str
    consumed_training_runs: int
    consumed_inference_evals: int
    completed_job_ids: frozenset[str] = frozenset()
    attempted_job_ids: frozenset[str] = frozenset()
    satisfied_dependencies: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CampaignGrant:
    job_id: str
    operation: str
    fold: str
    feature_set: str
    model_id: str
    seed: int
    dataset_manifest_sha256: str
    graph_artifact_root: str
    authorization_sha256: str

    def allows_fold(
        self, fold: str, feature_set: str, dataset_hash: str | None, graph_root: str | None
    ) -> bool:
        return (
            fold == self.fold
            and feature_set == self.feature_set
            and dataset_hash == self.dataset_manifest_sha256
            and graph_root == self.graph_artifact_root
        )


class CampaignGuard:
    def __init__(
        self,
        auth: CampaignAuthorization | None,
        context: CampaignContext,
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
        """The final test is never covered by a campaign authorisation (its own lock and key apply)."""
        if self.auth is None:
            self._deny("NO_CAMPAIGN_AUTHORIZATION", "no campaign authorisation is active")
        assert self.auth is not None
        if request != self.auth.scope:
            self._deny("SCOPE", f"a {self.auth.scope} authorisation cannot authorise {request}")

    def authorize_job(self, job: Job, config_hash_value: str) -> CampaignGrant:
        a, c = self.auth, self.context
        if a is None:
            raise CampaignAuthorizationError(
                "NO_CAMPAIGN_AUTHORIZATION", "no campaign authorisation is active"
            )
        if a.body_hash() != a.authorization_sha256:
            self._deny("TAMPERED", "authorisation content does not match its hash")
        if a.revoked:
            self._deny("REVOKED", "authorisation was revoked")
        if a.closed_at is not None:
            self._deny("CLOSED", f"authorisation closed at {a.closed_at}")
        if not (a.issued_at <= self.clock() < a.expires_at):
            self._deny("EXPIRED", f"authorisation valid {a.issued_at}..{a.expires_at}")
        scope, stage = PHASE_SCOPE[a.approved_phase]
        if job.required_authorization != scope or job.stage != stage:
            self._deny(
                "SCOPE", f"{a.approved_phase} cannot authorise {job.required_authorization} ({job.stage})"
            )
        if a.protocol_freeze_sha256 != c.protocol_freeze_sha256:
            self._deny("PROTOCOL_HASH", "the frozen protocol manifest differs from the authorised one")
        if a.plan_sha256 != c.plan_sha256:
            self._deny("PLAN_HASH", "the research plan changed after approval")
        if a.dataset_manifest_sha256 != c.dataset_manifest_sha256:
            self._deny("DATASET_HASH", "dataset manifest hash differs")
        if a.graph_artifact_root != c.graph_artifact_root or a.graph_index_sha256 != c.graph_index_sha256:
            self._deny("GRAPH_HASH", "graph artifacts differ")
        if job.job_id not in a.allowed_job_ids:
            self._deny("JOB", f"{job.job_id} is not in the allowlist")
        if a.job_devices[job.job_id] != job.device:
            self._deny("DEVICE", f"{job.job_id}: device {job.device} not authorised")
        if a.job_config_hashes[job.job_id] != config_hash_value:
            self._deny("CONFIG_HASH", f"{job.job_id}: configuration hash differs from the authorised one")
        if job.fold not in a.allowed_folds:
            self._deny("FOLD", f"fold {job.fold} not authorised")
        if job.feature_set not in a.allowed_feature_sets:
            self._deny("FEATURE_SET", f"feature set {job.feature_set} not authorised")
        if job.model_id not in a.allowed_models:
            self._deny("MODEL", f"model {job.model_id} not authorised")
        if job.seed not in a.allowed_seeds:
            self._deny("SEED", f"seed {job.seed} not authorised")
        missing = [d for d in job.depends_on if d not in c.satisfied_dependencies]
        if missing:
            self._deny("DEPENDENCY", f"{job.job_id}: unmet dependencies {missing}")
        if job.job_id in c.completed_job_ids:
            self._deny("DUPLICATE", f"{job.job_id} already completed")
        if job.job_id in c.attempted_job_ids:
            self._deny("NOT_RETRIED", f"{job.job_id} already has an attempt; a new attempt needs approval")
        if job.operation == "train" and c.consumed_training_runs >= a.max_training_runs:
            self._deny("TRAINING_COUNT", f"{c.consumed_training_runs}/{a.max_training_runs} runs consumed")
        if job.operation == "inference" and c.consumed_inference_evals >= a.max_inference_evals:
            self._deny("INFERENCE_COUNT", "inference budget consumed")
        if job.operation == "reuse_checkpoint":
            self._deny("REUSE_NOT_A_RUN", "checkpoint reuse is a provenance check, not an executable job")
        return CampaignGrant(
            job.job_id,
            job.operation,
            job.fold,
            job.feature_set,
            job.model_id,
            job.seed,
            a.dataset_manifest_sha256,
            a.graph_artifact_root,
            a.authorization_sha256,
        )
