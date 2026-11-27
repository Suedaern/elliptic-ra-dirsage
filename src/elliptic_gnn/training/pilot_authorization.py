"""Pilot authorisation (PILOT_AUTHORIZATION_POLICY.md). Phase 6A tests it with synthetic fixtures only;
no real authorisation is created or activated.

A :class:`PilotAuthorization` binds an explicit user approval to: phase FAZ_6B, the exact pilot-plan hash,
allowed folds / feature sets / models / seeds, the maximum number of training runs and inference evaluations,
the dataset manifest hash, the graph artifact root and the graph index hash, an expiry time and a revocation
flag. Its own SHA-256 over all other fields detects edits. A :class:`PilotGuard` checks every job against it
and against the ledger (count of consumed pilot runs; duplicates). A pilot authorisation never covers HPO,
main experiments or the final test, which keeps its own lock. Like the other guards this is an
application-level control (TEST_ACCESS_POLICY §1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.errors import EllipticGNNError
from elliptic_gnn.experiments.plan import Job

__all__ = [
    "PilotAuthorization",
    "PilotAuthorizationError",
    "PilotContext",
    "PilotGrant",
    "PilotGuard",
    "seal",
]


class PilotAuthorizationError(EllipticGNNError, PermissionError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


class PilotAuthorization(StrictModel):
    schema_id: Literal["pilot-authorization/v1"] = "pilot-authorization/v1"
    approved_phase: Literal["FAZ_6B"]
    scope: Literal["pilot"]
    pilot_plan_sha256: Hex64
    allowed_folds: list[str] = Field(min_length=1)
    allowed_feature_sets: list[str] = Field(min_length=1)
    allowed_models: list[str] = Field(min_length=1)
    allowed_seeds: list[int] = Field(min_length=1)
    max_training_runs: int = Field(ge=1)
    max_inference_evals: int = Field(ge=0)
    dataset_manifest_sha256: Hex64
    graph_artifact_root: str
    graph_index_sha256: Hex64
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    #: Phase 6B narrowing (optional; ``None`` keeps the Phase 6A behaviour): exact job IDs, the configuration
    #: hash of every job and its device; a job outside these lists is refused (JOB / CONFIG_HASH / DEVICE).
    allowed_job_ids: list[str] | None = None
    job_config_hashes: dict[str, Hex64] | None = None
    job_devices: dict[str, Literal["cpu", "cuda"]] | None = None
    closed_at: datetime | None = None
    closure_reason: str | None = None
    authorization_sha256: Hex64

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))


def seal(fields: dict[str, Any]) -> PilotAuthorization:
    """Compute the self-hash (used by tests and, in Phase 6B, by the approval tooling)."""
    body = {k: v for k, v in fields.items() if k != "authorization_sha256"}
    tmp = PilotAuthorization.model_validate({**body, "authorization_sha256": "0" * 64})
    return PilotAuthorization.model_validate({**body, "authorization_sha256": tmp.body_hash()})


@dataclass(frozen=True)
class PilotContext:
    """Current state the authorisation must match."""

    pilot_plan_sha256: str
    dataset_manifest_sha256: str
    graph_artifact_root: str
    graph_index_sha256: str
    consumed_training_runs: int
    consumed_inference_evals: int
    completed_job_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PilotGrant:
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


class PilotGuard:
    def __init__(
        self,
        auth: PilotAuthorization | None,
        context: PilotContext,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.auth = auth
        self.context = context
        self.clock = clock or (lambda: datetime.now(tz=UTC))

    def _deny(self, code: str, detail: str) -> None:
        raise PilotAuthorizationError(code, detail)

    def authorize_job(self, job: Job) -> PilotGrant:
        a, c = self.auth, self.context
        if a is None:
            raise PilotAuthorizationError("NO_PILOT_AUTHORIZATION", "no pilot authorisation is active")
        if a.body_hash() != a.authorization_sha256:
            self._deny("TAMPERED", "authorisation content does not match its hash")
        if a.revoked:
            self._deny("REVOKED", "authorisation was revoked")
        if a.closed_at is not None:
            self._deny("CLOSED", f"authorisation closed at {a.closed_at}: {a.closure_reason}")
        now = self.clock()
        if not (a.issued_at <= now < a.expires_at):
            self._deny("EXPIRED", f"authorisation valid {a.issued_at}..{a.expires_at}, now {now}")
        if job.required_authorization != "pilot" or job.stage != "pilot":
            self._deny(
                "SCOPE", f"a pilot authorisation cannot authorise {job.required_authorization} ({job.stage})"
            )
        if a.pilot_plan_sha256 != c.pilot_plan_sha256:
            self._deny("PLAN_HASH", "the pilot plan changed after approval")
        if a.dataset_manifest_sha256 != c.dataset_manifest_sha256:
            self._deny("DATASET_HASH", "dataset manifest hash differs")
        if a.graph_artifact_root != c.graph_artifact_root or a.graph_index_sha256 != c.graph_index_sha256:
            self._deny("GRAPH_HASH", "graph artifacts differ")
        if job.fold not in a.allowed_folds:
            self._deny("FOLD", f"fold {job.fold} not authorised")
        if job.feature_set not in a.allowed_feature_sets:
            self._deny("FEATURE_SET", f"feature set {job.feature_set} not authorised")
        if job.model_id not in a.allowed_models:
            self._deny("MODEL", f"model {job.model_id} not authorised")
        if job.seed not in a.allowed_seeds:
            self._deny("SEED", f"seed {job.seed} not authorised")
        if a.allowed_job_ids is not None and job.job_id not in a.allowed_job_ids:
            self._deny("JOB", f"{job.job_id} is not an approved pilot job")
        if a.job_devices is not None and a.job_devices.get(job.job_id) != job.device:
            self._deny("DEVICE", f"{job.job_id}: device {job.device} not authorised")
        if job.job_id in c.completed_job_ids:
            self._deny("DUPLICATE", f"{job.job_id} already completed")
        if job.operation == "train" and c.consumed_training_runs >= a.max_training_runs:
            self._deny(
                "TRAINING_COUNT", f"{c.consumed_training_runs}/{a.max_training_runs} pilot runs consumed"
            )
        if job.operation == "inference" and c.consumed_inference_evals >= a.max_inference_evals:
            self._deny("INFERENCE_COUNT", "pilot inference budget consumed")
        return PilotGrant(
            job.job_id, job.operation, job.fold, job.feature_set, job.model_id, job.seed,
            a.dataset_manifest_sha256, a.graph_artifact_root, a.authorization_sha256,
        )  # fmt: skip

    def check_config_hash(self, job: Job, config_hash_value: str) -> None:
        """The configuration actually built for a job must be the one bound by the authorisation."""
        a = self.auth
        if a is None:
            raise PilotAuthorizationError("NO_PILOT_AUTHORIZATION", "no pilot authorisation is active")
        if a.job_config_hashes is not None and a.job_config_hashes.get(job.job_id) != config_hash_value:
            self._deny("CONFIG_HASH", f"{job.job_id}: configuration hash differs from the authorised one")

    def authorize_request(self, request: str) -> None:
        """Only 'pilot' can ever be covered; HPO, main experiments and the final test are always refused."""
        if request != "pilot":
            self._deny("SCOPE", f"a pilot authorisation cannot authorise {request}")
