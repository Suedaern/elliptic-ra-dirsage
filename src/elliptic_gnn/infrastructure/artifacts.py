"""Artifact management: unique run directories, manifests, SHA-256 integrity, resume checks.

Layout: ``<root>/<kind>/<phase>/<experiment_id>/<run_id>/`` (docs/REPRODUCIBILITY.md §3). A run
directory is created exclusively and never reused. Every file is written atomically without
overwrite, and listed in ``artifact_manifest.json`` with its relative POSIX path, size and SHA-256.
``verify`` recomputes all hashes; a modified, missing or unlisted file makes verification fail.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, ValidationError, model_validator

from elliptic_gnn.config.schema import Hex64, Identifier, SeedValue, StrictModel
from elliptic_gnn.errors import ArtifactExistsError, IntegrityError
from elliptic_gnn.infrastructure.atomic import atomic_write_bytes, atomic_write_json
from elliptic_gnn.infrastructure.ledger import AttemptRecord, RunIdentity, RunStatus
from elliptic_gnn.infrastructure.paths import resolve_within, validate_relative_path, validate_segment

__all__ = [
    "MANIFEST_NAME",
    "ArtifactEntry",
    "ArtifactManifest",
    "ArtifactStore",
    "CheckpointMetadata",
    "MetricMetadata",
    "PredictionMetadata",
    "ResumeDecision",
    "VerificationReport",
    "check_resume_eligibility",
    "sha256_file",
]

MANIFEST_NAME = "artifact_manifest.json"
ArtifactKind = Literal["checkpoint", "prediction", "metric", "config", "log", "other"]
RunKind = Literal["checkpoints", "predictions", "metrics", "pilots", "perturbations"]
Phase = Literal["pilot", "hpo", "dev", "final"]
SafeRelPath = Annotated[str, AfterValidator(lambda v: validate_relative_path(v).as_posix())]


# ---------------------------------------------------------------- metadata schemas
class CheckpointMetadata(StrictModel):
    schema_id: Literal["checkpoint/v1"] = "checkpoint/v1"
    model_id: Identifier
    config_hash: Hex64
    framework: Literal["torch", "xgboost", "sklearn"]
    framework_version: str
    n_parameters: int | None = Field(default=None, ge=0)
    epoch: int | None = Field(default=None, ge=0)
    fold: Identifier
    seed: SeedValue
    feature_set: Identifier
    graph_variant: Identifier = "clean"


class PredictionMetadata(StrictModel):
    schema_id: Literal["prediction/v1"] = "prediction/v1"
    model_id: Identifier
    seed: SeedValue
    split: Literal["train", "val", "test"]
    time_steps: list[Annotated[int, Field(ge=1, le=49)]] = Field(min_length=1)
    n_nodes: int = Field(ge=0)
    probability_of: Literal["illicit"] = "illicit"
    graph_variant: Identifier = "clean"
    campaign_id: Identifier | None = None

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if self.time_steps != sorted(set(self.time_steps)):
            raise ValueError("time_steps must be sorted and unique")
        if self.split == "test" and self.campaign_id is None:
            raise ValueError("test-split predictions require the authorised campaign_id")
        if self.split != "test" and self.campaign_id is not None:
            raise ValueError("campaign_id is only allowed for test-split predictions")
        return self


class MetricMetadata(StrictModel):
    schema_id: Literal["metric/v1"] = "metric/v1"
    split: Literal["train", "val", "test"]
    metric_names: list[str] = Field(min_length=1)
    aggregation: list[Literal["pooled", "timestep_macro", "per_timestep"]] = Field(min_length=1)


_METADATA_FOR_KIND = {
    "checkpoint": CheckpointMetadata,
    "prediction": PredictionMetadata,
    "metric": MetricMetadata,
}


class ArtifactEntry(StrictModel):
    path: SafeRelPath
    sha256: Hex64
    size_bytes: int = Field(ge=0)
    kind: ArtifactKind
    metadata: CheckpointMetadata | PredictionMetadata | MetricMetadata | None = None

    @model_validator(mode="after")
    def _metadata_matches_kind(self) -> Self:
        expected = _METADATA_FOR_KIND.get(self.kind)
        if expected is not None and not isinstance(self.metadata, expected):
            raise ValueError(f"{self.kind} artifact requires {expected.__name__}")
        if expected is None and self.metadata is not None:
            raise ValueError(f"{self.kind} artifact takes no metadata")
        if self.path == MANIFEST_NAME:
            raise ValueError("the manifest cannot list itself")
        return self


class ArtifactManifest(StrictModel):
    schema_id: Literal["artifact-manifest/v1"] = "artifact-manifest/v1"
    run_id: str
    created_at: str
    entries: list[ArtifactEntry]

    @model_validator(mode="after")
    def _unique_paths(self) -> Self:
        paths = [e.path for e in self.entries]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate paths in manifest")
        return self


@dataclass
class VerificationReport:
    ok: bool
    checked: int = 0
    missing: list[str] = field(default_factory=list)
    hash_mismatch: list[str] = field(default_factory=list)
    size_mismatch: list[str] = field(default_factory=list)
    unlisted: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class ResumeDecision:
    eligible: bool
    reasons: tuple[str, ...]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk_size):
            h.update(block)
    return h.hexdigest()


class ArtifactStore:
    """Creates run directories and writes/verifies artifacts under one root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create_run_dir(self, kind: RunKind, phase: Phase, experiment_id: str, run_id: str) -> Path:
        for segment in (kind, phase, experiment_id, run_id):
            validate_segment(segment)
        parent = resolve_within(self.root, f"{kind}/{phase}/{experiment_id}")
        parent.mkdir(parents=True, exist_ok=True)
        run_dir = parent / run_id
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ArtifactExistsError(f"run directory already exists: {run_dir}") from exc
        return run_dir

    def write_file(
        self,
        run_dir: Path,
        rel_path: str,
        data: bytes,
        kind: ArtifactKind,
        metadata: CheckpointMetadata | PredictionMetadata | MetricMetadata | None = None,
    ) -> ArtifactEntry:
        target = resolve_within(run_dir, rel_path)
        if target.name == MANIFEST_NAME:
            raise ArtifactExistsError("the manifest name is reserved")
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(target, data, overwrite=False)
        return ArtifactEntry(
            path=validate_relative_path(rel_path).as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            kind=kind,
            metadata=metadata,
        )

    def write_manifest(self, run_dir: Path, run_id: str, entries: list[ArtifactEntry]) -> Path:
        """Write the manifest after checking that every listed file matches its entry."""
        manifest = ArtifactManifest(
            run_id=run_id, created_at=datetime.now(tz=UTC).isoformat(timespec="seconds"), entries=entries
        )
        for e in manifest.entries:
            path = resolve_within(run_dir, e.path)
            if not path.is_file() or sha256_file(path) != e.sha256:
                raise IntegrityError(f"cannot write manifest: {e.path} is missing or does not match")
        target = run_dir / MANIFEST_NAME
        atomic_write_json(target, manifest.model_dump(mode="json"), overwrite=False)
        return target

    def load_manifest(self, run_dir: Path) -> ArtifactManifest:
        path = run_dir / MANIFEST_NAME
        try:
            return ArtifactManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError as exc:
            raise IntegrityError(f"manifest not found in {run_dir}") from exc
        except (json.JSONDecodeError, ValidationError) as exc:
            raise IntegrityError(f"manifest in {run_dir} is malformed: {exc}") from exc

    def verify(self, run_dir: Path) -> VerificationReport:
        try:
            manifest = self.load_manifest(run_dir)
        except IntegrityError as exc:
            return VerificationReport(ok=False, error=str(exc))
        report = VerificationReport(ok=True)
        listed = set()
        for e in manifest.entries:
            listed.add(e.path)
            report.checked += 1
            path = resolve_within(run_dir, e.path)
            if not path.is_file():
                report.missing.append(e.path)
                continue
            if path.stat().st_size != e.size_bytes:
                report.size_mismatch.append(e.path)
            if sha256_file(path) != e.sha256:
                report.hash_mismatch.append(e.path)
        for path in sorted(run_dir.rglob("*")):
            rel = path.relative_to(run_dir).as_posix()
            if path.is_file() and rel != MANIFEST_NAME and rel not in listed:
                report.unlisted.append(rel)
        report.ok = not (report.missing or report.hash_mismatch or report.size_mismatch or report.unlisted)
        return report

    def relative_ref(self, path: Path) -> str:
        """Reference of ``path`` relative to the store root (raises if outside)."""
        rel = Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        return validate_relative_path(rel).as_posix()


def check_resume_eligibility(
    attempt: AttemptRecord | None,
    expected: RunIdentity,
    store: ArtifactStore | None = None,
    run_dir: Path | None = None,
) -> ResumeDecision:
    """A completed run may be skipped only if its identity matches exactly and its artifacts verify."""
    reasons: list[str] = []
    if attempt is None:
        return ResumeDecision(False, ("no previous attempt",))
    if attempt.status is not RunStatus.COMPLETED:
        reasons.append(f"previous attempt status is {attempt.status.value}, not COMPLETED")
    got = attempt.identity
    for name in (
        "config_hash",
        "dataset_hash",
        "split_manifest_hash",
        "seed",
        "fold",
        "model_id",
        "feature_set",
        "graph_variant",
        "experiment_id",
        "stage",
    ):
        if getattr(got, name) != getattr(expected, name):
            reasons.append(f"{name} differs")
    if store is not None and run_dir is not None:
        report = store.verify(run_dir)
        if not report.ok:
            reasons.append("artifact verification failed")
    return ResumeDecision(not reasons, tuple(reasons) if reasons else ("identity and artifacts match",))
