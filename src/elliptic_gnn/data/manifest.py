"""Machine-readable dataset manifest with canonical SHA-256 self-hash and tamper detection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, RelPath, StrictModel
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.artifacts import sha256_file
from elliptic_gnn.infrastructure.paths import resolve_within

__all__ = ["DatasetManifest", "FileEntry", "load_manifest", "verify_manifest"]


class FileEntry(StrictModel):
    name: str
    path: RelPath
    size_bytes: int = Field(ge=0)
    sha256: Hex64
    rows: int | None = Field(default=None, ge=0)
    columns: int | None = Field(default=None, ge=0)
    header: bool | None = None
    delimiter: str | None = None
    encoding: str | None = None


class DatasetManifest(StrictModel):
    schema_id: Literal["dataset-manifest/v1"] = "dataset-manifest/v1"
    dataset_identifier: str
    dataset_version: str
    source_url: str
    download_endpoint: str
    acquisition_date: str
    license_record: RelPath
    license_record_sha256: Hex64
    archive: FileEntry
    files: list[FileEntry] = Field(min_length=1)
    parser_config: dict[str, Any]
    validation_status: Literal["PASSED", "FAILED"]
    validation_report: RelPath
    validation_report_sha256: Hex64
    git_commit: str | None
    git_dirty: bool | None
    environment_fingerprint: str
    manifest_sha256: str = ""

    def compute_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"manifest_sha256"}))

    def sealed(self) -> DatasetManifest:
        return self.model_copy(update={"manifest_sha256": self.compute_hash()})


def load_manifest(path: Path) -> DatasetManifest:
    try:
        return DatasetManifest.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise IntegrityError(f"dataset manifest not found: {path}") from exc
    except (json.JSONDecodeError, ValidationError) as exc:
        raise IntegrityError(f"dataset manifest is malformed: {exc}") from exc


def verify_manifest(path: Path, repo_root: Path, *, check_files: bool = True) -> list[str]:
    """Return a list of problems (empty = intact). Detects edits to the manifest and to every listed file."""
    m = load_manifest(path)
    problems: list[str] = []
    if m.manifest_sha256 != m.compute_hash():
        problems.append("manifest self-hash mismatch (manifest edited)")
    for rel, digest in (
        (m.license_record, m.license_record_sha256),
        (m.validation_report, m.validation_report_sha256),
    ):
        p = resolve_within(repo_root, rel)
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            problems.append(f"hash mismatch: {rel}")
    if check_files:
        for entry in [m.archive, *m.files]:
            p = resolve_within(repo_root, entry.path)
            if not p.is_file():
                problems.append(f"missing: {entry.path}")
                continue
            if p.stat().st_size != entry.size_bytes:
                problems.append(f"size mismatch: {entry.path}")
            if sha256_file(p) != entry.sha256:
                problems.append(f"hash mismatch: {entry.path}")
    return problems
