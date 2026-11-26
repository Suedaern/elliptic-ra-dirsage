"""Licence gate: re-verify the licence record and its evidence before any dataset access."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from elliptic_gnn.config.license import LicenseRecord
from elliptic_gnn.errors import EllipticGNNError
from elliptic_gnn.infrastructure.paths import resolve_within

__all__ = ["LicenseGateError", "LicenseVerification", "verify_license_record"]

EXPECTED_DATASET = "ellipticco/elliptic-data-set"
EXPECTED_LICENSE = "CC BY-NC-ND 4.0"


class LicenseGateError(EllipticGNNError):
    """The licence evidence is missing, invalid, tampered with or inconsistent."""


@dataclass(frozen=True)
class LicenseVerification:
    status: str
    license_identifier: str
    dataset_identifier: str
    evidence_sha256: str
    dataset_version: int | None


def verify_license_record(repo_root: Path, record_path: Path | None = None) -> LicenseVerification:
    """Validate the record, re-hash the raw evidence and re-read the licence from it. Fail closed."""
    repo_root = Path(repo_root)
    path = record_path or repo_root / "data" / "manifests" / "license_record.json"
    try:
        record = LicenseRecord.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise LicenseGateError(f"licence record not found: {path}") from exc
    except (json.JSONDecodeError, ValidationError) as exc:
        raise LicenseGateError(f"licence record is invalid: {exc}") from exc
    if not record.permits_phase2_download():
        raise LicenseGateError(
            f"licence gate closed: status {record.verification_status}, "
            f"approval {record.reviewer_approval.status}"
        )
    if record.license_identifier != EXPECTED_LICENSE:
        raise LicenseGateError(
            f"licence {record.license_identifier!r} differs from the expected {EXPECTED_LICENSE!r}; "
            "user decision required"
        )
    if record.verification_status == "CONFIRMED_OFFICIAL_PAGE":
        for rel in record.evidence_files:
            if not resolve_within(repo_root, rel).is_file():
                raise LicenseGateError(f"evidence file missing: {rel}")
        return LicenseVerification(
            record.verification_status, record.license_identifier, EXPECTED_DATASET, "", None
        )
    ev = record.api_evidence
    assert ev is not None  # guaranteed by the schema for CONFIRMED_OFFICIAL_API
    if ev.dataset_identifier != EXPECTED_DATASET:
        raise LicenseGateError(f"evidence is for {ev.dataset_identifier!r}, not {EXPECTED_DATASET!r}")
    raw_path = resolve_within(repo_root, ev.raw_metadata_file)
    if not raw_path.is_file():
        raise LicenseGateError(f"raw API evidence missing: {ev.raw_metadata_file}")
    raw = raw_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ev.raw_metadata_sha256:
        raise LicenseGateError("raw API evidence hash mismatch (evidence modified)")
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LicenseGateError("raw API evidence is not valid JSON") from exc
    if not isinstance(meta, dict):
        raise LicenseGateError("raw API evidence has an unexpected structure")
    if meta.get("ref") != EXPECTED_DATASET or meta.get("ownerRef") != EXPECTED_DATASET.split("/")[0]:
        raise LicenseGateError("raw API evidence does not describe the expected dataset and owner")
    names = {str(meta.get("licenseName", "")), str(meta.get("licenseNameNullable", ""))} - {""}
    if not names or any(EXPECTED_LICENSE not in n for n in names):
        raise LicenseGateError(f"raw API licence fields {sorted(names)} do not state {EXPECTED_LICENSE}")
    if ev.license_name_raw not in names:
        raise LicenseGateError("license_name_raw differs from the raw API evidence")
    version = meta.get("currentVersionNumber")
    if ev.dataset_version is not None and version != ev.dataset_version:
        raise LicenseGateError(f"dataset version in evidence ({version}) differs from the record")
    return LicenseVerification(
        record.verification_status,
        record.license_identifier,
        ev.dataset_identifier,
        digest,
        ev.dataset_version,
    )
