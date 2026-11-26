"""Schema of the dataset licence record (``data/manifests/license_record.json``).

The record documents *evidence* about the dataset licence. It does not draw legal conclusions:
``derived_artifacts_policy`` states the project's precautionary policy, not a legal interpretation.

Accepted confirmation levels (Phase 2 revision, D-44):

* ``CONFIRMED_OFFICIAL_PAGE``: a screenshot of the official Kaggle dataset page is on file.
* ``CONFIRMED_OFFICIAL_API``: verifiable metadata from the official Kaggle API is on file, with the exact
  dataset identifier, retrieval timestamp, owner, version, raw response file and its SHA-256.

A Creative Commons licence link alone, or a third-party source alone, is never sufficient. The download is
permitted only for a confirmed record with reviewer approval (``permits_phase2_download``); the evidence file
hash and content are re-verified by :func:`elliptic_gnn.data.license_gate.verify_license_record`.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Self

from pydantic import Field, HttpUrl, model_validator

from elliptic_gnn.config.schema import Hex64, RelPath, StrictModel

__all__ = ["ApiEvidence", "LicenseRecord", "ReviewerApproval"]

CONFIRMED = ("CONFIRMED_OFFICIAL_PAGE", "CONFIRMED_OFFICIAL_API")


class ReviewerApproval(StrictModel):
    status: Literal["PENDING", "APPROVED", "REJECTED"]
    reviewer_role: str = Field(min_length=1)
    decided_on: date | None = None

    @model_validator(mode="after")
    def _decision_date(self) -> Self:
        if (self.status == "PENDING") != (self.decided_on is None):
            raise ValueError("decided_on is required exactly when the status is APPROVED or REJECTED")
        return self


class ApiEvidence(StrictModel):
    """Provenance of licence metadata retrieved from the official Kaggle API."""

    api_source: HttpUrl
    dataset_identifier: str = Field(pattern=r"^[a-z0-9-]+/[a-z0-9-]+$")
    retrieved_at: datetime
    dataset_version: int | None = Field(default=None, ge=1)
    dataset_owner: str = Field(min_length=1)
    license_name_raw: str = Field(min_length=1)
    raw_metadata_file: RelPath
    raw_metadata_sha256: Hex64
    authenticated_request: bool
    credentials_stored: Literal[False] = False

    @model_validator(mode="after")
    def _official_host(self) -> Self:
        if self.api_source.host != "www.kaggle.com" or not str(self.api_source.path or "").startswith(
            "/api/"
        ):
            raise ValueError("API evidence must come from the official Kaggle API (www.kaggle.com/api/...)")
        if not str(self.api_source).rstrip("/").endswith(self.dataset_identifier):
            raise ValueError("api_source must name the exact dataset identifier")
        return self


class LicenseRecord(StrictModel):
    schema_id: Literal["license-record/v1"] = "license-record/v1"
    dataset_name: str = Field(min_length=1)
    dataset_provider: str = Field(min_length=1)
    official_source_url: HttpUrl
    dataset_version: str | None
    license_identifier: str = Field(min_length=1)
    license_url: HttpUrl
    license_evidence_type: list[
        Literal[
            "kaggle_api_metadata", "official_page_screenshot", "official_page_text", "publication_statement"
        ]
    ] = Field(min_length=1)
    evidence_retrieval_date: date
    evidence_files: list[RelPath]
    verification_status: Literal[
        "UNVERIFIED", "API_METADATA_ONLY", "CONFIRMED_OFFICIAL_PAGE", "CONFIRMED_OFFICIAL_API"
    ]
    api_evidence: ApiEvidence | None = None
    attribution_requirements: list[str] = Field(min_length=1)
    redistribution_restrictions: list[str] = Field(min_length=1)
    derived_artifacts_policy: str = Field(min_length=1)
    reviewer_approval: ReviewerApproval
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _evidence_consistency(self) -> Self:
        if self.verification_status == "CONFIRMED_OFFICIAL_PAGE":
            if "official_page_screenshot" not in self.license_evidence_type:
                raise ValueError("CONFIRMED_OFFICIAL_PAGE requires official_page_screenshot evidence")
            if not self.evidence_files:
                raise ValueError("CONFIRMED_OFFICIAL_PAGE requires at least one evidence file")
        if self.verification_status == "CONFIRMED_OFFICIAL_API":
            ev = self.api_evidence
            if ev is None or "kaggle_api_metadata" not in self.license_evidence_type:
                raise ValueError(
                    "CONFIRMED_OFFICIAL_API requires kaggle_api_metadata evidence and api_evidence"
                )
            if ev.raw_metadata_file not in self.evidence_files:
                raise ValueError("the raw API metadata file must be listed in evidence_files")
            if self.license_identifier not in ev.license_name_raw:
                raise ValueError("license_identifier does not appear in the raw API licence name")
            if not str(self.official_source_url).rstrip("/").endswith(ev.dataset_identifier):
                raise ValueError("official_source_url and the API dataset identifier differ")
        if self.reviewer_approval.status == "APPROVED" and self.verification_status not in CONFIRMED:
            raise ValueError("approval requires a CONFIRMED_OFFICIAL_PAGE or CONFIRMED_OFFICIAL_API status")
        return self

    def permits_phase2_download(self) -> bool:
        return self.verification_status in CONFIRMED and self.reviewer_approval.status == "APPROVED"
