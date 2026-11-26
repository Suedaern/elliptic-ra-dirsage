"""Schema of the dataset licence record (``data/manifests/license_record.json``).

The record documents *evidence* about the dataset licence. It does not draw legal conclusions:
``derived_artifacts_policy`` states the project's precautionary policy, not a legal interpretation.
Phase 2 refuses to start the download unless a record with ``verification_status`` equal to
``CONFIRMED_OFFICIAL_PAGE`` and ``reviewer_approval.status`` equal to ``APPROVED`` exists.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Self

from pydantic import Field, HttpUrl, model_validator

from elliptic_gnn.config.schema import RelPath, StrictModel

__all__ = ["LicenseRecord", "ReviewerApproval"]


class ReviewerApproval(StrictModel):
    status: Literal["PENDING", "APPROVED", "REJECTED"]
    reviewer_role: str = Field(min_length=1)
    decided_on: date | None = None

    @model_validator(mode="after")
    def _decision_date(self) -> Self:
        if (self.status == "PENDING") != (self.decided_on is None):
            raise ValueError("decided_on is required exactly when the status is APPROVED or REJECTED")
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
    verification_status: Literal["UNVERIFIED", "API_METADATA_ONLY", "CONFIRMED_OFFICIAL_PAGE"]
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
        if (
            self.reviewer_approval.status == "APPROVED"
            and self.verification_status != "CONFIRMED_OFFICIAL_PAGE"
        ):
            raise ValueError("approval requires verification_status CONFIRMED_OFFICIAL_PAGE")
        return self

    def permits_phase2_download(self) -> bool:
        return (
            self.verification_status == "CONFIRMED_OFFICIAL_PAGE"
            and self.reviewer_approval.status == "APPROVED"
        )
