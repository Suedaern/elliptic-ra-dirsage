from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from elliptic_gnn.config.license import LicenseRecord

TEMPLATE = Path("data/manifests/license_record.template.json")


@pytest.fixture
def template(repo_root: Path) -> dict[str, Any]:
    return json.loads((repo_root / TEMPLATE).read_text(encoding="utf-8"))


def test_template_validates_and_blocks_phase2(template: dict[str, Any]) -> None:
    record = LicenseRecord.model_validate(template)
    assert record.license_identifier == "CC BY-NC-ND 4.0"
    assert record.verification_status == "API_METADATA_ONLY"
    assert record.permits_phase2_download() is False


def confirmed(template: dict[str, Any]) -> dict[str, Any]:
    return template | {
        "license_evidence_type": ["kaggle_api_metadata", "official_page_screenshot"],
        "evidence_files": ["docs/evidence/kaggle_license_2026-12-01.png"],
        "verification_status": "CONFIRMED_OFFICIAL_PAGE",
        "reviewer_approval": {
            "status": "APPROVED",
            "reviewer_role": "project owner",
            "decided_on": "2026-12-01",
        },
    }


def test_confirmed_record_permits_phase2(template: dict[str, Any]) -> None:
    assert LicenseRecord.model_validate(confirmed(template)).permits_phase2_download() is True


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"license_evidence_type": ["kaggle_api_metadata"]}, "official_page_screenshot"),
        ({"evidence_files": []}, "at least one evidence file"),
        ({"evidence_files": ["../outside.png"]}, "invalid path segment"),
        ({"verification_status": "API_METADATA_ONLY"}, "approval requires"),
        (
            {"reviewer_approval": {"status": "APPROVED", "reviewer_role": "owner", "decided_on": None}},
            "decided_on",
        ),
        ({"official_source_url": "not a url"}, "URL"),
        ({"surprise": 1}, "Extra inputs"),
    ],
)
def test_invalid_records(template: dict[str, Any], over: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        LicenseRecord.model_validate(confirmed(template) | over)
