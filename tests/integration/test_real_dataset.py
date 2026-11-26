"""Optional integration checks against the downloaded Elliptic files (marker ``realdata``; skipped if absent).

Read-only: these tests verify the committed manifests against the raw files and never write.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elliptic_gnn.data.license_gate import verify_license_record
from elliptic_gnn.data.manifest import verify_manifest

pytestmark = pytest.mark.realdata

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "elliptic"
if not (RAW / "elliptic_txs_features.csv").is_file():
    pytest.skip("real Elliptic files not present", allow_module_level=True)


def test_license_gate() -> None:
    assert verify_license_record(ROOT).status == "CONFIRMED_OFFICIAL_API"


def test_dataset_manifest_matches_raw_files() -> None:
    assert verify_manifest(ROOT / "data/manifests/dataset_manifest.json", ROOT) == []


def test_committed_reports_consistent() -> None:
    rep = json.loads((ROOT / "data/manifests/validation_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "PASSED" and rep["access_mode"] == "integrity_only_access"
    fm = json.loads((ROOT / "data/manifests/feature_mapping.json").read_text(encoding="utf-8"))
    assert fm["tx_mapping_status"] == "VERIFIED"
    pm = json.loads((ROOT / "data/manifests/partition_manifest.json").read_text(encoding="utf-8"))
    assert all(pm["checks"].values())
    assert all(p["n_labelled"] is None for p in pm["partitions"] if p["role"] == "test")
    eda = json.loads((ROOT / "artifacts/metrics/phase2/development_eda.json").read_text(encoding="utf-8"))
    assert eda["steps"] == [1, 34] and max(p["step"] for p in eda["per_step"]) == 34
