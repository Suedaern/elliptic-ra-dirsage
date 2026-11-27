"""FAZ 6C protocol freeze manifest: build, write-once, verification, tamper detection, no execution grant,
and the documentation validator's frozen-file rule. Tests never write the real manifest (temporary path)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import elliptic_gnn.config.freeze as fz
from elliptic_gnn.errors import IntegrityError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tmp_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "freeze" / "protocol_freeze_test.json"
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", target)  # root / absolute path -> absolute path
    return target


def test_build_and_verify_roundtrip(tmp_manifest: Path) -> None:
    m = fz.build_freeze_manifest(ROOT)
    assert m["status"] == "FROZEN" and m["grants_execution_authorization"] is False
    assert m["research_protocol_status"] == ["FROZEN", "1.0.0", True]
    assert m["graph_artifacts"]["artifact_count"] == 616
    assert set(m["policy_section_hashes"]) == set(fz.POLICY_SECTIONS)
    assert m["model_architecture"]["specifications"]["ra_dirsage"]["trainable_parameters_tx_h64"] == 27359
    assert tmp_manifest == fz.FREEZE_MANIFEST and not tmp_manifest.exists()
    path = fz.write_freeze_manifest(ROOT)
    assert path == tmp_manifest
    rep = fz.verify_freeze_manifest(ROOT)
    assert rep["passed"] and rep["mismatches"] == [] and rep["grants_execution_authorization"] is False
    with pytest.raises(IntegrityError, match="never overwritten"):
        fz.write_freeze_manifest(ROOT)


def test_verification_detects_tampering(tmp_manifest: Path) -> None:
    fz.write_freeze_manifest(ROOT)
    data = json.loads(tmp_manifest.read_text(encoding="utf-8"))
    data["bound_documents"]["docs/STATISTICAL_ANALYSIS_PLAN.md"] = "0" * 64
    data["bound_files"]["research_protocol"]["sha256"] = "1" * 64
    data["source_fingerprint"] = "2" * 64
    data["environment_fingerprint"] = "3" * 64
    tmp_manifest.write_text(json.dumps(data), encoding="utf-8")
    rep = fz.verify_freeze_manifest(ROOT)
    assert not rep["passed"]
    assert {
        "manifest self-hash",
        "source_fingerprint",
        "bound file research_protocol",
        "bound document docs/STATISTICAL_ANALYSIS_PLAN.md",
        "environment fingerprint",
    } <= set(rep["mismatches"])
    assert (
        "environment fingerprint"
        not in fz.verify_freeze_manifest(ROOT, check_environment=False)["mismatches"]
    )


def test_missing_manifest(tmp_manifest: Path) -> None:
    rep = fz.verify_freeze_manifest(ROOT)
    assert rep == {"present": False, "passed": False, "mismatches": ["manifest missing"]}


def test_policy_sections_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "policies.yaml"
    fake.write_text("status: FROZEN\ntraining_limits: {}\n", encoding="utf-8")
    monkeypatch.setitem(fz.BOUND_FILES, "protocol_policies", str(fake))
    with pytest.raises(IntegrityError, match="lack sections"):
        fz.build_freeze_manifest(ROOT)


def test_write_refuses_unfrozen_protocol(
    tmp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = ROOT / "configs/protocols/research_protocol_draft.yaml"
    monkeypatch.setitem(fz.BOUND_FILES, "research_protocol", str(draft))
    with pytest.raises(IntegrityError, match="not FROZEN"):
        fz.write_freeze_manifest(ROOT)
    assert not tmp_manifest.exists()


def test_validator_requires_manifest_for_frozen_files(repo_copy: Path) -> None:
    script = repo_copy / "scripts" / "validate_docs.py"
    manifest = repo_copy / "artifacts/manifests/protocol_freeze"
    if manifest.exists():
        shutil.rmtree(manifest)
    out = subprocess.run(
        [sys.executable, str(script), "--root", str(repo_copy), "--skip-git"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 1 and "FROZEN without a protocol freeze manifest" in out.stdout
