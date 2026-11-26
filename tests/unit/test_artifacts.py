from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from elliptic_gnn.config.hashing import sha256_hex
from elliptic_gnn.errors import ArtifactExistsError, IntegrityError, PathSecurityError
from elliptic_gnn.infrastructure.artifacts import (
    MANIFEST_NAME,
    ArtifactEntry,
    ArtifactStore,
    CheckpointMetadata,
    MetricMetadata,
    PredictionMetadata,
    check_resume_eligibility,
    sha256_file,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity

CFG = sha256_hex("cfg")


def ckpt_meta() -> CheckpointMetadata:
    return CheckpointMetadata(
        model_id="sage",
        config_hash=CFG,
        framework="torch",
        framework_version="2.6.0",
        n_parameters=1234,
        epoch=3,
        fold="F3",
        seed=42,
        feature_set="LOCAL",
    )


@pytest.fixture
def store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts")


def make_run(store: ArtifactStore) -> tuple[Path, list[ArtifactEntry]]:
    run_dir = store.create_run_dir("pilots", "pilot", "PIL", "run-001")
    entries = [
        store.write_file(run_dir, "model.pt", b"synthetic-weights", "checkpoint", ckpt_meta()),
        store.write_file(
            run_dir,
            "pred/val.npz",
            b"synthetic-preds",
            "prediction",
            PredictionMetadata(model_id="sage", seed=42, split="val", time_steps=[29, 30], n_nodes=10),
        ),
        store.write_file(
            run_dir,
            "metrics.json",
            b"{}",
            "metric",
            MetricMetadata(split="val", metric_names=["ap"], aggregation=["pooled"]),
        ),
        store.write_file(run_dir, "train.log", b"log", "log"),
    ]
    store.write_manifest(run_dir, "run-001", entries)
    return run_dir, entries


def test_roundtrip_and_verify(store: ArtifactStore) -> None:
    run_dir, entries = make_run(store)
    assert run_dir == store.root / "pilots" / "pilot" / "PIL" / "run-001"
    report = store.verify(run_dir)
    assert report.ok and report.checked == 4
    manifest = store.load_manifest(run_dir)
    assert [e.path for e in manifest.entries] == ["model.pt", "pred/val.npz", "metrics.json", "train.log"]
    assert entries[0].sha256 == sha256_file(run_dir / "model.pt")
    assert store.relative_ref(run_dir / "model.pt") == "pilots/pilot/PIL/run-001/model.pt"


def test_modified_artifact_fails_verification(store: ArtifactStore) -> None:
    run_dir, _ = make_run(store)
    (run_dir / "model.pt").write_bytes(b"synthetic-weightZ")  # same size, different content
    report = store.verify(run_dir)
    assert not report.ok and report.hash_mismatch == ["model.pt"] and report.size_mismatch == []
    (run_dir / "train.log").write_bytes(b"longer log")
    report = store.verify(run_dir)
    assert "train.log" in report.size_mismatch


def test_missing_and_unlisted(store: ArtifactStore) -> None:
    run_dir, _ = make_run(store)
    (run_dir / "metrics.json").unlink()
    (run_dir / "extra.txt").write_text("sneaky")
    report = store.verify(run_dir)
    assert report.missing == ["metrics.json"] and report.unlisted == ["extra.txt"] and not report.ok


def test_manifest_problems(store: ArtifactStore, tmp_path: Path) -> None:
    empty = store.create_run_dir("metrics", "dev", "E1-L", "run-x")
    report = store.verify(empty)
    assert not report.ok and "manifest not found" in (report.error or "")
    (empty / MANIFEST_NAME).write_text("{not json")
    assert "malformed" in (store.verify(empty).error or "")
    with pytest.raises(IntegrityError):
        store.load_manifest(empty)


def test_overwrite_protection(store: ArtifactStore) -> None:
    run_dir, entries = make_run(store)
    with pytest.raises(ArtifactExistsError):
        store.create_run_dir("pilots", "pilot", "PIL", "run-001")
    with pytest.raises(ArtifactExistsError):
        store.write_file(run_dir, "model.pt", b"new", "checkpoint", ckpt_meta())
    with pytest.raises(ArtifactExistsError):
        store.write_manifest(run_dir, "run-001", entries)
    with pytest.raises(ArtifactExistsError, match="reserved"):
        store.write_file(run_dir, f"sub/{MANIFEST_NAME}", b"x", "other")


def test_manifest_requires_matching_files(store: ArtifactStore) -> None:
    run_dir = store.create_run_dir("pilots", "pilot", "PIL", "run-002")
    entry = store.write_file(run_dir, "a.bin", b"abc", "other")
    (run_dir / "a.bin").write_bytes(b"abd")
    with pytest.raises(IntegrityError):
        store.write_manifest(run_dir, "run-002", [entry])


@pytest.mark.parametrize("bad", ["../escape.bin", "/abs.bin", "a\\b.bin", "C:/x.bin"])
def test_path_traversal_prevented(store: ArtifactStore, bad: str) -> None:
    run_dir = store.create_run_dir("pilots", "pilot", "PIL", "run-003")
    with pytest.raises(PathSecurityError):
        store.write_file(run_dir, bad, b"x", "other")


@pytest.mark.parametrize("segment", ["..", "a/b", "", "CON"])
def test_run_dir_segments_validated(store: ArtifactStore, segment: str) -> None:
    with pytest.raises(PathSecurityError):
        store.create_run_dir("pilots", "pilot", segment, "run")


def test_relative_ref_outside_root(store: ArtifactStore, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"not in the subpath|is not in"):
        store.relative_ref(tmp_path / "elsewhere.txt")


def test_metadata_schemas() -> None:
    with pytest.raises(ValidationError, match="campaign_id"):
        PredictionMetadata(model_id="sage", seed=1, split="test", time_steps=[35], n_nodes=1)
    PredictionMetadata(model_id="sage", seed=1, split="test", time_steps=[35], n_nodes=1, campaign_id="C1")
    with pytest.raises(ValidationError, match="only allowed for test"):
        PredictionMetadata(model_id="sage", seed=1, split="val", time_steps=[29], n_nodes=1, campaign_id="C1")
    with pytest.raises(ValidationError, match="sorted and unique"):
        PredictionMetadata(model_id="sage", seed=1, split="val", time_steps=[30, 29], n_nodes=1)
    with pytest.raises(ValidationError, match="requires CheckpointMetadata"):
        ArtifactEntry(path="m.pt", sha256=CFG, size_bytes=1, kind="checkpoint")
    with pytest.raises(ValidationError, match="takes no metadata"):
        ArtifactEntry(path="m.log", sha256=CFG, size_bytes=1, kind="log", metadata=ckpt_meta())
    with pytest.raises(ValidationError, match="list itself"):
        ArtifactEntry(path=MANIFEST_NAME, sha256=CFG, size_bytes=1, kind="other")
    from elliptic_gnn.infrastructure.artifacts import ArtifactManifest

    e = ArtifactEntry(path="a", sha256=CFG, size_bytes=1, kind="other")
    with pytest.raises(ValidationError, match="duplicate paths"):
        ArtifactManifest(run_id="r", created_at="t", entries=[e, e])


def identity(**over: object) -> RunIdentity:
    base: dict[str, object] = {
        "experiment_id": "PIL",
        "stage": "pilot",
        "model_id": "sage",
        "feature_set": "LOCAL",
        "fold": "F3",
        "seed": 42,
        "config_hash": CFG,
    }
    return RunIdentity.model_validate(base | over)


def test_resume_eligibility(store: ArtifactStore, tmp_path: Path) -> None:
    run_dir, _ = make_run(store)
    with Ledger(tmp_path / "l.sqlite") as led:
        assert not check_resume_eligibility(None, identity()).eligible
        rec = led.plan(identity())
        assert not check_resume_eligibility(rec, identity()).eligible  # PLANNED, not COMPLETED
        led.start(rec.attempt_id)
        done = led.complete(rec.attempt_id, [store.relative_ref(run_dir / "model.pt")])
        ok = check_resume_eligibility(done, identity(), store, run_dir)
        assert ok.eligible, ok.reasons
        changed = check_resume_eligibility(done, identity(seed=7, config_hash=sha256_hex("other")))
        assert not changed.eligible
        assert "config_hash differs" in changed.reasons and "seed differs" in changed.reasons
        (run_dir / "model.pt").write_bytes(b"tampered-weights!")
        tampered = check_resume_eligibility(done, identity(), store, run_dir)
        assert not tampered.eligible and "artifact verification failed" in tampered.reasons
    data = json.loads((run_dir / MANIFEST_NAME).read_text())
    assert data["schema_id"] == "artifact-manifest/v1"
