"""Amendment v1.0.5: final test plan and final checkpoint manifest on the real repository (read-only; no
test data,
no model execution)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from elliptic_gnn.finaltest import plan as fp

REPO = Path(__file__).resolve().parents[2]
HAS = (REPO / "artifacts/manifests/phase8/controlled_checkpoint_manifest_FAZ8-CTRL.json").is_file()


@pytest.fixture(scope="module")
def manifest() -> dict:
    stored = fp.load_final_manifest(REPO, fp.CHECKPOINT_MANIFEST)
    return stored or fp.build_final_checkpoint_manifest(REPO)


@pytest.mark.skipif(not HAS, reason="needs the FAZ 7B and FAZ 8 manifests")
def test_final_checkpoint_manifest(manifest: dict) -> None:
    slots = manifest["slots"]
    assert len(slots) == 130 and manifest["eligible_slots"] == 130, [
        s["reasons"] for s in slots if not s["eligible"]
    ][:3]
    assert Counter(s["feature_set"] for s in slots) == {"TX": 60, "LOCAL": 35, "FULL": 35}
    assert Counter(s["final_graph_condition"] for s in slots) == {"clean": 120, "p2_max_rewired": 10}
    for s in slots:
        assert (
            s["checkpoint_sha256"]
            and s["original_predictions_sha256"]
            and s["original_freeze_in_verified_chain"]
        )
        assert s["thresholds"]["bound_checkpoint_sha256"] == s["checkpoint_sha256"]
        assert s["thresholds"]["target_fpr"] == 0.01 and s["historical_authorization_sha256"]
    assert {s["device"] for s in slots if s["model_id"] in ("rf", "xgb")} == {"cpu"}


@pytest.mark.skipif(not HAS, reason="needs the FAZ 7B and FAZ 8 manifests")
def test_final_specs_and_readiness(manifest: dict) -> None:
    specs = fp.final_specs(REPO, "T", manifest)
    graph = [s for s in specs if s.operation == "test_graph_build"]
    clean = [s for s in specs if s.experiment_id == "TEST-CLEAN"]
    rob = [s for s in specs if s.experiment_id == "TEST-ROB"]
    assert (len(graph), len(clean), len(rob)) == (3, 130, 540)
    assert Counter(s.model_id for s in rob) == dict.fromkeys(fp.ROB_MODELS, 90)
    assert {s.graph_condition for s in rob} == {
        f"{p}-{lv}-s{r}" for p in ("P1", "P2") for lv in (100, 250, 500) for r in (101, 202, 303)
    }
    assert all(s.checkpoint_sha256 for s in clean + rob)
    e2 = [s for s in clean if s.graph_condition == "p2_max_rewired"]
    assert len(e2) == 10 and all("test_graph:TEST-GRAPH:e2" in s.depends_on for s in e2)
    assert len({s.destination() for s in specs}) == len(specs) == 673
    rep = fp.final_plan_readiness(REPO)
    assert rep["passed"], rep["problems"]
    assert rep["valid_threshold_dependencies"] == 130 and rep["inference_specs"] == 670
    assert rep["test_data_access"] == "none" and rep["model_execution"] == "none"


def test_refusal_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from elliptic_gnn.config.hashing import config_hash
    from elliptic_gnn.errors import IntegrityError

    bad = tmp_path / "m.json"
    bad.write_text(json.dumps({"a": 1, "manifest_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="self-hash"):
        fp._load(bad)
    good = {"a": 1}
    bad.write_text(json.dumps(good | {"manifest_sha256": config_hash(good)}), encoding="utf-8")
    assert fp._load(bad)["a"] == 1
    run = tmp_path / "run"
    run.mkdir()
    (run / "ck.bin").write_bytes(b"x")
    (run / "p.npz").write_bytes(b"y")
    rec = {
        "checkpoint": {"artifact_file": "ck.bin", "sha256": "0" * 64, "meta_file": "m.json"},
        "predictions": {"file": "p.npz", "sha256": "0" * 64},
    }
    assert fp._verify_slot(tmp_path, run, rec, {}, {}) == [
        "checkpoint artifact hash mismatch",
        "predictions artifact hash mismatch",
    ]
    d = tmp_path / fp.FINAL_DIR
    d.mkdir(parents=True)
    (d / fp.CHECKPOINT_MANIFEST).write_text("{}", encoding="utf-8")
    with pytest.raises(IntegrityError, match="written once"):
        fp.write_final_plan(tmp_path)
    (d / fp.CHECKPOINT_MANIFEST).unlink()
    monkeypatch.setattr(
        fp,
        "build_final_checkpoint_manifest",
        lambda root: {
            "slots": [{"slot_id": "x", "eligible": False}],
            "eligible_slots": 129,
            "design_slots": 130,
        },
    )
    with pytest.raises(IntegrityError, match="ineligible final checkpoint slots"):
        fp.write_final_plan(tmp_path)
    assert fp.load_final_manifest(tmp_path, fp.PLAN_MANIFEST) is None
