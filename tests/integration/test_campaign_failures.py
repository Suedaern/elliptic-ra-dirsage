"""Amendment v1.0.1: injected failures inside the production job body, timeouts, and reuse-audit refusals on
the synthetic campaign repository (no real data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_campaign_synthetic import CAMPAIGN, authorize, campaign_repo  # noqa: F401
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401


@pytest.mark.gpu
def test_injected_failures_and_timeouts(campaign_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import elliptic_gnn.experiments.campaign_runner as cr
    import elliptic_gnn.experiments.pilot_runner as pr
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs, reuse_audit, write_selection_manifest

    root = campaign_repo
    authorize(root, 1)
    by = {
        (s.job.model_id, s.job.fold): s.job.job_id
        for s in hpo_specs(root, CAMPAIGN)
        if s.candidate_id and s.candidate_id.endswith("-C1")
    }
    with monkeypatch.context() as m:
        m.setitem(pr.PREFLIGHT_MIN, "ram_available_bytes", 1 << 60)
        code, out = cr.run_campaign_job(root, CAMPAIGN, by[("rf", "F1")])
        assert code == cr.EXIT_SYSTEMIC and out["status"] == "PREFLIGHT_FAILED"
    differing_inputs = iter(("a" * 64, "b" * 64))
    injections: dict[tuple[str, str], tuple[str, Any]] = {
        ("xgb", "F1"): ("_actual_device", lambda model: "tpu"),
        # v1.0.2: a round-trip integrity violation (inputs differ between the two inferences) stays systemic
        ("mlp", "F1"): ("inputs_sha256", lambda snaps: next(differing_inputs)),
        ("sage", "F1"): ("_alignment", lambda pred, fold: {"rows": 1, "node_ids_equal": False}),
        ("dirsage", "F1"): ("_policy_folds", lambda root: {}),
    }
    for key, (name, value) in injections.items():
        with monkeypatch.context() as m:
            m.setattr(cr, name, value)
            code, out = cr.run_campaign_job(root, CAMPAIGN, by[key])
        assert code == cr.EXIT_SYSTEMIC and out["kind"] == "INTEGRITY_FAILURE", (key, out)
        assert cr.run_campaign_job(root, CAMPAIGN, by[key])[1]["code"] == "NOT_RETRIED"
    st = cr.campaign_status(root, CAMPAIGN)
    assert st["counts"]["failed"] == 4 and st["counts"]["completed"] == 0
    # v1.0.2: an isolated tolerance breach with every integrity check passing is job-level, never retried
    import elliptic_gnn.experiments.numerical_validation as nv

    with monkeypatch.context() as m:
        m.setattr(nv, "tolerance_for", lambda model_id, device: (-1.0, "test-negative-tolerance"))
        code, out = cr.run_campaign_job(root, CAMPAIGN, by[("dirsage_g", "F1")])
    assert code == cr.EXIT_JOB_FAILURE and out["kind"] == "NUMERICAL_TOLERANCE", out
    assert cr.run_campaign_job(root, CAMPAIGN, by[("dirsage_g", "F1")])[1]["code"] == "NOT_RETRIED"
    fail = next((root / "artifacts/campaigns" / CAMPAIGN).glob("*dirsage_g_F1*/*/failure.json"))
    rec = json.loads(fail.read_text(encoding="utf-8"))
    assert rec["systemic"] is False and rec["numerical_diagnostics"]["decision"] == "NUMERICAL_TOLERANCE"
    assert all(rec["numerical_diagnostics"]["integrity_checks"].values())
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    res = cr.execute_campaign(
        root, CAMPAIGN, timeout_s=1.0, command=sleeper, progress_every=4, log=lambda m: None
    )
    assert {r["status"] for r in res} == {"FAILED_TIMEOUT", "NOT_RETRIED"}
    _, body = write_selection_manifest(root, CAMPAIGN)
    assert all(v["status"] == "SELECTION_FAILED" for v in body["models"].values())
    rep = reuse_audit(root, CAMPAIGN)
    assert rep["eligible"] == 0 and rep["additional_training_needed"] == 7


@pytest.mark.gpu
def test_reuse_audit_detects_provenance_changes(campaign_repo: Path) -> None:  # noqa: F811
    import elliptic_gnn.experiments.campaign_runner as cr
    import elliptic_gnn.experiments.hpo_campaign as hc

    root = campaign_repo
    authorize(root, 1)
    specs = cr._authorized_specs(root, CAMPAIGN)[1]  # execution numbering (artifact directories)
    f3 = {m: next(s for s in specs if s.job.model_id == m and s.job.fold == "F3") for m in ("rf", "mlp")}
    for s in f3.values():
        assert cr.run_campaign_job(root, CAMPAIGN, s.job.job_id)[0] == cr.EXIT_COMPLETED
    agg = hc.aggregate(root, CAMPAIGN)
    models = {
        m: {
            "selected_candidate": s.candidate_id,
            "selected_configuration_hash": s.config_hash,
            "f3_checkpoint": {"job_id": s.job.job_id, "attempt_id": agg["jobs"][s.job.job_id]["attempt_id"]},
        }
        for m, s in f3.items()
    }
    path = root / hc.SELECTION_DIR / f"hpo_selection_{CAMPAIGN}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": models}), encoding="utf-8")
    rep = hc.reuse_audit(root, CAMPAIGN)
    assert rep["models"]["rf"]["status"] == "ELIGIBLE" and rep["models"]["mlp"]["status"] == "ELIGIBLE"
    base = root / "artifacts/campaigns" / CAMPAIGN
    rf_path = next(base.glob(f"{f3['rf'].slug}/*/run_record.json"))
    rec = json.loads(rf_path.read_text(encoding="utf-8"))
    rec["header"]["context"]["source_fingerprint"] = "0" * 64
    rec["header"]["context"]["freeze_record_sha256"] = "1" * 64
    rec["prediction_alignment"]["node_ids_equal"] = False
    rec["config_hash"] = "2" * 64
    rec["training_population_sha256"] = "3" * 64
    rf_path.write_text(json.dumps(rec), encoding="utf-8")
    mlp_path = next(base.glob(f"{f3['mlp'].slug}/*/run_record.json"))
    mlp = json.loads(mlp_path.read_text(encoding="utf-8"))
    mlp["complexity"]["total"] = 1
    mlp_path.write_text(json.dumps(mlp), encoding="utf-8")
    rep = hc.reuse_audit(root, CAMPAIGN)
    reasons = " ".join(rep["models"]["rf"]["reasons"])
    for text in ("fingerprint", "freeze record", "alignment", "provenance", "configuration hash"):
        assert text in reasons, reasons
    mlp_reasons = " ".join(rep["models"]["mlp"]["reasons"])
    assert "architecture parameter count differs" in mlp_reasons and "populations differ" in mlp_reasons
    (rf_path.parent / "model.pkl").write_bytes(b"x")
    assert "checkpoint artifact hash mismatch" in hc.reuse_audit(root, CAMPAIGN)["models"]["rf"]["reasons"]
