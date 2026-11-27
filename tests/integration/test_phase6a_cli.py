"""Phase 6A CLI (research group, calibration report) and development adapter validation.

The adapter-validation tests read the real development artifacts (marker ``realdata``; skipped if absent).
They are authorised in Phase 6A as adapter validation only: no model is built or run on real data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_NOT_IMPLEMENTED, EXIT_OK, main

ROOT = Path(__file__).resolve().parents[2]
HAVE_ARTIFACTS = (ROOT / "data" / "raw" / "elliptic" / "elliptic_txs_features.csv").is_file() and any(
    (ROOT / "artifacts" / "graphs").glob("*/index.json")
)


def present_auth() -> bool:
    return (ROOT / "configs" / "authorizations" / "pilot_authorization.json").is_file()


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(["--root", str(ROOT), *args])
    return code, capsys.readouterr().out


def test_research_plan_commands(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out = run(capsys, "research", "plan-validate", "--json")
    s = json.loads(out)
    assert code == EXIT_OK and s["training_jobs"] == 265 and s["problems"] == []
    out_file = tmp_path / "plan.json"
    code, _ = run(capsys, "research", "expand", "--out", str(out_file))
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert code == EXIT_OK and len(payload["jobs"]) == 265 + 7 + 549
    code, out = run(capsys, "research", "pilot-plan")
    assert code == EXIT_OK and out.count(" pilot ") >= 9 and "pilot_repeat" in out
    code, out = run(capsys, "research", "pilot-plan", "--json")
    assert json.loads(out)["training_budget"] == 10
    code, out = run(capsys, "research", "dry-run", "--json")
    d = json.loads(out)
    assert code == EXIT_OK and d["would_execute"] == 0 and d["training_performed"] is False
    code, out = run(capsys, "research", "dry-run", "--stage", "pilot")
    assert ("NO_PILOT_AUTHORIZATION" in out) is not present_auth()
    code, out = run(capsys, "research", "authorization-status", "--json")
    st = json.loads(out)
    # Phase 6B: the sealed pilot authorisation exists (later closed and revoked); before Phase 6B it did not.
    present = (ROOT / "configs" / "authorizations" / "pilot_authorization.json").is_file()
    assert code == EXIT_OK and st["pilot_authorization_present"] is present
    if present:
        assert st["pilot_authorization_state"]["sealed"] is True
    assert st["authorized_requests"] == ["adapter_validation", "synthetic_test"]
    code, out = run(capsys, "research", "resources", "--json")
    assert code == EXIT_OK and json.loads(out)["planned_devices"]["rf"] == "cpu"
    code, out = run(capsys, "research", "readiness-validate")
    assert code == EXIT_OK and out.startswith("PASSED")
    for cmd in ("train", "optimize", "evaluate"):
        assert main([cmd]) == EXIT_NOT_IMPLEMENTED  # fail closed: nothing runs


def test_calibration_report_command(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _ = main(["--root", str(tmp_path), "statistics", "calibration-report"]), None
    assert code in (EXIT_FAILED, 2, 4)  # no repository / no results
    d = ROOT / "artifacts" / "metrics" / "phase6a" / "calibration"
    if d.is_dir() and any(d.glob("*.json")):
        code, out = run(capsys, "statistics", "calibration-report")
        assert code == EXIT_OK and "null" in out


@pytest.mark.realdata
@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="development artifacts not present")
def test_development_adapter_validation(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    # FAZ 6C: the report goes to an explicit new file; the committed Phase 6A report is never rewritten
    report = tmp_path / "adapter_validation.json"
    code, out = run(capsys, "research", "adapter-validate", "--no-device", "--json", "--out", str(report))
    rep = json.loads(out)
    assert json.loads(report.read_text(encoding="utf-8"))["passed"] is True
    assert run(capsys, "research", "adapter-validate", "--no-device", "--out", str(report))[0] == EXIT_FAILED
    assert code == EXIT_OK and rep["passed"] and rep["model_execution"] == "none"
    assert rep["proxy_consistency"]["max_abs_float64_path_vs_stored"] == 0.0
    assert rep["folds"]["F3/TX"]["feature_dim"] == 21 and rep["checks"]["test_step_35_refused"]
    assert all(v.get("model_execution_refused", True) for v in rep["folds"].values())
