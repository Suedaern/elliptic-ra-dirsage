"""FAZ 6C and Phase 6B research CLI commands (read-only on the real repository; writes go to tmp paths)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import elliptic_gnn.config.freeze as fz
from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK, main

ROOT = Path(__file__).resolve().parents[2]


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(["--root", str(ROOT), *args])
    return code, capsys.readouterr().out


def test_hpo_candidates_and_freeze_validate(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "research", "hpo-candidates")
    assert code == EXIT_OK and "frozen file matches" in out
    code, out = run(capsys, "research", "hpo-candidates", "--write")
    assert code == EXIT_FAILED  # the frozen file exists and is never overwritten
    code, out = run(capsys, "research", "freeze-validate", "--json")
    res = json.loads(out)
    assert code == EXIT_OK and len(res) == 28 and all(v["passed"] for v in res.values())


def test_hpo_candidates_without_frozen_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    (tmp_path / "configs" / "experiments").mkdir(parents=True)
    code = main(["--root", str(tmp_path), "research", "hpo-candidates", "--write"])
    out = capsys.readouterr().out
    assert code == EXIT_OK and "frozen file matches" in out
    assert (tmp_path / "configs/experiments/hpo_candidates_final.yaml").is_file()
    code = main(["--root", str(tmp_path / "missing"), "research", "hpo-candidates"])
    assert "no frozen file" in capsys.readouterr().out or code != EXIT_OK


def test_provenance_and_pilot_commands(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "research", "provenance", "--json")
    prov = json.loads(out)
    assert code == EXIT_OK and prov["git_available"] and len(prov["source_fingerprint"]) == 64
    code, out = run(capsys, "research", "pilot-status")
    assert code == EXIT_OK and "consumed training runs 10, inference evaluations 2" in out
    code, out = run(capsys, "research", "pilot-audit")
    assert code == EXIT_OK and out.startswith("PASSED")
    code, out = run(capsys, "research", "authorization-status", "--json")
    st = json.loads(out)
    assert st["pilot_authorization_state"]["revoked"] is True
    code, out = run(capsys, "research", "dry-run")
    assert code == EXIT_OK and "would execute 0" in out


def test_pilot_close_on_temporary_repository(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(["--root", str(tmp_path), "research", "pilot-close", "--reason", "nothing to close"])
    assert code == EXIT_FAILED  # no authorisation in an empty repository
    capsys.readouterr()


def test_freeze_build_and_verify(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", tmp_path / "freeze.json")
    code, out = run(capsys, "research", "freeze-verify")
    assert code == EXIT_FAILED and "manifest missing" in out
    code, out = run(capsys, "research", "freeze-build")
    assert code == EXIT_OK and "protocol freeze manifest written" in out
    code, out = run(capsys, "research", "freeze-verify", "--ignore-environment")
    assert code == EXIT_OK and out.startswith("PASSED")
    assert run(capsys, "research", "freeze-build")[0] == EXIT_FAILED  # never overwritten


def test_determinism_assess_command(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import elliptic_gnn.experiments.determinism as dt

    def fake_assess(out: Path, *, epochs: int) -> dict[str, Any]:
        return {"decision": {"decision": "KEEP_EXISTING_POLICY", "median_runtime_overhead": 0.5}}

    monkeypatch.setattr(dt, "assess", fake_assess)
    code, out = run(capsys, "research", "determinism-assess", "--out", str(tmp_path), "--epochs", "1")
    assert code == EXIT_OK and "KEEP_EXISTING_POLICY" in out
