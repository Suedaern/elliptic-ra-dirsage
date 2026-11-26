"""CLI smoke tests and exit-code policy (in-process, plus one real console-script call)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from elliptic_gnn.cli.main import (
    EXIT_FAILED,
    EXIT_INTERNAL,
    EXIT_NOT_IMPLEMENTED,
    EXIT_OK,
    EXIT_USAGE,
    find_repo_root,
    main,
)
from elliptic_gnn.infrastructure.artifacts import ArtifactStore
from elliptic_gnn.infrastructure.ledger import Ledger
from tests.unit.test_ledger import ident


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(capsys, "--help")[0] == EXIT_OK
    code, out, _ = run(capsys, "version")
    assert code == EXIT_OK and out.startswith("elliptic-gnn ")


def test_usage_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(capsys, "no-such-command")[0] == EXIT_USAGE
    assert run(capsys)[0] == EXIT_USAGE
    assert run(capsys, "config", "hash")[0] == EXIT_USAGE


@pytest.mark.parametrize("cmd", ["train", "optimize", "evaluate"])
def test_deferred_commands_do_nothing(capsys: pytest.CaptureFixture[str], cmd: str) -> None:
    code, out, err = run(capsys, cmd, "--anything")
    assert (
        code == EXIT_NOT_IMPLEMENTED and "NOT IMPLEMENTED" in err and "Nothing was done" in err and out == ""
    )


def test_doctor(capsys: pytest.CaptureFixture[str], repo_root: Path) -> None:
    code, out, _ = run(capsys, "--root", str(repo_root), "doctor", "--json")
    payload = json.loads(out)
    names = {c["check"] for c in payload["checks"]}
    assert {"python", "virtualenv", "project_config", "packages", "cuda"} <= names
    assert code == (EXIT_OK if payload["ok"] else EXIT_FAILED)


def test_doctor_reports_bad_config(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out, _ = run(capsys, "--root", str(tmp_path), "doctor")
    assert code == EXIT_FAILED and "[FAIL] project_config" in out


def test_doctor_without_cuda(
    capsys: pytest.CaptureFixture[str], repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code, out, _ = run(capsys, "--root", str(repo_root), "doctor")
    assert "[WARN] cuda" in out
    code, out, _ = run(capsys, "--root", str(repo_root), "doctor", "--require-gpu")
    assert code == EXIT_FAILED and "[FAIL] cuda" in out


@pytest.mark.gpu
def test_doctor_smoke(capsys: pytest.CaptureFixture[str], repo_root: Path) -> None:
    code, out, _ = run(capsys, "--root", str(repo_root), "doctor", "--smoke", "--require-gpu")
    assert code == EXIT_OK, out
    assert "smoke:pyg_on_cuda" in out


def test_config_validate_and_hash(
    capsys: pytest.CaptureFixture[str], repo_root: Path, tmp_path: Path
) -> None:
    code, out, _ = run(capsys, "--root", str(repo_root), "config", "validate", "--json")
    assert code == EXIT_OK and json.loads(out)["ok"] is True
    bad = tmp_path / "bad.yaml"
    bad.write_text((repo_root / "configs/project.yaml").read_text() + "\nunexpected: 1\n")
    code, _, err = run(capsys, "config", "validate", str(bad))
    assert code == EXIT_FAILED and "unexpected" in err
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("x: 1\ny: [1, 2]\n")
    b.write_text("y: [1, 2]\nx: 1\n")
    ha = run(capsys, "config", "hash", str(a))[1].strip()
    hb = run(capsys, "config", "hash", str(b))[1].strip()
    assert ha == hb and len(ha) == 64
    for kind, rel in (
        ("project", "configs/project.yaml"),
        ("protocol", "configs/protocols/research_protocol_draft.yaml"),
        ("matrix", "configs/experiments/experiment_matrix_draft.yaml"),
    ):
        code, out, _ = run(capsys, "config", "hash", str(repo_root / rel), "--kind", kind, "--json")
        assert code == EXIT_OK and len(json.loads(out)["sha256"]) == 64


def test_protocol_validate(capsys: pytest.CaptureFixture[str], repo_root: Path, tmp_path: Path) -> None:
    code, out, _ = run(capsys, "--root", str(repo_root), "protocol", "validate", "--json")
    payload = json.loads(out)
    assert (
        code == EXIT_OK and payload["ok"] and payload["training_runs"] == 265
    )  # Phase 6A: D-69 adds 5 uniform-fusion runs
    m = (repo_root / "configs/experiments/experiment_matrix_draft.yaml").read_text()
    bad = tmp_path / "m.yaml"
    bad.write_text(m.replace("final_fold: F3", "final_fold: F2", 1))
    code, out, _ = run(capsys, "--root", str(repo_root), "protocol", "validate", "--matrix", str(bad))
    assert code == EXIT_FAILED and "final fold differ" in out
    bad.write_text(m.replace("training_runs: 265", "training_runs: 200"))
    code, _, err = run(capsys, "--root", str(repo_root), "protocol", "validate", "--matrix", str(bad))
    assert code == EXIT_FAILED and "training_runs" in err


def test_ledger_status(capsys: pytest.CaptureFixture[str], repo_root: Path, tmp_path: Path) -> None:
    db = tmp_path / "l.sqlite"
    code, out, _ = run(capsys, "--root", str(repo_root), "ledger", "status", "--db", str(db))
    assert code == EXIT_OK and "not initialised" in out and not db.exists()
    with Ledger(db) as led:
        rec = led.plan(ident())
        led.start(rec.attempt_id)
        led.fail(rec.attempt_id, "synthetic failure")
    code, out, _ = run(capsys, "--root", str(repo_root), "ledger", "status", "--db", str(db), "--json")
    assert code == EXIT_OK and json.loads(out)["counts"]["FAILED"] == 1


def test_artifacts_verify(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    run_dir = store.create_run_dir("metrics", "dev", "E1-L", "r1")
    entry = store.write_file(run_dir, "m.txt", b"metric", "other")
    store.write_manifest(run_dir, "r1", [entry])
    assert run(capsys, "artifacts", "verify", str(run_dir))[0] == EXIT_OK
    (run_dir / "m.txt").write_bytes(b"metriX")
    code, out, _ = run(capsys, "artifacts", "verify", str(run_dir), "--json")
    assert code == EXIT_FAILED and json.loads(out)["hash_mismatch"] == ["m.txt"]
    code, out, _ = run(capsys, "artifacts", "verify", str(tmp_path / "artifacts" / "metrics"))
    assert code == EXIT_FAILED and "manifest not found" in out
    assert run(capsys, "artifacts", "verify", str(tmp_path / "missing"))[0] == EXIT_FAILED


def test_test_lock_status(capsys: pytest.CaptureFixture[str], repo_root: Path, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    shutil.copy2(repo_root / "configs/project.yaml", root / "configs/project.yaml")
    (root / "pyproject.toml").write_text("")
    code, out, _ = run(capsys, "--root", str(root), "test-lock", "status", "--json")
    payload = json.loads(out)
    assert code == EXIT_OK and payload["state"] == "LOCKED" and payload["campaigns_executed"] == 0


def test_internal_error_exit_code(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import elliptic_gnn.cli.main as cli

    def boom(args: object) -> int:
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(cli, "cmd_version", boom)
    code, _, err = run(capsys, "version")
    assert code == EXIT_INTERNAL and "ZeroDivisionError" in err


def test_find_repo_root(repo_root: Path, tmp_path: Path) -> None:
    assert find_repo_root(repo_root / "src" / "elliptic_gnn") == repo_root
    from elliptic_gnn.errors import ConfigError

    with pytest.raises(ConfigError):
        find_repo_root(tmp_path)


def test_console_script_entry_point(repo_root: Path) -> None:
    exe = Path(sys.executable).with_name("elliptic-gnn.exe" if sys.platform == "win32" else "elliptic-gnn")
    if not exe.exists():
        pytest.fail(f"console script not installed: {exe}")
    proc = subprocess.run([str(exe), "version"], capture_output=True, text=True, cwd=repo_root, check=False)
    assert proc.returncode == 0 and proc.stdout.startswith("elliptic-gnn")
    proc = subprocess.run([str(exe), "train"], capture_output=True, text=True, cwd=repo_root, check=False)
    assert proc.returncode == EXIT_NOT_IMPLEMENTED
