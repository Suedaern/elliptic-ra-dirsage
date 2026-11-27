"""Shared fixtures. Tests use temporary directories and synthetic fixtures only; no dataset is read."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-gpu",
        action="store_true",
        default=False,
        help="fail (instead of skip) GPU tests when CUDA is unavailable",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    import torch

    if torch.cuda.is_available() or config.getoption("--require-gpu"):
        return
    skip = pytest.mark.skip(reason="CUDA unavailable (run with --require-gpu to turn this into a failure)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


#: Committed or historical files the test suite must never modify (FAZ 6C §9). Hashed at session start and
#: compared at session end (``pytest_sessionfinish``); any difference fails the run.
PROTECTED = (
    "artifacts/graphs",
    "artifacts/pilots",
    "artifacts/manifests",
    "artifacts/metrics",
    "data/manifests",
    "configs",
)
_PROTECTED_HASHES: dict[str, str] = {}


def protected_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    import hashlib

    out: dict[str, str] = {}
    for rel in PROTECTED:
        base = root / rel
        if not base.exists():
            continue
        for f in sorted(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            out[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def pytest_sessionstart(session: pytest.Session) -> None:
    """Redirect the real repository's audit log to a session file and snapshot the protected files."""
    import os
    import tempfile

    from elliptic_gnn.infrastructure.paths import AUDIT_LOG_ENV, AUDIT_REDIRECT_ROOT_ENV

    log_dir = Path(tempfile.mkdtemp(prefix="elliptic-gnn-test-audit-"))
    os.environ[AUDIT_LOG_ENV] = str(log_dir / "test_access_audit.jsonl")
    os.environ[AUDIT_REDIRECT_ROOT_ENV] = str(REPO_ROOT)
    _PROTECTED_HASHES.update(protected_hashes())


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not _PROTECTED_HASHES:
        return
    after = protected_hashes()
    keys = set(_PROTECTED_HASHES) | set(after)
    changed = sorted(k for k in keys if _PROTECTED_HASHES.get(k) != after.get(k))
    if changed:
        session.exitstatus = 1
        print(f"\nPROTECTED ARTIFACTS MODIFIED BY THE TEST SUITE ({len(changed)}): {changed[:20]}")


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def repo_copy(tmp_path: Path) -> Path:
    """A temporary copy of the documentation and configuration tree (for negative tests)."""
    dst = tmp_path / "repo"
    for name in ("docs", "configs", "scripts"):
        shutil.copytree(REPO_ROOT / name, dst / name)
    for name in ("README.md", "pyproject.toml", ".gitignore"):
        shutil.copy2(REPO_ROOT / name, dst / name)
    freeze = REPO_ROOT / "artifacts" / "manifests" / "protocol_freeze"
    if freeze.is_dir():  # FAZ 6C: the validator checks frozen files against the freeze manifest
        shutil.copytree(freeze, dst / "artifacts" / "manifests" / "protocol_freeze")
    return dst


class FakeClock:
    """Deterministic, manually advanced UTC clock."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
