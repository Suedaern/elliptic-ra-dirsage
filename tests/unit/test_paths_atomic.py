from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from elliptic_gnn.errors import ArtifactExistsError, PathSecurityError
from elliptic_gnn.infrastructure import atomic
from elliptic_gnn.infrastructure.atomic import atomic_write_bytes, atomic_write_json, atomic_write_text
from elliptic_gnn.infrastructure.paths import resolve_within, validate_relative_path, validate_segment


@pytest.mark.parametrize("good", ["a", "a/b.json", "run_01/x-y+z.pt", "_hidden_ok"])
def test_valid_relative_paths(good: str) -> None:
    assert validate_relative_path(good).as_posix() == good


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "/etc/passwd",
        "C:/x",
        "C:x",
        "\\\\server\\share",
        "a\\b",
        "../x",
        "a/../../x",
        "./a",
        "~/.ssh",
        "a//b/..",
        "CON",
        "nul.txt",
        "a/LPT1",
        "bad name",
        "dot.",
        "a\x00b",
        ".hidden",
    ],
)
def test_invalid_relative_paths(bad: str) -> None:
    with pytest.raises(PathSecurityError):
        validate_relative_path(bad)


def test_validate_segment_rejects_dot_segments() -> None:
    for seg in (".", ".."):
        with pytest.raises(PathSecurityError):
            validate_segment(seg)


def test_resolve_within_blocks_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    assert resolve_within(root, "a/b") == (root / "a" / "b").resolve()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("symlinks not permitted for this user on this platform")
        import _winapi  # directory junctions need no symlink privilege on Windows

        _winapi.CreateJunction(str(outside), str(link))
    with pytest.raises(PathSecurityError, match="escapes root"):
        resolve_within(root, "link/file.txt")


def test_atomic_write_and_no_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    atomic_write_bytes(target, b"one")
    assert target.read_bytes() == b"one"
    with pytest.raises(ArtifactExistsError):
        atomic_write_bytes(target, b"two")
    assert target.read_bytes() == b"one"
    atomic_write_bytes(target, b"three", overwrite=True)
    assert target.read_bytes() == b"three"
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")], "temporary files must be removed"


def test_atomic_write_race_detected_by_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the destination appears between the existence check and publication, link() refuses."""
    target = tmp_path / "f.txt"
    real_link = os.link

    def racing_link(src: str, dst: str) -> None:
        Path(dst).write_bytes(b"other writer")
        real_link(src, dst)

    monkeypatch.setattr(atomic.os, "link", racing_link)
    with pytest.raises(ArtifactExistsError):
        atomic_write_text(target, "mine")
    assert target.read_bytes() == b"other writer"


def test_atomic_write_fallback_without_hardlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_link(src: str, dst: str) -> None:
        raise OSError("hard links unsupported")

    monkeypatch.setattr(atomic.os, "link", no_link)
    target = tmp_path / "f.txt"
    atomic_write_text(target, "data")
    assert target.read_text() == "data"


def test_fallback_exclusive_create_refuses_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_link(src: str, dst: str) -> None:
        Path(dst).write_text("appeared")
        raise OSError("hard links unsupported")

    monkeypatch.setattr(atomic.os, "link", no_link)
    with pytest.raises(ArtifactExistsError):
        atomic_write_text(tmp_path / "f.txt", "data")


def test_atomic_write_cleans_up_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(atomic.os, "fsync", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(tmp_path / "f.txt", "data")
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_requires_parent(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        atomic_write_text(tmp_path / "missing" / "f.txt", "x")


def test_atomic_json_is_deterministic(tmp_path: Path) -> None:
    atomic_write_json(tmp_path / "a.json", {"b": 1, "a": 2})
    atomic_write_json(tmp_path / "b.json", {"a": 2, "b": 1})
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert json.loads((tmp_path / "a.json").read_text()) == {"a": 2, "b": 1}
