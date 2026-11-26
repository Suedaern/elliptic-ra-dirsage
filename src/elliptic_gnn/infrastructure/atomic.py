"""Atomic file writes with overwrite protection.

Data is written to a temporary file in the destination directory, flushed and fsynced, and then
published in one step:

* ``overwrite=False`` (default): published with ``os.link``, which fails if the destination exists.
  A reader therefore sees either no file or the complete file, and an existing file is never
  replaced. If the file system does not support hard links, an exclusive create (``open(..., "xb")``)
  is used instead; that fallback is exclusive but not atomic for readers, and is reported as such.
* ``overwrite=True``: published with ``os.replace`` (atomic replacement). Used only for derived files
  such as ledger exports, never for run artifacts.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from elliptic_gnn.errors import ArtifactExistsError

__all__ = ["atomic_write_bytes", "atomic_write_json", "atomic_write_text"]


def _fsync_dir(directory: Path) -> None:
    # Directory fsync is not supported on Windows; best effort elsewhere.
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)  # pragma: no cover - POSIX only
    try:  # pragma: no cover
        os.fsync(fd)
    finally:  # pragma: no cover
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes, *, overwrite: bool = False) -> None:
    """Write ``data`` to ``path`` atomically. Refuse to replace an existing file unless ``overwrite``."""
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {path.parent}")
    if not overwrite and path.exists():
        raise ArtifactExistsError(f"refusing to overwrite existing file: {path}")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if overwrite:
            tmp.replace(path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError as exc:
                raise ArtifactExistsError(f"refusing to overwrite existing file: {path}") from exc
            except OSError:
                _exclusive_create(path, data)
        _fsync_dir(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def _exclusive_create(path: Path, data: bytes) -> None:
    try:
        with path.open("xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError as exc:
        raise ArtifactExistsError(f"refusing to overwrite existing file: {path}") from exc


def atomic_write_text(path: Path, text: str, *, overwrite: bool = False) -> None:
    """UTF-8 text variant of :func:`atomic_write_bytes` (LF line endings are preserved as given)."""
    atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def atomic_write_json(path: Path, obj: Any, *, overwrite: bool = False) -> None:
    """Write ``obj`` as indented, key-sorted JSON (deterministic bytes for identical content)."""
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, text, overwrite=overwrite)
