"""Safe relative paths: no absolute paths, no traversal, no reserved names.

Artifact references are stored as POSIX-style paths relative to a root, so the repository can be
moved without breaking references, and a crafted path can never point outside that root.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from elliptic_gnn.errors import PathSecurityError

__all__ = [
    "AUDIT_LOG_ENV",
    "AUDIT_REDIRECT_ROOT_ENV",
    "audit_log_path",
    "resolve_within",
    "validate_relative_path",
    "validate_segment",
]

#: Test isolation (FAZ 6C): when both are set and ``root`` is the redirected repository, audited accesses are
#: logged to the override file instead of the repository audit log. The test suite sets them for the whole
#: session (tests/conftest.py) for the real repository only; temporary test repositories keep their own logs;
#: research runs never set them.
AUDIT_LOG_ENV = "ELLIPTIC_GNN_AUDIT_LOG"
AUDIT_REDIRECT_ROOT_ENV = "ELLIPTIC_GNN_AUDIT_REDIRECT_ROOT"


def audit_log_path(root: Path, relative: str | Path) -> Path:
    """Audit-log location: the configured repository path, or the session override (tests only)."""
    import os

    override = os.environ.get(AUDIT_LOG_ENV)
    redirected = os.environ.get(AUDIT_REDIRECT_ROOT_ENV)
    if override and redirected and Path(redirected).resolve() == Path(root).resolve():
        return Path(override)
    return Path(root) / relative


_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._+\-]{0,127}$")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def validate_segment(segment: str) -> str:
    """Validate one path component (directory or file name)."""
    if segment in {".", ".."} or not _SEGMENT.fullmatch(segment):
        raise PathSecurityError(f"invalid path segment {segment!r}")
    if segment.split(".")[0].upper() in _WINDOWS_RESERVED:
        raise PathSecurityError(f"reserved device name {segment!r}")
    if segment.endswith("."):
        raise PathSecurityError(f"segment may not end with '.': {segment!r}")
    return segment


def validate_relative_path(path: str | PurePosixPath) -> PurePosixPath:
    """Return ``path`` as a validated relative POSIX path, or raise :class:`PathSecurityError`."""
    text = str(path)
    if not text or "\x00" in text:
        raise PathSecurityError("empty path or NUL byte")
    if "\\" in text:
        raise PathSecurityError(f"backslash in path {text!r}; use '/' separators")
    win = PureWindowsPath(text)
    posix = PurePosixPath(text)
    if posix.is_absolute() or win.is_absolute() or win.drive or text.startswith("~"):
        raise PathSecurityError(f"absolute path not allowed: {text!r}")
    if posix.as_posix() != text:
        raise PathSecurityError(f"non-canonical path {text!r} (expected {posix.as_posix()!r})")
    for part in posix.parts:
        validate_segment(part)
    return posix


def resolve_within(root: Path, rel: str | PurePosixPath) -> Path:
    """Resolve ``rel`` under ``root`` and verify that the result stays inside ``root``.

    Symbolic links are resolved, so a link that points outside the root is also rejected.
    """
    safe = validate_relative_path(rel)
    root_resolved = root.resolve()
    target = (root_resolved / Path(*safe.parts)).resolve()
    if not target.is_relative_to(root_resolved):
        raise PathSecurityError(f"path {str(rel)!r} escapes root {root_resolved}")
    return target
