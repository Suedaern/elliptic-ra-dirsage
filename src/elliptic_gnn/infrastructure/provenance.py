"""Campaign provenance (FAZ 6C §10; RESEARCH_EXECUTION_POLICY §8).

Phase 6B recorded ``git_dirty = true`` for every pilot job because the runtime audit log had changed. That
historical record stays as it is. For future campaigns the working-tree state is classified instead of reduced
to one flag:

* **source**: ``src/``, ``tests/``, ``scripts/``, ``pyproject.toml``, ``requirements/``;
* **configuration**: ``configs/`` (frozen protocol, matrix, candidate lists, plans);
* **runtime_approved**: exactly the paths a campaign may change (the audit log, the ledger export and the
  campaign's own output directory), listed explicitly per campaign; never a broad directory tree;
* **other**: everything else (documentation, committed manifests and metrics).

:func:`require_clean_for_campaign` blocks execution when source or configuration paths are modified, or when
any path changes that is neither approved runtime output nor documentation. Fingerprints: SHA-256 over the
content of every tracked file under ``src/`` (source) and ``configs/`` (configuration), in sorted path order,
independent of git metadata (so a freeze manifest can record them without a circular dependency on the commit
that contains it).
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from elliptic_gnn.errors import IntegrityError

__all__ = [
    "DEFAULT_RUNTIME_PATHS",
    "SOURCE_PREFIXES",
    "CampaignProvenance",
    "ProvenanceError",
    "classify",
    "collect_provenance",
    "require_clean_for_campaign",
    "tree_fingerprint",
]

SOURCE_PREFIXES = ("src/", "tests/", "scripts/", "pyproject.toml", "requirements/")
CONFIG_PREFIXES = ("configs/",)
#: Runtime paths every campaign may append to (exact files, not trees).
DEFAULT_RUNTIME_PATHS = ("artifacts/manifests/test_access_audit.jsonl", "artifacts/manifests/ledger.jsonl")


class ProvenanceError(IntegrityError):
    """Source or configuration changes block a research campaign."""


@dataclass(frozen=True)
class CampaignProvenance:
    git_head: str | None
    git_available: bool
    source_dirty: list[str] = field(default_factory=list)
    configuration_dirty: list[str] = field(default_factory=list)
    runtime_changes: list[str] = field(default_factory=list)
    other_changes: list[str] = field(default_factory=list)
    source_fingerprint: str = ""
    configuration_fingerprint: str = ""
    approved_runtime_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "git_head": self.git_head,
            "git_available": self.git_available,
            "source_dirty": self.source_dirty,
            "configuration_dirty": self.configuration_dirty,
            "runtime_changes": self.runtime_changes,
            "other_changes": self.other_changes,
            "source_clean": not self.source_dirty,
            "configuration_clean": not self.configuration_dirty,
            "source_fingerprint": self.source_fingerprint,
            "configuration_fingerprint": self.configuration_fingerprint,
            "approved_runtime_paths": list(self.approved_runtime_paths),
        }


def _git(root: Path, *args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        return subprocess.run(
            [git, *args], cwd=root, capture_output=True, text=True, check=True, timeout=60
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None


def _changed_paths(root: Path) -> list[str] | None:
    out = _git(root, "status", "--porcelain", "--untracked-files=all")
    if out is None:
        return None
    paths: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().strip('"')
        if " -> " in rel:  # rename: both sides count
            paths.extend(p.strip() for p in rel.split(" -> "))
        else:
            paths.append(rel)
    return sorted(set(paths))


def classify(paths: list[str], approved_runtime: tuple[str, ...]) -> dict[str, list[str]]:
    """Split changed paths into source / configuration / approved runtime / other."""
    out: dict[str, list[str]] = {"source": [], "configuration": [], "runtime": [], "other": []}
    for p in paths:
        if p.startswith(SOURCE_PREFIXES):
            out["source"].append(p)
        elif p.startswith(CONFIG_PREFIXES):
            out["configuration"].append(p)
        elif any(p == r or (r.endswith("/") and p.startswith(r)) for r in approved_runtime):
            out["runtime"].append(p)
        else:
            out["other"].append(p)
    return out


def tree_fingerprint(root: Path, prefix: str) -> str:
    """SHA-256 over (path, content hash) of every file under ``prefix`` that git does not ignore: tracked and
    untracked files, so the value does not depend on whether new files are committed yet (ERRATA E-08)."""
    root = Path(root)
    listed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", prefix)
    if listed is None:
        files = sorted(p.relative_to(root).as_posix() for p in (root / prefix).rglob("*") if p.is_file())
    else:
        files = sorted({f for f in listed.split("\0") if f})
    h = hashlib.sha256()
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        data = path.read_bytes().replace(b"\r\n", b"\n")  # line-ending independent (autocrlf working copies)
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(data).hexdigest().encode())
        h.update(b"\n")
    return h.hexdigest()


def collect_provenance(
    root: Path, approved_runtime: tuple[str, ...] = DEFAULT_RUNTIME_PATHS
) -> CampaignProvenance:
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD")
    changed = _changed_paths(root)
    if changed is None:
        return CampaignProvenance(
            None,
            False,
            source_fingerprint=tree_fingerprint(root, "src"),
            configuration_fingerprint=tree_fingerprint(root, "configs"),
            approved_runtime_paths=approved_runtime,
        )
    c = classify(changed, approved_runtime)
    return CampaignProvenance(
        git_head=head.strip() if head else None,
        git_available=True,
        source_dirty=c["source"],
        configuration_dirty=c["configuration"],
        runtime_changes=c["runtime"],
        other_changes=c["other"],
        source_fingerprint=tree_fingerprint(root, "src"),
        configuration_fingerprint=tree_fingerprint(root, "configs"),
        approved_runtime_paths=approved_runtime,
    )


def require_clean_for_campaign(
    root: Path,
    approved_runtime: tuple[str, ...] = DEFAULT_RUNTIME_PATHS,
    *,
    allow_other_prefixes: tuple[str, ...] = ("docs/", "README.md"),
) -> CampaignProvenance:
    """Block a campaign on source, configuration or unexpected artifact changes (not approved runtime)."""
    prov = collect_provenance(root, approved_runtime)
    if not prov.git_available:
        raise ProvenanceError("git state unavailable: provenance cannot be established")
    unexpected = [p for p in prov.other_changes if not p.startswith(allow_other_prefixes)]
    problems = []
    if prov.source_dirty:
        problems.append(f"source changes: {prov.source_dirty[:10]}")
    if prov.configuration_dirty:
        problems.append(f"configuration changes: {prov.configuration_dirty[:10]}")
    if unexpected:
        problems.append(f"unexpected artifact changes: {unexpected[:10]}")
    if problems:
        raise ProvenanceError("; ".join(problems))
    return prov
