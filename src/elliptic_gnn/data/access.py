"""Development-only data access and the narrow integrity-only access path.

* :func:`development_view` returns only rows of time steps < the locked test start (1–34). Asking for a
  view that reaches the test period raises :class:`TestAccessDenied`; there is no flag to override it.
* Dataset-wide integrity checks (hashing, schema, referential integrity, duplicates, partition membership)
  necessarily read the test rows in the raw files. They run through :func:`integrity_only_access`, which
  writes an ``integrity_only_access`` event to the test-access audit log. It grants no training or evaluation
  right and returns nothing; results must be aggregate-only (:mod:`elliptic_gnn.data.validation`).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.infrastructure.paths import audit_log_path

__all__ = ["DevelopmentView", "development_view", "integrity_only_access", "load_development_data"]

TEST_START = 35


@dataclass(frozen=True)
class DevelopmentView:
    features: pd.DataFrame
    classes: pd.DataFrame
    edges: pd.DataFrame
    max_step: int


def development_view(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    max_step: int = TEST_START - 1,
    test_start: int = TEST_START,
) -> DevelopmentView:
    """Rows of steps 1..max_step only; edges whose both endpoints are development transactions."""
    if max_step >= test_start:
        raise TestAccessDenied(
            "UNAUTHORIZED_EVALUATION",
            f"development views end at step {test_start - 1}; step {max_step} is locked",
        )
    dev = features.loc[features["c1"] <= max_step]
    ids = pd.Index(dev["c0"])
    cls = classes.loc[classes["txId"].isin(ids)]
    e = edges.loc[edges["src"].isin(ids) & edges["dst"].isin(ids)]
    return DevelopmentView(dev, cls, e, max_step)


@contextmanager
def integrity_only_access(audit_log: Path, purpose: str, operations: list[str]) -> Iterator[None]:
    """Record an integrity-only read of the raw files (including test rows) in the audit log."""
    allowed = {
        "file_hashing",
        "schema_validation",
        "referential_integrity",
        "duplicate_checks",
        "partition_membership",
        "structural_validation",
        "dataset_wide_totals",
    }
    unknown = sorted(set(operations) - allowed)
    if unknown:
        raise TestAccessDenied(
            "INTEGRITY_SCOPE_EXCEEDED", f"operations not allowed under integrity-only access: {unknown}"
        )
    audit_log = Path(audit_log)
    audit_log.parent.mkdir(parents=True, exist_ok=True)

    def write(outcome: str) -> None:
        entry = {
            "ts": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "event": "integrity_only_access",
            "outcome": outcome,
            "purpose": purpose,
            "operations": sorted(operations),
            "grants_training_or_evaluation": False,
            "test_lock_state": "LOCKED",
        }
        with audit_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    write("started")
    try:
        yield
    except BaseException:
        write("aborted")
        raise
    write("completed")


def _audit(audit_log: Path, entry: dict[str, object]) -> None:
    audit_log = Path(audit_log)
    audit_log.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.now(tz=UTC).isoformat(timespec="seconds"), **entry}
    with audit_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def load_development_data(
    root: Path,
    *,
    purpose: str,
    audit_log: Path | None = None,
    max_step: int = TEST_START - 1,
    test_start: int = TEST_START,
) -> DevelopmentView:
    """The only authorised entry point for development-phase consumers (graph construction, preprocessing).

    1. Refuses any ``max_step`` that reaches the locked test period.
    2. Verifies the dataset manifest and the SHA-256 of every raw file (fail closed).
    3. Reads the features file chunk by chunk and discards locked-period rows at parse time; label and edge
       records are filtered to development transactions immediately.
    4. Appends a ``development_access`` event to the audit log.
    """
    from elliptic_gnn.data.manifest import verify_manifest
    from elliptic_gnn.data.reader import (
        CLASSES_FILE,
        EDGES_FILE,
        FEATURES_FILE,
        read_classes,
        read_edges,
        read_features_until,
    )
    from elliptic_gnn.errors import IntegrityError

    root = Path(root)
    log = audit_log or audit_log_path(root, "artifacts/manifests/test_access_audit.jsonl")
    if max_step >= test_start:
        _audit(
            log,
            {
                "event": "development_access",
                "outcome": "refused_locked_step",
                "purpose": purpose,
                "max_step": max_step,
            },
        )
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", f"development data ends at step {test_start - 1}")
    problems = verify_manifest(root / "data" / "manifests" / "dataset_manifest.json", root)
    if problems:
        _audit(log, {"event": "development_access", "outcome": "refused_integrity", "purpose": purpose})
        raise IntegrityError(f"dataset integrity check failed: {problems}")
    raw = root / "data" / "raw" / "elliptic"
    feats, _discarded = read_features_until(raw / FEATURES_FILE, max_step)
    classes, _, ci = read_classes(raw / CLASSES_FILE)
    edges, _, ei = read_edges(raw / EDGES_FILE)
    if ci or ei:
        raise IntegrityError(f"parse issues: {ci + ei}")
    view = development_view(feats, classes, edges, max_step=max_step, test_start=test_start)
    _audit(
        log,
        {
            "event": "development_access",
            "outcome": "granted",
            "purpose": purpose,
            "max_step": max_step,
            "rows_retained": len(view.features),
            "locked_rows_discarded_at_parse": True,
            "grants_training_or_evaluation": False,
            "test_lock_state": "LOCKED",
        },
    )
    return view
