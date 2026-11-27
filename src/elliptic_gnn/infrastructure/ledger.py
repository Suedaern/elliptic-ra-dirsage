"""Experiment ledger (SQLite, local, no server).

Design (DECISION_LOG D-32)
--------------------------
* **Run identity vs. attempt identity.** A *run* is identified by ``run_key``: the SHA-256 of its
  canonical identity (experiment, stage, model, feature set, fold, seed, configuration hash, dataset
  hash, split-manifest hash, graph variant). Every execution of a run is an *attempt* with its own
  ``attempt_id`` and a running ``attempt_no``.
* **Statuses.** ``PLANNED -> RUNNING -> COMPLETED | FAILED | ABORTED``; ``PLANNED -> ABORTED | INVALID``;
  ``COMPLETED -> INVALID`` (post-hoc invalidation with a reason, e.g. a bug found later). ``FAILED``,
  ``ABORTED`` and ``INVALID`` are terminal.
* **No silent overwrite.** A completed attempt is immutable except for invalidation; rows are never
  deleted. Both rules are enforced in Python *and* by SQLite triggers, so a manual SQL ``UPDATE`` or
  ``DELETE`` also fails.
* **Duplicate detection.** Planning a run that already has an active (PLANNED/RUNNING) attempt, or a
  valid COMPLETED attempt, raises :class:`DuplicateRunError`. A deliberate rerun needs
  ``allow_rerun=True`` and a written ``rerun_reason``. FAILED/ABORTED attempts are kept and a new
  attempt records ``retry_of``.
* **Atomicity.** Each operation runs in one ``BEGIN IMMEDIATE`` transaction with ``synchronous=FULL``.
* **Version control.** The SQLite file is git-ignored; a deterministic JSON Lines export
  (``export_jsonl``) is the committed, diffable record.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import Field

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, Identifier, SeedValue, Stage, StrictModel
from elliptic_gnn.errors import DuplicateRunError, LedgerTransitionError, UnknownAttemptError
from elliptic_gnn.infrastructure.atomic import atomic_write_text
from elliptic_gnn.infrastructure.paths import validate_relative_path

__all__ = ["ALLOWED_TRANSITIONS", "AttemptRecord", "Ledger", "RunIdentity", "RunStatus"]

SCHEMA_VERSION = 1


class RunStatus(StrEnum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    INVALID = "INVALID"


ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PLANNED: frozenset({RunStatus.RUNNING, RunStatus.ABORTED, RunStatus.INVALID}),
    RunStatus.RUNNING: frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.ABORTED}),
    RunStatus.COMPLETED: frozenset({RunStatus.INVALID}),
    RunStatus.FAILED: frozenset(),
    RunStatus.ABORTED: frozenset(),
    RunStatus.INVALID: frozenset(),
}
ACTIVE = (RunStatus.PLANNED, RunStatus.RUNNING)


class RunIdentity(StrictModel):
    """Everything that makes two executions 'the same run'."""

    experiment_id: Identifier
    stage: Stage
    model_id: Identifier
    feature_set: Identifier
    fold: Identifier
    seed: SeedValue
    config_hash: Hex64
    dataset_hash: Hex64 | None = None
    split_manifest_hash: Hex64 | None = None
    graph_variant: Identifier = "clean"

    def run_key(self) -> str:
        return config_hash(self)


class AttemptRecord(StrictModel):
    attempt_id: str
    run_key: Hex64
    attempt_no: int = Field(ge=1)
    status: RunStatus
    identity: RunIdentity
    git_commit: str | None
    git_dirty: bool | None
    environment_fingerprint: str | None
    planned_at: str
    start_time: str | None
    end_time: str | None
    runtime_s: float | None
    artifact_refs: list[str]
    failure_reason: str | None
    retry_of: str | None
    rerun_reason: str | None


_TRANSITION_SQL = " OR ".join(
    f"(OLD.status = '{old.value}' AND NEW.status IN ({', '.join(repr(n.value) for n in sorted(new))}))"
    for old, new in ALLOWED_TRANSITIONS.items()
    if new
)

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS runs (
    run_key TEXT PRIMARY KEY,
    identity_json TEXT NOT NULL,
    experiment_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    model_id TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    fold TEXT NOT NULL,
    seed INTEGER NOT NULL,
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    run_key TEXT NOT NULL REFERENCES runs(run_key),
    attempt_no INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PLANNED','RUNNING','COMPLETED','FAILED','ABORTED','INVALID')),
    git_commit TEXT,
    git_dirty INTEGER,
    environment_fingerprint TEXT,
    planned_at TEXT NOT NULL,
    start_time TEXT,
    end_time TEXT,
    runtime_s REAL,
    artifact_refs TEXT NOT NULL DEFAULT '[]',
    failure_reason TEXT,
    retry_of TEXT,
    rerun_reason TEXT,
    UNIQUE (run_key, attempt_no)
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id),
    ts TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    detail TEXT
);
CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger runs are immutable'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS attempts_no_delete BEFORE DELETE ON attempts
BEGIN SELECT RAISE(ABORT, 'ledger rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'ledger events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'ledger rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS attempts_identity_frozen BEFORE UPDATE ON attempts
WHEN NEW.attempt_id IS NOT OLD.attempt_id OR NEW.run_key IS NOT OLD.run_key
  OR NEW.attempt_no IS NOT OLD.attempt_no OR NEW.planned_at IS NOT OLD.planned_at
BEGIN SELECT RAISE(ABORT, 'attempt identity is immutable'); END;
CREATE TRIGGER IF NOT EXISTS attempts_transition BEFORE UPDATE ON attempts
WHEN NEW.status IS NOT OLD.status AND NOT ({_TRANSITION_SQL})
BEGIN SELECT RAISE(ABORT, 'illegal status transition'); END;
CREATE TRIGGER IF NOT EXISTS attempts_terminal_frozen BEFORE UPDATE ON attempts
WHEN OLD.status IN ('FAILED', 'ABORTED', 'INVALID')
BEGIN SELECT RAISE(ABORT, 'terminal attempt is immutable'); END;
CREATE TRIGGER IF NOT EXISTS attempts_completed_frozen BEFORE UPDATE ON attempts
WHEN OLD.status = 'COMPLETED' AND (
  NEW.status IS NOT 'INVALID' OR NEW.artifact_refs IS NOT OLD.artifact_refs
  OR NEW.start_time IS NOT OLD.start_time OR NEW.end_time IS NOT OLD.end_time
  OR NEW.runtime_s IS NOT OLD.runtime_s OR NEW.git_commit IS NOT OLD.git_commit)
BEGIN SELECT RAISE(ABORT, 'completed attempt can only be invalidated'); END;
"""


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class Ledger:
    """Append-only experiment ledger backed by a local SQLite file."""

    def __init__(self, db_path: Path, *, clock: Callable[[], datetime] = _utc_now) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA synchronous = FULL")
        # executescript commits implicitly, so the idempotent schema script runs outside _transaction
        self._conn.executescript(_SCHEMA)
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            self._conn.close()
            raise RuntimeError(f"unsupported ledger schema version {version}")

    # ---------------------------------------------------------------- plumbing
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _now(self) -> str:
        return self._clock().astimezone(UTC).isoformat(timespec="microseconds")

    def _event(
        self, attempt_id: str, from_status: str | None, to_status: str, detail: dict[str, Any]
    ) -> None:
        self._conn.execute(
            "INSERT INTO events (attempt_id, ts, from_status, to_status, detail) VALUES (?, ?, ?, ?, ?)",
            (attempt_id, self._now(), from_status, to_status, json.dumps(detail, sort_keys=True)),
        )

    def _row_to_record(self, row: sqlite3.Row) -> AttemptRecord:
        identity_json = self._conn.execute(
            "SELECT identity_json FROM runs WHERE run_key = ?", (row["run_key"],)
        ).fetchone()[0]
        return AttemptRecord(
            attempt_id=row["attempt_id"],
            run_key=row["run_key"],
            attempt_no=row["attempt_no"],
            status=RunStatus(row["status"]),
            identity=RunIdentity.model_validate_json(identity_json),
            git_commit=row["git_commit"],
            git_dirty=None if row["git_dirty"] is None else bool(row["git_dirty"]),
            environment_fingerprint=row["environment_fingerprint"],
            planned_at=row["planned_at"],
            start_time=row["start_time"],
            end_time=row["end_time"],
            runtime_s=row["runtime_s"],
            artifact_refs=json.loads(row["artifact_refs"]),
            failure_reason=row["failure_reason"],
            retry_of=row["retry_of"],
            rerun_reason=row["rerun_reason"],
        )

    def _fetch(self, attempt_id: str) -> sqlite3.Row:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise UnknownAttemptError(attempt_id)
        return row

    @staticmethod
    def _check_transition(current: RunStatus, target: RunStatus) -> None:
        if target not in ALLOWED_TRANSITIONS[current]:
            raise LedgerTransitionError(f"illegal transition {current.value} -> {target.value}")

    # ---------------------------------------------------------------- lifecycle
    def plan(
        self,
        identity: RunIdentity,
        *,
        git_commit: str | None = None,
        git_dirty: bool | None = None,
        environment_fingerprint: str | None = None,
        allow_rerun: bool = False,
        rerun_reason: str | None = None,
    ) -> AttemptRecord:
        """Register a new attempt (status PLANNED). Raises :class:`DuplicateRunError` on duplicates."""
        if allow_rerun and not (rerun_reason and rerun_reason.strip()):
            raise ValueError("a deliberate rerun requires a non-empty rerun_reason")
        run_key = identity.run_key()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO runs (run_key, identity_json, experiment_id, stage, model_id, "
                "feature_set, fold, seed, config_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_key,
                    identity.model_dump_json(),
                    identity.experiment_id,
                    identity.stage.value,
                    identity.model_id,
                    identity.feature_set,
                    identity.fold,
                    identity.seed,
                    identity.config_hash,
                    now,
                ),
            )
            rows = conn.execute(
                "SELECT attempt_id, attempt_no, status FROM attempts WHERE run_key = ? ORDER BY attempt_no",
                (run_key,),
            ).fetchall()
            statuses = [RunStatus(r["status"]) for r in rows]
            if any(s in ACTIVE for s in statuses):
                raise DuplicateRunError(f"run {run_key[:12]} already has an active attempt")
            if RunStatus.COMPLETED in statuses and not allow_rerun:
                raise DuplicateRunError(
                    f"run {run_key[:12]} is already COMPLETED; pass allow_rerun with a reason to rerun"
                )
            attempt_no = (rows[-1]["attempt_no"] + 1) if rows else 1
            retry_of = rows[-1]["attempt_id"] if rows else None
            attempt_id = f"{self._clock().astimezone(UTC):%Y%m%dT%H%M%S%fZ}-{uuid.uuid4().hex[:12]}"
            conn.execute(
                "INSERT INTO attempts (attempt_id, run_key, attempt_no, status, git_commit, git_dirty, "
                "environment_fingerprint, planned_at, retry_of, rerun_reason) "
                "VALUES (?, ?, ?, 'PLANNED', ?, ?, ?, ?, ?, ?)",
                (
                    attempt_id,
                    run_key,
                    attempt_no,
                    git_commit,
                    None if git_dirty is None else int(git_dirty),
                    environment_fingerprint,
                    now,
                    retry_of,
                    rerun_reason if allow_rerun else None,
                ),
            )
            self._event(attempt_id, None, RunStatus.PLANNED.value, {"attempt_no": attempt_no})
        return self.get(attempt_id)

    def start(self, attempt_id: str) -> AttemptRecord:
        return self._transition(attempt_id, RunStatus.RUNNING, start_time=self._now())

    def complete(self, attempt_id: str, artifact_refs: list[str]) -> AttemptRecord:
        refs = [validate_relative_path(r).as_posix() for r in artifact_refs]
        row = self._fetch(attempt_id)
        end = self._now()
        runtime = None
        if row["start_time"] is not None:
            runtime = (
                datetime.fromisoformat(end) - datetime.fromisoformat(row["start_time"])
            ).total_seconds()
        return self._transition(
            attempt_id, RunStatus.COMPLETED, end_time=end, runtime_s=runtime, artifact_refs=json.dumps(refs)
        )

    def fail(self, attempt_id: str, reason: str) -> AttemptRecord:
        return self._terminal_with_reason(attempt_id, RunStatus.FAILED, reason)

    def abort(self, attempt_id: str, reason: str) -> AttemptRecord:
        return self._terminal_with_reason(attempt_id, RunStatus.ABORTED, reason)

    def invalidate(self, attempt_id: str, reason: str) -> AttemptRecord:
        if not reason.strip():
            raise ValueError("invalidation requires a reason")
        return self._transition(attempt_id, RunStatus.INVALID, failure_reason=reason)

    def record_context(self, attempt_id: str, context: dict[str, Any]) -> None:
        """Append a campaign-context event (status unchanged) to an attempt (amendment v1.0.1).

        Events are append-only (SQLite triggers), so the context cannot be edited later.
        """
        with self._transaction():
            row = self._fetch(attempt_id)
            self._event(attempt_id, row["status"], row["status"], {"campaign_context": context})

    def record_recovery(self, attempt_id: str, record: dict[str, Any]) -> None:
        """Append an artifact-recovery event (status unchanged) to an attempt (amendment v1.0.2).

        The attempt's status (FAILED) and columns are never changed: a terminal attempt stays immutable and
        the event is append-only.
        """
        with self._transaction():
            row = self._fetch(attempt_id)
            self._event(attempt_id, row["status"], row["status"], {"recovery_record": record})

    def _terminal_with_reason(self, attempt_id: str, target: RunStatus, reason: str) -> AttemptRecord:
        if not reason.strip():
            raise ValueError(f"{target.value} requires a reason")
        row = self._fetch(attempt_id)
        runtime = None
        end = self._now()
        if row["start_time"] is not None:
            runtime = (
                datetime.fromisoformat(end) - datetime.fromisoformat(row["start_time"])
            ).total_seconds()
        return self._transition(attempt_id, target, end_time=end, runtime_s=runtime, failure_reason=reason)

    def _transition(self, attempt_id: str, target: RunStatus, **columns: Any) -> AttemptRecord:
        with self._transaction() as conn:
            row = self._fetch(attempt_id)
            current = RunStatus(row["status"])
            self._check_transition(current, target)
            assignments = ", ".join(f"{c} = ?" for c in ["status", *columns])
            conn.execute(
                f"UPDATE attempts SET {assignments} WHERE attempt_id = ?",  # noqa: S608 - fixed column names
                (target.value, *columns.values(), attempt_id),
            )
            detail = {k: v for k, v in columns.items() if k in {"failure_reason", "artifact_refs"}}
            self._event(attempt_id, current.value, target.value, detail)
        return self.get(attempt_id)

    # ---------------------------------------------------------------- queries
    def get(self, attempt_id: str) -> AttemptRecord:
        return self._row_to_record(self._fetch(attempt_id))

    def attempts(self, run_key: str | None = None) -> list[AttemptRecord]:
        if run_key is None:
            rows = self._conn.execute("SELECT * FROM attempts ORDER BY planned_at, rowid").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM attempts WHERE run_key = ? ORDER BY attempt_no", (run_key,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def find_completed(self, identity: RunIdentity) -> AttemptRecord | None:
        """Latest valid COMPLETED attempt of this run, or ``None``."""
        row = self._conn.execute(
            "SELECT * FROM attempts WHERE run_key = ? AND status = 'COMPLETED' "
            "ORDER BY attempt_no DESC LIMIT 1",
            (identity.run_key(),),
        ).fetchone()
        return None if row is None else self._row_to_record(row)

    def events(self, attempt_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT ts, from_status, to_status, detail FROM events WHERE attempt_id = ? ORDER BY event_id",
            (attempt_id,),
        ).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"]) if r["detail"] else {}} for r in rows]

    def status_counts(self) -> dict[str, int]:
        counts = {s.value: 0 for s in RunStatus}
        for row in self._conn.execute("SELECT status, COUNT(*) AS n FROM attempts GROUP BY status"):
            counts[row["status"]] = row["n"]
        return counts

    def export_jsonl(self, path: Path) -> int:
        """Write every attempt (with its identity and events) as deterministic JSON Lines."""
        lines = []
        for rec in self.attempts():
            payload = rec.model_dump(mode="json") | {"events": self.events(rec.attempt_id)}
            lines.append(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        atomic_write_text(Path(path), "".join(line + "\n" for line in lines), overwrite=True)
        return len(lines)
