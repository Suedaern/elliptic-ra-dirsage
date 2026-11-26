from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from elliptic_gnn.config.hashing import sha256_hex
from elliptic_gnn.errors import (
    DuplicateRunError,
    LedgerTransitionError,
    PathSecurityError,
    UnknownAttemptError,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity, RunStatus
from tests.conftest import FakeClock

CFG = sha256_hex("config-a")


def ident(**over: object) -> RunIdentity:
    base: dict[str, object] = {
        "experiment_id": "HPO-G",
        "stage": "hpo",
        "model_id": "ra_dirsage",
        "feature_set": "LOCAL",
        "fold": "F1",
        "seed": 42,
        "config_hash": CFG,
    }
    return RunIdentity.model_validate(base | over)


@pytest.fixture
def ledger(tmp_path: Path, clock: FakeClock) -> Ledger:
    led = Ledger(tmp_path / "ledger.sqlite", clock=clock)
    yield led
    led.close()


def test_full_lifecycle(ledger: Ledger, clock: FakeClock) -> None:
    rec = ledger.plan(ident(), git_commit="abc", git_dirty=False, environment_fingerprint="fp")
    assert rec.status is RunStatus.PLANNED and rec.attempt_no == 1 and rec.retry_of is None
    assert rec.git_dirty is False
    ledger.start(rec.attempt_id)
    clock.advance(12.5)
    done = ledger.complete(rec.attempt_id, ["checkpoints/hpo/HPO-G/r1/model.pt"])
    assert done.status is RunStatus.COMPLETED
    assert done.runtime_s == pytest.approx(12.5)
    assert done.artifact_refs == ["checkpoints/hpo/HPO-G/r1/model.pt"]
    events = [e["to_status"] for e in ledger.events(rec.attempt_id)]
    assert events == ["PLANNED", "RUNNING", "COMPLETED"]
    assert ledger.find_completed(ident()) == done
    assert ledger.status_counts()["COMPLETED"] == 1


def test_run_identity_key_is_stable_and_sensitive() -> None:
    assert ident().run_key() == ident().run_key()
    assert ident().run_key() != ident(seed=43).run_key()
    assert ident().run_key() != ident(graph_variant="p2_r050").run_key()


def test_duplicate_detection(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    with pytest.raises(DuplicateRunError, match="active"):
        ledger.plan(ident())
    ledger.start(rec.attempt_id)
    with pytest.raises(DuplicateRunError, match="active"):
        ledger.plan(ident())
    ledger.complete(rec.attempt_id, [])
    with pytest.raises(DuplicateRunError, match="already COMPLETED"):
        ledger.plan(ident())
    with pytest.raises(ValueError, match="rerun_reason"):
        ledger.plan(ident(), allow_rerun=True)
    rerun = ledger.plan(ident(), allow_rerun=True, rerun_reason="determinism check")
    assert rerun.attempt_no == 2 and rerun.retry_of == rec.attempt_id
    assert rerun.rerun_reason == "determinism check"


def test_failed_runs_are_kept_and_retried(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    ledger.start(rec.attempt_id)
    with pytest.raises(ValueError, match="requires a reason"):
        ledger.fail(rec.attempt_id, "  ")
    failed = ledger.fail(rec.attempt_id, "CUDA out of memory")
    assert failed.status is RunStatus.FAILED and failed.failure_reason == "CUDA out of memory"
    retry = ledger.plan(ident())
    assert retry.retry_of == rec.attempt_id and retry.attempt_no == 2
    assert [a.status for a in ledger.attempts(ident().run_key())] == [RunStatus.FAILED, RunStatus.PLANNED]
    assert ledger.find_completed(ident()) is None


def test_illegal_transitions(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    with pytest.raises(LedgerTransitionError):
        ledger.complete(rec.attempt_id, [])
    with pytest.raises(LedgerTransitionError):
        ledger.fail(rec.attempt_id, "never started")
    ledger.abort(rec.attempt_id, "operator cancelled")
    with pytest.raises(LedgerTransitionError):
        ledger.start(rec.attempt_id)
    with pytest.raises(LedgerTransitionError):
        ledger.invalidate(rec.attempt_id, "x")
    with pytest.raises(UnknownAttemptError):
        ledger.get("missing")


def test_invalidation_of_completed(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    ledger.start(rec.attempt_id)
    ledger.complete(rec.attempt_id, [])
    with pytest.raises(ValueError, match="reason"):
        ledger.invalidate(rec.attempt_id, " ")
    inv = ledger.invalidate(rec.attempt_id, "bug in feature scaler found later")
    assert inv.status is RunStatus.INVALID
    assert ledger.find_completed(ident()) is None
    # an invalidated run can be planned again without allow_rerun
    assert ledger.plan(ident()).attempt_no == 2


def test_planned_can_be_invalidated(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    assert ledger.invalidate(rec.attempt_id, "configuration error").status is RunStatus.INVALID


def test_artifact_refs_must_be_relative(ledger: Ledger) -> None:
    rec = ledger.plan(ident())
    ledger.start(rec.attempt_id)
    with pytest.raises(PathSecurityError):
        ledger.complete(rec.attempt_id, ["/abs/model.pt"])
    with pytest.raises(PathSecurityError):
        ledger.complete(rec.attempt_id, ["../escape.pt"])
    assert ledger.get(rec.attempt_id).status is RunStatus.RUNNING


def test_sql_triggers_block_tampering(ledger: Ledger, tmp_path: Path) -> None:
    rec = ledger.plan(ident())
    ledger.start(rec.attempt_id)
    ledger.complete(rec.attempt_id, ["a.pt"])
    raw = sqlite3.connect(tmp_path / "ledger.sqlite")
    statements = [
        ("UPDATE attempts SET artifact_refs = '[\"b.pt\"]' WHERE attempt_id = ?", (rec.attempt_id,)),
        ("UPDATE attempts SET status = 'RUNNING' WHERE attempt_id = ?", (rec.attempt_id,)),
        ("DELETE FROM attempts WHERE attempt_id = ?", (rec.attempt_id,)),
        ("DELETE FROM runs", ()),
        ("UPDATE runs SET seed = 1", ()),
        ("UPDATE events SET to_status = 'X'", ()),
        ("DELETE FROM events", ()),
        ("UPDATE attempts SET attempt_no = 9 WHERE attempt_id = ?", (rec.attempt_id,)),
    ]
    for sql, params in statements:
        with pytest.raises(sqlite3.DatabaseError):
            raw.execute(sql, params)
    raw.close()
    assert ledger.get(rec.attempt_id).artifact_refs == ["a.pt"]


def test_terminal_rows_immutable_via_sql(ledger: Ledger, tmp_path: Path) -> None:
    rec = ledger.plan(ident())
    ledger.abort(rec.attempt_id, "stop")
    raw = sqlite3.connect(tmp_path / "ledger.sqlite")
    with pytest.raises(sqlite3.DatabaseError):
        raw.execute("UPDATE attempts SET failure_reason = 'edited' WHERE attempt_id = ?", (rec.attempt_id,))
    raw.close()


def test_transaction_rolls_back_on_error(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("crash during event write")

    monkeypatch.setattr(ledger, "_event", boom)
    with pytest.raises(RuntimeError):
        ledger.plan(ident())
    monkeypatch.undo()
    assert ledger.attempts() == []
    assert ledger.plan(ident()).attempt_no == 1


def test_persistence_and_export(tmp_path: Path, clock: FakeClock) -> None:
    db = tmp_path / "l.sqlite"
    with Ledger(db, clock=clock) as led:
        a = led.plan(ident())
        led.start(a.attempt_id)
        led.fail(a.attempt_id, "boom")
        b = led.plan(ident(seed=7))
    with Ledger(db, clock=clock) as led:
        assert {r.attempt_id for r in led.attempts()} == {a.attempt_id, b.attempt_id}
        out = tmp_path / "ledger.jsonl"
        assert led.export_jsonl(out) == 2
        first = out.read_bytes()
        assert led.export_jsonl(out) == 2
        assert out.read_bytes() == first
        rows = [json.loads(line) for line in first.decode().splitlines()]
        assert rows[0]["status"] == "FAILED" and rows[0]["events"][-1]["detail"]["failure_reason"] == "boom"


def test_schema_version_mismatch(tmp_path: Path) -> None:
    db = tmp_path / "l.sqlite"
    Ledger(db).close()
    raw = sqlite3.connect(db)
    raw.execute("PRAGMA user_version = 99")
    raw.commit()
    raw.close()
    with pytest.raises(RuntimeError, match="schema version"):
        Ledger(db)
