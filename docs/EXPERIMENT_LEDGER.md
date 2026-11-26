# Experiment Ledger

Status: **APPLIED IN PHASE 1** (D-32). Code: `src/elliptic_gnn/infrastructure/ledger.py`.

## 1. Choice: SQLite (local file, standard library)

| Option | Atomicity | Concurrency | Immutability enforcement | Server | Verdict |
|---|---|---|---|---|---|
| JSONL only | append is not transactional; a partial last line is possible | needs a manual file lock | by convention only | none | rejected as the primary store |
| **SQLite** | transactions (`BEGIN IMMEDIATE`, `synchronous=FULL`) | built-in locking | SQL triggers | none | **chosen** |
| MLflow | yes | yes | no | a tracking server or a file store with a UI | rejected (extra dependency; the Phase 1 rule is no server) |

- The database `artifacts/manifests/ledger.sqlite` is git-ignored.
- The committed, diffable record is `artifacts/manifests/ledger.jsonl`, written by `Ledger.export_jsonl()`:
  deterministic ordering and bytes, written atomically.

## 2. Identity

- **Run identity** (`RunIdentity`): experiment ID, stage, model, feature set, fold, seed, configuration hash, dataset
  hash, split-manifest hash, graph variant. `run_key` is the SHA-256 of its canonical JSON.
- **Attempt identity**: every execution of a run is an attempt, with its own `attempt_id` (UTC timestamp plus a
  random suffix) and a running `attempt_no`.

Each attempt also stores the git commit and dirty flag, the environment fingerprint, the planned, start and end
times, the runtime, relative artifact references, the failure reason, `retry_of` and `rerun_reason`.

## 3. Status machine

```
PLANNED ──> RUNNING ──> COMPLETED ──> INVALID
   │           ├──────> FAILED
   │           └──────> ABORTED
   ├──> ABORTED
   └──> INVALID
```

- FAILED, ABORTED and INVALID are terminal.
- COMPLETED can only be **invalidated**: for example, when a bug is found later. A reason is required and the
  artifacts are not touched.
- FAILED, ABORTED and INVALID need a non-empty reason.
- Every transition is appended to the `events` table.

## 4. Guarantees (enforced in Python and in SQL)

| Guarantee | Mechanism | Test |
|---|---|---|
| No silent overwrite of a completed attempt | `attempts_completed_frozen` trigger; Python transition check | `test_sql_triggers_block_tampering` |
| Rows are never deleted | `*_no_delete` triggers | same |
| Events are append-only | `events_no_update` / `events_no_delete` triggers | same |
| Identity is immutable | `attempts_identity_frozen` and `runs_no_update` triggers | same |
| Illegal transitions are rejected | `attempts_transition` trigger; `LedgerTransitionError` | `test_illegal_transitions` |
| Duplicate execution is detected | `plan()` refuses if an active (PLANNED/RUNNING) or valid COMPLETED attempt exists; a deliberate rerun needs `allow_rerun=True` plus a written reason | `test_duplicate_detection` |
| Failed runs are kept | FAILED rows stay; a retry is a new attempt with `retry_of` | `test_failed_runs_are_kept_and_retried` |
| Atomicity | one transaction per operation; rollback on error | `test_transaction_rolls_back_on_error` |
| Artifact references are relative and safe | `validate_relative_path` | `test_artifact_refs_must_be_relative` |
| Schema versioning | `PRAGMA user_version` | `test_schema_version_mismatch` |

All tests use synthetic run records in temporary directories. No training was run.

## 5. CLI

`elliptic-gnn ledger status [--db PATH] [--json]` prints the attempt count per status. It reports "not initialised"
when no database exists, and it never creates one.
