# Test Access Policy (locked test period, steps 35–49)

Status: **INFRASTRUCTURE APPLIED IN PHASE 1** (D-33). Code: `src/elliptic_gnn/infrastructure/test_access.py`.
There is no real test data in Phase 1. Data-level isolation is verified in Phases 2–3.

## 1. What the guard is, and is not

The guard is an **application-level research-discipline control**. The project's own code paths cannot read the
test period without passing it, and every attempt is audited.

It is **not a security boundary**. Anyone with file-system access can read the CSVs directly or edit the code. No
claim of tamper-proof protection is made.

## 2. Default state and the unlock conditions

The default state is **LOCKED**. `TestAccessGuard.request_access()` issues a `TestAccessGrant` only if all of the
following hold, in this order:

| # | Condition | Denial code |
|---|---|---|
| 1 | Requested phase = `phase9_final_test` | `WRONG_PHASE` |
| 2 | At least one configuration hash requested | `NO_CONFIGURATIONS` |
| 3 | The authorisation file exists | `MISSING_AUTHORIZATION` |
| 4 | It validates against `test-authorization/v1` | `MALFORMED_AUTHORIZATION` |
| 5 | The key file is **outside the repository**, hex-encoded, ≥ 32 bytes | `KEY_INSIDE_REPOSITORY`, `KEY_UNAVAILABLE` |
| 6 | The HMAC-SHA256 signature over the canonical authorisation content verifies (constant-time comparison) | `INVALID_SIGNATURE` |
| 7 | The explicit authorisation statement is present, unaltered | `STATEMENT_MISSING` |
| 8 | Inside the validity window `authorized_at ≤ now < expires_at` | `AUTHORIZATION_EXPIRED` |
| 9 | The frozen experiment manifest is readable | `MANIFEST_UNREADABLE` |
| 10 | Its SHA-256 equals the authorised manifest hash | `MANIFEST_MISMATCH` |
| 11 | The manifest's frozen configuration hashes equal the authorised set | `CONFIG_SET_MISMATCH` |
| 12 | Every requested configuration hash is in the frozen set | `CONFIG_HASH_NOT_FROZEN` |
| 13 | The campaign was not executed before | `CAMPAIGN_ALREADY_EXECUTED` |
| 14 | The campaign limit (1) is not exhausted | `CAMPAIGN_LIMIT_REACHED` |
| – | The campaign registry is readable and well-formed | `REGISTRY_CORRUPT` |

An environment variable or a CLI flag alone can never unlock the test period: a valid signature over the exact
manifest hash and configuration hashes is required (tested).

Future data loaders must call `assert_test_access(grant, config_hash)` before reading any test-period row. It raises
`UNAUTHORIZED_EVALUATION` without a grant issued by the guard in the same process, and `CONFIG_HASH_NOT_GRANTED` for a
configuration the grant does not cover.

## 3. Files

| File | Location | Committed? |
|---|---|---|
| HMAC key | outside the repository (e.g. `%USERPROFILE%\.elliptic_gnn\test_access.key`), created in Phase 9 with `generate_key_file` (refuses to overwrite) | **never** |
| Signed authorisation | `artifacts/test_access/authorization.json` | no (git-ignored) |
| Campaign registry | `artifacts/manifests/test_campaigns.json` | yes (makes reuse visible) |
| Audit log | `artifacts/manifests/test_access_audit.jsonl`, one line per request with the timestamp, outcome, reason code, campaign ID, manifest hash and number of requested configurations | yes |

The audit log and the logger never record the key or the signature (tested). The structured logger also redacts
fields whose names look like secrets.

## 4. Phase 9 procedure (planned; not executed)

1. Freeze the experiment manifest, including the frozen configuration hashes.
2. The user creates the key outside the repository.
3. The user writes and signs the authorisation (`sign_authorization`) with the explicit statement.
4. The campaign runs once.
5. Test-split predictions carry the `campaign_id` (`prediction/v1` schema).

A second campaign is refused. Any rerun needs a new decision and an ERRATA entry.

## 7. Development access path (Phase 3, D-50)

`elliptic_gnn.data.access.load_development_data` is the **only** entry point for development consumers (graph
construction, preprocessing, proxies, perturbations, materialisation). It:
- refuses `max_step >= 35`;
- verifies the dataset manifest and the raw-file hashes, failing closed on any mismatch;
- discards locked-period feature rows chunk by chunk at parse time;
- filters labels and edges to development IDs;
- audits every call as `development_access`, with the outcome `granted`, `refused_locked_step` or `refused_integrity`.

The graph package cannot import the raw reader (static test).

Sentinel S1 reads the locked test **ID list** to prove that no development artifact contains a test transaction. That
read is a membership check and runs under audited `integrity_only_access`. No final-test graph, tensor, scaler
transform, proxy or perturbation exists.

## 6. Integrity-only access path (Phase 2, D-45)

Dataset acquisition and integrity validation necessarily read the raw files, and those files physically contain steps
35–49. This access is kept **separate from evaluation access** and is never hidden:

- `elliptic_gnn.data.access.integrity_only_access(audit_log, purpose, operations)` writes `integrity_only_access` events
  (started / completed / aborted) to `artifacts/manifests/test_access_audit.jsonl`, with
  `grants_training_or_evaluation: false` and `test_lock_state: LOCKED`.
- The only allowed operations are file hashing, schema validation, referential integrity, duplicate checks, partition
  membership, structural validation and dataset-wide totals. Any other operation (e.g. a feature export) is refused
  with `INTEGRITY_SCOPE_EXCEEDED`.
- The path issues **no grant**. `assert_test_access` still refuses without a Phase 9 grant, and the guard was not
  relaxed.
- Integrity results are aggregate-only: pass/fail flags, dataset-wide published totals, test-partition transaction
  count and ID-list hash. They contain no test feature values, no test labels and no per-step test distributions.
- All development analyses go through `development_view()`, which refuses any view that reaches step 35
  (`UNAUTHORIZED_EVALUATION`). EDA refuses forged views that contain locked-period rows.

**Phase 2 audit record.** 9 entries: 4 integrity-only runs (validation twice, feature-mapping structural checks,
partition membership), each started and completed, plus 1 retrospective record. The retrospective record covers an
exploratory signature check: it parsed the raw files in full before the audited module existed, but computed
statistics only after `development_view()` (ERRATA E-06). The test lock remains **LOCKED**, with 0 campaigns used.

The raw files physically contain the test data. The application-level lock is not an absolute security boundary (§1).

## 5. Tested scenarios (synthetic manifests)

- missing authorisation;
- invalid authorisation (malformed; signed with another key; edited after signing);
- wrong phase;
- modified experiment manifest;
- modified configuration hash (not frozen);
- duplicate campaign execution;
- campaign limit;
- expired authorisation;
- altered statement;
- key inside the repository, short or garbage;
- unauthorised evaluation (no grant or a forged grant);
- corrupt registry;
- a valid synthetic authorisation (grant issued; state becomes `LOCKED_CAMPAIGN_LIMIT_REACHED`).

CLI: `elliptic-gnn test-lock status [--json]`.

## 8. Training authorisation guard (Phase 4)

`src/elliptic_gnn/training/authorization.py`. `AUTHORIZED_REQUESTS = {"synthetic_test"}`.

| Request | Phase 4 |
|---|---|
| synthetic tests | allowed |
| real-data fit | **denied** |
| real-data inference | **denied** |
| HPO | **denied** |
| pilot | **denied** |
| main experiments | **denied** |
| final-test evaluation | **denied** (also blocked by the HMAC test lock) |

- **Enforcement:** every baseline `fit` and `predict` calls `assert_fold_allowed(fold)`. Non-synthetic folds raise
  `TrainingNotAuthorizedError`. A fold declared synthetic must not reference the dataset manifest or graph artifacts
  (MODEL_INTERFACE §2).
- **Changing the policy:** the policy is a module constant. Later phases change it only through a recorded
  decision.
- **Limits:** as with the test lock (§1), this is an application-level control. Code that bypasses the research
  entry points, for example by calling scikit-learn on arrays loaded by hand, is not prevented.
