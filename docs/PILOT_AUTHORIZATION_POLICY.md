# Pilot Authorisation Policy (Phase 6A: mechanism only; no authorisation exists)

Code: `src/elliptic_gnn/training/pilot_authorization.py`, `training/authorization.py` (`active_grant`). Expected file
location for Phase 6B: `configs/authorizations/pilot_authorization.json` (absent; `research authorization-status`).

## 1. Separation of policies

| Policy | Covers | Phase 6A state |
|---|---|---|
| Global request policy (`AUTHORIZED_REQUESTS`) | `synthetic_test`, `adapter_validation` | unchanged except the added adapter validation |
| Pilot authorisation | pilot training and pilot inference jobs of the approved plan only | mechanism implemented and tested with synthetic fixtures; **not created, not active** |
| Test lock | the single Phase 9 campaign | LOCKED, separate key and audit |

A pilot authorisation never authorises HPO, main experiments or the final test (`SCOPE` refusal; sentinels R2–R4).

## 2. What a pilot authorisation binds

`schema_id`, `approved_phase = FAZ_6B`, `scope = pilot`, the exact pilot-plan SHA-256, allowed folds, feature sets,
models and seeds, maximum training runs and inference evaluations, dataset-manifest SHA-256, graph artifact root, graph
index SHA-256, `issued_at`, `expires_at`, `revoked`, `approved_by_user = true`, a non-empty approval statement, and
`authorization_sha256` over all other fields (edits are detected as `TAMPERED`).

## 3. Decision rules (`PilotGuard.authorize_job`)

Refusal codes, checked in this order: `NO_PILOT_AUTHORIZATION`, `TAMPERED`, `REVOKED`, `EXPIRED`, `SCOPE` (job not a
pilot job), `PLAN_HASH`, `DATASET_HASH`, `GRAPH_HASH`, `FOLD`, `FEATURE_SET`, `MODEL`, `SEED`, `DUPLICATE` (job already
completed), `TRAINING_COUNT` / `INFERENCE_COUNT` (budget consumed, counted from the ledger). A successful check returns a
`PilotGrant` for one job; the training code accepts the job's development fold only inside `active_grant(grant)` and
only for exactly that fold, feature set, dataset manifest and graph root.

## 4. Expiry and revocation

An authorisation is valid only between `issued_at` and `expires_at`. Setting `revoked = true` (and re-sealing) or deleting
the file withdraws it immediately; any edit without re-sealing makes it invalid. A new authorisation is needed after
any change of the pilot plan, dataset manifest or graph artifacts.

## 5. Verification in Phase 6A

Synthetic fixtures (`training/readiness_sentinels.fixture_authorization`, marked "SYNTHETIC TEST FIXTURE") cover the
positive path and every refusal code; `active_grant` is tested with a synthetic "development" fixture fold. No real
authorisation file was written, and no real-data model was run.
