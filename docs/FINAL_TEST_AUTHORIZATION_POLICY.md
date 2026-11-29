# Final Test Authorisation Policy (amendment v1.0.5)

FAZ 9B needs **two** independent records, both created only after explicit user approval of FAZ 9B. Neither exists for
the real repository after FAZ 9A.

## 1. Signed test-access authorisation (opens the lock)

`test-authorization/v1` (`infrastructure/test_access.py`), git-ignored at `artifacts/test_access/authorization.json`,
created by `research final-sign --campaign <C> --key <outside-key> --authorized-by <name>`. It binds the campaign
identity, the SHA-256 of `artifacts/manifests/finaltest/final_test_plan.json`, the set of frozen configuration hashes,
the explicit statement and a validity window, and is HMAC-SHA256-signed with a key stored outside the repository.

## 2. Final-test campaign authorisation (authorises operations)

`final-test-campaign-authorization/v1` (`training/final_test_authorization.py`), written once to
`configs/authorizations/<authorization_id>.json` by `research final-authorize`.

| Field group | Content |
|---|---|
| Identity | `authorization_id`, immutable `test_campaign_id`, `approved_phase: FAZ_9`, `scope: final_test`, optional `continuation_of` |
| Bindings | freeze record (v1.0.5), compatibility-chain head, research plan and experiment matrix, final test plan, final checkpoint manifest, FAZ 7B and FAZ 8 threshold manifests, protocol policies, source and environment fingerprints, dataset manifest, SHA-256 of the signed test-access authorisation |
| Operations | exactly the authorised operations: 3 graph constructions (`TEST-GRAPH:clean`, `TEST-GRAPH:e2`, `TEST-GRAPH:perturbations`) and up to 670 inferences (130 `TEST-CLEAN`, 540 `TEST-ROB`), each with model, feature set, fold F3, seed, device, configuration hash, slot and checkpoint hash, graph condition, perturbation, destination and dependencies |
| Limits | `max_graph_builds`, `max_inference_evals` (equal to the listed operations), `max_training_runs: 0` (training is not representable) |
| Validity | `issued_at`, `expires_at`; `revoked`, `closed_at`; `approved_by_user: true`, approval statement and reference |

The guard (`FinalTestGuard`) refuses before any data or model code runs: tampered, revoked, closed or expired records;
any binding difference (including a replaced signed file); a closed lock or a lock held by another campaign; an
operation outside the allowlist; a binding or perturbation difference; a checkpoint that no longer verifies; unmet
dependencies; duplicates; attempted operations (no retry); exhausted limits; any scope other than `final_test`; a
continuation that is not a subset of its predecessor. Each operation process additionally needs a live process grant
from the open lock (mode `continue`). Historical authorisations of other schemas never open test access
(`CAMPAIGN_TYPE`).

## 3. Inactive specification (FAZ 9A)

The validated plan (`final-plan-validate`: 130 + 540 inference specifications, 3 graph operations, 130/130 eligible
checkpoints, 130/130 thresholds) and the schema are frozen with v1.0.5. No real signed authorisation, no real
final-test authorisation and no key were created; the real lock is LOCKED 0/1.

## 4. Recommended FAZ 9B parameters

One authorisation covering all 673 operations; validity 48 h (conservative runtime 12.6 h plus graph construction,
verification and margin; FINAL_TEST_EXECUTABLE_READINESS.md §5); signed test-access authorisation with the same window;
the test campaign identity fixed once (e.g. `FAZ9-FINAL`).
