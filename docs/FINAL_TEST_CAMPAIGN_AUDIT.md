# Final Test Campaign Audit (FAZ9-FINAL)

## 1. Authorisation and lock

| Item | Value |
|---|---|
| Test campaign identity | `FAZ9-FINAL` (immutable) |
| Signed test-access authorisation | HMAC-signed, git-ignored; file SHA-256 `a0d5767f…` (bound by the final-test authorisation); valid 2026-11-29 18:02:37Z – 2026-12-01 18:02:37Z; key outside the repository, never printed or committed |
| Final-test authorisation | `FAZ9-FINAL-A1`, `final-test-campaign-authorization/v1`, issued `d92c6d2f…` 2026-11-29 18:03:30Z, expiry 2026-12-01 18:03:30Z; 3 graph + 670 inference operations; 0 training |
| Lock transition | LOCKED 0/1 → OPEN (2026-11-29 18:05:01Z, first operation) → CLOSED (2026-12-01 18:08:20Z) = `LOCKED_CAMPAIGN_LIMIT_REACHED` 1/1 |
| Closure | authorisation revoked 2026-12-01 18:08:19Z (after its expiry; the last operation had completed 2026-11-29 23:20Z; nothing ran in between); no active authority remains |
| Second campaign | refused (`LOCK_CLOSED`, non-executing check); closed `FAZ9-FINAL-A1` refused for any request (`REVOKED`); the test loader was not reopened |

## 2. Operations

| Type | Authorised | Attempted | Completed | Failed | Aborted | Never attempted |
|---|---|---|---|---|---|---|
| Graph construction | 3 | 3 | 3 | 0 | 0 | 0 |
| Clean / reference inference | 130 | 130 | 130 | 0 | 0 | 0 |
| Robustness inference | 540 | 540 | 540 | 0 | 0 | 0 |

No retries, no interruptions, no continuation, no device fallback; ineligible or non-estimable conditions: none (18/18
perturbation conditions ACHIEVED, 60/60 nominal RDA estimable, no undefined step metric).

## 3. Integrity

`artifacts/metrics/phase9b/final_artifact_verification.json`: test graph, E2 and perturbation manifests verified
(`9d22c59b…`, `0dd4cee2…`, `ec90eac6…`); every one of the 670 metrics recomputed from the stored canonical predictions
with the frozen thresholds (difference 0); 670/670 node and snapshot alignment checks; 670/670 thresholds frozen and
bound to their checkpoints; 670/670 checkpoint hashes verified against the final checkpoint manifest; 405/405 gate
records valid; 95/95 SP records with 15 verified permutations; `fitted_on_test: false`; no training mode, no training
fit. Final manifests: metric `73467523…`, prediction `3f5b2b63…` (write-once); FAZ 10 handoff `c1ed4a90…`.

## 4. Ledger and classification

1,490 attempts (1,489 COMPLETED, 1 historical FAILED HPO J125); 673 test-stage attempts; 0 open. Classification:
PILOT 12, AUTHORIZED_HPO 132, AUTHORIZED_MAIN 98, AUTHORIZED_OPERATIONS 575, **AUTHORIZED_TEST 673**, UNAUTHORIZED 0,
UNKNOWN 0. Training attempts unchanged at 265; final checkpoint slots 130.

## 5. Audits after closure

`final-audit`, `pilot-audit`, `campaign-audit FAZ7A-HPO`, `main-audit FAZ7B-MAIN`, `phase8-audit` (×3),
`freeze-verify` (v1.0.5 `279debc7…`), `compatibility-chain` (4 links): all PASSED. Historical artifacts: unchanged
(inventory comparison).
