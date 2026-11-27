# Synthetic Campaign Validation (amendment v1.0.1 acceptance gate)

Tests: `tests/integration/test_campaign_synthetic.py`. Synthetic data only; no real Elliptic artifact is read and
no model runs on real data. Synthetic jobs do not count toward the 265-run budget.

## 1. Synthetic repository

**Data and artifacts.**
- A synthetic raw dataset: 49 steps of 4 transactions, 1 illicit, 1 licit and 2 unknown per step, with chain edges.
- It goes through the real Phase 2 pipeline (validation, dataset manifest, feature mapping, partitions) and the real
  Phase 3 pipeline (snapshots, fold scalers, proxies, proxy scalers, perturbations, SP permutations).

**Protocol and history.**
- The repository gets its own protocol freeze record (`research freeze-build`) and its own git history.
- Every production check therefore runs unmodified: freeze verification, provenance, the v2 authorisation, the
  ledger, the audited adapter and the per-job fold checks.

## 2. End-to-end campaign through the CLI (`test_synthetic_hpo_campaign_end_to_end`)

| Step | Command | Result |
|---|---|---|
| Readiness | `campaign-plan-validate` | PASSED (132 jobs resolve in the synthetic repository) |
| Authorisation | `campaign-authorize --max-candidates 2` + commit | 42 jobs: 7 models × 2 candidates × F1/F2/F3 |
| Dry run | `campaign-dry-run` | 42 × WOULD_EXECUTE |
| Execution | `campaign-execute` (one process per job, production runner) | **42/42 COMPLETED**; RF/XGB on CPU, the five neural models on CUDA |
| Records | – | Fold checks match the frozen folds; populations disjoint; round trip ≤ 1e-6; campaign context recorded |
| Status | `campaign-status` | authorised 42, attempted 42, completed 42, failed 0, aborted 0, never attempted 0 |
| Selection | `hpo-select` | 7/7 SELECTED from 2 candidates each; the manifest is never overwritten (a second call fails) |
| Reuse audit | `reuse-audit` | 7/7 ELIGIBLE |
| Audit | `campaign-audit` | PASSED |
| Closure | `campaign-close`, then `campaign-dry-run` | revoked; every job REVOKED |

Runtime: 10 min 44 s.

## 3. Negative end-to-end paths (`test_negative_campaign_paths`)

A spy training body records any call. No refused request reached it.

| Path | Result |
|---|---|
| Missing authorisation | NO_CAMPAIGN_AUTHORIZATION |
| v2 record without a mandatory binding | schema error |
| Legacy v1 record | LEGACY_SCHEMA |
| Wrong freeze record hash | PROTOCOL_HASH |
| Wrong matrix hash | MATRIX_HASH |
| Wrong source fingerprint | SOURCE_FINGERPRINT |
| Wrong environment fingerprint | ENVIRONMENT |
| Wrong configuration hash | CONFIG_HASH |
| Unauthorised fold | FOLD |
| Unauthorised feature set | FEATURE_SET |
| Unauthorised seed | SEED |
| Unauthorised device | DEVICE |
| Unknown job | JOB |
| Expired authorisation | EXPIRED |
| Edited without re-sealing | TAMPERED |
| Dirty source file | SOURCE_FINGERPRINT |
| Uncommitted configuration change | provenance error |
| Completed job run again | DUPLICATE |
| Failed training | FAILED, TRAINING_FAILURE |
| Failed job run again | NOT_RETRIED |
| Interrupted campaign | resume skips completed and failed jobs |
| Child exits 0 without a ledger record | systemic stop |
| Job-count overflow | TRAINING_COUNT |
| Corrupted checkpoint | INTEGRITY_FAILED |
| Incomplete candidate folds | SELECTION_FAILED, never averaged over successful folds |
| Reuse of an invalid checkpoint | INELIGIBLE |
| Final-test scope requested | SCOPE |

`test_in_process_jobs_all_families` runs one job per model family through the production child function in-process,
so the job body counts toward coverage.
