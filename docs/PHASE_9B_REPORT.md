# Phase 9B Report: Single Authorised Locked Final Test Campaign

Status: **COMPLETE** (campaign 2026-11-29 18:04–23:20 UTC; closure 2026-12-01 18:08 UTC; protocol v1.0.5, freeze
`279debc7…`). One campaign (`FAZ9-FINAL`), 673/673 operations completed; the lock is permanently closed (1/1).
Results are descriptive; confirmatory statistics are FAZ 10 (not started).

## 1. Sequence

| Step | Result |
|---|---|
| Final preflight | HEAD `73da521`, clean tree; freeze, 4-link chain, scientific equivalence, dataset, environment, historical freezes and authorisations; pilot, HPO, main (E-16 resolved), FAZ 8 audits; 132 HPO, J125 preserved, 105 + 25 + 130 slots, 130 thresholds, 549 development inferences, 670 + 3 specifications, 265 training attempts; no open attempt, no active authorisation; lock LOCKED 0/1. Regression **710 collected, 710 passed** (incl. documentation validation, GPU tests, sentinels F1–F32); inventory recorded |
| E-18 exception | exactly the four recorded files; discrepancy unchanged and whitespace-only; all other gates clean |
| Resources | RAM 15.9 GB (4.2 GB available), VRAM 3.2 / 4 GB free, disk 649 GB free, CUDA and 8 CPU cores; 48 h ≥ conservative 13.9 h |
| Key, signing, authorisation | key outside the repository; signed test-access authorisation (git-ignored); `FAZ9-FINAL-A1` (673 operations, 0 training); dry run 673 × WOULD_EXECUTE_AFTER_LOCK_OPEN |
| Execution | lock opened atomically; 3 graph operations, 130 clean, 540 robustness: all COMPLETED; 0 failures, 0 retries |
| Aggregation and verification | write-once final manifests; all metrics recomputed (difference 0); FINAL_TEST_CAMPAIGN_AUDIT.md |
| Closure | authorisation revoked, lock CLOSED, no active authority; second campaign refused (non-executing); historical audits PASSED |
| Handoff | FAZ 10 analysis-input manifest (FAZ10_ANALYSIS_INPUT_READINESS.md) |

## 2. Main descriptive findings (TX unless stated)

- **Ranking:** RF 0.508 > Dir-SAGE-G 0.464 > RA-DirSAGE 0.407 > MLP 0.406 > Dir-SAGE 0.381 > XGBoost 0.342 > GraphSAGE
  0.287; the validation ranking did not transfer.
- **LOCAL / FULL:** RF and XGBoost 0.73–0.78; neural models lower, and lower on FULL than on LOCAL in every seed.
- **Topology:** Dir-SAGE real − rewired +0.124 (5/5); GraphSAGE −0.046 (1/5 favour the real graph).
- **Ablations:** Dir-SAGE − GraphSAGE +0.094 (5/5); Dir-SAGE-G − uniform +0.157 (5/5); RA − Dir-SAGE-G −0.056 (2/5);
  RA − RI +0.019 (3/5); RA − SP −0.069 (1/5).
- **Robustness:** 18/18 conditions ACHIEVED; RA-DirSAGE does not meet the joint criterion against Dir-SAGE-G or SP
  (PF7 not met descriptively); P2 degrades more than P1.
- **Temporal:** all models collapse after step 43 (degradation 0.33–0.59 on TX; positive for every seed).
- **Thresholds:** low-FPR thresholds keep test FPR near 0.01 on TX with low recall; 0.5 gives high FPR for neural models.

Negative results are preserved; nothing in the methodology was changed in response.

## 3. Accounting

Training attempts 265 (additional 0); final checkpoint slots 130/130; inference 670/670 completed (attempted 670,
failed 0, aborted 0, never attempted 0); graph operations 3/3; unauthorised 0; unapproved retries 0; historical
artifacts modified 0.

## 4. Documents

FINAL_TEST_RESULTS, FINAL_TEST_TOPOLOGY_RESULTS, FINAL_TEST_ABLATION_RESULTS, FINAL_TEST_ROBUSTNESS_RESULTS,
FINAL_TEST_TEMPORAL_RESULTS, FINAL_TEST_FEATURE_SENSITIVITY, FINAL_TEST_THRESHOLD_RESULTS, FINAL_TEST_GATE_DIAGNOSTICS,
FINAL_TEST_COMPUTATIONAL_PROFILING, FINAL_TEST_CAMPAIGN_AUDIT, FAZ10_ANALYSIS_INPUT_READINESS.
