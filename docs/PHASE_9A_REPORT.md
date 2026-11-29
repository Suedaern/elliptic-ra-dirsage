# Phase 9A Report: Final Test Infrastructure, Historical Audit Correction, Protocol v1.0.5

Status: **PASSED** (2026-11-29). Implementation and validation only. **No real locked-test feature, label or graph
tensor was accessed; no real test graph or perturbation was generated; no real test inference ran; no active real
authorisation exists; the real final test lock is LOCKED 0/1.** FAZ 9B was not started.

## 1. Sequence

| Step | Result |
|---|---|
| Initial verification (v1.0.4, HEAD `c8c81b7`) | all checks passed except the known E-16 strict main audit; manifests self-verified; 132 HPO, 105 + 25 slots, 549 inferences, 817 ledger attempts, J125 records preserved; baseline regression 679/679 |
| E-16 resolution | historical-audit semantics (HISTORICAL_AUDIT_CORRECTION_E16.md); FAZ7B-MAIN (v1.0.3) and FAZ 8 (v1.0.4) historical audits PASSED |
| E2 / FAZ 8 consistency audit | from stored predictions only: 549/549 APs recomputed (difference 0), 60/60 nominal RDA (difference 0), paired RDA (difference 0), E2 0.9941 with 34 BELOW_TARGET permitted by the frozen policy, 18 conditions achieved, 549/549 thresholds bound; no discrepancy (`artifacts/metrics/phase9a/faz8_consistency_audit.json`) |
| Amendment v1.0.5 | T1–T7, T10 implemented; T8–T9 planned for FAZ 10 (AMENDMENT_IMPLEMENTATION_v1.0.5.md) |
| Synthetic end-to-end final campaign | PASSED (SYNTHETIC_FINAL_TEST_CAMPAIGN.md); two defects found and fixed before the freeze |
| Negative integration tests | PASSED |
| Executable dry run | 670/670 specifications; 130/130 eligible checkpoints; 130/130 thresholds; 3 graph operations |
| Scientific equivalence | no scientific change (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.5.md) |
| Freeze v1.0.5 | `279debc7…`; chain 1.0.1 → 1.0.5 verified (PROTOCOL_FREEZE_v1.0.5.md) |
| Post-commit verification | every check PASSED, including `main-audit FAZ7B-MAIN` |
| Frozen-state regression | 707 passed; `test_validate_docs` (3) passed after this report was written; historical artifacts unchanged |
| Quality gates | ruff check, mypy strict, pip check clean; `ruff format --check`: 4 bound files cosmetically unformatted (ERRATA E-18) |

## 2. Coverage of new modules (frozen-state run)

`historical_audit.py` 100 %, `infrastructure/test_access.py` 100 %, `training/final_test_authorization.py` 100 %,
`finaltest/data.py` 96 %, `finaltest/plan.py` 94 %, `finaltest/campaign.py` 90 %; total 95 %.

## 3. Accounting

Training attempts 265/265 (additional training 0); final checkpoint slots 130/130 eligible; threshold dependencies
130/130; final inference specifications 670/670; ledger 817 attempts, unchanged; no test-stage attempt.

## 4. Outstanding for FAZ 9B (requires separate explicit approval)

Key generation outside the repository; `final-sign` and `final-authorize` (recommended validity 48 h; campaign identity
fixed once); `final-execute`; aggregation, audit, closure (FINAL_TEST_EXECUTION_GUIDE.md). Then FAZ 10 analysis
orchestration (FINAL_TEST_EXECUTABLE_READINESS.md §6).
