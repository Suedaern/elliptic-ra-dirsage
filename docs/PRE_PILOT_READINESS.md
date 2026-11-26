# Pre-Pilot Readiness (Phase 6A)

Status: **technical readiness reached; Phase 6B not authorised.** The research protocol stays DRAFT. No real-data model
forward, backward, fit or prediction was run; the final test lock is LOCKED (campaigns 0/1).

## 1. Initial verification (before any modification)

Performed at the start of Phase 6A, before any file was changed (the Phase 5 ordering deviation was not repeated):
HEAD `92f5818`, clean working tree; dataset manifest OK; feature mapping VERIFIED (TX 21); partitions OK; configuration
and protocol OK (260 runs at that time); 616 graph artifacts verified; graph validation 26/26 (scalers, proxy scalers,
perturbation and SP manifests); sentinels S1–S12 12/12 and M1–M13 + A1–A12 25/25 (37/37); 505 regression tests passed;
test lock LOCKED, campaigns 0/1.

## 2. Readiness checklist

| Item | Status | Reference |
|---|---|---|
| Approved decisions D-63, D-69 (option A), D-71, D-56 (provisional), D-73 (implement + calibrate) | applied | DECISION_LOG D-74–D-82 |
| Experiment matrix 265 runs (E-UNI) | done | EXPERIMENT_MATRIX §9 |
| Real development adapter | implemented and validated (no model execution) | REAL_DATA_ADAPTER |
| Proxy numerical consistency (T40) | resolved (float64 path reproduces stored proxies bitwise) | PROXY_NUMERICAL_CONSISTENCY |
| Research execution plan | 265 training, 7 reuse, 549 inference jobs; dry run executes nothing | RESEARCH_EXECUTION_POLICY |
| Pilot plan | machine-readable DRAFT, consistent with matrix PIL | PILOT_EXPERIMENT_PLAN |
| Pilot authorisation | mechanism validated with synthetic fixtures; none created | PILOT_AUTHORIZATION_POLICY |
| Hardware / resources | measurement fields defined; data footprint measured | RESOURCE_PROFILING §7 |
| Hyperparameter candidates | proposal within approved counts | `configs/experiments/hpo_candidates_draft.yaml` (D-80) |
| Statistical methods | calibrated; recommendation: estimation-focused primary analysis | STATISTICAL_CALIBRATION_REPORT, SAP §14–§15 |
| Readiness sentinels R1–R14 | 14/14 PASS | LEAKAGE_SENTINELS |

## 3. Blocking user decisions before Phase 6B / 6C

1. Primary statistical approach (D-82): Method D as recommended, or Method A with the sharp-null interpretation.
   Required before the Phase 6C freeze; Phase 6B pilots do not depend on it.
2. Phase 6B authorisation: approval of the pilot plan (hash `55b81e77…`) and creation of a pilot authorisation.
3. Optionally, the full 2,000-repetition calibration campaign (≈ 4–5 h wall) to tighten the Monte-Carlo intervals.
