# Final Result Consistency Audit (FAZ 9B → FAZ 10)

Status: FAZ 10 operation A10 (`analysis/consistency.py`; output `artifacts/analysis/FAZ10/consistency_audit.json`).
Audit verdict field `passed: false`, because one quoted document value is a rounding error (§3); a manual read of
the FAZ 9B summary found two further prose issues (§3.1). No stored result, metric or table value is inconsistent. FAZ 9B documents are not edited; corrections are appended in ERRATA.

## 1. Metric recomputation

670/670 records recomputed from the stored predictions with the frozen `evaluate`: maximum absolute difference 0.0
(METHOD_D_EXECUTION_REPORT.md §3).

## 2. FAZ 9B analysis tables

167 values in `artifacts/metrics/phase9b/final_test_tables.json` compared with the FAZ 10 recomputation at full
precision: **0 discrepancies.**

## 3. Values quoted in FAZ 9B documents

20 rounded values checked against the full-precision FAZ 10 value (rounded to the quoted number of decimals):

| Claim | Document | Quoted | Full precision | Status |
|---|---|---|---|---|
| PF5 RA − Dir-SAGE-G | PHASE_9B_REPORT, FINAL_TEST_ABLATION_RESULTS | −0.056 | −0.05645 | consistent |
| PF3 Dir-SAGE − GraphSAGE | PHASE_9B_REPORT | +0.094 | +0.09387 | consistent |
| Dir-SAGE-G − uniform | PHASE_9B_REPORT | +0.157 | +0.15681 | consistent |
| PF6 RA − RI | PHASE_9B_REPORT | +0.019 | +0.01938 | consistent |
| **PF8 RA − SP** | **PHASE_9B_REPORT (results summary); FINAL_TEST_ABLATION_RESULTS §2** | **−0.069** | **−0.06847** | **DISCREPANT: correct rounding −0.068 (E-21)** |
| Dir-SAGE real − rewired | PHASE_9B_REPORT, FINAL_TEST_TOPOLOGY_RESULTS | +0.124 | +0.12436 | consistent |
| PF2 GraphSAGE real − rewired | idem | −0.046 | −0.04615 | consistent |
| Kendall τ TX–LOCAL / TX–FULL / LOCAL–FULL | FINAL_TEST_FEATURE_SENSITIVITY | 0.238 / 0.143 / 0.143 | 0.2381 / 0.1429 / 0.1429 | consistent |
| E2 pooled achieved ratio test / development | topology documents | 0.9909 / 0.9941 | 0.99085 / 0.99410 | consistent |
| TX test AP RA-DirSAGE / Dir-SAGE-G / RF | FINAL_TEST_RESULTS | 0.4072 / 0.4636 / 0.5078 | 0.40717 / 0.46362 / 0.50778 | consistent |
| PF7 P2 RDA RA / Dir-SAGE-G; P1 RDA Dir-SAGE-G | FINAL_TEST_ROBUSTNESS_RESULTS | 0.0515 / 0.0484; 0.0071 | 0.05154 / 0.04839; 0.00707 | consistent |
| PF1 validation AP Dir-SAGE / XGBoost | FAZ10_ANALYSIS_INPUT_READINESS | 0.7978 / 0.6371 | 0.79779 / 0.63706 | consistent |

The PF8 discrepancy is 1 in the third decimal. The sign, the per-seed count (1/5 positive) and every table value are
correct; the number is quoted only in prose. Correct value: **−0.068** (−0.0685 at four decimals).

### 3.1 Additional manual cross-check of FAZ 9B summary prose

The PHASE_9B_REPORT results summary was also read against `results.json`: temporal degradation range "0.33–0.59"
should read 0.32–0.59 (GraphSAGE 0.3248; ERRATA E-21); "neural models lower on FULL than on LOCAL in every seed"
holds on average for all five neural models but not in two GraphSAGE seeds (ERRATA E-24). "Degradation positive for
every model and every seed" holds (minimum per-seed degradation 0.17 over all 26 arms).

## 4. Rounding reconciliation

The seed mean of paired differences equals the difference of seed means (same five seeds): RA − Dir-SAGE-G
−0.0564461 either way. A difference taken from four-decimal table entries (0.4072 − 0.4636 = −0.0564) can deviate by
up to 1 × 10⁻⁴; such differences are never used for calculation.

## 5. Worst-condition definition (ERRATA E-20)

FAZ 9B reported "P1 worst" and "P2 worst" as within-type minima. SAP §6.1 defines worst-condition AP as the minimum
over the six conditions (2 types × 3 levels) per seed, then the seed mean. The FAZ 9B numbers are correct for what they
compute; the SAP quantity is added as a corrected derivative output (table T11, column "Worst"):

| Model | FAZ 9B P1 within-type | FAZ 9B P2 within-type | SAP worst condition (6), seed mean |
|---|---|---|---|
| GraphSAGE | 0.2447 | 0.2331 | 0.2331 |
| Dir-SAGE | 0.2967 | 0.2796 | 0.2778 |
| Dir-SAGE-G | 0.4419 | 0.3759 | 0.3759 |
| RA-DirSAGE | 0.3581 | 0.3144 | 0.3144 |
| RI-DirSAGE-G | 0.3291 | 0.3015 | 0.2937 |
| SP-DirSAGE | 0.4430 | 0.3842 | 0.3836 |

The SAP value can be below both within-type values because the minimising condition differs between seeds. No
conclusion changes.

## 6. PF7

Recomputed RDA (RA 0.0515, Dir-SAGE-G 0.0484) equals FAZ 9B; descriptive joint criterion NOT MET (as in FAZ 9B).
