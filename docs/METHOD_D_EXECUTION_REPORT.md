# Method D Execution Report (FAZ 10)

Status: **EXECUTED ONCE, VERIFIED.** The frozen Method D (SAP §17; `protocol_policies_v1.0.0.yaml`
`statistical_analysis`) and the frozen PF1–PF8 family ran once on the immutable FAZ9-FINAL artifacts. No model was
loaded, no prediction was regenerated, the test loader was not opened.

## 1. Authority and bindings

| Item | Value |
|---|---|
| Protocol | v1.0.6, freeze `a0d2bd8c…` (commit `28002a8`) |
| Analysis plan | `artifacts/manifests/analysis/faz10_analysis_plan.json`, `plan_sha256` `12f91323…` (file `327e1f26…`, bound by the freeze record) |
| Authorisation | `configs/analysis_authorizations/FAZ10-ANALYSIS.json` (`final-analysis-authorization/v1`, `authorization_sha256` `301bea53…`, commit `01530a2`); grants: training NO, model execution NO, test access NO, graph generation NO |
| Input | `faz10_analysis_input_manifest.json` (file `2409699c…`, manifest `c1ed4a90…`): 670 prediction records = 130 clean + 540 robustness |
| Output manifest | `artifacts/manifests/analysis/faz10_analysis_output_manifest.json`, `manifest_sha256` `72bbba4a…`, `results_canonical_sha256` `97f46345…`; 84 files under `artifacts/analysis/FAZ10/` |
| Run | 2026-12-02 14:13:14 → 18:30:27 UTC (single process; compute 15,393 s) |

## 2. Gates before execution

Frozen-state regression 783/783 passed (710 earlier + 73 FAZ 10 tests); ruff, ruff format, mypy strict, pip check,
`validate_docs`; `freeze-verify`, `compatibility-chain` (five links), `freeze-validate`, `readiness-validate`,
`pilot-audit`, `campaign-audit FAZ7A-HPO`, `main-audit FAZ7B-MAIN`, `phase8-audit` FAZ8-GRAPH / FAZ8-CTRL / FAZ8-ROB,
`final-audit FAZ9-FINAL-A1`, `e2-verify`, `final-plan-validate`, `phase8-plan-validate`, `analysis-plan-validate`: all
PASSED. Historical inventory: unchanged (0 modified; 3 added files, the v1.0.6 records and plan). `analysis-dry-run`:
13/13 operations WOULD_EXECUTE.

## 3. Input validation (A01)

670/670 records valid against the frozen design (134 groups × 5 seeds); prediction and checkpoint hashes, threshold
bindings (`frozen_clean_validation`, 670/670), steps 35–49, label alignment across all records; 16,670 labelled rows;
50,834 unknown-label rows excluded. Every stored metric was recomputed with the frozen `evaluate` (pooled AP, macro
AP, ROC-AUC, 15 per-step AP, 3 × 12 threshold metrics): maximum absolute difference **0.0**.

## 4. Settings (read from the frozen policy; `check_settings` refuses any other value for a real run)

B = 10,000; seed 42; L = 1 primary, L = 2 / 3 sensitivity; confidence 0.95; percentile interval
(`numpy.quantile`, linear); invalid draws redrawn up to 10 × B; exhaustive step-level swap test; Holm over PF1–PF8 as
descriptive bookkeeping; `validated_coverage_claim: false`.

## 5. Execution record

| Operation | Result |
|---|---|
| A03 contrast resolution | PF1–PF8 re-resolved from the protocol and the validation artifacts and compared with the plan: identical. PF1 = Dir-SAGE vs XGBoost (validation AP 0.7978 vs 0.6371) |
| A04–A06 draws | L = 1, 2, 3: 10,000/10,000 valid each, 0 invalid, rejection rate 0 |
| A07 randomization | 8/8 contrasts, 16,384 patterns each (complete enumeration of 2^15 via complement symmetry) |
| A08 Holm | family of 8; no non-estimable contrast; no placeholder |
| A09 secondary | 42 pre-specified secondary contrasts (unadjusted, outside the Holm family) |
| A02 descriptive | dataset, configurations, clean, validation vs test, robustness (60 nominal RDA records), E2, temporal, thresholds, gate diagnostics (405 records; 95 SP records with verified permutations), costs, Kendall τ |
| A10 consistency | 167 FAZ 9B table values: 0 discrepancies; 20 quoted document values: 19 consistent, 1 rounding discrepancy (ERRATA E-21) |
| A11 / A12 | 17 table groups (JSON + LaTeX), 16 figure groups (SVG + PNG + source JSON) |
| A13 | output manifest written once |

The output manifest records the 23 entry points blocked during the run and `additional_training: 0`,
`additional_model_inference: 0`, `additional_graph_generation: 0`, `test_loader_opened: false`.

## 6. Verification

`research analysis-verify --recompute`: PASSED (84 file hashes, results canonical hash, 17 tables vs results, 16 figures vs tables, plan hash, full deterministic repeat 18:33–22:52 UTC identical). Authorisation closed with `research analysis-close`
(closed 2026-12-02 22:53:13 UTC, revoked; authorisation sha256 after closure `72c82226…`).

## 7. Not executed

- Hierarchical (seed-resampling) bootstrap of `research_protocol_v1.0.0` `statistics.seed_handling`: not part of the
  frozen Method D policy; pending user decision (no result was used to decide this).
- PSI / Wasserstein shift measures: need raw test features; outside the FAZ 10 boundary.
- Bootstrap p-values: not defined by the policy; not reported.
