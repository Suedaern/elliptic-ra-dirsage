# Amendment Implementation v1.0.6 (FAZ 10 analysis orchestration; ERRATA E-18)

Status: implementation only (D-111, ERRATA E-18 resolution, E-19). Bound by `protocol_freeze_v1.0.6.json` with
`configs/protocols/amendment_v1.0.6.yaml`. Unchanged: `src/elliptic_gnn/models`, `graphs`, `data`, `statistics`,
`evaluation` (metrics, predictions, thresholds), training engine, runner and checkpoint format, protocol policies,
experiment matrix, HPO selections, numerical validation policy (all 14 semantic scope categories identical).

## 1. Items

| Item | Resolution | Module |
|---|---|---|
| T8 | Method D orchestration over the frozen statistics code: common draws per block length (`statistics.bootstrap.draw_valid_steps`, seed 42, B = 10,000, L = 1 primary, L = 2 / 3 sensitivity, at most 10 × B attempts, non-circular blocks), chunked frozen weighted AP (`statistics.fast_ap.PresortedScores`), seed-mean contrasts, PF7 −ΔRDA (`randomization._rda_from_aps`, frozen weights), exhaustive 2^15 step-level swap test (`randomization.randomization_test`, `randomization_test_rda`), Holm bookkeeping (`effects.holm_family`) | `analysis/method_d.py` |
| T9 | PF1–PF8 transcribed from SAP §7 and checked against `research_protocol_v1.0.0.yaml` `statistics.primary_family` and the `statistical_analysis` policy (`verify_family_against_protocol`); PF1 resolved from validation AP only (`resolve_pf1` refuses test-derived sources, ties and missing seeds); 42 pre-specified secondary contrasts | `analysis/contrasts.py` |
| E-18 | `ruff format` on the four recorded files; formatting only, AST-identical (E18_FORMAT_NORMALIZATION.md) | four files |
| Inputs | fail-closed loader of the immutable final artifacts: input manifest self-hash, 670 records against the frozen design (134 groups × 5 seeds), prediction and checkpoint hashes, threshold binding, steps 35–49, label alignment across records, metric recomputation with the frozen `evaluate` (tolerance 1e-12) | `analysis/inputs.py` |
| Descriptive | dataset characteristics, configurations, clean results, validation-vs-test, robustness (RDA, worst condition, realised ratio), E2 topology, temporal (Theil–Sen), thresholds, gate diagnostics, costs | `analysis/descriptive.py` |
| Consistency | comparison of every recomputed value with the FAZ 9B tables and with the numbers quoted in FAZ 9B documents | `analysis/consistency.py` |
| Publication | 17 table groups (JSON + IEEE LaTeX), 16 figure groups (SVG + PNG + source sidecar) | `analysis/report.py` |
| Plan and authorisation | hash-bound analysis plan (A01–A13; grants: no training, model execution, test access or graph generation), `final-analysis-authorization/v1` bound to the plan, the freeze record, the input manifest and the implementation fingerprint; analysis boundary | `analysis/plan.py` |
| Runner | write-once outputs and output manifest; `verify_outputs` (recompute option) | `analysis/runner.py` |
| Synthetic | synthetic repository with the real layout, labels and design but generated scores (no real prediction is read) | `analysis/synthetic.py` |

## 2. Analysis boundary

During `analysis-run` the runner replaces 21 execution entry points with a refusing stub and restores them afterwards:
the test data path (`finaltest.data.load_test_view`, `build_test_graphs`, `build_e2_test_graphs`,
`build_test_perturbations`, `test_fold`), `finaltest.campaign.inference_body` and `test_fold`, `assert_test_access`
(two bindings), `assert_fold_allowed` (three bindings), `load_checkpoint` / `save_checkpoint` (training checkpoints and
runner), `training.engine.predict_logits`, edge deletion and rewiring (two bindings each); and
`TestAccessGuard.request_access` / `close_campaign`. The list of blocked entry points is recorded in the output
manifest. Operation kinds that train, run HPO or inference, build graphs or perturbations, access the test loader,
select thresholds or calibrate are refused at plan validation (`FORBIDDEN_KINDS`).

## 3. CLI

`research analysis-plan-write`, `analysis-plan-validate`, `analysis-authorize`, `analysis-dry-run`, `analysis-run`,
`analysis-verify [--recompute]`, `analysis-close`.

## 4. Freeze binding

The record binds, in addition to the v1.0.5 artifacts: the final metric manifest, the final prediction manifest, the
FAZ 10 analysis-input manifest and the analysis plan. The plan binds the protocol version string `1.0.6`, the
superseded v1.0.5 record hash and all scientific content; the freeze record binds the plan file; the authorisation
binds both (no hash cycle).

## 5. Acceptance gates

73 analysis tests (`tests/integration/test_faz10_analysis.py`; 97 % branch coverage of `analysis/`, every module
≥ 95 %), synthetic end-to-end analysis through the production entry point, era adaptations (E-19, no assertion
weakened), scientific equivalence (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.6.md), freeze v1.0.6, frozen-state regression
(PHASE_10_REPORT.md).
