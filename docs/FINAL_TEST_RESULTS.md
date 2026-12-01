# Final Test Results (FAZ 9B, locked test steps 35–49)

**LOCKED TEST — descriptive only.** Single authorised campaign `FAZ9-FINAL` (protocol v1.0.5), 670/670 evaluations
completed. Frozen checkpoints and frozen clean-validation thresholds; no training, adaptation, recalibration or
threshold optimisation. No significance or equivalence claims: confirmatory statistics (Method D, PF1–PF8 with Holm)
are FAZ 10. Means are over five model seeds (sample SD); seeds are not independent test observations. Sources:
`final_metric_manifest_FAZ9-FINAL-A1.json`, `artifacts/metrics/phase9b/final_test_tables.json`; figures in
`artifacts/metrics/phase9b/figures/` (`test_clean_ap.png`).

## 1. TX (primary), clean test graph

| Model | Pooled AP mean (SD) | Min–max | Macro step AP | ROC-AUC | F1 at F1-opt threshold |
|---|---|---|---|---|---|
| RF | 0.5078 (0.0040) | 0.503–0.513 | 0.385 | 0.855 | 0.569 |
| Dir-SAGE-G | 0.4636 (0.0653) | 0.391–0.536 | 0.313 | 0.788 | 0.495 |
| RA-DirSAGE | 0.4072 (0.0829) | 0.310–0.474 | 0.288 | 0.769 | 0.438 |
| MLP | 0.4061 (0.1391) | 0.246–0.565 | 0.334 | 0.787 | 0.438 |
| Dir-SAGE | 0.3811 (0.0370) | 0.321–0.414 | 0.276 | 0.757 | 0.434 |
| XGBoost | 0.3417 (0.1352) | 0.222–0.493 | 0.319 | 0.806 | 0.297 |
| GraphSAGE | 0.2872 (0.0633) | 0.216–0.354 | 0.257 | 0.784 | 0.363 |
| *Controls:* SP-DirSAGE | 0.4756 (0.0417) | 0.433–0.530 | 0.314 | 0.782 | 0.460 |
| RI-DirSAGE-G | 0.3878 (0.0693) | 0.283–0.447 | 0.269 | 0.761 | 0.433 |
| Uniform Dir-SAGE | 0.3068 (0.0481) | 0.223–0.343 | 0.245 | 0.735 | 0.371 |

TX test ranking: RF > Dir-SAGE-G > RA-DirSAGE > MLP > Dir-SAGE > XGBoost > GraphSAGE. On F3 validation (FAZ 7B) it was
Dir-SAGE > RA-DirSAGE > Dir-SAGE-G > GraphSAGE > XGBoost > RF > MLP: the development ranking did not carry over to the
test period. All models lose much of their validation AP (validation TX means 0.70–0.80). Per-seed values are in the
tables JSON.

## 2. LOCAL and FULL (secondary benchmark)

| Model | LOCAL AP mean (SD) | FULL AP mean (SD) |
|---|---|---|
| RF | 0.7764 (0.0005) | 0.7839 (0.0009) |
| XGBoost | 0.7342 (0.0080) | 0.7741 (0.0050) |
| MLP | 0.5791 (0.0976) | 0.3374 (0.0346) |
| Dir-SAGE | 0.5609 (0.0618) | 0.3486 (0.0600) |
| Dir-SAGE-G | 0.5497 (0.0836) | 0.3695 (0.0374) |
| RA-DirSAGE | 0.5108 (0.0656) | 0.3518 (0.0461) |
| GraphSAGE | 0.4496 (0.0427) | 0.4065 (0.0654) |

Tree ensembles dominate on LOCAL and FULL; neural models degrade on FULL relative to LOCAL (FINAL_TEST_FEATURE_SENSITIVITY.md).

## 3. Companion documents

Topology: FINAL_TEST_TOPOLOGY_RESULTS.md · Ablations: FINAL_TEST_ABLATION_RESULTS.md · Robustness:
FINAL_TEST_ROBUSTNESS_RESULTS.md · Temporal: FINAL_TEST_TEMPORAL_RESULTS.md · Feature sets:
FINAL_TEST_FEATURE_SENSITIVITY.md · Thresholds: FINAL_TEST_THRESHOLD_RESULTS.md · Gates: FINAL_TEST_GATE_DIAGNOSTICS.md
· Cost: FINAL_TEST_COMPUTATIONAL_PROFILING.md · Audit: FINAL_TEST_CAMPAIGN_AUDIT.md.

## 4. Limitations

15 test steps with very few illicit nodes after step 43 (2–36 per step at 43–48); five seeds; one dataset; TX is not
proven leakage-free (feature provenance limitations unchanged); results are descriptive pending FAZ 10.
