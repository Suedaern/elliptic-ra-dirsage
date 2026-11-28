# Feature-Set Sensitivity (RQ6, development summary; FAZ 7B)

**DEVELOPMENT / VALIDATION; descriptive.** TX (21 transaction-specific features) is the primary feature set; LOCAL
(93) and FULL (165) are secondary benchmarks run with the TX-selected configurations (no secondary HPO). Figure:
`artifacts/metrics/phase7b/figures/feature_set_sensitivity.png`. The full tables are in MAIN_DEVELOPMENT_RESULTS.md §2.

## 1. Mean pooled validation AP (five seeds)

| Model | TX | LOCAL | FULL |
|---|---|---|---|
| RF | 0.613 | 0.987 | 0.987 |
| XGBoost | 0.637 | 0.976 | 0.982 |
| MLP | 0.580 | 0.892 | 0.918 |
| GraphSAGE | 0.748 | 0.972 | 0.963 |
| Dir-SAGE | 0.798 | 0.973 | 0.965 |
| Dir-SAGE-G | 0.780 | 0.965 | 0.932 |
| RA-DirSAGE | 0.781 | 0.970 | 0.946 |

Seed-paired differences per model (TX − LOCAL, TX − FULL, LOCAL − FULL) are in MAIN_DEVELOPMENT_RESULTS.md §2; TX is
lower than LOCAL and FULL for every model and every seed (−0.18 to −0.37 on average).

## 2. Rankings

- TX: Dir-SAGE > RA-DirSAGE > Dir-SAGE-G > GraphSAGE > XGBoost > RF > MLP.
- LOCAL and FULL: RF > XGBoost > Dir-SAGE > GraphSAGE > RA-DirSAGE > Dir-SAGE-G > MLP (identical orders).
- Kendall's τ (descriptive point estimates over 7 models): TX–LOCAL −0.048, TX–FULL −0.048, LOCAL–FULL +1.000. The
  time-step bootstrap of τ (SAP §8a) belongs to the final analysis.

## 3. Interpretation limits

- The feature sets differ together in information content, dimensionality (21 / 93 / 165) and potential leakage
  exposure (the LOCAL and FULL columns include address-level aggregates); the configurations were selected on TX.
- The differences are therefore **not** a measurement of leakage magnitude, and LOCAL/FULL results are not described
  as leakage-free. The appropriate statement is that performance and the model ranking change when the aggregate
  features are included.
- Resource differences: training time grows with the input width for RF, XGBoost and the MLP (COMPUTATIONAL_PROFILING_7B.md).
