# Development-Only EDA Report (time steps 1–34)

Status: **DONE**, 2026-11-26. Machine-readable: `artifacts/metrics/phase2/development_eda.json` (aggregates only).
Code: `src/elliptic_gnn/data/eda.py`.

Scope:
- `development_eda()` accepts only a `DevelopmentView` (steps 1–34) and refuses forged views that contain locked-period
  rows (tested).
- **No test-period statistics were produced.**
- These results are descriptive. They were not used for feature selection or for architecture changes.

## 1. Totals and imbalance

| Quantity | Value |
|---|---|
| Transactions | 136,265 |
| Labelled / unknown | 29,894 (21.9%) / 106,371 (78.1%) |
| Illicit / licit | 3,462 / 26,432 |
| Illicit share of labelled | 11.6% (illicit : licit = 1 : 7.6) |
| Edges within development | 156,843 |

The illicit share varies strongly across steps: from 0.4% (step 5) to 36.0% (step 13).

## 2. Per step

| Step | Tx | Illicit | Licit | Unknown | Edges | Illicit share |
|---|---|---|---|---|---|---|
| 1 | 7880 | 17 | 2130 | 5733 | 9164 | 0.008 |
| 2 | 4544 | 18 | 1099 | 3427 | 5241 | 0.016 |
| 3 | 6621 | 11 | 1268 | 5342 | 8316 | 0.009 |
| 4 | 5693 | 30 | 1410 | 4253 | 8180 | 0.021 |
| 5 | 6803 | 8 | 1874 | 4921 | 8623 | 0.004 |
| 6 | 4328 | 5 | 480 | 3843 | 5242 | 0.010 |
| 7 | 6048 | 102 | 1101 | 4845 | 7253 | 0.085 |
| 8 | 4457 | 67 | 1098 | 3292 | 5186 | 0.058 |
| 9 | 4996 | 248 | 530 | 4218 | 5939 | 0.319 |
| 10 | 6727 | 18 | 954 | 5755 | 8588 | 0.019 |
| 11 | 4296 | 131 | 565 | 3600 | 4656 | 0.188 |
| 12 | 2047 | 16 | 490 | 1541 | 2213 | 0.032 |
| 13 | 4528 | 291 | 518 | 3719 | 4827 | 0.360 |
| 14 | 2022 | 43 | 374 | 1605 | 2078 | 0.103 |
| 15 | 3639 | 147 | 471 | 3021 | 3823 | 0.238 |
| 16 | 2975 | 128 | 402 | 2445 | 3120 | 0.242 |
| 17 | 3385 | 99 | 712 | 2574 | 3650 | 0.122 |
| 18 | 1976 | 52 | 337 | 1587 | 2115 | 0.134 |
| 19 | 3506 | 80 | 665 | 2761 | 3838 | 0.107 |
| 20 | 4291 | 260 | 640 | 3391 | 4755 | 0.289 |
| 21 | 3537 | 100 | 541 | 2896 | 3959 | 0.156 |
| 22 | 5894 | 158 | 1605 | 4131 | 7014 | 0.090 |
| 23 | 4165 | 53 | 1134 | 2978 | 4584 | 0.045 |
| 24 | 4592 | 137 | 989 | 3466 | 5124 | 0.122 |
| 25 | 2314 | 118 | 476 | 1720 | 2619 | 0.199 |
| 26 | 2523 | 96 | 421 | 2006 | 2690 | 0.186 |
| 27 | 1089 | 24 | 182 | 883 | 1168 | 0.117 |
| 28 | 1653 | 85 | 199 | 1369 | 1717 | 0.299 |
| 29 | 4275 | 329 | 845 | 3101 | 4541 | 0.280 |
| 30 | 2483 | 83 | 441 | 1959 | 2561 | 0.158 |
| 31 | 2816 | 106 | 604 | 2106 | 3049 | 0.149 |
| 32 | 4525 | 342 | 981 | 3202 | 4952 | 0.259 |
| 33 | 3151 | 23 | 418 | 2710 | 3366 | 0.052 |
| 34 | 2486 | 37 | 478 | 1971 | 2692 | 0.072 |

Each step has slightly more edges than nodes. That fits one connected component per step (the Kaggle description).
Edge density per step is about 1/n (from ~1.5e-4 to ~1e-3).

## 3. Degree structure (directed, development)

| | Mean | Median | p90 | p99 | Max |
|---|---|---|---|---|---|
| In-degree | 1.15 | 1 | 2 | 9 | 284 |
| Out-degree | 1.15 | 1 | 2 | 5 | 472 |

- Isolated transactions: **0**.
- No in-edges: 34,738 transactions (25.5%). No out-edges: 24,018 (17.6%).
- Masked directional channels will therefore be common: the d_in = 0 case is frequent. This is consistent with the
  truncated neighbourhoods that L09 reports (M4), although the data cannot separate truncation from genuine flow
  structure.

## 4. Feature sets: dimensionality and data quality

| Set | Dimensionality | NaN | Inf | Constant | Near-constant (SD < 1e-6) | SD range | max \|mean\| |
|---|---|---|---|---|---|---|---|
| TX | 21 | 0 | 0 | 0 | 0 | 0.37–1.15 | 0.34 |
| LOCAL | 93 | 0 | 0 | 0 | 0 | 0.24–1.22 | 0.34 |
| FULL | 165 | 0 | 0 | 0 | 0 | 0.24–1.22 | 0.58 |

No serious data-quality problem was found.

**M1 note.** On development rows, the means reach |0.58| and the SDs range from 0.24 to 1.22. So the values are not
standardised on the development subset. This is consistent with L09's report of a dataset-wide z-score, **but it is
not proof** (LEAKAGE_PAPER_ASSESSMENT §11). No scaler was fitted.
