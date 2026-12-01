# Final Test Temporal Results (locked test, steps 35–49)

**LOCKED TEST — descriptive.** Per-step AP is the frozen AP of each test step (labelled nodes only; unknown nodes are
graph context). The pre-registered stratification is pre = 35–42, post = 43–49 (research protocol; L01 dark-market
closure at step 43); degradation = mean AP(35–42) − mean AP(43–49) per seed, then over seeds; Theil–Sen slope of the
seed-mean per-step AP (descriptive). No other boundary was examined. No causal interpretation. Figure
`test_temporal.png`. Shift measures (PSI, Wasserstein) and bootstrap uncertainty are FAZ 10.

## 1. Support and prevalence per step

| Step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Labelled | 1341 | 1708 | 498 | 756 | 1183 | 1211 | 1132 | 2154 | 1370 | 1591 | 1221 | 712 | 846 | 471 | 476 |
| Illicit | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |
| Prevalence | 0.136 | 0.019 | 0.080 | 0.147 | 0.068 | 0.092 | 0.102 | 0.111 | 0.018 | 0.015 | 0.004 | 0.003 | 0.026 | 0.076 | 0.118 |

Every step contains both classes, so no step-level metric is undefined (single-class policy not triggered).

## 2. Pre/post-43 degradation and slope (TX, clean)

| Model | Degradation mean (SD) over seeds | Theil–Sen slope of mean per-step AP |
|---|---|---|
| RF | 0.586 (0.010) | −0.061 |
| MLP | 0.539 (0.145) | −0.062 |
| Dir-SAGE-G | 0.472 (0.064) | −0.047 |
| RA-DirSAGE | 0.443 (0.072) | −0.041 |
| XGBoost | 0.396 (0.177) | −0.046 |
| Dir-SAGE | 0.374 (0.033) | −0.037 |
| GraphSAGE | 0.325 (0.043) | −0.034 |

Secondary: RF LOCAL 0.834, RF FULL 0.807. All other models, feature sets and graph conditions, and per-step AP and F1
(at the frozen F1-optimal threshold) per seed, are in `final_test_tables.json` (`temporal`).

## 3. Description

Every model collapses after step 43: per-step AP (seed means, TX) falls from 0.2–0.9 before to ≈ 0.004–0.20 afterwards (a transient
rise to 0.20–0.37 at step 46 for some models, a step with only 2 illicit nodes), with a weak partial recovery at steps 48–49. The
degradation is positive for every model and every seed. Models with higher pre-43 AP (RF, MLP, Dir-SAGE-G) lose the
most in absolute terms. Post-43 steps have very few illicit nodes (2–56), so their per-step AP values are highly
variable; the frozen power caveat applies (SAP §4).
