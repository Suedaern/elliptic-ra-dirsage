# Final Test Threshold Results (frozen clean-validation thresholds on the locked test)

**LOCKED TEST — descriptive.** Thresholds of each checkpoint were fixed on its own clean F3 validation predictions
(0.5; maximum-F1; low-FPR with validation FPR ≤ 0.01, +∞ fallback) and applied unchanged; nothing was re-optimised or
recalibrated. The low-FPR target has no guarantee under temporal shift. Figure `test_thresholds.png`.

## 1. TX, clean (means over seeds)

| Model | F1 at F1-opt | Precision / recall at F1-opt | FPR at 0.5 | FPR at low-FPR | Recall at low-FPR |
|---|---|---|---|---|---|
| RF | 0.569 | see JSON | 0.011 | 0.006 | 0.184 |
| Dir-SAGE-G | 0.495 | | 0.157 | 0.007 | 0.291 |
| RA-DirSAGE | 0.438 | | 0.185 | 0.011 | 0.300 |
| MLP | 0.438 | | 0.338 | 0.003 | 0.058 |
| Dir-SAGE | 0.434 | | 0.085 | 0.010 | 0.277 |
| XGBoost | 0.297 | | 0.219 | 0.013 | 0.237 |
| GraphSAGE | 0.363 | | 0.179 | 0.027 | 0.252 |
| SP-DirSAGE | 0.460 | | 0.217 | 0.008 | 0.324 |
| RI-DirSAGE-G | 0.433 | | 0.192 | 0.012 | 0.289 |
| Uniform Dir-SAGE | 0.371 | | 0.079 | 0.013 | 0.237 |

Precision, MCC, balanced accuracy, false positives per 1,000 licit nodes and confusion counts for every threshold,
model, feature set, graph condition and seed are in `final_test_tables.json` (`clean_results`) and in the final metric
manifest.

## 2. Description

- The fixed 0.5 threshold produces high false-positive rates for most neural models on the test period (0.08–0.34),
  whereas the tree ensembles stay low (RF 0.011).
- At the frozen low-FPR thresholds the actual test FPR stays close to the 0.01 target for most models (0.003–0.013;
  GraphSAGE 0.027), with low recall (0.06–0.32): the validation operating point roughly transfers in FPR but not in
  recall.
- E2 checkpoints on the rewired test graph: Dir-SAGE FPR 0.39 at 0.5; GraphSAGE recall 0.07 at the low-FPR threshold.
- On LOCAL / FULL, the low-FPR thresholds overshoot the target for most models (0.013–0.033), with higher recall
  (0.34–0.74).
