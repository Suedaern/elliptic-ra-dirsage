# Threshold Selection (Phase 4)

Code: `src/elliptic_gnn/evaluation/thresholds.py`. Thresholds are selected on **validation predictions only**;
`select_thresholds` refuses a prediction set whose `meta["split"]` is not `val` (sentinel M4). Decision rule
everywhere: predict illicit iff probability ≥ τ. Candidates are the distinct validation probabilities plus +∞
(predict nothing).

| Name | Rule | Ties |
|---|---|---|
| `default` | τ = 0.5 | – |
| `f1_opt` | maximise illicit F1 on labelled validation nodes | the larger τ (more conservative) |
| `low_fpr` | among τ with empirical validation FPR ≤ target (0.01, D-08), maximise recall | the larger τ |

- **Infeasibility:** if no non-trivial threshold meets the target (only τ = +∞ is feasible, e.g. the top-scored
  labelled node is licit), the status is `NO_FEASIBLE_NONTRIVIAL` and τ = +∞. The target is never relaxed silently.
  This status is reported with the result.
- **Granularity:** the empirical FPR moves in steps of 1 / n_licit, so the achieved validation FPR can lie well
  below the target. `validation_fpr_at_low_fpr` and `validation_recall_at_low_fpr` are recorded.
- **Freezing:** each `ThresholdSet` stores the target, the status, the SHA-256 of the validation predictions and
  the checkpoint SHA-256. Later evaluations, including the Phase 9 test, apply the frozen values unchanged.
- **Test FPR:** reported as observed. It need not equal the target.
- **Robustness evaluation** uses the thresholds selected on clean validation predictions (STRUCTURAL_ROBUSTNESS_PROTOCOL
  §7). Thresholds are not re-selected per perturbation.
