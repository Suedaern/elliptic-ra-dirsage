# Validation Threshold Manifest (FAZ 7B)

Immutable manifest: `artifacts/manifests/main/validation_threshold_manifest_FAZ7B-MAIN.json` (`manifest_sha256`
`e5aff358…`). **DEVELOPMENT / VALIDATION**: thresholds are selected on the F3 validation predictions of each checkpoint
and are reused unchanged for later robustness and final-test evaluation (frozen threshold policy). Metrics evaluated
at these thresholds on the same validation data are optimistic and are not generalisation estimates.

## 1. Policy (frozen `threshold_policy`, unchanged)

- Fixed threshold 0.5.
- F1-optimal threshold: the largest threshold among the F1 maximisers on the labelled validation nodes.
- Low-FPR threshold: target FPR 0.01; maximum recall among thresholds with validation FPR ≤ 0.01, ties to the largest
  threshold; none feasible → `NO_FEASIBLE_NONTRIVIAL` (+∞).
- No retuning per perturbation; no test data.

## 2. Content (105 entries, one per slot)

Model, feature set, seed, fold, eligibility, slot checkpoint SHA-256, prediction artifact SHA-256, the checkpoint
SHA-256 the threshold record is bound to (equal to the slot checkpoint for all 105), the canonical validation
prediction hash the thresholds were computed from (re-verified from the prediction file), the threshold-policy section
hash of the freeze record, the three thresholds, the low-FPR status, the target FPR, and the achieved validation FPR
and recall at the low-FPR threshold.

| Check | Result |
|---|---|
| Entries | 105 |
| Threshold record bound to the slot checkpoint | 105/105 |
| Bound to the canonical validation predictions | 105/105 |
| Low-FPR status | OK for all 105 (no +∞ fallback needed) |
| Reused slots | thresholds of the original HPO F3 run (same checkpoint, same F3 validation predictions) |
