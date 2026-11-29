# Final Test Execution Guide (FAZ 9B; amendment v1.0.5)

**Status: prepared, not executed.** Nothing in this guide may run on the real repository without explicit, separate
user approval of FAZ 9B. FAZ 9A validated every step on isolated synthetic data only.

## 1. Plan

`artifacts/manifests/finaltest/final_test_plan.json` and `final_checkpoint_manifest.json` (bound by the v1.0.5 freeze
record) define 673 operations from the frozen matrix (`phase9_test_evals`: clean 130, perturbed 540):

| Operation | Count | Content |
|---|---|---|
| `TEST-GRAPH:clean` | 1 | test snapshots 35–49 (frozen construction, original direction); TX 21 / LOCAL 93 / FULL 165 features with the F3 training-only scalers; proxies with the F3 training proxy scalers (float64 path, one float32 conversion) |
| `TEST-GRAPH:e2` | 1 | E2-TOPO rule on the test snapshots: `perturbation_rng(404, 'P2', 1.0, t)`, target 1.0, 100 × \|E_t\|, one realisation; BELOW_TARGET / FAILED reported; no fallback |
| `TEST-GRAPH:perturbations` | 1 | 18 conditions: P1 deletion and P2 degree-preserving rewiring at 0.10 / 0.25 / 0.50 with seeds 101 / 202 / 303; ACHIEVED / PARTIAL / FAILED_REWIRING |
| `TEST-CLEAN:<slot>` | 130 | one per final checkpoint slot (105 FAZ 7B incl. 7 reuses, 25 FAZ 8 controls); clean test graph, except the 10 E2-TOPO checkpoints on the E2 test graph (RQ1(b)) |
| `TEST-ROB:<model>:TX:F3:s<seed>:<P>-<level>-s<seed>` | 540 | GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G, SP-DirSAGE × 5 seeds × 18 conditions |

Devices: RF and XGBoost on CPU (30 evaluations), neural models on CUDA (640). Thresholds: the frozen clean-validation
thresholds of each slot (0.5, F1-optimal, low-FPR at target 0.01, +∞ fallback), verified against the checkpoint and the
canonical validation predictions; never re-optimised; no calibration.

## 2. Commands (FAZ 9B, after approval)

```
research final-plan-validate                       # 670/670 resolved, 130/130 eligible, 130/130 thresholds
research final-sign --campaign FAZ9-FINAL --key <outside-key> --authorized-by <name> --valid-hours 48
research final-authorize --authorization FAZ9-FINAL-A1 --campaign FAZ9-FINAL --statement "<approval>" --reference "<ref>" --valid-hours 48
research final-dry-run --authorization FAZ9-FINAL-A1           # WOULD_EXECUTE_AFTER_LOCK_OPEN for all operations
research final-execute --authorization FAZ9-FINAL-A1 --key <outside-key>   # opens the lock, runs in order
research final-status  --authorization FAZ9-FINAL-A1
research final-aggregate --authorization FAZ9-FINAL-A1         # write-once prediction and metric manifests
research final-audit   --authorization FAZ9-FINAL-A1
research final-close   --authorization FAZ9-FINAL-A1
research final-lock-close --campaign FAZ9-FINAL --reason "<reason>"
```

After an interruption: `research final-execute` again (same authorisation, never-attempted operations only); after
expiry: a continuation authorisation with `--continuation-of` and explicit approval (FINAL_TEST_LOCK_LIFECYCLE.md).

## 3. Data boundary

- Test data only through `finaltest.data` with a live grant from the open lock; every access audited.
- Development adapters and sources still refuse steps ≥ 35; no development code path sees test data.
- No fitting on test data: scalers, proxy scalers, class weights, thresholds and probabilities are never fitted or
  updated (verified in the synthetic negatives by forbidding the fitting functions during the whole test path).
- No training: the schema cannot represent training; `fit` is refused under the inference-only grant.
- Unknown labels are excluded from metrics and kept as graph context. TX is not described as proven leakage-free.

## 4. Outputs

Per operation (git-ignored, `artifacts/finaltest/<campaign>/runs/`): canonical predictions with node and snapshot
alignment, pooled AP, macro time-step AP, ROC-AUC, F1, precision, recall, MCC, balanced accuracy, FPR, false positives
per 1,000 licit nodes and confusion counts at the three frozen thresholds, undefined-metric statuses, threshold
provenance, active graph hashes and corruption status, gate diagnostics (gated models), SP permutation hashes, resource
measurements. Aggregates (committed): `final_prediction_manifest_<id>.json`, `final_metric_manifest_<id>.json`.
Per-seed results are preserved; no ensemble replaces primary metrics; no statistical inference in FAZ 9.

## 5. Disclosed implementation constraint

The frozen model code (`src/elliptic_gnn/models`, bound by the freeze and unchanged) names its evaluation split `val`
and accepts only `train` / `val`. Test snapshots are therefore passed through that evaluation entry point under the
name `val`; the test period is identified by the fold provenance (`finaltest:<campaign>`), the graph artifact root
(`artifacts/finaltest/<campaign>/graphs`), the run record (`evaluation_period: locked test steps 35-49`) and the
prediction metadata (`threshold_reference: frozen_clean_validation`). No model code changed.
