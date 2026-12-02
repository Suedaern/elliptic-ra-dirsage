# Final Evaluation Adapter Audit (`val` split naming)

Status: **PASSED** (FAZ 10). No scientific boundary violation was found. Evidence comes from source code, stored run
records and manifests; the test loader was not reopened and no model was executed.

## 1. The naming limitation

The frozen model code evaluates a fold through one of two split names, `train` or `val`
(`PredictionArtifactMeta.split: Literal["train", "val"]`). The final-test path
(`finaltest/campaign.inference_body`) builds a fold whose evaluation split holds the **test snapshots 35-49** and
calls `model.predict(fold, "val")`. Prediction artifacts therefore carry `split: "val"`; their provenance is
recorded separately (`threshold_reference: frozen_clean_validation`, test campaign identity, operation identity,
evaluation period "locked test steps 35-49"). This is an internal adapter name, frozen to keep the model code
byte-identical; it does not mean that validation data were used.

## 2. Evidence

| Concern | Evidence | Result |
|---|---|---|
| Training | `inference_body` calls only `load_checkpoint`, `model.predict`, `evaluate`, `save_predictions` and, for gated models, `gate_diagnostics`; no `fit`. `assert_fold_allowed(fold, inference=True)` runs in every `predict`; since v1.0.5 a fit under an inference-only grant is refused. All 670 inference run records have `counts_as_training_fit: false`; the 3 graph records likewise | no training |
| Early stopping | early stopping lives only in the training loop (`training/engine.py`); `predict_logits` is decorated `@torch.no_grad()` and calls `net.eval()` | not reachable |
| Checkpoint selection | the checkpoint of each operation is the slot of the final checkpoint manifest, compared by SHA-256 before loading (`checkpoint file differs` check); no checkpoint was written: the 673 run directories contain only `run_record.json`, an attempt record and (670×) `predictions_test.npz` | none |
| Threshold selection | thresholds come from the slot's frozen record (`bound_checkpoint_sha256` checked); `evaluate(pred, thresholds)` only applies them; 670/670 threshold provenances equal the final checkpoint manifest (FAZ 10 input validation) | none |
| HPO | no HPO code is imported by the final-test path; ledger stage `test` only | none |
| Preprocessing fit | `finaltest/data._scalers` rebuilds the F3 training-only scalers from their records and verifies their hashes ("training-only (steps 1-28) scalers"); the test graph manifest records `fitted_on_test: false` | no fit |
| Parameter modification | evaluation mode and `no_grad`; checkpoint hashes re-verified for 670/670 operations after the campaign (FAZ 9B artifact verification) and unchanged in the FAZ 10 historical inventory | unchanged |

## 3. Residual limitation

The split label `val` in the prediction artifacts is misleading when read without its provenance fields. Every
FAZ 10 document and table therefore labels these values "locked test (steps 35-49)". A future refactoring could add
an explicit `test` split name; that would change frozen model code and is not part of FAZ 10.
