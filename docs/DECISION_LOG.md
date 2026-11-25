# Decision Log

Status values: PROPOSED (awaiting user) · APPROVED · REJECTED · SUPERSEDED.

| ID | Date | Decision | Options | Recommendation | Status |
|---|---|---|---|---|---|
| D-01 | 2026-11-25 | Novelty framing | (a) keep "novel DA-Gated architecture"; (b) **controlled empirical study + incremental adaptation (Dir-SAGE + ACM-style node-wise gate)** | (b), because Dir-SAGE (L17) and ACM (L21) exist | PROPOSED |
| D-02 | 2026-11-25 | Model naming | keep "DA-Gated GraphSAGE" / rename to "Dir-SAGE-G" (or similar) and cite L17 and L21 | rename | PROPOSED |
| D-03 | 2026-11-25 | Explicit time-step feature | (a) as in the master instruction: LOCAL/FULL include time, no-time as sensitivity; (b) **primary sets exclude time** (LOCAL_NO_TIME, FULL_NO_TIME), time-included as E9b | (b): test time values are entirely outside the training range, and time is constant within a snapshot | PROPOSED |
| D-04 | 2026-11-25 | Final-model training range | (A) **train 1–28, early stopping and thresholds on 29–34 (= the F3 models)**; (B) retrain 1–34 with fixed epochs | A (clean thresholds, no retraining, test evaluation of F3 checkpoints) | PROPOSED |
| D-05 | 2026-11-25 | Fold boundaries | keep the master-instruction folds; revisit only if Phase 2 counts show fewer than ~50 illicit nodes in a validation fold (before any training) | keep | PROPOSED |
| D-06 | 2026-11-25 | Scaler fitting population | **all nodes in training-range snapshots** / labelled training nodes only | all nodes (no labels used) | PROPOSED |
| D-07 | 2026-11-25 | Aggregate test-label counts in the Phase 2 dataset report | allow (counts per step only, already published in aggregate) / forbid | allow | PROPOSED |
| D-08 | 2026-11-25 | Low-FPR operating target | validation FPR ≤ 1% / ≤ 0.5% / other | 1% | PROPOSED |
| D-09 | 2026-11-25 | Bias inside the W_in/W_out transforms | none (a shared output bias) / per channel | none | PROPOSED |
| D-10 | 2026-11-25 | HPO budget | **20 trials (MVP)** / 40 (extended) | 20, revisited after the Phase 6 cost measurement | PROPOSED |
| D-11 | 2026-11-25 | Control hyperparameters | inherit from the parent model / tune separately | inherit (isolates the factor), with the limitation stated | PROPOSED |
| D-12 | 2026-11-25 | Optional E9 sub-experiments | E9a / E9b / E9c | E9b mandatory if D-03 = (b); E9a next; E9c last | PROPOSED |
| D-13 | 2026-11-25 | Dataset access | the user downloads from Kaggle manually / the user provides a Kaggle API token locally (never committed) | manual download into `data/raw/` | PROPOSED |
| D-14 | 2026-11-25 | Phase 0 docs language | English (the paper language) with the report in Turkish | English | APPLIED IN PHASE 0, REVERSIBLE |
