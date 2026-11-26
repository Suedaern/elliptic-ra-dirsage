# Class Imbalance Policy (Phase 4)

Principle: each model uses **one** imbalance mechanism. Its statistics come from the **labelled training nodes of
the current fold only**: no validation or test labels, and no unknown nodes. Sample weights are never combined with
class weights (no double weighting).

| Model | Mechanism | Values | Source of n_pos / n_neg |
|---|---|---|---|
| RF | `class_weight` | None or `balanced_subsample` (HPO dimension, EXPERIMENT_MATRIX §3) | scikit-learn, from the fit labels (training only) |
| XGBoost | `scale_pos_weight` | 1 (`none`) or n_neg/n_pos (`neg_pos_ratio`) (HPO dimension) | labelled training nodes |
| MLP / GraphSAGE / Dir-SAGE | BCEWithLogits `pos_weight` | n_neg/n_pos (fixed, not tuned) | labelled training nodes |

- No oversampling, undersampling or synthetic minority samples.
- The values used are written to `fit_info` (`class_weight`, `scale_pos_weight`, `pos_weight`, `n_pos`, `n_neg`,
  `sample_weights: None`) and so reach the checkpoint metadata and the ledger.
- **Sentinels:**
  - M3: changing validation labels leaves `pos_weight` and `scale_pos_weight` unchanged.
  - M13: the training population hash and the class weights are unchanged after a validation-label mutation.
- **Thresholds:** imbalance also matters for threshold-dependent metrics. Thresholds are chosen on validation
  predictions only (THRESHOLD_SELECTION.md). AP, the primary metric, does not depend on a threshold.
