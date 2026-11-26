# Baseline Models (Phase 4)

Status: **implemented; exercised on synthetic data only.** No baseline has been fitted or evaluated on the
Elliptic dataset. Real-data fitting, inference, HPO, pilots and the final test are denied by the training
authorisation guard (TEST_ACCESS_POLICY §8).

Code: `src/elliptic_gnn/models/` (configuration `config.py`, data contract `data.py`, models `baselines.py`,
networks `gnn/networks.py`, accounting `describe.py`). Architecture source: MODEL_DESIGN §2–§3. Search spaces:
EXPERIMENT_MATRIX §3.

## 1. Overview

| ID | Family | Input | Graph view | Imbalance handling (CLASS_IMBALANCE_POLICY.md) | Early stopping |
|---|---|---|---|---|---|
| `rf` | scikit-learn `RandomForestClassifier` | labelled training nodes' features | none | `class_weight` ∈ {None, balanced_subsample} (HPO) | none (500 trees) |
| `xgb` | XGBoost `XGBClassifier`, `binary:logistic`, `hist` | labelled training nodes' features | none | `scale_pos_weight` ∈ {1, n_neg/n_pos} (HPO) | validation `aucpr`, boosting rounds |
| `mlp` | PyTorch | node features | none | BCE `pos_weight` = n_neg/n_pos | validation AP (TRAINING_ENGINE.md) |
| `sage` | PyTorch + PyG `SAGEConv` | node features + edges | undirected (D-53) | BCE `pos_weight` | validation AP |
| `dirsage` | PyTorch + `DirSAGEConv` | node features + edges | directed | BCE `pos_weight` | validation AP |

Phase 5 models (`dirsage_g`, `ra_dirsage`, `ri_dirsage_g`, `sp_dirsage`, optional `dirsage_uniform`) are
implemented in Phase 5 (PROPOSED_ARCHITECTURE.md, CONTROLLED_ABLATION_MODELS.md); `config_for()` builds a
`DirectionalConfig` for them. The Phase 4 baselines below are unchanged, except XGBoost's early-stopping metric
(§4, D-63).

## 2. Shared neural skeleton (MODEL_DESIGN §2)

    x -> Linear(d_in, d_h) -> ReLU -> [Dropout -> layer_l -> ReLU] x L -> Dropout -> Linear(d_h, 1) -> logit

L = 2. The forward pass returns one logit per node. The sigmoid is applied only when probabilities are produced.

- **MLP:** `layer_l` = Linear(d_h, d_h). The MLP ignores any edge index passed to it (tested).
- **GraphSAGE:** `layer_l` = `SAGEConv(d_h, d_h, aggr="mean", root_weight=True)` on the undirected view:
  h′_v = W_nb · mean_{u ∈ N(v)} h_u + b + W_self · h_v. It has one bias and no self-loops. An isolated node's
  neighbour mean is 0. The test compares the layer against this formula on a path graph with an isolated node.
- **Dir-SAGE:** `layer_l` = `DirSAGEConv`: h′_v = W_self h_v + b + W_in · mean_{u→v} h_u + W_out · mean_{v→w} h_w.
  - Fixed sum fusion: no gate and no reliability proxies.
  - W_in and W_out have no bias (D-09).
  - An empty in- or out-neighbourhood contributes the zero vector, never NaN.
  - Tests check orientation on a → b → c (b sees a as in-neighbour and c as out-neighbour), that reversing all
    edges swaps the two channels exactly, mean rather than sum aggregation, and the isolated-node output.

## 3. Trainable parameters per message-passing layer (d = hidden width)

| Model | Per layer | d = 64 | d = 128 |
|---|---|---|---|
| MLP hidden layer | d² + d | 4,160 | 16,512 |
| GraphSAGE | 2d² + d | 8,256 | 32,896 |
| Dir-SAGE | 3d² + d | 12,352 | 49,280 |

Total parameters = 2 × per-layer + (d_in·d + d) input + (d + 1) output. `elliptic-gnn models describe <id>` prints
the totals for TX (d_in = 21), LOCAL (93) and FULL (165). For TX and d = 64 the totals are 9,793 (MLP), 17,985 (GraphSAGE) and 26,177 (Dir-SAGE).
Parameter counts are reported as computational context. Neural models are **not** parameter-matched to each other.
Tree models report tree statistics instead (depth, leaves, rounds used), which are not comparable to parameter
counts.

## 4. Tabular details

- **Fit population:** labelled training nodes only (labels 0/1). Unknown nodes are never part of a supervised fit,
  and a fit with an unknown or single-class label vector is refused.
- **Positive class:** the probability column is the index of class 1 in `classes_`. It is looked up, never
  assumed, so it is correct even if the class order changes.
- **XGBoost:**
  - `eval_set` is the fold's labelled validation nodes, and never test nodes.
  - **Early stopping (Phase 5, D-63):** default `eval_metric = "sklearn_ap"`. A custom metric computes the
    exact scikit-learn AP of the transformed probability of label 1 on the validation set, and the
    `ExactAPEarlyStopping` callback stops on the exact values (XGBoost's own log rounds custom metrics to 6
    significant digits). Improvement means AP > best (ties keep the earlier round); `best_iteration` and
    `best_score` are booster attributes, so `predict_proba` uses trees 0..best_iteration and the values survive
    UBJSON. Verified on synthetic data: maximisation, positive-class semantics, exact agreement of the recorded
    best score with sklearn AP of the predictions, best iteration, prediction range and checkpoint round trip.
    `eval_metric = "aucpr"` (Phase 4 behaviour) stays selectable.
  - `best_iteration` is recorded.
  - The device is explicit (`cpu` or `cuda`). If CUDA was requested and the fitted booster reports another device,
    the fit fails (§6).
- **RF:** 500 trees; `n_jobs` and `random_state` come from the config.

## 5. Search spaces (EXPERIMENT_MATRIX §3)

`SEARCH_SPACES` in `config.py`; `check_in_search_space()` refuses any other dimension or value.

| Model | Dimensions and values | Status |
|---|---|---|
| RF | max_features {sqrt, 0.3}, min_samples_leaf {1, 5}, class_weight {None, balanced_subsample} | as approved |
| MLP / GraphSAGE / Dir-SAGE | hidden {64, 128}, lr {1e-3, 3e-3}, dropout {0.2, 0.5}; weight_decay 5e-4; L = 2 | as approved |
| XGBoost | max_depth {3, 4, 6, 8}, learning_rate {0.03, 0.05, 0.1}, subsample {0.7, 0.85, 1.0}, colsample_bytree {0.6, 0.8, 1.0}, scale_pos_weight policy {none, neg_pos_ratio} | **value lists PROPOSED (D-56)**; the approved protocol names only the dimensions; frozen in Phase 6 |

Maximum epochs (200), patience (20), XGBoost maximum rounds (2000) and early-stopping rounds (50) are
**placeholders** until the Phase 6 freeze.

## 6. Device policy

- No silent fallback. A CUDA request without a usable GPU raises `TrainingFailureError`, and a CUDA out-of-memory
  error is not caught or retried with a smaller batch.
- **XGBoost and CUDA in this environment:** the pinned `xgboost==3.4.1` wheel is built for CUDA 13.3, but the
  installed driver (552.44) supports CUDA 12.4. XGBoost then switches to CPU and emits only a warning.
  - The baseline reads the device from the fitted booster's configuration and raises
    `TrainingFailureError("XGBoost fell back from CUDA ...")`.
  - **XGBoost therefore runs on CPU only** in this environment (T36). Changing the XGBoost build would be a
    dependency change and needs user approval.
- RF has no GPU path.

## 7. Complexity metadata

`complexity()` reports:

- RF: trees, mean and maximum fitted depth, total leaves.
- XGBoost: maximum rounds, `best_iteration`, trees used, depth.
- Neural models: total and message-passing parameters, hidden width, layers, graph input.

Checkpoint sizes, inference latency and peak memory are recorded by the synthetic runner (RESOURCE_PROFILING §6).

## 8. Per-model formulation, references, known limitations and differences from published architectures

References are only the verified entries of LITERATURE_REVIEW.md and the library implementations. The original RF
and XGBoost papers are not yet entries in the literature review. They are cited here by library only, and will be
added with verification in the paper phase.

### 8.1 Random Forest (`rf`)

- **Formulation:** an ensemble of T = 500 CART trees, each grown on a bootstrap sample with `max_features`
  candidate features per split. ŷ(x) = (1/T) Σ_t p_t(class 1 | x), where p_t is the class-1 fraction in the leaf
  of tree t.
- **Reference:** scikit-learn `RandomForestClassifier` (pinned version, ENVIRONMENT_REPORT.md). L04 is the
  Elliptic-context motivation for tree models.
- **Known limitations:**
  - no graph information;
  - leaf-fraction probabilities are not calibrated (AP is rank-based and unaffected, but thresholded metrics are
    affected);
  - pickle checkpoints (T35);
  - `class_weight` is a tuned dimension, so its effect is confounded with other HPO choices.
- **Differences from common use:** none in the algorithm. Elliptic-specific choices are the TX feature set,
  labelled-only fit and fold-local data.

### 8.2 XGBoost (`xgb`)

- **Formulation:** additive boosted trees F_M(x) = Σ_m f_m(x) fitted to the logistic loss with second-order
  updates; p = σ(F_M(x)). `scale_pos_weight` multiplies the loss of positive examples. Early stopping keeps the
  round with the best validation `aucpr`.
- **Reference:** XGBoost `XGBClassifier` (pinned 3.4.1). L04 motivates gradient-boosted trees on Elliptic.
- **Known limitations:**
  - XGBoost's `aucpr` is its own precision–recall area estimate and is **not identical** to scikit-learn AP. Since
    Phase 5 the default early-stopping metric is the exact scikit-learn AP (§4, D-63); `aucpr` remains an option;
  - validation data are reused for early stopping, model selection and thresholds (the same reuse applies to every
    model);
  - **CPU only in this environment** (§6, T36);
  - the value lists are PROPOSED (D-56).
- **Differences:** none in the algorithm. `hist` tree method; no sample weights.

### 8.3 MLP (`mlp`)

- **Formulation:** h⁰ = ReLU(W₀x + b₀); h^l = ReLU(W_l · Dropout(h^{l−1}) + b_l) for l = 1, 2;
  logit = w·Dropout(h²) + c.
- **Reference:** the graph-free control of MODEL_DESIGN §2. It has the same skeleton as the GNNs, with each
  message-passing layer replaced by a Linear layer.
- **Known limitations:** no graph information (by design); epochs and patience are placeholders (D-56).
- **Differences:** none intended. The MLP is defined by this project as a matched control, not taken from a
  publication.

### 8.4 GraphSAGE (`sage`)

- **Formulation:** h_v^l = ReLU(W_self^l · h_v^{l−1} + W_nb^l · mean_{u ∈ N(v)} h_u^{l−1} + b^l), with N(v) the
  neighbours in the undirected view. Empty neighbourhoods give a zero mean.
- **Reference:** L13 (Hamilton, Ying & Leskovec, 2017), mean aggregator; implemented with PyG `SAGEConv`.
- **Differences from the published architecture:**
  - **full neighbourhoods**, no neighbour sampling (snapshots are small);
  - **no L2 normalisation** of the embeddings;
  - a separate sum of the self and neighbour transforms (`root_weight`), which is equivalent to the paper's
    concatenation followed by one linear map;
  - an extra input projection Linear(d_in, d_h) and a linear output head;
  - transductive training per snapshot union rather than the paper's inductive minibatch setting;
  - the undirected view (direction discarded, D-53).
- **Known limitations:**
  - direction information is lost;
  - the mean aggregator is degree-insensitive;
  - isolated nodes behave like an MLP on their own features (no neighbour signal).

### 8.5 Dir-SAGE (`dirsage`)

- **Formulation:** h_v^l = ReLU(W_self h_v + b + W_in · mean_{u→v} h_u + W_out · mean_{v→w} h_w), the
  row-normalised form of L17's `X Ω + D_out⁻¹ A X W_out + D_in⁻¹ Aᵀ X W_in`.
- **Reference:** L17 (Rossi et al., 2023, Dir-GNN / Dir-SAGE); own `DirSAGEConv` built on PyG `scatter`.
- **Differences from the published architecture:**
  - **fixed sum fusion**: L17 combines the directions with a scalar α grid-searched over {0, 0.5, 1}; here both
    channels have free weights, so the relative scale is learned. This equals α = 0.5 up to reparametrisation,
    though not exactly under weight decay;
  - **no jumping knowledge**;
  - no bias in W_in/W_out (D-09);
  - input projection and output head as in §2;
  - L = 2 and the shared hyperparameter grid.
- **Known limitations:**
  - a node without in- (or out-) neighbours receives a zero channel, which the model cannot distinguish from a
    neighbour mean that happens to be 0. There is no availability mask; masks are what the Phase 5 reliability
    models add;
  - about 1.5× the message-passing parameters of GraphSAGE (§3);
  - no adaptive per-node weighting (by design: that is RA-DirSAGE's contribution, MODEL_DESIGN §4).
