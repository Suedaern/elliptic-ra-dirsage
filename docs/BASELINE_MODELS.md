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

Phase 5 models (`dirsage_g`, `ra_dirsage`, `ri_dirsage_g`, `sp_dirsage`) are **not implemented**;
`config_for()` refuses them.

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
