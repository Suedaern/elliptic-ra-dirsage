# Model Interface and Data Contract (Phase 4)

All baselines, and the Phase 5 models later, implement one contract:

    model = make_baseline(config)        # typed config: RFConfig | XGBConfig | MLPConfig | GNNConfig
    info  = model.fit(fold)              # dict: fit population, class weights, best epoch/iteration, hashes
    pred  = model.predict(fold, split)   # PredictionSet; split in {"train", "val"}
    model.complexity()                   # dict: parameters or tree statistics

Every `fit` and `predict` first calls `assert_fold_allowed(fold)`: in Phase 4 only synthetic folds pass
(TEST_ACCESS_POLICY §8).

## 1. `SnapshotData`

One time step: `step`, `split`, `tx_ids`, `x`, `edge_index` (directed, `[source; target]`, local indices) and
`labels` (1 illicit, 0 licit, −1 unknown). Construction validates:

- `split` must be `train` or `val`; `test` raises `TestAccessDenied`;
- consistent shapes;
- strictly increasing transaction IDs (node identity is explicit and no row-order assumption is made);
- labels in {−1, 0, 1};
- edge endpoints inside the snapshot;
- finite features.

## 2. `FoldData`

A fold's snapshots plus provenance.

- **Fields:** `fold`, `feature_set`, `snapshots`, `provenance` ∈ {synthetic, development}, `provenance_id`,
  `dataset_manifest_sha256`, `graph_artifact_root`, `preprocessing_hash`.
- **Synthetic folds:** must have a `synthetic:` ID and **no** dataset hash or graph artifact root, so a real fold
  cannot pass as synthetic through this API.
- **Development folds:** must carry both the dataset hash and the graph artifact root.
- **Checks:** duplicate steps and inconsistent feature dimensions are refused.
- **Helpers:**
  - `labeled_xy(split)` returns the tabular fit population (labelled nodes only);
  - `population_hash(split)` hashes step, transaction IDs and labels, and is written into checkpoints.

No adapter from the Phase 3 development graph artifacts to `FoldData` exists yet. It is not needed until real
training is authorised (Phase 6 onwards).

## 3. `PredictionSet`

Scores for (snapshot, transaction) pairs: `model_id`, `seed`, `fold`, `feature_set`, `score_type` (probability or
logit), `steps`, `node_ids`, `labels`, `scores`, `meta`. Positive class = illicit. Validation:

- non-empty;
- equal lengths;
- finite scores;
- valid labels;
- probabilities in [0, 1];
- unique (step, node) pairs.

Unknown-label rows are kept in the set, so the evaluated population is explicit, and are filtered by every metric
(EVALUATION_METRICS.md).

## 4. Alignment

`align_predictions(a, b)` fails closed unless both sets cover exactly the same (step, node) population with equal
labels. Row order may differ. The paired bootstrap (`PairedBundle`) applies the same check across all models and
seeds.

## 5. Prediction artifacts

`save_predictions` / `load_predictions` (`evaluation/predictions.py`) use one `.npz` file (`allow_pickle=False`)
with embedded JSON metadata:

- identifiers: experiment ID, run ID, model, seed, fold, feature set, split, score type;
- references and hashes: threshold reference, checkpoint hash, dataset manifest hash, graph artifact hash,
  preprocessing hash;
- context: perturbation condition, synthetic flag, row count.

Files are never overwritten. Loading verifies the expected SHA-256 and any expected metadata fields. Prediction
files are restricted data (they encode labels) and are git-ignored (`artifacts/**/*.npz`).
