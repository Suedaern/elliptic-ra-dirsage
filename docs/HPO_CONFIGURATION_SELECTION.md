# HPO Configuration Selection (FAZ 7A)

**Status: FINAL.** Immutable manifest `artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json`
(`manifest_sha256` `8d3a07e48bb0…`, written once by `research hpo-select`; grants no execution). **DEVELOPMENT /
HPO** selection only: it fixes one configuration per model for FAZ 7B and is not evidence about test performance.

## 1. Rule (frozen, D-90; unchanged in v1.0.2)

- Score S(c) = [AP(F1) + AP(F2) + AP(F3)] / 3, pooled validation AP per fold.
- A candidate is eligible only with all three folds completed and finite; incomplete folds are never averaged.
- Ties: candidates within 0.002 of the best are tied; fewer parameters, then lower learning rate, then lower
  candidate number. A model without an eligible candidate is SELECTION_FAILED (no automatic training).
- Selection policy hash `c268d62d…`; the selection code (`experiments/hpo_selection.py`) is byte-identical to v1.0.1.

## 2. Inputs

- 132 logical jobs, exactly one result each (`exactly_one_result_per_logical_job: true`): 131 original COMPLETED
  attempts and one validated recovery (J125, RA-DirSAGE GNN-C5 F2, J125_RECOVERY_REPORT.md).
- Every completed record passed cross-version provenance: the authority named in its campaign context is sealed, the
  job is in its allowlist, freeze record, source and environment fingerprints match that authority, and the job
  started before the authority's revocation (CROSS_VERSION_PROVENANCE_AUDIT.md).
- The manifest records the parent authorisation (`FAZ7A-HPO`, current hash `f1bf339a…`, issued `9b5e04e0…`), the
  continuation `FAZ7A-HPO-R2` (`4a6df359…`), freeze record v1.0.2 (`87af1817…`) and the compatibility record
  (`09a219a8…`).

## 3. Seven selected configurations

| Model | Selected | Raw highest | Mean AP | Configuration (hash) |
|---|---|---|---|---|
| RF | RF-C3 | RF-C3 | 0.6261 | 500 trees, max depth none, min samples leaf 5, max features sqrt, no class weight (`29be2221…`) |
| XGBoost | XGB-C2 | XGB-C2 | 0.6477 | max depth 8, learning rate 0.1, subsample 1.0, colsample 0.8, scale_pos_weight neg/pos ratio, ≤ 2,000 rounds, patience 50 (`dd62bbc2…`) |
| MLP | MLP-C6 | MLP-C6 | 0.4870 | hidden 64, 2 layers, dropout 0.5, lr 3e-3, weight decay 1e-4 (`3493a477…`) |
| GraphSAGE | GNN-C6 | GNN-C6 | 0.6254 | hidden 128, 2 layers, dropout 0.2, lr 3e-3, weight decay 0 (`fb730127…`) |
| Dir-SAGE | GNN-C6 | GNN-C6 | 0.6561 | as GraphSAGE GNN-C6 (`60cdfbfb…`) |
| Dir-SAGE-G | GNN-C6 | GNN-C6 | 0.6772 | as GraphSAGE GNN-C6 (`ccde67e7…`) |
| RA-DirSAGE | GNN-C6 | GNN-C6 | 0.6766 | as GraphSAGE GNN-C6 (`a1784848…`) |

Neural models keep the frozen limits (300 epochs, patience 25, AP-based checkpoint selection, TX, seed 42 for HPO).
Configuration hashes differ between the GNNs because the model identity is part of the configuration.

## 4. Tie-breaking decisions

No model had a tie: the runner-up was more than 0.002 below the best for all seven (smallest margin XGBoost,
0.0037: XGB-C2 0.6477 vs XGB-C6 0.6440; RA-DirSAGE 0.0047: GNN-C6 0.6766 vs GNN-C5 0.6719). The complexity and
learning-rate tie-breakers were therefore not used, and the raw highest candidate equals the selected one.

## 5. Inheritance and use

- Inheritance rules are copied unchanged from the frozen policy into the manifest (`inherited`).
- The F3 checkpoint of each selected configuration is the planned seed-42 reuse source; all seven are eligible
  (HPO_CHECKPOINT_REUSE_AUDIT.md).
- FAZ 7B has not started and needs explicit user approval.
