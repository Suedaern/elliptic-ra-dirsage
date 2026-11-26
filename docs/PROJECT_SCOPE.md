# Project Scope

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1, Phase 1 and Phase 1-R1).

## Working title (Phase 1-R1)

**Reliability-Aware Directional Graph Learning for Illicit Bitcoin Transaction Classification: A Leakage-Conscious
Evaluation of Structural Robustness.**

Central question (a hypothesis): using transaction-specific features that exclude the reported future address
aggregates, does reliability-conditioned directional aggregation improve classification and retain performance under
controlled structural perturbations? Neither the harmfulness of the real topology nor the success of the proposed model
is assumed.

## In scope

- Supervised binary node classification (illicit vs licit) on Elliptic, using per-snapshot directed graphs.
- **Mandatory models:**
  - RF and XGBoost (strong tabular baselines);
  - MLP (no-graph neural control);
  - GraphSAGE (undirected reference);
  - Dir-SAGE (directional reference);
  - Dir-SAGE-G (gated reference);
  - RA-DirSAGE (reliability-aware candidate);
  - RI-DirSAGE-G (reliability-input control);
  - SP-DirSAGE (shuffled-proxy control).
- **Feature sets (D-37):**
  - **TX (primary)**, the 21 transaction-specific features;
  - LOCAL and FULL (secondary benchmark).

  No time index and no txId as inputs.
- **Evaluation:** chronological partition performance on the published benchmark, with rolling-origin model selection
  (F1–F3). Final checkpoints are the F3 models; the test set (35–49) is locked.
- **Mandatory experiment groups** (EXPERIMENT_MATRIX.md):
  - TX HPO and main comparison;
  - topology utility (E2-TOPO);
  - aggregation and reliability ablations (E3-AGG, E4-REL, E4-SP);
  - inference-time structural robustness (E5-ROB);
  - chronological benchmark analysis (E6-TEMP);
  - feature-set sensitivity (E7-FS);
  - computational efficiency (S-COST);
  - descriptive gate analysis (S-GATE).
- **Core budget:** 260 training runs (Phase 1-R1, D-31R). Final approval follows the Phase 6 pilot measurements.

## Contributions (Phase 1-R1, D-37)

1. Reliability-conditioned directional aggregation as an **incremental** architectural adaptation.
2. A controlled evaluation of reliability-proxy placement and alignment (gate vs input; true vs shuffled alignment).
3. A structural robustness evaluation under synthetic graph perturbations.
4. A feature-set sensitivity analysis motivated by documented future-information leakage in Elliptic.

**Prohibited claims:**
- leakage-free evaluation, or complete elimination of dataset leakage;
- entity-disjoint generalisation;
- strict temporal generalisation;
- real-time AML detection;
- a first-ever architecture;
- state-of-the-art performance without comparable evidence;
- a causal interpretation of gate weights.

## Optional (only with approval)

Logistic Regression, GCN, uniform fusion, dispersion proxy, loss comparison, depth, unknown-node removal,
time-index sensitivity, LOCAL robustness, equal-budget secondary tuning, larger HPO, more seeds.

## Out of scope

- Models: GAT, graph transformers, temporal GNNs, LSTM, graph autoencoders.
- Methods: pseudo-labelling; SMOTE in the GNN experiments; training-time corruption and adversarial training (unless approved).
- Other datasets: Elliptic++, Elliptic2, AMLworld, or any second dataset.
- Software: any frontend, API, dashboard or database; paid compute.
- Claims: see the prohibited-claims list above.
- Redistribution of dataset-derived artifacts (CC BY-NC-ND 4.0).

## Constraints

- **Hardware:** GTX 1650 (4 GB), i5-10300H, 16 GB RAM.
- **Environment:** project-local venv (Phase 1; ENVIRONMENT_SETUP).
- **Priorities:** academic correctness over speed or scores. Negative results are results.
