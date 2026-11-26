# Project Scope

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1).

## Research direction (D-01R)

**Reliability-aware directional message passing under temporal distribution shift and structural perturbations.**

Central question (a hypothesis): can reliability-conditioned directional aggregation reduce harmful neighbourhood
reliance in illicit transaction classification, under temporal distribution shift and synthetic structural
perturbations? Neither the harmfulness of the real topology nor the success of the proposed model is assumed.

## In scope

- Supervised binary node classification (illicit vs licit) on Elliptic, using per-snapshot directed graphs.
- **Mandatory models:**
  - RF and XGBoost (strong tabular baselines);
  - MLP (no-graph neural control);
  - GraphSAGE (undirected reference);
  - Dir-SAGE (directional reference);
  - Dir-SAGE-G (gated reference);
  - RA-DirSAGE (reliability-aware candidate);
  - RI-DirSAGE-G (reliability-input control).
- **Feature sets:** LOCAL (93 local features) and FULL (local + aggregated). No time index and no txId as inputs.
- **Evaluation:** chronological, with rolling-origin model selection (F1–F3). Final checkpoints are the F3 models; the test set (35–49) is locked.
- **Mandatory experiment groups** (EXPERIMENT_MATRIX.md):
  - LOCAL/FULL comparison;
  - topology-utility control (E2-TOPO);
  - controlled aggregation ablation (E3-AGG, E4-REL);
  - inference-time structural robustness (E5-ROB);
  - temporal robustness (E6-TEMP);
  - computational efficiency (S-COST);
  - descriptive gate analysis (S-GATE).
- **Core budget:** 225 training runs, including pilot, HPO and the capacity-matched control (Phase 1, D-31). Final approval follows the Phase 6 pilot measurements.

## Contributions (wording PENDING approval; NOVELTY_ASSESSMENT §3)

1. A controlled, test-locked empirical study of topology utility, direction, gating and reliability conditioning under temporal shift and structural perturbation (primary).
2. RA-DirSAGE as an **incremental** architectural combination (Dir-SAGE + node-wise channel mixing + label-free direction-specific proxies), tested against a reliability-input control.
3. An inference-time directed perturbation protocol and step-level statistics.
4. A descriptive analysis of gate behaviour.

## Optional (only with approval)

Logistic Regression, GCN, uniform fusion, parameter-matched control, dispersion proxy, loss comparison, depth,
unknown-node removal, time-index sensitivity, FULL robustness, larger HPO, more seeds.

## Out of scope

- Models: GAT, graph transformers, temporal GNNs, LSTM, graph autoencoders.
- Methods: pseudo-labelling; SMOTE in the GNN experiments; training-time corruption and adversarial training (unless approved).
- Other datasets: Elliptic++, Elliptic2, AMLworld, or any second dataset.
- Software: any frontend, API, dashboard or database; paid compute.
- Claims: real-time or entity-disjoint claims.
- Redistribution of dataset-derived artifacts (CC BY-NC-ND 4.0).

## Constraints

- **Hardware:** GTX 1650 (4 GB), i5-10300H, 16 GB RAM.
- **Environment:** a project-local venv will be created in Phase 1; not before.
- **Priorities:** academic correctness over speed or scores. Negative results are results.
