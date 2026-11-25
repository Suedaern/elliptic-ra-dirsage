# elliptic-adaptive-gnn

**Working title (EN):** Temporal Robustness and Direction-Aware Adaptive Graph Learning for Illicit Transaction Detection in Financial Networks
**Working title (TR):** Finansal Ağlarda Yasa Dışı İşlem Tespiti için Zamansal Dayanıklılık ve Yön Duyarlı Adaptif Çizge Öğrenimi

> **Status: PHASE 0-R1 (research design revision), DRAFT / PENDING_APPROVAL.**
> No dataset, no model code, no experiments yet. All protocols are drafts until the user approves them.

## What this project is

A graduate AI course project, to be written up as an IEEE-format conference paper.

- **Task:** supervised binary node classification on the Elliptic Bitcoin transaction graph. The positive class is illicit; unknown nodes are excluded from the loss and the metrics.
- **Research direction:** reliability-aware directional message passing under temporal distribution shift and structural perturbations.
- **Research questions:**
  - **RQ1** topology utility beyond local and precomputed features;
  - **RQ2** directional and gated aggregation;
  - **RQ3** reliability-conditioned gating versus a reliability-input control;
  - **RQ4** inference-time structural robustness;
  - **RQ5** temporal robustness.
- **Models:** RF, XGBoost, MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE (working name) and the RI-DirSAGE-G control.
- **Novelty position:**
  - Dir-SAGE is an existing method (Rossi et al., 2023).
  - Dir-SAGE-G and RA-DirSAGE are incremental combinations of existing mechanisms.
  - The main contribution is the controlled, test-locked evaluation (docs/NOVELTY_ASSESSMENT.md).

## Data licence

The Elliptic Data Set is distributed on Kaggle under **CC BY-NC-ND 4.0**, according to Kaggle's public API metadata
(user confirmation pending; docs/DATASET_SPECIFICATION.md §2). Raw data, processed data and dataset-derived
artifacts are **not** redistributed in this repository. The licence for this repository's source code is a separate
decision (not yet chosen).

## Documentation map

| File | Content |
|---|---|
| `docs/PROJECT_SCOPE.md` | Scope, contributions, optional and out-of-scope items |
| `docs/ENVIRONMENT_REPORT.md` | Hardware/software audit and the Phase 1 installation plan |
| `docs/LITERATURE_REVIEW.md` | 44 sources with verification levels |
| `docs/NOVELTY_ASSESSMENT.md` | Novelty matrix and safe contribution claims |
| `docs/RELATED_METHODS_COMPARISON.md` | Feature-by-feature comparison of RA-DirSAGE with its closest methods |
| `docs/RESEARCH_PROTOCOL.md` | RQs, hypotheses, splits, test lock, leakage, fairness |
| `docs/DATASET_SPECIFICATION.md` | Dataset facts, licence, feature sets, entity-overlap limits |
| `docs/MODEL_DESIGN.md` | Model equations, reliability proxies, controls |
| `docs/STRUCTURAL_ROBUSTNESS_PROTOCOL.md` | Inference-time perturbation protocol (P1, P2) |
| `docs/EXPERIMENT_MATRIX.md` | Experiment groups and the training/evaluation budget |
| `docs/STATISTICAL_ANALYSIS_PLAN.md` | Metrics, primary family PF1–PF7, hierarchical bootstrap |
| `docs/THREATS_TO_VALIDITY.md` | Risk register |
| `docs/REPRODUCIBILITY.md` | Metadata, ledger, artifact policy |
| `docs/PHASE_PLAN.md` · `docs/ACCEPTANCE_CRITERIA.md` | Phases and their acceptance criteria |
| `docs/DECISION_LOG.md` · `docs/ERRATA.md` | Decisions and deviations |
| `docs/PHASE_0_REPORT.md` · `docs/PHASE_0_R1_REPORT.md` | Phase reports |
| `configs/protocols/research_protocol_draft.yaml` · `configs/experiments/experiment_matrix_draft.yaml` | Machine-readable drafts |
| `scripts/validate_docs.py` | Documentation consistency validator (`python scripts/validate_docs.py`) |

## Ground rules

- The final test set (time steps 35 to 49) stays locked until a separate, explicit user approval (Phase 9).
- Each phase starts only with user approval.
- No remote Git operations.
