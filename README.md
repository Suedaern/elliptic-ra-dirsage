# elliptic-adaptive-gnn

**Working title (EN):** Temporal Robustness and Direction-Aware Adaptive Graph Learning for Illicit Transaction Detection in Financial Networks
**Working title (TR):** Finansal Ağlarda Yasa Dışı İşlem Tespiti için Zamansal Dayanıklılık ve Yön Duyarlı Adaptif Çizge Öğrenimi

> **Status: PHASE 0 (research design), DRAFT / PENDING_APPROVAL.**
> No code, no dataset, no experiments yet. Every protocol in `docs/` and `configs/` is a draft until the user approves it.

## What this project is

A graduate AI course project that will become an IEEE-format conference paper. The task is
**supervised binary node classification** on the Elliptic Bitcoin transaction graph
(positive class = illicit, negative = licit, unknown nodes excluded from loss and metrics).

The project is a test-locked, controlled empirical study. It asks:

- whether graph learning helps beyond strong tabular baselines under a chronological split (RQ1);
- where any gain comes from: local features, pre-aggregated features, or message passing (RQ2);
- whether modelling edge direction separately helps (RQ3);
- whether node-wise gating of self/incoming/outgoing channels helps (RQ4);
- how models degrade over time (RQ5), with class-imbalance handling (RQ6) and at what cost (RQ7).

The novelty assessment (`docs/NOVELTY_ASSESSMENT.md`) found that the direction-aware model is already
published (Dir-SAGE, Rossi et al., 2023) and that node-wise softmax channel mixing exists (ACM-GNN,
Luan et al., 2022). The proposed gated model is therefore positioned as an **incremental architectural
adaptation** inside a **controlled empirical study**, pending user approval.

## Documentation map

| File | Content |
|---|---|
| `docs/PROJECT_SCOPE.md` | Scope, contributions (as re-assessed), out-of-scope items |
| `docs/ENVIRONMENT_REPORT.md` | Verified hardware/software audit |
| `docs/LITERATURE_REVIEW.md` | Verified sources with per-paper notes |
| `docs/NOVELTY_ASSESSMENT.md` | Novelty matrix and recommended framing |
| `docs/RESEARCH_PROTOCOL.md` | RQs, hypotheses, splits, test lock, leakage, fairness |
| `docs/DATASET_SPECIFICATION.md` | Dataset facts, feature sets, unknown-node policy, integrity checks |
| `docs/MODEL_DESIGN.md` | The eight model families and the controls |
| `docs/EXPERIMENT_MATRIX.md` | Experiment groups, run counts, MVP vs extended scope |
| `docs/STATISTICAL_ANALYSIS_PLAN.md` | Metrics, undefined-metric policy, temporal block bootstrap |
| `docs/THREATS_TO_VALIDITY.md` | Risk register |
| `docs/REPRODUCIBILITY.md` | Metadata, ledger, artifact policy |
| `docs/PHASE_PLAN.md` | Phases 0 to 11 |
| `docs/ACCEPTANCE_CRITERIA.md` | Acceptance criteria for every phase |
| `docs/DECISION_LOG.md` | Decisions made or pending |
| `docs/ERRATA.md` | Protocol deviations and errors |
| `docs/PHASE_0_REPORT.md` | Phase 0 completion report |
| `configs/protocols/research_protocol_draft.yaml` | Machine-readable protocol draft |
| `configs/experiments/experiment_matrix_draft.yaml` | Machine-readable experiment matrix draft |

## Ground rules

- The final test set (time steps 35 to 49) stays locked until a separate, explicit user approval (Phase 9).
- Each phase starts only with user approval.
- No remote Git operations.
