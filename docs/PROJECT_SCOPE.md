# Project Scope

Status: **DRAFT / PENDING_APPROVAL**.

## In scope

- Supervised binary node classification (illicit vs licit) on the Elliptic Bitcoin transaction graph.
- Directed per-snapshot graphs; unknown nodes used for message passing only.
- Eight model families: LR, RF, XGBoost, MLP, GCN, GraphSAGE, Dir-SAGE (Direction-Aware GraphSAGE), and a gated Dir-SAGE.
  Controls: uniform fusion, parameter-matched, in-only and out-only.
- Chronological evaluation with a locked test period (steps 35–49) and rolling-origin validation.
- Ablations: topology (real vs degree-preserving randomised directed graph), feature set (LOCAL vs FULL), direction, gating, loss.
- Temporal robustness analysis, cost profiling, descriptive gate analysis.
- An IEEE conference-format paper and a reproducibility package.

## Contributions (as re-assessed in NOVELTY_ASSESSMENT.md; final wording PENDING user approval)

1. **C2 + C3 (primary):** a controlled, test-locked empirical study separating the contributions of feature sources,
   directed topology and direction under temporal shift, against strong tabular baselines.
2. **C1 (secondary, reframed):** a capacity-controlled evaluation of an incremental adaptation, namely node-wise gating
   of Dir-SAGE's self/in/out channels (an ACM-style mixing over direction channels).
3. **C4 (tertiary):** a descriptive analysis of the learned gates.
4. **Methodology:** temporal-block uncertainty, an undefined-metric policy, validation-frozen operating points.

## Out of scope (unless the user approves otherwise)

GAT, graph transformers, temporal GNNs (EvolveGCN etc.), LSTM, graph autoencoders. Pseudo-labelling or label
propagation. SMOTE in the GNN experiments. Elliptic++ / Elliptic2 / AMLworld. Unsupervised anomaly detection. Any
frontend, REST API, dashboard, database or mobile app. Paid APIs or cloud compute. Claims of real-time detection.

## Constraints

- Hardware: GTX 1650 (4 GB), i5-10300H, 16 GB RAM (verified; ENVIRONMENT_REPORT.md).
- Academic correctness over speed and scores. Negative results are valid results.
