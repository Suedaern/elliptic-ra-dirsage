# Final Scientific Analysis (FAZ 10)

Status: complete. Scope: the single locked test evaluation FAZ9-FINAL (steps 35–49) analysed under protocol v1.0.6
with the frozen Method D. Only stored, hash-verified artifacts were used (670 prediction records, metric records,
labels and metadata); no training, HPO, inference, graph or perturbation generation took place, and the test loader
was not reopened. All inference is exploratory (STATISTICAL_ANALYSIS_PLAN.md §17); "favours" describes the sign of a
point estimate.

## 1. Data and design

Elliptic Bitcoin dataset (temporal split; T01): training F3 steps 1–28, validation 29–34, locked test 35–49 with
16,670 labelled nodes (1,083 illicit, prevalence 0.065; per step 2–239 illicit) and 50,834 unknown-label nodes
excluded from metrics. Ten model arms on TX (RF, XGBoost, MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE and the
controls RI-DirSAGE-G, SP-DirSAGE, uniform Dir-SAGE), seven on LOCAL and FULL, GraphSAGE / Dir-SAGE on the E2 rewired
graph, six graph models under P1 / P2 (3 levels × 3 realisations); five training seeds each; frozen thresholds from
clean F3 validation. Architectures and selected configurations: T02, T03.

## 2. Clean performance (TX primary; T04, F01)

| Model | Pooled AP (SD) | Macro AP | ROC-AUC |
|---|---|---|---|
| RF | 0.5078 (0.0040) | 0.3849 | 0.8554 |
| SP-DirSAGE | 0.4756 (0.0417) | 0.3136 | 0.7818 |
| Dir-SAGE-G | 0.4636 (0.0653) | 0.3129 | 0.7878 |
| RA-DirSAGE | 0.4072 (0.0829) | 0.2876 | 0.7694 |
| MLP | 0.4061 (0.1391) | 0.3338 | 0.7867 |
| RI-DirSAGE-G | 0.3878 (0.0693) | 0.2689 | 0.7609 |
| Dir-SAGE | 0.3811 (0.0370) | 0.2760 | 0.7574 |
| XGBoost | 0.3417 (0.1352) | 0.3192 | 0.8058 |
| Uniform Dir-SAGE | 0.3068 (0.0481) | 0.2450 | 0.7350 |
| GraphSAGE | 0.2872 (0.0633) | 0.2573 | 0.7837 |

SD is seed variability. Rankings by seed-mean pooled AP have no ties. RF is the most stable model; XGBoost and MLP
are bimodal across seeds.

## 3. Primary family (PF1–PF8; PF1_PF8_RESULTS.md)

Four contrasts have intervals that exclude zero at every block length: PF3 (directionality, +0.094), PF4 (gating,
+0.083), PF5 (RA − Dir-SAGE-G, −0.056) and PF8 (RA − SP, −0.068). PF1, PF2, PF6 and PF7 cover zero. Seed agreement is
complete only for PF3 (5/5); PF4 3/5, PF5 2/5, PF8 1/5 positive. Holm bookkeeping values: PF5 0.002, PF8 0.032, PF3
0.14, PF4 0.17, others 1.0 — reported, not used for decisions.

## 4. Secondary and descriptive analyses

- **Validation vs test (T06, F04).** Every model loses AP from validation to test (−0.105 RF to −0.461 GraphSAGE);
  the validation ranking does not transfer (Dir-SAGE 1st → 5th, RF 6th → 1st among the seven HPO models).
- **Topology (T07, F05).** PF2 −0.046 (GraphSAGE); Dir-SAGE real − rewired +0.124 (5/5, interval
  [−0.047, +0.240]). One realisation, achieved rewiring 0.9909 (test).
- **Fusion and proxies (T08, T09, F06).** Learned gating vs uniform fusion +0.157 (5/5); proxy ablations as in §3.
- **Robustness (T10, T11, F07–F09).** 18/18 conditions ACHIEVED; 60/60 nominal RDA records. P1 RDA: Dir-SAGE-G
  0.0071, SP 0.0103, RA 0.0205, GraphSAGE 0.0217, RI 0.0251, Dir-SAGE 0.0380. P2 RDA: GraphSAGE 0.0300, RI 0.0475,
  Dir-SAGE-G 0.0484, SP 0.0496, RA 0.0515, Dir-SAGE 0.0556. Worst-condition AP (SAP, six conditions): SP 0.3836,
  Dir-SAGE-G 0.3759, RA 0.3144, RI 0.2937, Dir-SAGE 0.2778, GraphSAGE 0.2331. Lower RDA alone is not superiority:
  GraphSAGE has low P2 RDA at the lowest AP level. Four per-seed RDA values are negative (P1) and kept.
- **Temporal (T14, F10, F11).** Mean per-step AP drops from steps 35–42 to 43–49 for every model (degradation 0.32–0.59
  for the seven HPO models; RF 0.658 → 0.073). Theil–Sen slopes are negative (descriptive).
- **Feature sets (T05, F02, F03).** RF / XGBoost gain about +0.27 / +0.39 from TX to LOCAL; GNN gains are smaller and
  FULL is below LOCAL for all GNNs and MLP. Kendall τ: TX–LOCAL 0.238, TX–FULL 0.143, LOCAL–FULL 0.143. Under the
  validation rule, the LOCAL / FULL PF1 analogue (Dir-SAGE vs RF) favours RF (−0.216 / −0.435, 0/5).
- **Thresholds (T15, F12).** At the frozen default threshold the GNNs have FPR 0.08–0.19; the low-FPR threshold
  (target 0.01) gives realised FPR 0.003–0.027. Thresholds were not re-optimised.
- **Gates (F13).** 405 gate records; the self channel has the largest mean weight in every learned-gate summary (TX clean: 0.51–0.73 by
  model and layer; uniform fusion 0.42, equal weights over the available channels); P2 leaves availability patterns
  unchanged; descriptive only (FINAL_TEST_GATE_DIAGNOSTICS.md).
- **Costs (T16, F16).** Existing FAZ 7B / 8 / 9B profiling only; gated GNNs ≈ 12 ms model-only latency on F3
  validation, RF 670 ms end-to-end. No new benchmark.

## 5. Limitations (T17)

Coverage of the bootstrap intervals not validated; randomization valid only for the sharp null; five seeds and 15
test steps; one dataset and one temporal split; one E2 realisation (≈ 99 % rewired); TX not proven leakage-free and
LOCAL / FULL contain post-period aggregates; entity overlap not auditable (no identifiers), so evaluation is not
entity-disjoint; post-43 support 2–56 illicit nodes per step; hierarchical seed bootstrap and shift measures not
executed.

## 6. Conclusions (exploratory)

On the locked Elliptic test period, directional aggregation and learned gating were associated with higher AP for
GraphSAGE-type models on TX, but no GNN exceeded the strongest tabular model (RF), and the proposed reliability-aware
gate (RA-DirSAGE) did not improve on its gated or shuffled-proxy controls and was not more robust under structural
perturbation. All models degrade strongly after step 43. These are exploratory findings from one dataset; they are
not confirmatory, causal or general claims (SCIENTIFIC_CLAIM_AUDIT.md).
