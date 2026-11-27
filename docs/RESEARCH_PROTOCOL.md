# Research Protocol

Status: **FROZEN — protocol v1.0.0 (FAZ 6C, 2026-11-27)**. The machine-readable mirror is
`configs/protocols/research_protocol_v1.0.0.yaml`, and the policies are in `configs/protocols/protocol_policies_v1.0.0.yaml`.
Both are bound by `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0.json` (PROTOCOL_FREEZE). History: revised
in Phase 0-R1, Phase 1 and Phase 1-R1 as DRAFT / PENDING_APPROVAL; the 0.4.0-draft mirror
`configs/protocols/research_protocol_draft.yaml` is kept unchanged. §11 lists what FAZ 6C froze.

**Working paper title (Phase 1-R1):** *Reliability-Aware Directional Graph Learning for Illicit Bitcoin Transaction
Classification: A Leakage-Conscious Evaluation of Structural Robustness.*

## 1. Problem formulation and claim scope

Each time step t ∈ {1, …, 49} gives a directed snapshot G_t = (V_t, E_t, X_t). No edges cross time steps (L01;
verified in Phase 2). Labels y_v ∈ {0 = licit, 1 = illicit} exist for a subset of nodes. The rest are unknown, and
unknown labels are **never treated as negative labels**.

**Task:** supervised binary node classification. Train on the labelled nodes of earlier snapshots and evaluate on the
labelled nodes of later snapshots.

**Central question (a hypothesis, not a premise):** using transaction-specific features that exclude the reported
future address aggregates, can reliability-conditioned directional aggregation improve illicit-transaction
classification and retain performance under controlled structural perturbations?

We do **not** assume that the real topology is harmful (L10 reports this for one protocol, in a preprint), nor that
the proposed model solves anything.

**Claim scope (D-37, approved R1–R4; applies to every result):**
- **Chronological partition performance on the published Elliptic benchmark.** Results describe performance on the
  published chronological partitions of the released features. They are **not** temporal or deployment
  generalisation.
- **Retrospective transaction classification.** The whole snapshot (about 3 h of transactions) and forward-neighbour
  information are available at prediction time.
- The chronological split **does not by itself solve** M2 (future address aggregates) or M3 (address/entity overlap)
  (LEAKAGE_PAPER_ASSESSMENT).

**Prohibited claims:**
- leakage-free evaluation, or complete elimination of dataset leakage;
- entity-disjoint generalisation;
- strict temporal generalisation;
- real-time AML detection;
- a first-ever architecture;
- state-of-the-art performance without comparable evidence;
- a causal interpretation of gate weights.

**Contributions (D-37 / D-01R):**
1. reliability-conditioned directional aggregation as an incremental architectural adaptation;
2. a controlled evaluation of reliability-proxy placement and alignment (gate vs input, true vs shuffled alignment);
3. a structural robustness evaluation under synthetic graph perturbations;
4. a feature-set sensitivity analysis motivated by documented future-information leakage in Elliptic.

## 2. Research questions (revised in Phase 1-R1)

The mapping to the Phase 0 RQs is in DECISION_LOG D-25. All confirmatory comparisons use the **TX** feature set.

| RQ | Question | H1 | H0 | Primary comparison | Primary metric | Experiments |
|---|---|---|---|---|---|---|
| **RQ1 Topology utility** | Does explicit graph message passing provide measurable benefits when using transaction-specific features that exclude the reported future address aggregates? | (a) The best GNN beats the best tabular model on TX. (b) GraphSAGE on the real graph beats GraphSAGE trained and evaluated on a maximally degree-preserving-rewired graph (TX). | ΔAP ≤ 0 | PF1, PF2 | pooled test AP | E1-TX, E2-TOPO |
| **RQ2 Directional and adaptive aggregation** | Do directional aggregation and node-specific gating improve classification performance under the TX feature protocol? | (a) Dir-SAGE > GraphSAGE. (b) Dir-SAGE-G > Dir-SAGE. | ΔAP ≤ 0 | PF3, PF4 | pooled test AP | E1-TX, E3-AGG |
| **RQ3 Reliability conditioning** | Does conditioning directional gates on label-free neighbourhood proxies improve performance relative to appropriate gated, input-feature and shuffled-proxy controls? | RA-DirSAGE beats (a) Dir-SAGE-G, (b) RI-DirSAGE-G and (c) SP-DirSAGE. | ΔAP ≤ 0 | PF5, PF6, PF8 | pooled test AP | E1-TX, E4-REL, E4-SP |
| **RQ4 Structural robustness** | Does RA-DirSAGE retain stronger classification performance under controlled inference-time structural perturbations? | RDA_P2(RA) < RDA_P2(Dir-SAGE-G), with mean perturbed AP not lower | ΔRDA ≥ 0 | PF7 (with the interpretation rule, STATISTICAL_ANALYSIS_PLAN §6.1) | RDA under P2, with the mandatory companion metrics | E5-ROB |
| **RQ5 Chronological benchmark performance** | How does classification performance vary across the published chronological benchmark partitions? | descriptive | n/a | none (descriptive); pre-43 vs post-43 pre-registered | per-step AP | E6-TEMP |
| **RQ6 Feature-set sensitivity** | How do classification performance and relative model rankings change across TX, LOCAL and FULL? | descriptive | n/a | none (descriptive): per-model ΔAP between feature sets; rank agreement | pooled test AP; rank correlation | E1-TX, E7-FS |

**RQ6 interpretation rule.** The TX–LOCAL performance difference is **not** a leakage-inflation estimate. Feature
dimensionality (21 vs 93 vs 165) and information content change together with the leakage mechanisms, so they are
confounding factors. RQ6 reports how performance and rankings *change*, not why.

**Supporting analyses** (no confirmatory claims):
- S-COST: computational efficiency (mandatory).
- S-GATE: gate behaviour, descriptive only (mandatory).
- Optional: class imbalance (O-LOSS), depth, unknown nodes, time index.

**Variables per RQ:**
- Independent variable: the model, graph variant or feature set named in the comparison.
- Dependent variables: AP, plus the secondary metrics.
- Controls: split, feature set, tuning protocol (shared GNN configuration list), seeds, early stopping, thresholds
  frozen from validation.
- Threats: THREATS_TO_VALIDITY.md (T08 capacity, T09 HPO budget, T11 power, T21 entity overlap, T23 perturbation
  realism, T24 proxy interpretation, T28–T32 leakage and feature-set confounds).

Hypotheses may be rejected. Negative and null results are reported with the same prominence.

## 3. Temporal split and model selection

| Set | Steps | Use |
|---|---|---|
| F1 | train 1–16 / val 17–22 | HPO only |
| F2 | train 1–22 / val 23–28 | HPO only |
| F3 | train 1–28 / val 29–34 | HPO; final checkpoints; early stopping; thresholds |
| **Locked test** | **35–49** | **Phase 9 only** |

- D-04 is approved: the final checkpoints are the F3 models (policy A), with no retraining on 1–34. The full selection
  procedure is in EXPERIMENT_MATRIX §2.
- Boundaries are fixed before seeing the data and are never changed because of test results. If the Phase 2 class
  counts show fewer than about 50 illicit nodes in a validation fold, a change is proposed **before any training** (D-05).
- **Pre-43 vs post-43** (steps 35–42 vs 43–49) is a **pre-registered secondary stratification**, based on L01's
  reported dark-market closure at step 43. No other break point is chosen after seeing results.
- The chronological ordering of folds **does not remove M2 or M3** (LEAKAGE_PAPER_ASSESSMENT §4).

## 4. Feature sets (D-37; Phase 1-R1)

| Name | Content | Role |
|---|---|---|
| **`TX`** | the 21 transaction-specific features (L09 Features 2–22; provisional, verified in Phase 2; DATASET_SPECIFICATION §5) | **primary**: HPO, main comparisons, aggregation ablations, reliability conditioning, topology utility, structural robustness, profiling, gate analysis |
| `LOCAL` | the 93 non-time local features. **Contains the 72 address aggregates that L09 reports as computed after the test period (M2).** | secondary benchmark (RQ6) |
| `FULL` | the 93 local + 72 aggregated neighbourhood features (no time index, no txId); keeps the future-information (M2) and precomputed-neighbourhood limitations | secondary benchmark (RQ6) |
| `LOCAL_T`, `FULL_T` | the above plus the time-step column | optional sensitivity only (O-TIME) |

**General policy:**
- The transaction ID is never a model feature.
- The time index is never a primary model feature. It is used only for splitting, snapshot construction, chronological
  evaluation and the approved optional sensitivity analysis.
- Unknown labels are never treated as negative labels.
- Fold-local normalisation is mandatory for every feature set (R4).
- **Reliability proxies are computed from the active feature set on the active graph.** In TX experiments, proxies are
  computed from TX features only. Computing them from LOCAL or FULL features is forbidden, also in robustness
  experiments.
- TX is **not** called leakage-free. It targets only the reported feature-construction mechanism M2.

## 5. Test-lock policy (fail-closed)

Unchanged in substance from Phase 0:
- **Excluded from every development decision:** the test period (35–49) is never used for HPO, selection, early
  stopping, thresholds, feature selection, architecture work, calibration, scalers (feature or proxy scalers),
  class weights, shift references or perturbation generation.
- **Guarded access (implemented in Phase 1; TEST_ACCESS_POLICY):** a test-access grant needs all of the following:
  - the approved phase (`phase9_final_test`);
  - an HMAC-signed authorisation file containing the explicit statement, the frozen manifest's SHA-256 and the frozen
    configuration hashes;
  - a key stored outside the repository;
  - an unused campaign.

  Every request is audited. An environment variable or CLI flag alone cannot unlock the test period. This is an
  application-level discipline control, not a security boundary.
- **Allowed before Phase 9:** structural integrity checks and aggregate test-label counts per step (D-07).
- **Perturbed test graphs** are generated only after authorisation, with code and seeds frozen beforehand.
- **One campaign:** reruns are new runs and get an ERRATA entry. No changes after unlock.

## 6. Leakage prevention

- **Temporal:** per-snapshot graphs; Phase 3 sentinel tests for cross-step edges and for test access without a token.
- **Labels:** never model inputs and never gate inputs. Unknown nodes are never labelled.
- **Preprocessing:**
  - Feature scaler: all nodes of the fold's training snapshots (D-06).
  - Proxy scaler: same population, clean graphs, active feature set.
  - Class weights: labelled training nodes.
- **Feature-level (L09; LEAKAGE_PAPER_ASSESSMENT):**
  - **M1** (dataset-wide z-score): removed by fold-local re-standardisation, **under stated assumptions**
    (LEAKAGE_PAPER_ASSESSMENT §4; synthetic test).
  - **M2** (future address aggregates): excluded from TX. This targets only that reported mechanism.
  - **M3** (address/entity overlap): **cannot be resolved** with the anonymised release. Chronological splitting,
    bootstrap and feature removal do not solve it.
  - **M4** (truncated neighbourhoods): a research limitation. Synthetic perturbations do not simulate it.
  - FULL and the out-direction proxies use forward neighbours, so results are retrospective.
- **Perturbation:** the clean graph is never modified. Perturbed graphs are identical across models and hashed.
- **Within-snapshot order** is unknown. No real-time claims.

## 7. Fairness

- Same splits, feature sets, masks, evaluation code and thresholding rule for every model.
- The **shared configuration list** for the four tuned GNN variants gives equal tuning opportunities. **Each
  architecture selects its own configuration** from its own TX validation results.
- The same early-stopping rule for all neural models.
- Strong tabular baselines (tuned RF and XGBoost).
- **Controls inherit hyperparameters:** RI-DirSAGE-G and SP-DirSAGE (D-29) inherit RA-DirSAGE's configuration and
  optimizer policy, so only the factor of interest changes.
- **Secondary feature sets:** LOCAL and FULL runs reuse the TX-selected configuration of each model. This is a
  **controlled configuration transfer**; feature-set-specific optimality is not claimed (T09, T32). Optional equal-budget
  secondary tuning: O-SEC-HPO.
- **Parameter counts** are reported for every model. Dir-SAGE vs GraphSAGE differ by 1.5× in transform parameters,
  which is intrinsic to directionality (T08). SP-DirSAGE has exactly RA-DirSAGE's parameter count (MODEL_DESIGN §5.1).
- **Undirected construction:** symmetrise, deduplicate, no self-loops for GraphSAGE. Applied identically to clean and
  perturbed graphs.

## 8. Threshold selection and calibration

τ = 0.5, τ_F1 and τ_lowFPR (validation FPR ≤ 1%, D-08) are all frozen from the **clean F3 validation** predictions:
**per seed** for the primary single-model analysis, and from the seed-ensemble validation predictions for the secondary
ensemble analysis (D-28). They are applied unchanged to the test set and to every perturbed condition. Calibration is
optional (temperature or isotonic, fitted on validation only) and reported separately.

## 9. Computational profiling

Training cost is logged during every fit:
- wall-clock time;
- peak RSS;
- peak GPU allocated and reserved memory.

Inference benchmark (S-COST): one timed run per TX model (9 models), with 10 warm-up iterations, `cuda.synchronize`,
30 repetitions, median and IQR. CPU and GPU results are reported separately. Parameter counts and checkpoint sizes are
also reported. Ensemble inference cost is reported separately from single-model cost.

## 10. Failure handling and reproducibility

As in Phase 0: append-only ledger; FAILED runs recorded; no silent retries; aggregates over COMPLETED runs only,
with failure counts reported. See REPRODUCIBILITY.md.

## 11. Protocol freeze v1.0.0 (FAZ 6C)

**What is frozen** (D-89–D-94):
- research questions RQ1–RQ6 and the supporting analyses, unchanged;
- TX as the primary feature set, LOCAL and FULL as secondary feature sets;
- the unknown-label policy (excluded from losses and metrics, kept as graph context);
- the temporal partitions and fold structure;
- the model family and control models (Dir-SAGE-G, RI-DirSAGE-G, SP-DirSAGE, uniform fusion);
- the primary family PF1–PF8 and the E-UNI descriptive analysis;
- the HPO protocol and candidate lists (HPO_PROTOCOL, HPO_CANDIDATE_MATRIX);
- training limits: neural 300 epochs with patience 25; XGBoost 2,000 rounds with patience 50;
- the threshold and final-checkpoint policies;
- the seed policy (final seeds 42, 123, 2026, 3407, 5678);
- the CUDA policy (CUDA_DETERMINISM_ASSESSMENT);
- Method D as the primary statistical analysis (SAP §17);
- the robustness and E2-TOPO protocols (STRUCTURAL_ROBUSTNESS_PROTOCOL §12–§13);
- the experiment matrix v1.0.0: 265 training runs.

The proposed architecture was not modified.

**Pilot results (FAZ 6B) are development-only feasibility observations.** RA-DirSAGE did not outperform Dir-SAGE-G or
SP-DirSAGE in the single-seed pilot. This is not a final scientific conclusion. It led to no change of the
architecture, the models, the research questions, the PF1–PF8 contrasts or the statistical policy. The study tests
the proposed hypothesis; it does not guarantee that the proposed architecture is superior. Pilot artifacts and records
are preserved unchanged, and pilot checkpoints are never reused.

**Claim boundaries.**
- **Permitted:** conclusions about observed effects under the evaluated benchmark conditions (one dataset, the
  temporal split, the TX/LOCAL/FULL feature sets, the tested perturbations), with Method D uncertainty statements.
- **Prohibited:** "first architecture of its kind", state-of-the-art performance, leakage-free evaluation,
  entity-disjoint evaluation, strict real-time applicability, verified neighbourhood reliability, causal
  interpretation of gate weights, and confirmatory statistical superiority.
- **Negative results** are reported. The text is never rewritten as if the proposed model were bound to win.

**Change control.** Any change after the freeze needs:
- an explicit change request;
- a justification;
- an impact analysis;
- a version increment (1.0.1 or 1.1.0);
- user approval;
- an ERRATA or amendment record.

The freeze manifest is never overwritten (PROTOCOL_FREEZE). The freeze grants no execution authorisation; FAZ 7 jobs
need a campaign authorisation (RESEARCH_EXECUTION_POLICY §9).
