# Research Protocol

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1 and Phase 1). Nothing is frozen; the protocol is frozen only before Phase 6.
Machine-readable mirror: `configs/protocols/research_protocol_draft.yaml`.

## 1. Problem formulation and claim scope

Each time step t ∈ {1, …, 49} gives a directed snapshot G_t = (V_t, E_t, X_t). No edges cross time steps (L01;
verified in Phase 2). Labels y_v ∈ {0 = licit, 1 = illicit} exist for a subset of nodes; the rest are unknown.

**Task:** supervised binary node classification. Train on the labelled nodes of earlier snapshots; evaluate on
the labelled nodes of later snapshots.

**Research direction (D-01, revised):** reliability-aware directional message passing under temporal distribution
shift and structural perturbations.

**Central question (a hypothesis, not a premise):** can reliability-conditioned directional aggregation reduce
harmful neighbourhood reliance in illicit transaction classification, under temporal distribution shift and
synthetic structural perturbations?

We do **not** assume that the real topology is harmful (L10 reports this for one protocol, in a preprint), nor that
the proposed model solves anything.

**Claim scope (applies to every result):**
- **Chronological snapshot generalisation.** Train on earlier snapshots, test on later ones. No training-time access to held-out snapshots.
- **Retrospective transaction classification.** The whole snapshot (about 3 h of transactions) and forward-neighbour information are available at prediction time.
- **No claim of entity-disjoint generalisation.** A chronological split is not an entity-disjoint split. The public Elliptic release has no address or entity identifiers (to be confirmed in Phase 2), so entity overlap across splits cannot be audited from the released data. L09 reports that common splits are not properly isolated.
- **No claim of strict real-time detection.**

**Phase 1 finding: the claim scope is pending a user decision (D-37).** The L09 full text was read in Phase 1
(LEAKAGE_PAPER_ASSESSMENT). Two reported mechanisms limit what a chronological split of the released features can show:
- 72 of the 93 LOCAL features are address-level aggregates computed at a reference time after the test period
  (look-ahead leakage);
- the same addresses recur across the training and test splits (non-independence).

The minimum proposed wording (R1) replaces "chronological snapshot generalisation" with "chronological benchmark split
of the released Elliptic features". The bullets above stay in force until the user decides; nothing in the protocol
was changed unilaterally.

## 2. Research questions

Revised in Phase 0-R1. The mapping to the Phase 0 RQs is in DECISION_LOG D-25.

| RQ | Question | H1 | H0 | Primary comparison | Primary metric | Experiments |
|---|---|---|---|---|---|---|
| **RQ1 Topology utility** | Does explicit graph message passing provide measurable benefits beyond local and precomputed neighbourhood features? | (a) The best GNN has a higher AP than the best tabular model on FULL. (b) GraphSAGE on the real graph beats GraphSAGE trained and evaluated on a maximally degree-preserving-rewired graph (LOCAL). | ΔAP ≤ 0 | PF1: best-GNN vs best-tabular (FULL; both chosen on validation). PF2: sage(real) vs sage(rewired), LOCAL | pooled test AP | E1-L, E1-F, E2-TOPO |
| **RQ2 Directional and adaptive aggregation** | Does directional or node-specific gated aggregation improve classification relative to appropriate controls? | (a) Dir-SAGE > GraphSAGE. (b) Dir-SAGE-G > Dir-SAGE. | ΔAP ≤ 0 | PF3: dirsage vs sage. PF4: dirsage_g vs dirsage (LOCAL) | pooled test AP | E1-L, E3-AGG |
| **RQ3 Reliability conditioning** | Does feeding label-free neighbourhood reliability proxies into directional gating give measurable benefits over standard gated aggregation and capacity-matched controls? | (a) RA-DirSAGE > Dir-SAGE-G. (b) RA-DirSAGE > RI-DirSAGE-G. | ΔAP ≤ 0 | PF5: ra vs dirsage_g. PF6: ra vs ri_dirsage_g (LOCAL) | pooled test AP | E1-L, E4-REL |
| **RQ4 Structural robustness** | Does the reliability-conditioned model degrade less than competing GNNs under controlled inference-time graph perturbations? | RDA_P2(RA-DirSAGE) < RDA_P2(Dir-SAGE-G) | ΔRDA ≥ 0 | PF7: ra vs dirsage_g under P2 (LOCAL) | RDA under P2 (STRUCTURAL_ROBUSTNESS_PROTOCOL §8) | E5-ROB |
| **RQ5 Temporal robustness** | How do the models behave on future snapshots and under temporal shift? | descriptive: per-step degradation; association with feature shift and prevalence change | n/a | none (descriptive) | per-step AP; pre-43 vs post-43 degradation | E6-TEMP |

**Supporting analyses** (no confirmatory claims):
- S-COST: efficiency (mandatory).
- S-GATE: gate behaviour (mandatory, from existing artifacts).
- LOCAL vs FULL ΔAP for each model (descriptive part of RQ1).
- Optional: class imbalance (O-LOSS), depth, unknown nodes, time index.

**Variables per RQ:**
- Independent variable: the model or graph variant named in the comparison.
- Dependent variables: AP, plus the secondary metrics.
- Controls: split, feature set, tuning protocol (shared GNN configuration list), seeds, early stopping, thresholds frozen from validation.
- Threats: THREATS_TO_VALIDITY.md (T08 capacity, T09 HPO budget, T11 power, T21 entity overlap, T23 perturbation realism, T24 proxy interpretation).

Hypotheses may be rejected. Negative and null results are reported with the same prominence.

## 3. Temporal split and model selection

| Set | Steps | Use |
|---|---|---|
| F1 | train 1–16 / val 17–22 | HPO only |
| F2 | train 1–22 / val 23–28 | HPO only |
| F3 | train 1–28 / val 29–34 | HPO; final checkpoints; early stopping; thresholds |
| **Locked test** | **35–49** | **Phase 9 only** |

- D-04 is approved: final checkpoints are the F3 models, with no retraining on 1–34. The full selection procedure is in EXPERIMENT_MATRIX §2.
- Boundaries are fixed before seeing the data and are never changed because of test results. If the Phase 2 class
  counts show fewer than about 50 illicit nodes in a validation fold, a change is proposed **before any training** (D-05).
- **Pre-43 vs post-43** (steps 35–42 vs 43–49) is a **pre-registered secondary stratification**, based on L01's
  reported dark-market closure at step 43. No other break point is chosen after seeing results.

## 4. Feature sets (D-03 approved)

| Name | Content | Role |
|---|---|---|
| `LOCAL` | the 93 non-time local features | primary; topology and robustness experiments |
| `FULL` | the 93 local features + aggregated features (72 per L01; 71 per L10; verified in Phase 2) | primary; "beyond precomputed features" |
| `LOCAL_T`, `FULL_T` | the above plus the time-step column | optional sensitivity analysis only (O-TIME) |

- The transaction ID is never a model input.
- The time index is used only for splitting, snapshot construction, temporal evaluation and the approved sensitivity analysis.
- Column indices are confirmed from L01 and the real CSV schema in Phase 2 before anything is frozen.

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
  - Proxy scaler: same population, clean graphs.
  - Class weights: labelled training nodes.
- **Feature-level:**
  - FULL and the out-direction proxies use forward neighbours, so results are retrospective.
  - L09 (full text read in Phase 1) reports that dataset-wide normalisation (M1), look-ahead address aggregates (M2) and
    addresses shared across splits (M3) are present in the released features. See LEAKAGE_PAPER_ASSESSMENT.
  - M1 is neutralised exactly by fold-train re-standardisation (LEAKAGE_PAPER_ASSESSMENT §4).
  - M2 and M3 cannot be removed by any split of the released features; the proposals are under D-37.
- **Perturbation:** the clean graph is never modified. Perturbed graphs are identical across models and hashed.
- **Within-snapshot order** is unknown. No real-time claims.

## 7. Fairness

- Same splits, feature sets, masks, evaluation code and thresholding rule for every model.
- The **shared configuration list** for the four tuned GNN variants gives equal tuning opportunities.
- The same early-stopping rule for all neural models.
- Strong tabular baselines (tuned RF and XGBoost).
- **Controls inherit hyperparameters:** C7 (RI-DirSAGE-G) and the capacity control PM-Dir-SAGE-G (D-29) inherit RA-DirSAGE's configuration, so only the factor of interest changes.
- **Per-architecture selection:** the four tuned GNN variants share one candidate list, but each selects its own configuration from its own validation results. FULL runs reuse the LOCAL-selected configuration as a documented budget choice; optimality on FULL is not claimed (D-17, T09).
- **Parameter counts** are reported for every model. Dir-SAGE vs GraphSAGE differ by 1.5× in transform parameters,
  which is intrinsic to directionality (T08). The gate overhead is about 5% (MODEL_DESIGN §6).
- **Undirected construction:** symmetrise, deduplicate, no self-loops for GraphSAGE. Applied identically to clean and perturbed graphs.

## 8. Threshold selection and calibration

τ = 0.5, τ_F1 and τ_lowFPR (validation FPR ≤ 1%, D-08) are all frozen from the **clean F3 validation** predictions:
**per seed** for the primary single-model analysis, and from the seed-ensemble validation predictions for the secondary
ensemble analysis (D-28). They are applied unchanged to the test set and to every perturbed condition. Calibration is optional
(temperature or isotonic, fitted on validation only) and reported separately.

## 9. Computational profiling

Training cost is logged during every fit:
- wall-clock time;
- peak RSS;
- peak GPU allocated and reserved memory.

Inference benchmark (S-COST): one timed run per LOCAL model, with 10 warm-up iterations, `cuda.synchronize`,
30 repetitions, median and IQR. CPU and GPU results are reported separately. Parameter counts and checkpoint sizes are also reported.

## 10. Failure handling and reproducibility

As in Phase 0: append-only ledger; FAILED runs recorded; no silent retries; aggregates over COMPLETED runs only,
with failure counts reported. See REPRODUCIBILITY.md.
