# Experiment Matrix and Computational Budget

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1, Phase 1 and Phase 1-R1). The earlier matrices at commits
`1096794`, `d0d548d` and `50d7339` are superseded. Machine-readable mirror:
`configs/experiments/experiment_matrix_draft.yaml` (0.4.0-draft).

## 1. Conventions

- **Training run (fit):** one model trained once (model × feature set × fold × seed × graph variant).
- **Inference-only evaluation:** scoring an existing checkpoint on a (possibly perturbed) graph, with no training.
  Validation scoring that is part of a fit is **not** counted separately.
- Folds: F1 (train 1–16 / val 17–22), F2 (1–22 / 23–28), F3 (1–28 / 29–34). Test 35–49 is locked.
- Selection seed: **42** (HPO). Final seeds: **{42, 123, 2026, 3407, 5678}** on F3.
- **Checkpoint reuse (kept):** every HPO trial saves its F3 seed-42 checkpoint. The selected configuration's seed-42
  checkpoint **is** one of the five final checkpoints, so only four new F3 fits are needed per tuned model.
- **Feature sets (D-37):** **TX is primary.** All HPO, main comparisons, ablations, controls, topology utility,
  robustness, profiling and gate analysis run on TX. LOCAL and FULL are secondary benchmark sets (RQ6).
- No runtime estimates (nothing measured). Phase 6 measures the time per fit.

## 2. Model-selection procedure (D-04 detail)

1. **Search space and budget** are frozen in Phase 6 (§3). Configurations come from a pre-registered seeded list.
   - The **same candidate list is used for all four tuned GNN variants** (shared configuration set).
   - **Each architecture selects its own configuration** from its own TX validation results (D-18).
2. Every configuration is trained on **F1, F2 and F3** (TX) with seed 42.
   - Neural models: early stopping on that fold's own validation AP (patience and max epochs frozen in Phase 6).
   - XGBoost: early stopping on boosting rounds against that fold's validation set.
   - RF: no early stopping.
3. **Selection score** = mean over F1–F3 of each fold's pooled validation AP. Tie (|Δ| < 0.002): choose the
   configuration with fewer parameters, then the lower learning rate.
4. The selected configuration is serialised and hashed (`config_hash`). Failed trials stay in the ledger and count
   against the budget.
5. **Final eligible checkpoints:** the selected configuration on F3 with all 5 seeds (seed 42 reused). Thresholds come
   from each seed's own F3 validation predictions (primary). Ensemble thresholds are used only for the secondary
   ensemble analysis (D-28).
6. **No retraining on 1–34** before the test (D-04, policy A). The F3 checkpoints are exactly what Phase 9 tests.
7. **Validation optimism.** F3 validation is used for early stopping, selection and thresholds, so development-phase
   F3 metrics are optimistic. The locked test is the unbiased estimate.
8. **Hyperparameter policy across feature sets.**
   - LOCAL and FULL runs use each model's **TX-selected configuration** (controlled configuration transfer).
   - Feature-set-specific optimality is not claimed (T09, T32).
   - Cross-feature-set comparisons (RQ6) are therefore made at equal tuning effort (zero extra tuning on
     LOCAL/FULL).
   - Alternative O-SEC-HPO (optional): an equal small budget per secondary set. Each of the 7 tuned models gets 3
     pre-registered configurations, F3 only, seed 42, for 42 fits.

## 3. HPO budgets (TX, selection seed 42, 3 folds)

| Family | Search dimensions (Phase 6 freezes values) | Configs | Fits |
|---|---|---|---|
| RF | max_features ∈ {sqrt, 0.3}, min_samples_leaf ∈ {1, 5}, class_weight ∈ {None, balanced_subsample}; 500 trees; 6 of 8 grid points | 6 | 18 |
| XGBoost | seeded random: max_depth, learning_rate, subsample, colsample_bytree, scale_pos_weight ∈ {1, n_neg/n_pos}; early stopping | 8 | 24 |
| MLP | hidden ∈ {64, 128}, lr ∈ {1e-3, 3e-3}, dropout ∈ {0.2, 0.5}: 6 points | 6 | 18 |
| GNN ×4 (GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE) | **shared** 6 configs: hidden ∈ {64, 128}, lr ∈ {1e-3, 3e-3}, dropout ∈ {0.2, 0.5}, weight_decay = 5e-4, L = 2 | 6 each | 72 |
| RI-DirSAGE-G (C7) | inherits RA-DirSAGE's configuration | 0 | 0 |
| SP-DirSAGE (shuffled-proxy control, D-29) | inherits RA-DirSAGE's configuration and optimizer policy | 0 | 0 |
| **Total HPO** | | | **132** |

The small budget is threat T09.

## 4. Experiment groups

| ID | RQ | Category | Model variant(s) | FS | Folds | Seeds | Training fits | Inference-only evals (dev) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| PIL | n/a | pilot | 9 TX models (1 each) + determinism repeat (ra) | TX | F3 | 42 | 9 + 1 = **10** | 2 (perturbation dry run) | pilot artifacts isolated |
| HPO-B | RQ1 | tabular HPO | rf, xgb, mlp | TX | F1–F3 | 42 | **60** | 0 | F3 seed-42 checkpoints reused |
| HPO-G | RQ1–3 | GNN HPO | sage, dirsage, dirsage_g, ra_dirsage | TX | F1–F3 | 42 | **72** | 0 | shared list; per-architecture selection |
| E1-TX | RQ1, 2, 3, 5, 6 | primary TX | rf, xgb, mlp, sage, dirsage, dirsage_g, ra_dirsage | TX | F3 | 4 new + 42 reused | 7 × 4 = **28** | 0 | +7 reused checkpoints |
| E2-TOPO | RQ1 | ablation | sage, dirsage on maximally P2-rewired graphs | TX | F3 | 5 | **10** | 0 | topology utility (PF2) |
| E3-AGG | RQ2 | reuse | sage vs dirsage vs dirsage_g | TX | F3 | 5 | **0** | 0 | from E1-TX |
| E4-REL | RQ3 | ablation | ri_dirsage_g (input-feature control) | TX | F3 | 5 | **5** | 0 | inherits RA |
| E4-SP | RQ3 | shuffled-proxy control | sp_dirsage | TX | F3 | 5 | **5** | 0 | inherits RA; permutation manifests |
| E-UNI | RQ2 (descriptive) | uniform-fusion control (D-69, Phase 6A) | dirsage_uniform | TX | F3 | 5 | **5** | 0 | inherits Dir-SAGE-G's selected configuration; no HPO; outside PF1–PF8; gate parameters not applicable |
| E5-ROB | RQ4 | inference only | sage, dirsage, dirsage_g, ra_dirsage, ri_dirsage_g, sp_dirsage | TX | F3 | 5 | **0** | 6 × 5 × 2 × 3 × 3 = **540** | P1 + P2, levels 0.10/0.25/0.50, 3 realisations |
| E6-TEMP | RQ5 | analysis | all final checkpoints | all | n/a | n/a | **0** | 0 | Phase 9 predictions; descriptive |
| E7-FS | RQ6 | secondary benchmark | rf, xgb, mlp, sage, dirsage, dirsage_g, ra_dirsage | LOCAL, FULL | F3 | 5 | 7 × 2 × 5 = **70** | 0 | TX configurations transferred; no controls, robustness or HPO |
| S-COST | support | inference only | 9 TX models | TX | n/a | 1 timing run each | **0** | **9** | single-model cost; ensemble cost separate |
| S-GATE | support | analysis | dirsage_g, ra_dirsage, sp_dirsage | TX | n/a | 5 | **0** | 0 | descriptive; gates exported during the evaluations above |

**Secondary scope (narrower by design).** LOCAL and FULL get only the 7 main models with 5 seeds, enough for per-seed
statistics and rank comparisons. They get no HPO, no RI/SP controls, no topology ablation and no robustness.

### Optional groups (not counted in the core budget)

| ID | Content | Training fits | Inference evals |
|---|---|---|---|
| O-LR | Logistic regression (TX HPO + secondary) | 13 | 0 |
| O-GCN | GCN | 27 | 0 |
| O-DISP | RA-DirSAGE + dispersion proxy | 5 | 0 |
| O-LOSS | BCE and focal loss for mlp, dirsage_g, ra_dirsage | 30 | 0 |
| O-DEPTH | L ∈ {1, 3} for sage and ra_dirsage | 20 | 0 |
| O-UNK | Unknown nodes removed: sage, ra_dirsage | 10 | 0 |
| O-TIME | Time index included: rf, xgb, ra_dirsage | 15 | 0 |
| O-SECROB | LOCAL inference-time robustness (6 GNNs; LOCAL proxies from LOCAL features) | 0 | 540 |
| O-SEC-HPO | Equal small secondary tuning (3 configs × 7 models × LOCAL/FULL, F3, seed 42) | 42 | 0 |
| O-HPO+ | Larger TX HPO for all 7 tuned families | 132 | 0 |
| O-SEED+ | 10 seeds for the four GNN variants (TX) | 20 | 0 |
| O-DATA2 | Second dataset | out of scope | n/a |

## 5. Budget summary (core, recommended)

| Category | Training fits |
|---|---|
| Pilot | 10 |
| Tabular HPO (rf, xgb, mlp; TX) | 60 |
| GNN HPO (4 variants; TX) | 72 |
| Primary TX experiments (E1-TX) | 28 |
| Secondary LOCAL/FULL experiments (E7-FS) | 70 |
| Ablations (E2-TOPO 10 + E4-REL 5 + E-UNI 5) | 20 |
| Shuffled-proxy controls (E4-SP) | 5 |
| **Total training runs** | **265** |

| Checkpoints and evaluations | Count |
|---|---|
| Final eligible checkpoints | TX: 7 × 5 = 35 (7 reused) + RI 5 + SP 5 + UNI 5 + TOPO 10 = 60; LOCAL/FULL: 70 → **130** |
| Development inference-only evaluations | robustness 540 + cost benchmark 9 = **549** |
| Locked-test inference-only evaluations (Phase 9) | clean 130 + perturbed 540 = **670** |

**Comparison:**

| Version | Training runs | Note |
|---|---|---|
| Phase 0 MVP | 1,416 (+ about 46 pilot) | superseded |
| Phase 0-R1 | 220 | superseded |
| Phase 1 | 225 | LOCAL primary, parameter-matched control; superseded |
| Phase 1 proposal (D-37 option B) | 260 | TX secondary; not applied |
| Phase 1-R1 | 260 | TX primary; LOCAL/FULL secondary |
| **Phase 6A (this; D-69)** | **265** | + 5 uniform-fusion control runs (E-UNI) |

The 260 runs fall in the 250–300 target. The final compute budget is approved after the Phase 6 pilot measurements.

**Scientific adequacy.** The unit of statistical inference is the test time step (n = 15). More fits do not raise that
ceiling. The core budget gives 5 final seeds per compared model, identical tuning opportunities across the GNN variants
on TX, and every pre-registered primary contrast (PF1–PF8).

## 6. Duplicate-configuration check

- HPO F3 seed-42 runs and E1-TX seed 42 are the **same** runs (reused, not retrained).
- E3-AGG and S-GATE introduce no fits.
- E2-TOPO graphs differ from E1-TX (rewired); E7-FS differs in feature set.
- The machine checks (`scripts/validate_docs.py` and `ExperimentMatrixDocument`) recompute every count, assert that no
  two groups share an identical (model, feature set, fold, seed, graph variant, configuration) key, and assert that HPO,
  primary, ablation and shuffled-proxy groups use only TX.

## 7. Known hardware risks

See ENVIRONMENT_REPORT: 4 GB VRAM (full-snapshot training is expected to fit), nondeterministic CUDA scatter
operations, WDDM timing noise.

## 8. Phase 5 note: models implemented, budget unchanged

The four mandatory Phase 5 models are implemented (synthetic validation only). No group was added, no Cartesian
expansion was generated, and the total stays **260** training runs. The masked-uniform fusion mode is implemented as
the optional `dirsage_uniform` (group O-UNI, 5 fits, not in the core budget). Its minimum-cost use is proposed in
CONTROLLED_ABLATION_MODELS §4.1 (option A: +5 fits on TX/F3 with the 5 final seeds and Dir-SAGE-G's selected
configuration, RQ2, descriptive; option B: 0 fits, inference-only uniform-gate evaluation of the Dir-SAGE-G
checkpoints). It needs user approval before Phase 6.

## 9. Phase 6A update (D-69 approved): 265 training runs

- **E-UNI** (5 fits): `dirsage_uniform`, TX, F3, the five final seeds, Dir-SAGE-G's selected configuration transferred
  (no independent HPO), clean training, same objective and checkpoint selection. Descriptive RQ2 comparison with
  Dir-SAGE-G; no new primary hypothesis (PF1–PF8 unchanged). Gate-specific quantities (gate parameters, gate
  diagnostics of adaptive weights) are not applicable to the uniform model; its fixed weights m / Σm are reported only
  for completeness. `dirsage_uniform` moved from optional to mandatory models; group O-UNI removed from the optional list.
- Inference: its clean F3 validation scoring is part of each fit (not counted); no development robustness evaluation and
  no S-COST entry are added (both unchanged at 540 and 9). Its 5 final checkpoints add 5 clean locked-test evaluations.
- Counts: training 260 → **265**; final eligible checkpoints 125 → **130**; development inference **549** (unchanged);
  locked-test inference 665 → **670** (clean 130 + perturbed 540). The machine-readable plan (RESEARCH_EXECUTION_POLICY)
  reproduces these numbers. The previous 260 runs are unchanged; the optional secondary HPO (O-SEC-HPO) stays unauthorised.

## 10. Phase 6B update: pilot group PIL executed (budget unchanged at 265)

The 10 PIL training runs and the 2 pilot perturbation evaluations were executed exactly as planned and all completed
(PILOT_EXPERIMENT_RESULTS). Remaining:
- 255 training runs (HPO 132, development 123);
- 7 reuse jobs;
- 549 development inference evaluations;
- 670 locked-test evaluations (Phase 9).

**Pilot checkpoints are not research checkpoints.** They are `PILOT_ONLY` and are never reused as HPO or final
checkpoints. Pilot configurations differ from every HPO candidate (weight decay 5e-4), so no reuse would be possible
anyway.

**No budget change is proposed.** The projected compute (COMPUTATIONAL_FEASIBILITY: central about 9 h, conservative
about 20 h) fits easily.

## 11. FROZEN experiment matrix v1.0.0 (FAZ 6C)

Machine-readable version: `configs/experiments/experiment_matrix_v1.0.0.yaml` (FROZEN). The 0.4.0-draft is kept
unchanged.

**Executable plan.** `research plan-validate`: plan SHA-256 `f3d955dd…`. The plan hash changed from `8ecea0a9…` only
because the matrix version is part of the plan hash; the jobs are identical. Sentinel F13 checks the counts against
the plan.

| Kind | Count | Status |
|---|---|---|
| Training: pilot | 10 | completed (FAZ 6B) |
| Training: HPO | 132 | pending (FAZ 7A) |
| Training: development and controlled experiments | 123 | pending (FAZ 7B / FAZ 8) |
| **Training total** | **265** | unchanged |
| Checkpoint reuse (seed-42 F3 HPO checkpoints) | 7 | provenance checks, not training |
| Final eligible checkpoints | 130 | |
| Development inference (E5-ROB 540 + S-COST 9) | 549 | inference only |
| Pilot perturbation evaluations | 2 | completed (FAZ 6B) |
| Locked-test inference (Phase 9) | 670 | 130 clean + 540 perturbed |

**What is not a job.**
- Validation during training is part of each training job.
- Resource profiling is recorded inside each job; the S-COST timing jobs are inference jobs.
- Statistical analysis is a post-hoc computation, not a job.

**Dependencies.** Every job ID is unique and every experiment group names its research-question dependency (`rq`).
- E5-ROB depends on RQ4 and S-COST on the cost analysis.
- There is no optional secondary HPO and no Cartesian expansion.
- E2-TOPO depends on its frozen protocol (STRUCTURAL_ROBUSTNESS_PROTOCOL §13).

**Pilot observations.** The pilot results changed nothing in the matrix. RA-DirSAGE did not outperform Dir-SAGE-G or
SP-DirSAGE in the single-seed pilot; this is not a final conclusion.
