# Experiment Matrix and Computational Budget

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1 and Phase 1; the Phase 0 matrix at commit `1096794` and the Phase 0-R1 matrix at `d0d548d` are superseded).
Machine-readable mirror: `configs/experiments/experiment_matrix_draft.yaml`.

## 1. Conventions

- **Training run (fit):** one model trained once (model × feature set × fold × seed × graph variant).
- **Inference-only evaluation:** scoring an existing checkpoint on a (possibly perturbed) graph, with no training.
  The validation scoring that is part of a fit is **not** counted separately.
- Folds: F1 (train 1–16 / val 17–22), F2 (1–22 / 23–28), F3 (1–28 / 29–34). Test 35–49 is locked.
- Selection seed: **42** (one seed, used in HPO). Final seeds: **{42, 123, 2026, 3407, 5678}** on F3.
- **Checkpoint reuse:** every HPO trial saves its F3 (seed 42) checkpoint. The selected configuration's seed-42
  F3 checkpoint therefore **is** one of the five final checkpoints, and only four new F3 fits are needed per
  tuned model. This avoids training the same configuration twice.
- Feature sets (D-03 approved): `LOCAL` (local features, no time index, no txId) and `FULL` (local + aggregated, no time index).
- **HPO on LOCAL only** (D-17). FULL runs inherit the LOCAL-selected configuration.
- No runtime estimates (nothing measured). Phase 6 measures the time per fit.

## 2. Model-selection procedure (D-04 detail)

1. **Search space and budget** are frozen in Phase 6 (§3 budgets). Configurations come from a pre-registered
   seeded list.
   - The **same candidate list is used for all four tuned GNN variants** (shared configuration set), so the GNNs get
     identical tuning opportunities.
   - **Each architecture selects its own configuration** from its own validation results (D-18).
2. Every configuration is trained on **F1, F2 and F3** with seed 42.
   - Neural models: early stopping on that fold's own validation AP (patience and max epochs frozen in Phase 6).
   - XGBoost: early stopping on boosting rounds against that fold's validation set.
   - RF: no early stopping.
3. **Selection score** = mean over F1–F3 of the pooled validation AP of each fold. Tie (|Δ| < 0.002): pick the
   configuration with fewer parameters, then the lower learning rate. The rule is fixed in advance.
4. The selected configuration is serialised and hashed (`config_hash`). Failed trials stay in the ledger and count against the budget.
5. **Final eligible checkpoints:** the selected configuration on F3 with all 5 seeds (seed 42 reused).
   Thresholds (τ_F1, τ_lowFPR) come from each seed's own F3 validation predictions (steps 29–34) for the primary
   single-model analysis. Thresholds from the 5-seed probability-averaged ensemble are used only for the secondary
   ensemble analysis (D-28).
6. **No retraining on 1–34** before the test (D-04 approved). The F3 checkpoints are exactly what is tested in Phase 9.
7. **Validation optimism.** F3 validation is used for early stopping, selection (as one of three folds) and
   thresholds, so development-phase F3 metrics are optimistic for the selected configurations. They are reported as *development only*. The locked test is the unbiased estimate.

## 3. HPO budgets (LOCAL, selection seed 42, 3 folds)

| Family | Search dimensions (Phase 6 freezes values) | Configs | Fits |
|---|---|---|---|
| RF | max_features ∈ {sqrt, 0.3}, min_samples_leaf ∈ {1, 5}, class_weight ∈ {None, balanced_subsample}; 500 trees; 6 of 8 grid points, pre-registered | 6 | 18 |
| XGBoost | seeded random: max_depth, learning_rate, subsample, colsample_bytree, scale_pos_weight ∈ {1, n_neg/n_pos}; early stopping on rounds | 8 | 24 |
| MLP | hidden ∈ {64, 128}, lr ∈ {1e-3, 3e-3}, dropout ∈ {0.2, 0.5}: 6 pre-registered points | 6 | 18 |
| GNN ×4 (GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE) | **shared** 6 configs: hidden ∈ {64, 128}, lr ∈ {1e-3, 3e-3}, dropout ∈ {0.2, 0.5}, weight_decay = 5e-4 fixed, L = 2 fixed | 6 each | 72 |
| RI-DirSAGE-G (C7) | inherits RA-DirSAGE's configuration (D-11 revised) | 0 | 0 |
| PM-Dir-SAGE-G (capacity control, D-29) | inherits RA-DirSAGE's configuration (identical architecture and parameter count) | 0 | 0 |
| **Total HPO** | | | **132** |

**Adequacy.** 6–8 configurations per family is a small budget. Mitigations:
- Spaces are restricted to the parameters known to matter most.
- Defaults are strong (tree ensembles are robust to tuning).
- The GNNs share an identical configuration list, so tuning is equal across variants.
- The limited search is a named threat (T09). Increasing it is the first item of the extended scope.
- **FULL inherits the LOCAL selection** as a controlled budget choice (D-17). These configurations are **not claimed to
  be optimal for FULL**. O-HPO+ would tune FULL separately.

## 4. Experiment groups

| ID | RQ | M/O | Model variant(s) | FS | Folds | Sel. seeds | Final seeds | HPO trials | Training fits | Inference-only evals (dev) | Perturbation (type / levels / seeds) | Reusable checkpoint | Depends on | Justification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PIL | n/a | M | 8 models (1 each) + determinism repeat (sage, ra) | LOCAL | F3 | 1 | n/a | n/a | 8 + 2 = **10** | 2 (perturbation pipeline dry run) | P1 + P2 / 0.25 / 1 | none (pilot artifacts isolated) | Phase 5 | Feasibility, timing, memory, determinism |
| HPO-B | RQ1 | M | rf, xgb, mlp | LOCAL | 3 | 1 | n/a | 6/8/6 | **60** | 0 | none | F3 seed-42 checkpoints | PIL | Baseline selection |
| HPO-G | RQ1–3 | M | sage, dirsage, dirsage_g, ra_dirsage | LOCAL | 3 | 1 | n/a | 6 each (shared) | **72** | 0 | none | F3 seed-42 checkpoints | PIL | GNN selection |
| E1-L | RQ1, RQ2, RQ3, RQ5 | M | rf, xgb, mlp, sage, dirsage, dirsage_g, ra_dirsage | LOCAL | F3 | n/a | 5 | inherited | 7 × 4 = **28** | 0 | none | +7 seed-42 reused | HPO-B, HPO-G | Main comparison (primary feature set) |
| E1-F | RQ1, RQ5 | M | rf, xgb, mlp, sage, dirsage, dirsage_g, ra_dirsage | FULL | F3 | n/a | 5 | inherited from LOCAL | 7 × 5 = **35** | 0 | none | none | HPO-B, HPO-G | LOCAL vs FULL; "beyond precomputed features" |
| E2-TOPO | RQ1 | M | sage, dirsage trained **and** evaluated on maximally rewired graphs (P2, target ρ = 1.0) | LOCAL | F3 | n/a | 5 | inherited | 2 × 5 = **10** | 0 | P2 / max / 1 graph realisation per training seed | none | E1-L | Is the *real* topology useful, at fixed degree sequence and capacity? (cf. L10) |
| E3-AGG | RQ2 | M | sage vs dirsage vs dirsage_g | LOCAL | F3 | n/a | 5 | n/a | **0** | 0 | none | E1-L | E1-L | Direction and gating ablation by reuse |
| E4-REL | RQ3 | M | ri_dirsage_g (C7) and dirsage_g_pm (capacity control, D-29), plus reuse of ra_dirsage and dirsage_g | LOCAL | F3 | n/a | 5 | inherited (RA) | 5 + 5 = **10** | 0 | none | E1-L | E1-L | Proxies as features vs proxies in the gate; capacity-matched control |
| E5-ROB | RQ4 | M | sage, dirsage, dirsage_g, ra_dirsage, ri_dirsage_g | LOCAL | F3 | n/a | 5 | n/a | **0** | 5 × 5 × 6 × 3 = **450** | P1 and P2 / {0.10, 0.25, 0.50} / 3 | E1-L, E4-REL | E1-L, E4-REL | Inference-time structural robustness |
| E6-TEMP | RQ5 | M | all final checkpoints | both | n/a | n/a | n/a | n/a | **0** | 0 (Phase 9 predictions) | none | Phase 9 predictions | Phase 9 | Per-step, pre/post-43 analysis, shift |
| S-COST | support | M | 9 LOCAL models | LOCAL | n/a | n/a | 1 timing run each | n/a | **0** | **9** (timed single-model inference benchmark; ensemble cost reported separately as 5× single-model forward passes) | none | E1-L | E1-L | Efficiency; training cost logged during every fit |
| S-GATE | support | M | dirsage_g, ra_dirsage | LOCAL | n/a | n/a | 5 | n/a | **0** | 0 (gates exported during the evaluations above) | clean + E5-ROB | E1-L, E5-ROB | E1-L | Descriptive gate behaviour |

### Optional groups (not counted in the core budget)

| ID | Content | Training fits | Inference evals |
|---|---|---|---|
| O-LR | Logistic regression, 4-point grid × 3 folds (LOCAL) + FULL (deterministic: 1 run) | 13 | 0 |
| O-GCN | GCN: HPO 6 × 3 + 4 LOCAL + 5 FULL | 27 | 0 |
| O-UNI | Uniform directional fusion (inherits Dir-SAGE-G) | 5 | 0 |
| O-DISP | RA-DirSAGE + dispersion proxy | 5 | 0 |
| O-LOSS | BCE and focal (γ = 2) for mlp, dirsage_g, ra_dirsage | 30 | 0 |
| O-DEPTH | L ∈ {1, 3} for sage and ra_dirsage | 20 | 0 |
| O-UNK | Unknown nodes removed: sage, ra_dirsage | 10 | 0 |
| O-TIME | Time index included: rf, xgb, ra_dirsage | 15 | 0 |
| O-FROB | FULL inference-time robustness (sage, dirsage, dirsage_g, ra_dirsage, ri) | 0 | 450 |
| O-HPO+ | Separate HPO on FULL (all 7 tuned families) | 132 | 0 |
| O-SEED+ | 10 seeds for the four GNN variants (LOCAL) | 20 | 0 |
| O-DATA2 | Second dataset | out of scope | n/a |

## 5. Budget summary (core, recommended)

| Category | Training fits |
|---|---|
| Pilot training | 10 |
| Baseline HPO (rf, xgb, mlp) | 60 |
| GNN HPO (4 variants) | 72 |
| Main development training (E1-L 28 + E1-F 35) | 63 |
| Controlled ablation training (E4-REL 10 + E2-TOPO 10) | 20 |
| **Total training runs** | **225** |

| Checkpoints and evaluations | Count |
|---|---|
| Final eligible checkpoints | LOCAL 9 × 5 = 45 (7 reused from HPO) + FULL 7 × 5 = 35 + TOPO 2 × 5 = 10 → **90** |
| Inference-only evaluations, development | robustness 450 + cost benchmark 9 = **459** |
| Inference-only evaluations, Phase 9 test | clean 90 + perturbed 450 = **540** |

**Phase 1 budget change (D-31).** The capacity-matched control adds 5 fits (LOCAL, F3, 5 final seeds, inherited
configuration): 220 → **225**, 85 → 90 final checkpoints, +1 cost benchmark, +5 clean Phase 9 evaluations. PM is not
evaluated under perturbation (it is a clean-graph RQ3 control). If the user chooses D-37 option B (TX leakage-sensitivity
set), the total becomes 260. The final compute budget is approved only after the Phase 6 pilot measurements.

**Comparison with Phase 0:** 1,416 training runs (MVP) + about 46 pilot → **225** training runs, about an 84%
reduction. Main levers:
- HPO on LOCAL only, with 6–8 configurations instead of 20 per model × feature set.
- No multi-seed runs on F1/F2.
- No separately trained ablation variants where reuse suffices.
- Robustness evaluated by inference only.

### Alternatives

| Scope | Training fits | What changes |
|---|---|---|
| Lean | ~188 | FULL only for rf, xgb, mlp, sage, ra (−10); E2-TOPO only sage (−5); 4 shared GNN configs (−24) |
| **Core (recommended)** | **225** | as above |
| Core+ | ~319 | XGB 12 configs (+12), GNN 10 shared configs (+48), O-GCN (+27), O-UNI (+5) |

**Scientific adequacy.** Under the time-step bootstrap, the unit of statistical inference is the test time step
(n = 15), not the number of fits. More seeds or fits do not raise that ceiling. The core budget provides:
- 5 final seeds per compared model;
- identical tuning opportunities across GNN variants;
- every pre-registered primary contrast (STATISTICAL_ANALYSIS_PLAN §7).

The main remaining weakness is the small HPO budget (T09).

## 6. Duplicate-configuration check

- HPO F3 seed-42 runs and E1-L seed 42 are the **same** runs (reused, not retrained).
- E3-AGG and S-GATE introduce no fits.
- E2-TOPO graphs differ from E1-L (rewired), so these are not duplicates.
- E1-F differs from E1-L in its feature set.
- The machine check (`scripts/validate_docs.py`) asserts that no two training groups share an identical
  (model, feature set, fold, seed, graph variant, loss, depth) key.

## 7. Known hardware risks

See ENVIRONMENT_REPORT §3:
- CPU-only torch installed now; a CUDA venv is planned for Phase 1.
- 4 GB VRAM (full-snapshot training expected to fit).
- Nondeterministic CUDA scatter operations.
- WDDM timing noise.
