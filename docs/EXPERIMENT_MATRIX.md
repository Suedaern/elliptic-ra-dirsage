# Experiment Matrix and Computational Budget (Phase 0.5)

Status: **DRAFT / PENDING_APPROVAL**. Machine-readable mirror: `configs/experiments/experiment_matrix_draft.yaml`.

## 1. Counting conventions

- **Fit** = one model training run (one model × feature set × fold × seed × variant).
- **Eval** = scoring one trained model on one split.
- S = 5 seeds (42, 123, 2026, 3407, 5678) for stochastic models. `lr` is deterministic: 1 run.
- Fo = 3 rolling-origin folds (F1, F2, F3).
- FS = 2 primary feature sets: `LOCAL*` and `FULL*`, where * = with or without time, depending on D-03.
- Under **Option A** (D-04), the final test models **are** the F3 models of the frozen configurations, so the final
  campaign needs **no retraining**: only test evaluations of saved F3 checkpoints. Under Option B, add one
  retraining per final model.
- Pilots, HPO, development runs and the final test campaign are counted separately. Pilot results are
  never mixed with final results.
- **No runtime estimates are given.** No measurements exist yet. Phase 6 measures t_fit per model family; the
  total is then Σ (fits × t_fit), reported before Phase 7 starts.

## 2. Hyperparameter optimisation (Phase 7, before E1)

| Item | MVP | Extended |
|---|---|---|
| Models tuned | all 8 families | all 8 |
| Feature sets | 2 | 2 |
| Trials per model × FS | 20 | 40 |
| Folds per trial | 3 | 3 |
| Seeds per trial | 1 (42) | 1 |
| **Fits** | 8 × 2 × 20 × 3 = **960** | **1,920** |

Controls (`dirsage_uniform`, `dirsage_pm`, `sage_in`, `sage_out`) are **not tuned separately**. They inherit the
frozen optimiser hyperparameters of their parent (`dirsage_gated` for E4, `dirsage` for E3), so only the factor
of interest changes. Validity note: the inherited hyperparameters may favour the parent model. Reported in THREATS T09.

## 3. Development experiment groups

| ID | RQ | Models | Feature sets | Seeds | Folds | Training fits | Reuses | Depends on | Status | Justification |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | RQ1 | 8 families | LOCAL*, FULL* | 5 (lr: 1) | 3 | (7×5+1)×2×3 = **216** | n/a | HPO | **Mandatory** | Main comparison |
| E2 | RQ2 | sage, dirsage, dirsage_gated on a **randomised** graph | LOCAL*, FULL* | 5 | 3 | 3×2×5×3 = **90** | real-graph and MLP runs from E1 | E1 configs | **Mandatory** | Real versus randomised topology at fixed features; LOCAL primary, FULL for the interaction |
| E3 | RQ3 | sage_in, sage_out | LOCAL* | 5 | 3 | 2×5×3 = **30** | sage (undirected), dirsage from E1 | E1 configs | **Mandatory** | Direction ablation |
| E4 | RQ4 | dirsage_uniform, dirsage_pm | LOCAL* | 5 | 3 | 2×5×3 = **30** | dirsage, dirsage_gated from E1 | E1 configs | **Mandatory** | Gating versus capacity |
| E5 | RQ6 | mlp, sage, dirsage_gated × {BCE, Focal} | LOCAL* | 5 | 3 | 3×2×5×3 = **90** | WBCE runs from E1 | E1 configs | **Mandatory** | Loss comparison on a small pre-specified model set |
| E6 | RQ5 | all frozen models | as frozen | n/a | n/a | **0** | Phase 9 test predictions | Phase 9 | **Mandatory** | Analysis only |
| E7 | RQ7 | all 8 families | LOCAL* | 1 seed for the timing benchmark | n/a | **0 extra** (instrumentation in all runs plus an inference benchmark on saved checkpoints) | checkpoints | E1 | **Mandatory** | Cost |
| E8 | C4 | dirsage_gated | LOCAL*, FULL* | 5 | n/a | **0** | saved gate weights | E1, Phase 9 | **Mandatory** | Descriptive gate analysis |
| E9a | sens. | sage, dirsage, dirsage_gated with unknown nodes **removed** | LOCAL* | 5 | 3 | **45** | n/a | E1 | Optional | Unknown-node dependence |
| E9b | sens. | rf, xgb, mlp, sage, dirsage_gated with the **alternative** time-feature choice | LOCAL | 5 | 3 | **75** | n/a | E1 | Optional (becomes mandatory if D-03 picks no-time as primary, to quantify the effect of the time index) | Time-index effect |
| E9c | sens. | sage, dirsage_gated with depth ∈ {1, 3} | LOCAL* | 5 | 3 | **60** | 2-layer runs from E1 | E1 | Optional | Depth sensitivity |
| E10 | ext. | calibration (temperature / isotonic) | as frozen | n/a | n/a | **0** (post-hoc on validation predictions) | predictions | E1 | Optional | Calibration |

**Development totals**
- MVP (mandatory): 216 + 90 + 30 + 30 + 90 = **456 fits** + 960 HPO fits = **1,416 fits**.
- Extended (+ E9a, b, c, + E4 on FULL (30), + HPO at 40 trials): 456 + 45 + 75 + 60 + 30 = 666 fits + 1,920 HPO = **2,586 fits**.

Validation evaluations: one per development fit (the validation fold), plus the training-range evaluation for diagnostics.

## 4. Pilot (Phase 6)

| Pilot | Fits |
|---|---|
| One F3 run per family × 2 FS (seed 42), recording time, memory and convergence | 16 |
| HPO feasibility: 3 trials × 8 families on LOCAL*, F3 only | 24 |
| Determinism check: 2 identical runs for mlp, sage, dirsage_gated (GPU) | 6 |
| **Total** | **≈ 46** |

Pilot artifacts are written to `artifacts/pilots/` and are never used in results.

## 5. Final locked-test campaign (Phase 9; separate approval)

Option A: evaluate the saved F3 checkpoints of every frozen mandatory configuration.

| Group | Test evals |
|---|---|
| E1 | (7×5 + 1) × 2 = 72 |
| E2 | 3×2×5 = 30 |
| E3 | 2×5 = 10 |
| E4 | 2×5 = 10 |
| E5 | 3×2×5 = 30 |
| Optional E9 (if run) | up to 45 + 75 + 60 = 180 / 3 folds → 60 |
| **Mandatory total** | **152 test evaluations, 0 retraining fits** |

## 6. Scope recommendation

**Minimum viable academic scope (recommended for the course):** HPO at 20 trials; E1–E8 mandatory; E9 optional,
in priority order E9b (time index), then E9a (unknown nodes), then E9c (depth).

**Extended scope:** 40-trial HPO, E4 and E5 on FULL, all of E9, calibration (E10), and possibly 10 seeds for the
gated model and Dir-SAGE if the seed variance is large relative to ΔAP.

## 7. Known hardware risks

- 4 GB VRAM: expected to fit full-snapshot training (ENVIRONMENT_REPORT §3). Verified in the pilot.
- The installed PyTorch is CPU-only. A CUDA build in a venv is required (Phase 1).
- Nondeterministic CUDA scatter operations (used for mean aggregation) can make GPU runs non-bit-reproducible.
  Measured in the pilot. If the variance is material, the deterministic algorithms flag or CPU training is used for GNNs.
- Laptop thermal throttling and WDDM noise in the timing measurements.

## 8. Not yet estimable

Wall-clock per fit, total campaign duration, and the HPO wall-clock: all wait for the Phase 6 measurements.
