# Pilot Experiment Plan (Phase 6B; DRAFT, not authorised)

Machine-readable plan: `configs/experiments/pilot_plan_draft.yaml` (schema `pilot-plan/v1`, validated by
`experiments.pilot.PilotPlan`; plan SHA-256 `55b81e77a25b3870792306af419652361d68bf89ae083ee14ac09c246d76c4eb`).
`elliptic-gnn research pilot-plan` prints it. Pilot results are not research results and are not used for model
selection.

## 1. Allocation (unchanged: matrix group PIL, 10 training runs + 2 inference evaluations)

The existing matrix allocation already covers every required model: RF and XGBoost on CPU, the seven neural models on
CUDA, and the tenth slot is the pre-existing determinism repeat of RA-DirSAGE. No change was needed. The five approved
uniform-fusion runs (E-UNI, D-69) are separate from the pilot budget.

## 2. Runs

Data scope: fold F3, feature set TX (21 features), training steps 1–28, validation steps 29–34, no test access. Seed 42.

| Run | Model | Feature set | Fold | Seed | Device | Configuration (provisional, D-56) | Maximum training |
|---|---|---|---|---|---|---|---|
| 1 | rf | TX | F3 | 42 | CPU | 500 trees, max_features sqrt, min_samples_leaf 1, class_weight None | 500 trees |
| 2 | xgb | TX | F3 | 42 | CPU | depth 6, lr 0.05, subsample 1.0, colsample 1.0, scale_pos_weight 1, exact-AP early stopping 50 | ≤ 2,000 rounds |
| 3 | mlp | TX | F3 | 42 | CUDA | hidden 64, lr 1e-3, dropout 0.2, weight decay 5e-4 (Adam) | ≤ 200 epochs, patience 20 |
| 4 | sage | TX | F3 | 42 | CUDA | as run 3 | ≤ 200 epochs, patience 20 |
| 5 | dirsage | TX | F3 | 42 | CUDA | as run 3 | ≤ 200 epochs, patience 20 |
| 6 | dirsage_g | TX | F3 | 42 | CUDA | as run 3 | ≤ 200 epochs, patience 20 |
| 7 | ra_dirsage | TX | F3 | 42 | CUDA | as run 3 | ≤ 200 epochs, patience 20 |
| 8 | ri_dirsage_g | TX | F3 | 42 | CUDA | as run 3 (input 21 + 4) | ≤ 200 epochs, patience 20 |
| 9 | sp_dirsage | TX | F3 | 42 | CUDA | as run 3 | ≤ 200 epochs, patience 20 |
| 10 | ra_dirsage (repeat) | TX | F3 | 42 | CUDA | identical to run 7 (determinism check) | ≤ 200 epochs, patience 20 |

Inference evaluations: run 7's checkpoint on P2 (ρ = 0.25, base seed 101) and on P1 (ρ = 0.25, base seed 101), as the
perturbation dry run.

## 3. Limits and failure policy

Maximum 7,200 s wall per run; 4 GB device memory; snapshot grouping 4; OOM or training failure → FAILED with reason and
GPU diagnostics, partial artifacts kept, **no retry, no batch change, no CPU fallback** (RESEARCH_EXECUTION_POLICY §6).

## 4. Measurements (RESOURCE_PROFILING §7)

Data loading, graph preparation and proxy preparation time; training wall time; time per epoch; best and last epoch; CPU
time; peak process RSS; peak GPU allocated and reserved memory; model-only and end-to-end inference latency; checkpoint
size. Determinism: run 10 vs run 7 (validation AP and prediction differences), reported, not assumed.

## 5. What the pilot decides (Phase 6C, with user approval)

Epoch limit and patience (D-56), the HPO candidate lists (`configs/experiments/hpo_candidates_draft.yaml`), the runtime
budget, and attainability checks for the perturbation levels. Nothing is frozen by the pilot itself.
