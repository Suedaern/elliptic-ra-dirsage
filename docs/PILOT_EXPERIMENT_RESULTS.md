# Pilot Experiment Results (Phase 6B)

Status: §1 was written and committed **before** any real pilot job ran. The results sections are added after
execution. Every pilot result is a development-only feasibility observation (`PILOT_ONLY`): it is not a research
result, not used for model selection, and the pilot checkpoints are never reused as final checkpoints.

## 1. Execution design (pre-specified)

**Jobs.** The approved plan (`configs/experiments/pilot_plan_draft.yaml`, full SHA-256
`55b81e77a25b3870792306af419652361d68bf89ae083ee14ac09c246d76c4eb`) has 12 jobs:
- 10 training jobs on F3/TX with seed 42 (runs 1–10);
- 2 structural perturbation evaluations of run 7's checkpoint: eval 1 is P2 at ρ = 0.25 with base seed 101; eval 2
  is P1 at ρ = 0.25 with base seed 101.

Ledger experiment IDs:

| Experiment ID | Jobs |
|---|---|
| `PIL` | runs 1–9 |
| `PIL-REPEAT` | run 10 |
| `PIL-PERT` | evals 1–2, graph variants `P2-r025-s101` and `P1-r025-s101` |

The normal validation during training and the checkpoint round trip belong to the training job. The two perturbation
evaluations are separate ledger attempts.

**Authorisation.** `configs/authorizations/pilot_authorization.json` is created by
`research pilot-authorize`. It is sealed with its own SHA-256 and binds:
- phase FAZ_6B and the full plan hash;
- the 12 job IDs, with the configuration hash and device of each;
- fold F3, feature set TX and seed 42;
- at most 10 training jobs and 2 inference evaluations;
- the dataset manifest hash, graph artifact root and graph index hash;
- an expiry time and the user's approval statement.

It never covers HPO, main experiments or the final test. Every job is checked by `PilotGuard`; the configuration hash
actually built is checked against the bound hash. Development artifacts are loaded through the audited adapter (purpose
`pilot`) only inside `active_grant` for exactly that fold, feature set, dataset and graph root. When the pilot ends,
the authorisation is closed and revoked (`research pilot-close`).

**Execution.** `research pilot-execute` runs the jobs strictly one after another, each in its own process
(`research pilot-run --job N`), with a wall-clock limit of 7,200 s per job. On timeout the job is killed and recorded
as FAILED (TIMEOUT). Before each job:
- authorisation and job identity are checked;
- the configuration hash is checked against the bound one;
- the dataset and graph hashes are checked;
- a preflight checks available RAM ≥ 2 GiB, free disk ≥ 2 GiB, free VRAM ≥ 1 GiB for CUDA jobs, the expected device,
  an exclusive execution lock and a fresh output directory.

A failed preflight writes no ledger record. Then the ledger records PLANNED → RUNNING → COMPLETED | FAILED.

**Failure policy.**

| Failure | Exit code | Effect on the campaign |
|---|---|---|
| Out of memory, or non-finite loss or gradients (job level) | 10 | Later independent jobs continue |
| Authorisation, integrity or leakage failure, or an unexpected execution error (systemic) | 20 | Campaign stops |

- No retry, no batch change, no CPU fallback, no hyperparameter change.
- A job that already has an attempt is never re-run without a new approval.
- An evaluation whose source run did not complete is skipped.
- Low AP is not a failure.

**Artifacts.** Each attempt is written once to `artifacts/pilots/phase6b/<run>_<model>/<attempt>/` (git-ignored):
- `job_header.json`: authorisation hash, identity, git state, environment fingerprint, preflight;
- the checkpoint and its metadata;
- validation predictions;
- gate weights (directional models);
- `run_record.json`, or `failure.json` for a failed attempt.

Only aggregate summaries are committed.

**Pre-specified descriptive rules.**
- Thresholds: `default` = 0.5, plus `f1_opt` and `low_fpr` (target FPR 0.01) selected on the same validation
  predictions. Their metrics are descriptive and optimistic. The perturbation evaluations reuse run 7's clean
  thresholds.
- Gate saturation indicator: a node with at least 2 available channels is saturated if its largest weight is ≥ 0.99.
  "Collapse" is flagged if more than 90 % of such nodes are saturated or the mean normalised entropy is below 0.1. It
  is a pilot observation, never an automatic redesign trigger.
- Checkpoint round trip and run 7 vs run 10: see PILOT_REPRODUCIBILITY_ASSESSMENT §1.

**Rehearsal.** `tests/integration/test_phase6b_pilot.py` runs the whole path (all 12 jobs, audit, closure) on synthetic
fixtures with a temporary ledger and authorisation, before any real job.

## 2. Execution (results)

Authorisation `430cd1439b04…` was issued 2026-11-27 06:17 UTC and closed and revoked at 06:22:40 UTC after
completion. The campaign ran 06:18:08–06:22:25 UTC, strictly sequentially, after the pre-execution commit `f06070f`.

| Item | Count |
|---|---|
| Training jobs attempted | 10 |
| Training jobs completed | 10 |
| Training jobs failed | 0 |
| Perturbation evaluations | 2 / 2 completed |
| Retries | 0 |
| Unauthorised jobs | 0 |
| Ledger stages hpo / dev / test | 0 / 0 / 0 |

The research ledger export is `artifacts/manifests/ledger.jsonl` (12 attempts, all COMPLETED). `research pilot-audit`
passed 11/11 checks:
- authorisation sealed and bound;
- ledger integrity and artifact references;
- no unauthorised stages;
- 10/10 checkpoints and 12/12 prediction artifacts verified;
- complete resource profiles;
- PILOT_ONLY marking;
- authorisation references;
- test lock LOCKED (0/1);
- restricted artifacts git-ignored.

Every job recorded `git_dirty = true`. The only pending change was the appended test-access audit log
(`artifacts/manifests/test_access_audit.jsonl`, written by the regression run). All code was committed in `f06070f`.

## 3. Correctness checks (all 10 training jobs: pass)

- TX = 21 columns, equal to the approved mapping, without txId or time-step columns.
- Training snapshots 1–28 and validation 29–34, with every step below 35.
- Feature scaler fitted on steps 1–28; proxy scaler fitted on steps 1–28 (proxy models).
- Supervised population = labelled training nodes (2,542 illicit / 22,665 licit).
- The 91,322 unknown training nodes are kept as graph context in the neural models and never enter the loss.
- pos_weight = 22,665 / 2,542 = 8.9162, from training labels only.
- Validation metrics use 4,687 labelled nodes; 15,049 unknown nodes are excluded.
- Graph inputs: GraphSAGE uses the undirected view, every directional model the directed graph, MLP/RF/XGB no graph.
- Prediction rows, steps and labels align with the fold.
- Checkpoint selection uses validation AP; no validation-based parameter update (engine structure; sentinels M5, M13).

## 4. Validation metrics (development only; f1_opt and low_fpr thresholds are optimistic)

| Run | Model | Pooled AP | Macro snapshot AP | ROC-AUC | F1 @0.5 | F1 @f1_opt | MCC @f1_opt | Best / stop |
|---|---|---|---|---|---|---|---|---|
| 1 | RF | 0.528 | 0.480 | 0.780 | 0.426 | 0.588 | 0.509 | – (500 trees) |
| 2 | XGBoost | 0.603 | 0.614 | 0.806 | 0.319 | 0.582 | 0.493 | 31 / 82 rounds |
| 3 | MLP | 0.545 | 0.575 | 0.817 | 0.542 | 0.578 | 0.524 | 26 / 46 |
| 4 | GraphSAGE | 0.632 | 0.529 | 0.838 | 0.496 | 0.573 | 0.468 | 14 / 34 |
| 5 | Dir-SAGE | 0.739 | 0.638 | 0.891 | 0.585 | 0.711 | 0.647 | 92 / 112 |
| 6 | Dir-SAGE-G | 0.764 | 0.662 | 0.917 | 0.627 | 0.717 | 0.651 | 104 / 124 |
| 7 | RA-DirSAGE | 0.675 | 0.558 | 0.882 | 0.585 | 0.657 | 0.573 | 48 / 68 |
| 8 | RI-DirSAGE-G | 0.514 | 0.413 | 0.774 | 0.379 | 0.504 | 0.383 | 15 / 35 |
| 9 | SP-DirSAGE | 0.748 | 0.661 | 0.913 | 0.638 | 0.677 | 0.594 | 99 / 119 |
| 10 | RA-DirSAGE (repeat) | 0.675 | 0.558 | 0.882 | 0.585 | 0.657 | 0.573 | 48 / 68 |

Precision, recall, FPR, balanced accuracy, FP per 1,000 licit transactions and confusion matrices at all three
thresholds are in `artifacts/metrics/phase6b/pilot_records.json`. Every low_fpr threshold was feasible (validation
FPR 0.007–0.0098); no validation snapshot was excluded (each has both classes).

**Interpretation limits.**
- These are single-seed feasibility runs with untuned, provisional configurations.
- RF and XGBoost are unweighted (`class_weight=None`, `scale_pos_weight=1`). That is a pilot setting, not the final
  imbalance comparison policy.
- Nothing here ranks the models, supports a superiority claim, or justifies removing a baseline or changing a
  research question.
- Early best epochs (GraphSAGE 14, RI-DirSAGE-G 15) and the gap between Dir-SAGE-G and RA-DirSAGE at a single seed are
  recorded as observations only.

## 5. Training diagnostics

**Neural models.**
- Initial training loss 1.23–1.28 (weighted BCE, node-level mean). Final loss: MLP 0.905, SAGE 0.768, Dir-SAGE 0.444,
  Dir-SAGE-G 0.449, RA 0.594, RI 0.832, SP 0.454.
- Every model stopped on patience 20; none reached the 200-epoch cap.
- Losses and gradients stayed finite.
- Optimiser: Adam (lr 1e-3, coupled L2 weight decay 5e-4, betas 0.9/0.999).
- Parameters: MLP 9,793, SAGE 17,985, Dir-SAGE 26,177, Dir-SAGE-G 27,335, RA and SP 27,359, RI 27,591.

**XGBoost.**
- The best iteration is 31 by exact scikit-learn AP (0.6034, equal to the pooled AP of the stored predictions).
- Training stopped after 50 rounds without improvement, at 82 rounds; the device was CPU.
- Prediction uses trees 0–31, verified with an explicit `iteration_range`; the best iteration survives the round trip.
- The auxiliary "all rounds differ" diagnostic is uninformative; see ERRATA.

**RF.** 500 fitted trees on 21 features; 55.5 MB checkpoint, hash-verified before unpickling.

**Checkpoint round trip.**
- Reloaded parameters are bitwise identical for every neural model.
- Prediction difference: 0 for RF, XGB and MLP; 4.7e-8 to 1.9e-7 for the graph models (CUDA scatter order). All are
  within the pre-specified 1e-6.

## 6. RA-DirSAGE gate diagnostics (run 7, clean validation; descriptive, not causal or reliability scores)

The validation checks all pass:
- masked channels are exactly 0;
- weights lie in [0, 1] and sum to 1 (maximum deviation 1.3e-7);
- every value is finite;
- the masks equal the availability of the active graph;
- there are 0 masked-channel violations.

No validation node is isolated. Availability patterns: self+in 3,738, self+out 5,665, self+in+out 10,333.

| Layer | Mean self / in / out | Mean when available (in / out) | Normalised entropy (mean / median, k ≥ 2) | Saturated (max ≥ 0.99) | Argmax share when k = 3 (self / in / out) |
|---|---|---|---|---|---|
| 1 | 0.478 / 0.243 / 0.279 | 0.341 / 0.344 | 0.874 / 0.954 | 3.1 % | 0.70 / 0.21 / 0.09 |
| 2 | 0.584 / 0.146 / 0.270 | 0.205 / 0.333 | 0.759 / 0.927 | 11.4 % | 0.83 / 0.00 / 0.17 |

No collapse indicator fired (rule fixed in §1). Layer 2 leans towards the self channel and never makes the incoming
channel the largest weight when all three channels are available. This is a pilot observation and no reason to
redesign. Dir-SAGE-G, RI and SP passed the same validation without collapse; Dir-SAGE-G's layer-2 normalised entropy is
0.44 and its saturation 22.8 %.

## 7. Structural perturbation pilot (run 7 checkpoint; no retraining; run 7's clean thresholds)

The original graph artifacts are unchanged (graph index hash identical before and after). Checks for both conditions:
- node IDs and labels are unchanged;
- every perturbed edge hash equals the manifest;
- proxies are recomputed on the perturbed graph through the float64 path with the training proxy scaler (reused, never
  refitted);
- availability masks are recomputed from the active graph and equal the gate masks;
- predictions are aligned with the clean predictions.

The clean reference is run 7's stored predictions; no additional clean forward pass was run.

| Metric | Clean | P1 ρ = 0.25 (seed 101) | P2 ρ = 0.25 (seed 101) |
|---|---|---|---|
| Realised corruption (pooled; min–max per step) | – | 0.24999 (0.24990–0.25015), ACHIEVED_EXACT_COUNT | 0.25032 (0.25000–0.25068), ACHIEVED |
| In/out degrees preserved | – | no (deletion) | yes, every step |
| Pooled AP | 0.6753 | 0.6255 (−0.0497; −7.4 %) | 0.5654 (−0.1099; −16.3 %) |
| Macro snapshot AP | 0.5579 | 0.5338 (−0.0241) | 0.4790 (−0.0789) |
| ROC-AUC | 0.8817 | 0.8601 | 0.8282 |
| F1 / FPR at τ = 0.5 | 0.585 / 0.296 | 0.541 / 0.319 | 0.539 / 0.318 |
| F1 / FPR at τ = f1_opt (0.572) | 0.657 / 0.175 | 0.608 / 0.174 | 0.561 / 0.200 |
| F1 / FPR at τ = low_fpr (0.726) | 0.416 / 0.0098 | 0.334 / 0.0085 | 0.335 / 0.0157 |
| Mean per-node gate change, layer 1 / 2 (½·L1) | – | 0.120 / 0.107 | 0.047 / 0.071 |
| Mean self weight, layer 1 / 2 | 0.478 / 0.584 | 0.571 / 0.638 | 0.484 / 0.593 |
| Nodes whose availability pattern changed | – | 6,073 | 0 |
| Inference wall time (predict) / GPU peak allocated | – | 0.149 s / 47.2 MB | 0.152 s / 47.5 MB |
| Fold construction (float64 proxy path) | – | 5.46 s | 5.34 s |

**Interpretation limits.**
- One nonzero level per type, so no corruption-curve RDA is computed.
- One model and one seed, so this is not a robustness comparison.
- The thresholds were selected on clean validation data.

**P1 shifts weight towards the self channel.** Deletion removes neighbours (6,073 nodes changed availability pattern),
so P1 moves more weight to self than P2 does.
