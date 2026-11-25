# Research Protocol

Status: **DRAFT / PENDING_APPROVAL**. Nothing in this document is frozen.
Machine-readable mirror: `configs/protocols/research_protocol_draft.yaml`.

## 1. Problem formulation

Each time step t ∈ {1, …, 49} gives a directed snapshot G_t = (V_t, E_t, X_t). Edges never cross time steps
(L01; to be verified). Labels y_v ∈ {0 = licit, 1 = illicit} exist for a subset V_t^L ⊂ V_t; the rest are
unknown. The task is **supervised binary node classification**: learn f(v | G_t) → P(y_v = 1), trained on
labelled nodes of training snapshots and evaluated on labelled nodes of later snapshots.

The study does *not* address unsupervised anomaly detection, and it does *not* claim real-time detection. All
claims concern **snapshot-level retrospective classification**: the whole snapshot (about 3 hours of
transactions, plus FULL features that use forward neighbours) is assumed available at prediction time.

## 2. Research questions and hypotheses

Notation: AP = average precision on the illicit class (definition in STATISTICAL_ANALYSIS_PLAN §1). Δ = paired
difference. "Significant" = the 95% temporal-block bootstrap CI excludes 0 after Holm correction within the
pre-registered primary family.

| RQ | H1 (alternative) | H0 (null) | Experiment | Independent variable(s) | Dependent | Controls | Primary metric | Test | Main validity threats |
|---|---|---|---|---|---|---|---|---|---|
| RQ1 Comparative performance | The best GNN has a higher AP than the best tabular model (XGBoost or RF) on the same feature set | ΔAP ≤ 0 | E1 | model family | AP, secondary metrics | split, feature set, HPO budget, seeds, early stopping | pooled test AP | paired temporal-block bootstrap of ΔAP; Holm | HPO-budget imbalance, post-43 regime, L09 leakage |
| RQ2 Topological contribution | With LOCAL features, GNNs on the real directed graph beat (a) the same GNN on a degree-preserving randomised graph and (b) the MLP | ΔAP(real − rand) ≤ 0 | E2 (+ E1 reuse) | topology ∈ {none, real, randomised}; features ∈ {LOCAL, FULL} | AP | architecture, hyperparameters, seeds | pooled AP | paired block bootstrap; interaction contrast (real−rand)_LOCAL − (real−rand)_FULL | aggregated-feature confounding, randomisation artefacts |
| RQ3 Direction awareness | Dir-SAGE has a higher AP than undirected GraphSAGE; both directions beat in-only and out-only | ΔAP ≤ 0 | E3 | direction mode ∈ {in, out, undirected, both} | AP | depth, width, features, HPO protocol | pooled AP | paired block bootstrap; Holm | capacity (2× parameters), empty in/out neighbourhoods |
| RQ4 Adaptive gating | Gated Dir-SAGE has a higher AP or a smaller temporal degradation than uniform fusion and the parameter-matched control | ΔAP ≤ 0 and Δdegradation ≥ 0 | E4 | fusion ∈ {sum (Dir-SAGE), uniform, gated, param-matched} | AP, degradation | channel transforms, masks, parameters (reported) | pooled AP | paired block bootstrap | capacity confounding, seed variance |
| RQ5 Temporal robustness | Performance decreases over test time steps; the decrease is associated with feature shift and prevalence change | slope = 0; no association | E6 | time step; shift measures (PSI, Wasserstein) | per-step AP/F1, degradation | frozen models, threshold | per-step AP | descriptive; Spearman ρ with block-aware CI; **no causal claim** | n = 15 steps, few illicit after step 43 |
| RQ6 Class imbalance | Weighted BCE or focal loss improves AP over plain BCE | ΔAP ≤ 0 | E5 | loss ∈ {BCE, WBCE, Focal} | AP, recall at low FPR | model, hyperparameters | pooled AP | paired block bootstrap | AP is rank-based and may be insensitive to loss weighting |
| RQ7 Computational efficiency | GNN gains (if any) come at a measurable cost in time and memory | n/a (descriptive) | E7 | model | train time, latency, RAM, VRAM, parameters | same hardware, warm-up, sync | cost per ΔAP | descriptive only | laptop GPU noise, WDDM |

Hypotheses are tested, not assumed. Negative and null results are reported with the same prominence.

## 3. Temporal split policy

| Set | Time steps | Use |
|---|---|---|
| Development pool | 1–34 | training, validation, HPO, model selection, thresholds |
| **Locked test** | **35–49** | **only in the Phase 9 final campaign** |

Rolling-origin validation (development only):

| Fold | Train | Validation |
|---|---|---|
| F1 | 1–16 | 17–22 |
| F2 | 1–22 | 23–28 |
| F3 | 1–28 | 29–34 |

- The test boundary (35) matches L01 and L10, which keeps results comparable with the literature.
- The boundaries are fixed **before** any data are seen and are never changed because of test results.
- Phase 2 will report class counts per fold. If a validation fold has fewer than about 50 illicit nodes, the
  issue is reported and a boundary change is proposed **before** any model is trained (D-05). It is never changed silently.

### 3.1 Final-model training (DECISION D-04, PENDING)

- **Option A (recommended):** final models are trained on 1–28. Early stopping and thresholds come from
  29–34, exactly as in F3. This avoids threshold transfer and epoch extrapolation, at the cost of 6 training steps.
- **Option B:** retrain on 1–34 with a fixed epoch count (the median best epoch over F1–F3, scaled
  proportionally) and thresholds from F3 out-of-fold predictions. More data, but the score distribution may
  shift, and the threshold transfer is then an assumption to validate.

## 4. Test-lock policy (fail-closed)

1. The test period (steps 35–49) is excluded from **all** of: HPO, model selection, early stopping, threshold
   selection, feature selection, architecture development, calibration fitting, normalisation fitting, and
   class-weight computation.
2. **Implementation (Phase 1/3):**
   - The data loader requires an explicit `TestAccessToken` object for any split containing steps ≥ 35.
   - The token is created only by the Phase 9 CLI command. That command checks for a signed approval file
     (`artifacts/manifests/test_authorization.json`). The file contains the user's approval text, a
     timestamp and the hash of the frozen experiment manifest.
   - Without the token, the loader raises an error (fail-closed). It never warns and continues.
3. **Allowed before Phase 9:** structural integrity checks of test snapshots (hashes, counts, NaN checks,
   degree distributions) and **aggregate** test-label counts per time step for the dataset report (D-07).
   Model scoring, predictions or metrics on the test period are not allowed.
4. Test-period **features** are never used to fit scalers, PCA, feature selection or shift references before Phase 9.
5. Shift statistics (E6) that involve test features are computed only in Phase 10, from the frozen data.
6. **One final campaign.** All frozen configurations are evaluated in a single campaign. Results are archived
   immediately. No configuration change is allowed afterwards. Any re-run (for example, after a crash) is
   logged as a new run, with the reason in ERRATA.md.
7. Leakage sentinel tests (Phase 3) assert that no development-time code path can read rows with step ≥ 35.

## 5. Leakage prevention

### 5.1 Temporal
- Edges do not cross time steps (L01; verified in Phase 2). Each snapshot is processed as its own graph, so
  there is no message passing from future snapshots. **Phase 3 asserts this with tests even if the data
  check passes.**
- In fold k, the model never sees snapshots after that fold's training range during training. Validation
  snapshots are scored only as inference graphs.

### 5.2 Labels
- Labels of validation and test nodes are never model inputs (no label features, no label propagation).
- Unknown nodes are never assigned labels.

### 5.3 Preprocessing
- Scalers (standardisation) are fitted per fold on the **training-range snapshots only**, using all nodes
  (labelled and unknown) in those snapshots. Unknown nodes are unlabelled but observed, and using their
  features does not use labels.
  - Alternative (D-06): labelled training nodes only.
- Class weights per fold: training-range labelled nodes only.
- No feature selection on any data before freezing, except the pre-defined feature-set choice.

### 5.4 Feature-level
- FULL features use forward (later) neighbours (L01). Results with FULL are labelled *retrospective*.
- The explicit time step: see DATASET_SPECIFICATION §4 and D-03.
- L09 reports split-isolation problems (address reuse). **Pending a full reading of L09**, the study will state
  this caveat and, where L09 provides the means, quantify it.

### 5.5 Within-snapshot ordering
The exact order of transactions inside a time step cannot be checked from the released data (no timestamps
beyond the step index). Any claim about strict real-time transaction-level detection is excluded.

## 6. Model-comparison fairness

- Same splits, same feature sets, same label masks, same evaluation code for every model.
- **HPO budget:** the same number of trials per model family (EXPERIMENT_MATRIX §2). Logistic Regression, which has a
  small space, may use an exhaustive grid of at most the same number of points.
- Same early-stopping rule for all neural models: validation AP, patience 30 epochs, at most 300 epochs,
  restore the best epoch. Final values are set in Phase 6 and frozen.
- Tabular baselines are *strong*: tuned XGBoost and RF, with class weighting allowed.
- Parameter counts are reported for every neural model. The gated model is compared with uniform fusion
  (same transforms, no gate) and with a parameter-matched Dir-SAGE (hidden size increased to match the
  gate's extra parameters). An exact match that cannot be reached is reported as a difference in parameter count.
- Graph construction for undirected models: symmetrise by adding reversed edges, remove duplicates, and add
  self-loops only where the architecture requires them (GCN). The same rule is used everywhere and logged.

## 7. Hyperparameter optimisation policy

- Spaces are defined in Phase 6 and frozen before Phase 7. A change requires user approval and an entry in DECISION_LOG.
- The objective is mean validation AP over F1–F3, with one seed (42) during search.
- Sampler: Optuna TPE (seeded) or random search with a fixed budget. **Failed or pruned trials are logged,
  not dropped.** A trial that hits OOM counts against the budget and is logged.
- The selected configurations are serialised and hashed (SHA-256 of canonical JSON). Phases 7–9 must use the
  hashed configurations.
- No large search starts before Phase 6 has measured the cost per trial.

## 8. Threshold selection and calibration

Three operating points are reported for every model:

1. **τ = 0.5** (default).
2. **τ_F1:** the threshold that maximises illicit F1 on the validation predictions (F3 validation, steps 29–34, under Option A).
3. **τ_lowFPR:** the largest-recall threshold with validation FPR ≤ 1% (pre-registered target; D-08).

On the test set we report recall and **actual** FPR at the frozen τ_lowFPR, and false positives per 1,000
evaluated licit transactions. Thresholds are chosen on validation only, so the test FPR may differ from the
target. Reporting that difference is a finding.

**Calibration (optional, E-extended).** Temperature scaling (neural models) or isotonic regression (trees), fitted
on validation predictions only. Calibrated and uncalibrated results are reported separately. Brier score and
reliability diagram.

## 9. Computational profiling (E7)

- CPU and GPU results are reported separately and never compared as a fair speed contest across devices.
- GPU timing: 10 warm-up iterations, `torch.cuda.synchronize()` before and after each timed region, at
  least 30 repetitions, median and IQR.
- Memory: `torch.cuda.max_memory_allocated` / `max_memory_reserved` (reset per run); peak process RSS via `psutil`.
- Inference latency = full-snapshot forward pass time per snapshot. Throughput = nodes per second.
- Parameter count, checkpoint size on disk.
- The background load at measurement time is recorded. The machine is a laptop with a WDDM display driver,
  so timing noise is expected and reported.

## 10. Experiment failure handling

- Every run gets a ledger row at start (status `RUNNING`), and it is updated to `COMPLETED`, `FAILED` (with
  traceback summary) or `ABORTED`.
- Failures are never retried silently. A retry is a new run with `retry_of = <run_id>`.
- OOM: logged as a failure. A mitigation (smaller batch / CPU fallback) is a protocol deviation and requires an ERRATA entry.
- Aggregates are computed only over `COMPLETED` runs, and the number of failed runs per cell is reported.

## 11. Reproducibility

See REPRODUCIBILITY.md (metadata schema, ledger, artifact immutability, determinism settings).
