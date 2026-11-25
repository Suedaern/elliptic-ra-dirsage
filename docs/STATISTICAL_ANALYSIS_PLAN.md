# Statistical Analysis Plan

Status: **DRAFT / PENDING_APPROVAL**. This plan is pre-registered: it is fixed before the test set is opened, and any
later change is logged in ERRATA.md as a deviation.

## 1. Metrics

The positive class is always **illicit (y = 1)**.

**Primary metric: Average Precision (AP)**
- AP = Σ_n (R_n − R_{n−1}) · P_n over score-sorted thresholds. This is the step-wise definition, as in
  `sklearn.metrics.average_precision_score`. **It is not a trapezoidal PR-AUC.**
- Trapezoidal PR-AUC is not reported, to avoid the known optimistic interpolation.

**Secondary metrics:** illicit F1, precision, recall, ROC-AUC, MCC, balanced accuracy, FPR, confusion matrix,
each at the three operating points (τ = 0.5, τ_F1, τ_lowFPR). Accuracy is supporting only.

**Operational metrics:** recall at τ_lowFPR; realised test FPR at τ_lowFPR; FP per 1,000 evaluated licit transactions.

**Calibration (optional):** Brier score, reliability diagram (10 equal-mass bins).

## 2. Aggregation levels

- **Pooled:** all labelled test nodes of steps 35–49 are concatenated, and the metric is computed once. Pooled AP is
  the primary endpoint.
- **Time-step macro:** the metric is computed per time step, then averaged over the steps where it is defined.
- **Per step:** a curve over steps 35–49 (E6).

Pooled and macro results are always reported separately.

## 3. Undefined-metric policy

| Situation at a time step | AP / recall / F1 | Precision | ROC-AUC / MCC | Action |
|---|---|---|---|---|
| No illicit nodes | undefined | undefined if no positive predictions | ROC-AUC undefined | Mark `NaN` (never 0). Exclude from the macro average. Report the count of excluded steps. |
| No licit nodes | AP defined; ROC-AUC undefined | n/a | n/a | Same as above |
| No positive predictions | precision undefined; F1 = 0 only if recall is defined (by convention reported as F1 = 0 *and* flagged) | NaN | MCC undefined | Flag |

Phase 2 reports the number of illicit nodes per test step from aggregate counts (D-07), so the number of steps
with defined metrics is known before any model is evaluated.

## 4. Seeds

Seed replicates measure **training stochasticity**, not sampling uncertainty over data. They are never treated as
independent datasets.

For each model configuration we report the mean, standard deviation and median of the metric across the 5 seeds,
and the min/max.

For inference about model differences, each configuration's predictions are first **averaged over seeds at the
probability level** (a seed ensemble), giving one prediction per node. A secondary analysis repeats the
comparison per seed and reports the fraction of seeds that agree in sign.

## 5. Uncertainty: temporal-block paired bootstrap (primary)

Nodes in a snapshot are dependent (they share a graph and a time), so a node-level naive bootstrap is **not**
the primary method.

- **Resampling unit:** time step (test steps 35–49, n = 15).
- **Procedure:** for b = 1…B (B = 10,000), sample 15 steps with replacement (paired: the same draws for both models),
  pool all labelled nodes from the drawn steps, and compute ΔAP = AP_A − AP_B. Report the percentile 95% CI.
- **Temporal dependence:** a moving-block variant (L31) with block length ℓ = 3 is run as a robustness check.
- **Degenerate resamples:** draws with zero illicit nodes are rejected and redrawn. The rejection rate is reported.

**Power caveat.** With n = 15 steps, and few illicit nodes after the step-43 regime change (L01), the CIs will be
wide. The study reports this explicitly. It also reports a **pre-43 versus post-43 split** as a descriptive,
pre-registered stratification (steps 35–42 versus 43–49).

## 6. Effect sizes

- ΔAP (absolute) with its 95% CI is the main effect size.
- Relative improvement ΔAP / AP_B.
- For per-step paired differences, the median difference and Cliff's δ across steps (descriptive).
- No Cohen's d on seed replicates as an indicator of practical significance (it is inflated by low seed variance).

## 7. Hypothesis tests and multiple comparisons

**Primary family** (pre-registered; Holm–Bonferroni at α = 0.05):

| # | Contrast | Feature set |
|---|---|---|
| P1 | best GNN (selected on **validation**) vs best tabular (selected on **validation**) | FULL* |
| P2 | same as P1 | LOCAL* |
| P3 | sage real vs sage randomised | LOCAL* |
| P4 | dirsage vs sage | LOCAL* |
| P5 | dirsage_gated vs dirsage_uniform | LOCAL* |
| P6 | dirsage_gated vs dirsage_pm | LOCAL* |

The p-value comes from the bootstrap: twice the smaller tail proportion of ΔAP ≤ 0 (or ≥ 0).

**Secondary** (reported with unadjusted CIs and labelled exploratory): every other pairwise contrast, the E5
losses, E9, and the per-step tests.

**Supporting test:** the Wilcoxon signed-rank test over per-step AP differences (the steps where AP is defined).
It is reported only as a robustness check, given its low power at n ≤ 15.

**Interpretation rule.** A difference is described as an "improvement" only if the Holm-adjusted CI excludes 0.
Otherwise the text says "no detectable difference at this sample size". No superiority language is used without
significance.

## 8. Temporal robustness analysis (E6)

- **Per-step AP / F1 curves** with seed bands.
- **Degradation:** (mean AP over steps 35–42) − (mean AP over steps 43–49), plus the slope of AP over steps
  (Theil–Sen estimator).
- **Feature shift per test step relative to the training range:**
  - PSI per feature (10 quantile bins defined on the training range, ε-smoothing), summarised by the median and the
    90th percentile across features.
  - 1-D Wasserstein distance per standardised feature, summarised the same way.
- **Prevalence change:** illicit share per step.
- **Association:** Spearman ρ between the shift summaries and the per-step AP, with the CI from the step bootstrap.
  **Descriptive only; never interpreted causally.**
- Shift measures that use test features are computed only after Phase 9 unlock.

## 9. Gate analysis (E8)

- Distributions of α_self, α_in and α_out (layers 1 and 2) by class, by in-degree and out-degree bins (0, 1, 2–3,
  4–10, >10), by time step, by TP/FP/TN/FN group (at τ_F1), and against confidence |p − 0.5|.
- Statistics: medians and IQRs; Kruskal–Wallis across bins (descriptive), with an effect size (ε²).
- **Mechanical masking:** nodes with masked channels have α fixed by construction (for example, an isolated node
  has α_self = 1). These nodes are analysed separately so that the mask does not drive the results.
- Language: "the model assigns higher weight to …", never "the model uses X because …".

## 10. Software

scipy.stats, numpy, and sklearn.metrics, with versions recorded. The bootstrap code is unit-tested on synthetic
data with known AP (Phase 1/4).
