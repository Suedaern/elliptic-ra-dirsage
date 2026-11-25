# Statistical Analysis Plan

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1). Pre-registered before test unlock. Every later
change is an ERRATA entry.

## 1. Metrics

- **Positive class:** illicit.
- **Primary metric:** Average Precision, AP = Σ_n (R_n − R_{n−1}) P_n, step-wise (`sklearn.metrics.average_precision_score`).
  It is not trapezoidal PR-AUC, and trapezoidal PR-AUC is not reported.
- **Secondary metrics:** illicit F1, precision, recall, ROC-AUC, MCC, balanced accuracy, FPR, confusion matrix,
  each at τ = 0.5, τ_F1 and τ_lowFPR.
- **Operational metrics:** recall at τ_lowFPR, realised FPR, FP per 1,000 licit.
- **Robustness metric:** RDA (STRUCTURAL_ROBUSTNESS_PROTOCOL §8).
- Accuracy is supporting only.

## 2. Aggregation levels

- **Pooled AP** over all labelled test nodes: the primary endpoint.
- **Time-step macro AP:** the mean over steps where AP is defined.
- **Per-step curves.**

Pooled and macro results are always reported separately.

## 3. Undefined metrics

- A step with no illicit (or no licit) labelled nodes gives undefined AP, recall, ROC-AUC or MCC. These are recorded
  as `NaN`, **never 0**, are excluded from the macro averages, and the excluded steps are counted and reported.
- If there are no positive predictions, precision is undefined (`NaN`, flagged).
- Phase 2 reports aggregate illicit counts per test step (D-07), so the number of defined steps is known before any evaluation.

## 4. Dependency structure and units

The data have **nested, non-independent** sources of variation:

```
test time step t (n = 15; the unit of resampling)
  └─ labelled nodes within t (dependent: shared graph and time)
model seed s (5; training stochasticity, NOT independent data)
perturbation realisation k (3; Monte-Carlo replicates of a synthetic process, NOT independent data)
```

**Rules:**
1. Nodes are never resampled independently (no node-level naive bootstrap).
2. **Model seeds** are collapsed into a **seed ensemble** (mean predicted probability per node) before
   inference. The per-seed spread is reported descriptively: mean, SD, median, min/max, and the fraction of seeds agreeing in the sign of Δ.
3. **Perturbation realisations** are collapsed by averaging the metric over k within each (model, type, level). The spread across k is reported descriptively.
4. **Time steps** are the resampling unit for all confidence intervals.

Seeds, realisations and steps are never stacked into one sample as if they were independent observations.

## 5. Confidence intervals: paired time-step bootstrap

- B = 10,000.
- Each draw takes 15 test steps with replacement; **the same draw is used for both models** (paired).
- Pool the labelled nodes of the drawn steps, compute the statistic (ΔAP, or ΔRDA via the per-step contributions of §6), and report percentile 95% CIs.
- Draws with zero illicit nodes are redrawn, and the redraw rate is reported.
- **Sensitivity:** a moving-block bootstrap (L31) with block length 3.
- **Power caveat:** n = 15 steps, with very few illicit nodes after step 43 (L01, L10). CIs will be wide, and the report says so explicitly.

## 6. Robustness statistics (RQ4)

For model m, type P2, and level ρ ∈ {0, 0.10, 0.25, 0.50}:

1. Compute ensemble predictions per realisation k on the perturbed graph G_t^{(ρ, k)}.
2. AP_m(ρ) = (1/3) Σ_k AP(pooled over the drawn steps | k).
3. RDA_m = AP_m(0) − AUPC_m, with AUPC computed by the trapezoidal rule over ρ and normalised by 0.5.

Bootstrap: resample time steps (as in §5). Within each draw, recompute AP_m(ρ) for every ρ and k on the same steps,
for both models, and form ΔRDA = RDA_ra − RDA_dirsage_g. Realisations and levels stay nested within steps.

Descriptive extras: AP(ρ) curves with bands across realisations, worst-condition AP, P1 results, and gate shifts.

## 7. Pre-registered primary family (Holm–Bonferroni, α = 0.05)

| ID | RQ | Contrast | FS | Statistic |
|---|---|---|---|---|
| PF1 | RQ1 | best GNN vs best tabular, each chosen by **F3 validation AP** (seed ensemble) among {sage, dirsage, dirsage_g, ra_dirsage} and {rf, xgb} | FULL | ΔAP |
| PF2 | RQ1 | sage (real graph) vs sage (E2-TOPO rewired) | LOCAL | ΔAP |
| PF3 | RQ2 | dirsage vs sage | LOCAL | ΔAP |
| PF4 | RQ2 | dirsage_g vs dirsage | LOCAL | ΔAP |
| PF5 | RQ3 | ra_dirsage vs dirsage_g | LOCAL | ΔAP |
| PF6 | RQ3 | ra_dirsage vs ri_dirsage_g | LOCAL | ΔAP |
| PF7 | RQ4 | ra_dirsage vs dirsage_g | LOCAL | −ΔRDA (P2) |

- The p-value is twice the smaller bootstrap tail proportion.
- Holm correction is applied over the 7 tests.
- Only these contrasts support confirmatory language.

**Secondary (exploratory, unadjusted CIs, labelled as such):**
- the same contrasts on the other feature set;
- every other pairwise contrast;
- LOCAL vs FULL per model;
- P1 robustness;
- pre/post-43 strata;
- macro AP;
- operating-point metrics;
- the Wilcoxon signed-rank test over per-step ΔAP (support only).

**Interpretation rule.** A difference is described as an improvement only when the Holm-adjusted test rejects
and the CI excludes 0. Otherwise the text says: "no detectable difference at this sample size."

## 8. Effect sizes

- ΔAP and ΔRDA, with 95% CIs (main effect sizes).
- Relative ΔAP.
- Median per-step difference and Cliff's δ over steps (descriptive).
- Cohen's d over seeds is not used for practical significance.

## 9. Temporal analysis (RQ5, descriptive)

- Per-step AP and F1 with seed bands.
- Degradation = mean AP(35–42) − mean AP(43–49), pre-registered.
- Theil–Sen slope over steps.

**Shift measures** (computed only after unlock, for test steps), each relative to the training range of F3 (1–28):
- PSI per feature (10 training-quantile bins, ε-smoothing): median and 90th percentile across features.
- 1-D Wasserstein distance per standardised feature.
- Illicit prevalence per step.
- Proxy distributions (degree, similarity) per step.

The association with per-step AP is measured by Spearman ρ, with a step-bootstrap CI. **No causal interpretation.**

## 10. Gate analysis (S-GATE, descriptive)

- α distributions by class, by in/out-degree bins (0, 1, 2–3, 4–10, >10), by step, by TP/FP/TN/FN at τ_F1, and against confidence |p − 0.5|.
- Under perturbation: shift in mean α per degree bin, clean vs perturbed.
- Nodes with masked channels are analysed separately, because their α is fixed by construction.
- Kruskal–Wallis with ε² (descriptive). No causal claims.

## 11. Software

numpy, scipy.stats and sklearn.metrics, with versions recorded. The bootstrap and RDA code is unit-tested on
synthetic inputs with known values (Phase 1/4).
