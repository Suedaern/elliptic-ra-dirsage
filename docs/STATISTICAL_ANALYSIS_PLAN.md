# Statistical Analysis Plan

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1, Phase 1 and Phase 1-R1: TX-primary family PF1–PF8, shuffled-proxy control, RQ6, RDA definition and realised-ratio policy). Pre-registered before test unlock. Every later
change is an ERRATA entry.

## 1. Metrics

- **Positive class:** illicit.
- **Primary metric:** Average Precision, AP = Σ_n (R_n − R_{n−1}) P_n, step-wise (`sklearn.metrics.average_precision_score`).
  It is not trapezoidal PR-AUC, and trapezoidal PR-AUC is not reported.
- **Secondary metrics:** illicit F1, precision, recall, ROC-AUC, MCC, balanced accuracy, FPR, confusion matrix,
  each at τ = 0.5, τ_F1 and τ_lowFPR.
- **Operational metrics:** recall at τ_lowFPR, realised FPR, FP per 1,000 licit.
- **Robustness metrics:** RDA (primary) plus the mandatory set in §6.1 (STRUCTURAL_ROBUSTNESS_PROTOCOL §8).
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
2. **Model seeds are evaluated one by one (primary).** The primary estimand is the **expected performance of a single
   trained model**, not of an ensemble.
   - For every model, seed and statistic, the metric is computed from that seed's own predictions.
   - The seed metrics are summarised by the **pre-registered aggregation rule: the arithmetic mean over the S = 5
     final seeds**.
   - Reported for every model: the per-seed metrics, their mean, SD, and min/max.
   - Reported for every contrast: the per-seed paired differences (seed s of A minus seed s of B) and the fraction of
     seeds that agree in sign. The pairing shares the seed value, data order and initialisation seed, but it is not a
     natural pairing across architectures.
   - Single-model computational cost is reported per seed (S-COST).
   - *Seed ensemble (secondary):* probability-averaged predictions over the 5 seeds are reported as a separately
     labelled secondary analysis. Its inference cost (5 forward passes) is reported separately from single-model cost.
3. **Perturbation realisations** are collapsed by averaging the metric over k within each (model, type, level). The spread across k is reported descriptively.
4. **Time steps** are the resampling unit for all confidence intervals.

**Two sources of uncertainty, kept apart.**
- *Temporal sampling uncertainty* (which 15 test periods happened to be observed) is quantified by the paired
  time-step bootstrap (§5). It is the basis of every confidence interval and test.
- *Seed variability* (training stochasticity for a fixed dataset) is reported descriptively: the SD and range across
  the 5 seeds, and the per-seed paired differences. Five seeds are not a sample from which a population-level interval
  is claimed.
- *Sensitivity:* a two-level bootstrap resamples time steps and then, within each draw, resamples the 5 seeds with
  replacement, independently per model. It shows how much the conclusions depend on the particular seed set. It is
  reported next to the primary interval and is not used for confirmatory decisions.

Seeds, realisations and steps are never stacked into one sample as if they were independent observations.

**Limitation (Phase 1-R1).** The snapshot bootstrap treats time steps as the units. It cannot remove the dependence
created by addresses and entities that recur across snapshots and splits (L09 M3), and the release has no identifiers
to model it. Confidence intervals are therefore conditional on that unmodelled dependence and may be too narrow. The
moving-block bootstrap (ℓ = 3) is a sensitivity check for serial dependence between neighbouring steps. Neither
bootstrap solves entity overlap.

## 5. Confidence intervals: paired time-step bootstrap

- B = 10,000.
- Each draw takes 15 test steps with replacement. **The same draw is used for both models and for every seed**
  (paired).
- Within a draw, for each model m and seed s, pool the labelled nodes of the drawn steps and compute AP_{m,s}.
- The contrast is Δ = mean_s AP_{A,s} − mean_s AP_{B,s}. Because both models have the same 5 seeds, this equals the
  mean of the per-seed paired differences.
- For RDA, the same is done per seed, with the realisation averaging of §6.
- Report percentile 95% CIs of Δ over the B draws.
- Seeds are never treated as extra resampling units or as independent data sets.
- Draws with zero illicit nodes are redrawn, and the redraw rate is reported.
- **Sensitivity:** a moving-block bootstrap (L31) with block length 3.
- **Power caveat:** n = 15 steps, with very few illicit nodes after step 43 (L01, L10). CIs will be wide, and the report says so explicitly.

## 6. Robustness statistics (RQ4)

For model m, type P2, and level ρ ∈ {0, 0.10, 0.25, 0.50}:

1. For each seed s, compute that checkpoint's predictions per realisation k on the perturbed graph G_t^{(ρ, k)}.
2. AP_{m,s}(ρ) = (1/3) Σ_k AP(pooled over the drawn steps | ρ, k). AP_{m,s}(0) is the clean AP.
3. RDA_{m,s} = AP_{m,s}(0) − AUPC_{m,s}, with AUPC_{m,s} = Σ_j w_j AP_{m,s}(ρ_j) (§6.1).
4. RDA_m = mean_s RDA_{m,s} (pre-registered seed aggregation).

Bootstrap: resample time steps (as in §5). Within each draw, recompute AP_{m,s}(ρ) for every ρ, k and s on the same
steps, for both models, and form ΔRDA = RDA_ra − RDA_dirsage_g. Realisations, levels and seeds stay nested within
steps.

### 6.1 Mandatory robustness metrics and the RDA definition

Levels ρ ∈ {0, 0.10, 0.25, 0.50}, with R = 3 realisations. Each metric is computed per model, perturbation type and
seed, then averaged over seeds:

| Metric | Definition |
|---|---|
| Clean AP | AP(0) on the unperturbed graph |
| AP per corruption level | AP(ρ) = mean over the 3 realisations, for ρ = 0.10, 0.25, 0.50 |
| Mean perturbed AP | (1/3) Σ over ρ ∈ {0.10, 0.25, 0.50} of AP(ρ), **per perturbation type**: the unweighted mean over the three non-zero nominal levels (each level already averaged over the 3 realisations). It deliberately uses equal weights per tested level, not the trapezoid weights; RDA supplies the range-weighted view. Reported separately for P1 and P2; P2 is the primary companion. |
| Worst-condition AP | min of AP(ρ) over the 6 conditions (2 types × 3 levels). The worst single realisation is reported descriptively. |
| Absolute AP degradation | ΔAP(ρ) = AP(0) − AP(ρ), per level |
| **RDA** (primary, P2) | normalised trapezoidal integral of absolute AP degradation over [0, 0.50]: (1/0.5) ∫₀^0.5 ΔAP(ρ) dρ, with ΔAP(0) = 0 |
| Performance–corruption curve | AP(ρ) against ρ, with realisation and seed bands, for both perturbation types |

**Trapezoidal weights.** The interval widths 0.10, 0.15 and 0.25, normalised by the range 0.5, give
w = (0.10, 0.25, 0.40, 0.25) for ρ = (0, 0.10, 0.25, 0.50). Therefore:

```
RDA = AP(0) − [0.10·AP(0) + 0.25·AP(0.10) + 0.40·AP(0.25) + 0.25·AP(0.50)]
    = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50)
```

The level 0.25 carries the largest weight because it sits between the two widest intervals. RDA can be negative.

**Verification of the two forms.** With AUPC = Σ_j w_j AP(ρ_j) and Σ_j w_j = 1:
AP(0) − AUPC = Σ_j w_j (AP(0) − AP(ρ_j)) = Σ_j w_j ΔAP(ρ_j). Because ΔAP(0) = 0, the weight 0.10 on ρ = 0 drops out,
leaving 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50). The remaining weights sum to 0.90, not 1, because the
first half of the first interval contributes zero degradation. A synthetic test checks that the weighted sum equals
`numpy.trapezoid(ΔAP, ρ) / 0.5` and that both forms agree (`tests/unit/test_r1_protocol.py`).

**Nominal vs realised perturbation ratios.** RDA uses the nominal grid ρ ∈ {0, 0.10, 0.25, 0.50}. The realised ratios
are recorded per snapshot in the perturbation manifest (STRUCTURAL_ROBUSTNESS_PROTOCOL §4).
- P1 realises ρ up to rounding (k_t = round(ρ|E_t|)).
- For P2, each condition (type, level, realisation) is classified before any metric is computed:
  - **ACHIEVED:** every evaluated snapshot reaches its target;
  - **PARTIAL:** some snapshots miss, but the edge-weighted pooled realised ratio is ≥ ρ − 0.02;
  - **FAILED_REWIRING:** the pooled realised ratio is < ρ − 0.02.
- Snapshots are never dropped, because that would change the evaluation set. PARTIAL conditions are flagged with
  their snapshot list.
- The primary nominal-grid RDA is reported only if no P2 condition is FAILED_REWIRING. Otherwise PF7 is reported as
  "not estimable on the nominal grid". The realised-ratio RDA (trapezoid over the mean realised ratios, normalised by
  their range) is then given, clearly labelled as a sensitivity result.
- The realised-ratio RDA is always reported next to the nominal one.
- **Comparability (D-48):** a nominal-grid RDA and an achieved-rate RDA that use different corruption intervals or
  different effective grids are **not compared directly**, neither across models nor across perturbation types. Compared
  models are always evaluated on the **same perturbed graphs** (identical realisations, STRUCTURAL_ROBUSTNESS_PROTOCOL §4).
- Failed conditions are never silently included. Attainability is checked on validation snapshots in the Phase 6 dry
  run. Any change of levels needs an ERRATA entry before Phase 9.

**Interpretation rule (pre-registered).** A low RDA can simply reflect a low clean AP: a model with little to lose
loses little.
- A model is described as *more robust* than another only if all of the following hold. A lower RDA alone is never
  evidence of superiority.
  - (i) Its RDA is lower (PF7, Holm).
  - (ii) Its mean perturbed AP is not lower (point estimate).
  - The paired effect sizes (ΔRDA, Δ clean AP, Δ mean perturbed AP) and their bootstrap CIs are reported and read
    together.
- If (i) holds but (ii) does not, the text says "degrades less from a lower clean level" and makes no robustness claim.
- Clean AP, mean perturbed AP and worst-condition AP are always reported next to RDA.
- Relative degradation ΔAP(ρ)/AP(0) is reported only if AP(0) ≥ 2× the illicit prevalence.

Descriptive extras: AP(ρ) curves with bands across realisations and seeds, P1 results, and gate shifts.

## 7. Pre-registered primary family (Holm–Bonferroni, α = 0.05)

| ID | RQ | Contrast | FS | Statistic |
|---|---|---|---|---|
| PF1 | RQ1 | best GNN vs best tabular, each chosen by **mean per-seed F3 validation AP** among {sage, dirsage, dirsage_g, ra_dirsage} and {rf, xgb} | TX | ΔAP |
| PF2 | RQ1 | sage (real graph) vs sage (E2-TOPO rewired) | TX | ΔAP |
| PF3 | RQ2 | dirsage vs sage | TX | ΔAP |
| PF4 | RQ2 | dirsage_g vs dirsage | TX | ΔAP |
| PF5 | RQ3 | ra_dirsage vs dirsage_g | TX | ΔAP |
| PF6 | RQ3 | ra_dirsage vs ri_dirsage_g | TX | ΔAP |
| PF7 | RQ4 | ra_dirsage vs dirsage_g | TX | −ΔRDA (P2), with the §6.1 interpretation rule |
| PF8 | RQ3 | ra_dirsage vs sp_dirsage (shuffled-proxy control) | TX | ΔAP |

- The p-value is twice the smaller bootstrap tail proportion.
- Holm correction is applied over the **8** tests (Phase 1-R1; previously 7 on LOCAL/FULL). PF8 was added because
  RQ3 now names the shuffled-proxy control explicitly (D-39, **approved by the user in Phase 2**).
- Only these contrasts support confirmatory language.

All PF statistics are single-model contrasts: the mean over the 5 seeds of the per-seed metric (§4, §5).

**Secondary (exploratory, unadjusted CIs, labelled as such):**
- the seed-ensemble versions of PF1–PF8;
- the PF contrasts that are estimable on LOCAL and FULL (PF1, PF3, PF4, PF5), labelled secondary benchmark;
- every other pairwise contrast;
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
- Per-seed paired differences and the seed SD are reported with every contrast (§4).

## 8a. Feature-set sensitivity (RQ6, descriptive)

- Per model: ΔAP(TX − LOCAL), ΔAP(TX − FULL) and ΔAP(LOCAL − FULL), with paired time-step bootstrap CIs and
  unadjusted, descriptive per-seed differences.
- Rankings: the order of the 7 main models by mean per-seed AP in each feature set, with Kendall's τ between feature
  sets and a bootstrap distribution of τ over time-step draws.
- **Not a leakage-inflation estimate.** Feature dimensionality (21 / 93 / 165), information content and the
  configuration transfer change together with M2. The text says "performance changes when the address aggregates are
  included", not "leakage inflates performance by X".

## 9. Chronological benchmark analysis (RQ5, descriptive)

- Per-step AP and F1 with seed bands.
- Degradation = mean AP(35–42) − mean AP(43–49), pre-registered.
- Theil–Sen slope over steps.

**Shift measures** (computed only after unlock, for test steps), each relative to the training range of F3 (1–28).
They describe the released feature values. They do not describe the information available at prediction time
(L09 M2):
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

## 12. Phase 4 implementation status (synthetic only; no hypothesis test has been run)

Code: `src/elliptic_gnn/statistics/` and `src/elliptic_gnn/evaluation/`. `elliptic-gnn statistics validate` runs
7 known-value checks. No real-data p-value, CI or effect has been computed.

| Plan item | Implementation |
|---|---|
| §4 per-seed metrics, seed summaries | `seed_summary` (n, mean, SD with ddof = 1, median, min, max; NaN values excluded and counted) |
| §4/§8 paired per-seed effects | `paired_effect` (pairs share the seed value only; mean, SD, median, sign agreement) |
| §5 paired time-step bootstrap | `paired_bootstrap(variant="iid")`: one step draw per replicate, shared by both models and every seed; AP recomputed from the drawn steps' labelled rows with multiplicity (a step drawn k times contributes k times; the multiplicity is held in the draw index, so prediction IDs stay unique); Δ = mean_s AP_A,s − mean_s AP_B,s; percentile CI; redraws counted |
| §5 sensitivity | `variant="block"` (moving blocks, default length 3) and `variant="hierarchical"` (also resamples seeds, independently per model) |
| §6.1 RDA | `rda_nominal`, `robustness_summary`, `seed_mean_summary` (realisation mean → per-seed RDA → seed mean), `rda_realised` (separately labelled), `compare_rda` (refuses nominal vs realised) |
| §7 Holm | `holm_adjust` over exactly PF1–PF8 (step-down, monotone, capped at 1; raw values kept) |

**Implementation choices to confirm (open questions for the Phase 6 freeze; nothing was decided silently):**

- **O-STAT-1 (p-value form):** §7 defines p = 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)) over the bootstrap distribution. This
  is implemented as written. It is a percentile-interval inversion, not a test under an explicitly centred null.
  The alternative is to centre (Δ* − Δ̂) before computing tail proportions. Decide before Phase 6 freezes the plan.
- **O-STAT-2 (redraw rule):** §5 redraws draws with zero illicit nodes. The implementation also redraws draws with
  zero licit nodes, because AP is undefined then. Both are counted in the single `redraws` figure. Confirm, or
  restrict to the illicit rule.
- **O-STAT-3 (incomplete family):** `holm_adjust` refuses a family other than PF1–PF8. The plan does not yet say
  what happens if a PF statistic is not estimable:
  - PF7 when the nominal RDA is NOT_ESTIMABLE_NOMINAL (FAILED_REWIRING);
  - PF2 if the E2-TOPO graphs are not built.
  Options are (a) the test counts as not rejected with p = 1 inside the family of 8, or (b) Holm over the
  remaining tests with the omission reported. This needs a decision.
- **O-STAT-4 (PF7 statistic):** the bootstrap of −ΔRDA needs the per-step perturbed predictions of both models on
  the same realisations. The paired machinery supports this, but the RDA-specific wrapper is not written; it is
  deferred to Phase 10.
- **O-STAT-5 (test-step count):** §5 assumes 15 test steps; the code uses the number of steps present in the
  aligned predictions.
