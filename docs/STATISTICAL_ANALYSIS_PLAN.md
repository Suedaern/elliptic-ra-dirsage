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

## 13. Phase 5 status of the open questions (synthetic only; no hypothesis test has been run on real data)

| Item | Decision / implementation | Status |
|---|---|---|
| O-STAT-1 p-value form | `centered_p_value`: p = (1 + #{\|Δ*_b − Δ̂\| ≥ \|Δ̂\|}) / (B + 1), reported next to the SAP percentile p-value by `paired_bootstrap` and `paired_rda_bootstrap`. Synthetic study below: **too liberal to be the primary test** (D-64); alternatives proposed (D-73) | **OPEN (user decision before the Phase 6 freeze)** |
| O-STAT-2 invalid replicates | a replicate lacking either class is invalid and redrawn; attempts ≤ 10 · B; valid/invalid counts, attempts and rejection rate recorded; fewer than B valid replicates → INSUFFICIENT_VALID_REPLICATES, no CI or p-value (D-65) | APPLIED (user direction) |
| O-STAT-3 non-estimable PF | `holm_family`: raw value NOT_ESTIMABLE, bookkeeping p = 1, family size 8, never rejected (D-66) | APPLIED (user direction) |
| O-STAT-4 PF7 wrapper | `statistics.rda_bootstrap.paired_rda_bootstrap` (D-67), validated against a direct computation on synthetic data | APPLIED |
| O-STAT-5 test steps | `FINAL_TEST_STEPS = 35..49` (15); `expected_n_steps` refuses a bundle with another step count | APPLIED |

**Method assumptions (centred test).** The time step is the exchangeable resampling unit; the bootstrap distribution
of Δ* − Δ̂ approximates the sampling distribution of Δ̂ − Δ under the null Δ = 0; the +1 terms count the observed
statistic as one replicate (p ≥ 1/(B + 1)). With 15 dependent test steps none of this is exact; the step bootstrap also
ignores entity overlap (§4). Redrawing one-class replicates makes the bootstrap conditional on both classes being
present in a replicate (D-65).

**Synthetic size and power study** (`statistics.calibration`, `scripts/stat_alternatives_study.py`; results in
`artifacts/metrics/phase5/stat_calibration_synthetic.json` and `stat_alternatives_synthetic.json`). 15 steps, 60 nodes
per step, per-step prevalence U(0.02, 0.25), shared per-step signal N(1, 0.4), correlated model scores, one seed,
B = 499. Rejection rates at α = 0.05:

| Test | Null (400 trials; MC SE 0.011) | Null, sparse (20 nodes/step, 300 trials) | Effect 0.25 (200 trials) | Effect 0.5 (200 trials) |
|---|---|---|---|---|
| SAP percentile bootstrap (pre-registered) | 0.105 / 0.100 | 0.080 | 0.595 / 0.605 | 0.975 |
| Centred-null bootstrap (candidate) | 0.100 / 0.093 | 0.093 | 0.605 / 0.610 | 0.975 |
| Bootstrap SE with t₁₄ quantiles | 0.078 | – | 0.560 | – |
| Exact sign-flip test, per-step ΔAP (macro estimand) | 0.063 | – | 0.415 | – |
| Wilcoxon signed-rank, per-step ΔAP | 0.060 | – | 0.435 | – |
| Step-level randomization test, pooled ΔAP | 0.065 | – | 0.465 | – |

(Two numbers = two independent synthetic runs.) **Reading:** with 15 steps both bootstrap p-values reject a true null
about twice as often as nominal in this synthetic design; the percentile CI is correspondingly expected to under-cover.
The pre-registered SAP p-value has the same problem, so the issue is not specific to the centring. Tests that condition
on the observed steps (randomization / sign-flip) are close to nominal size, at lower power. The synthetic design is one
scenario; it does not describe Elliptic.

**Proposed alternatives (D-73; chosen without seeing any real result; user approval required):**
1. **Recommended:** primary p-values from a **step-level paired randomization test** of the pooled-AP contrast: for
   each of the 2¹⁵ = 32,768 swap patterns (exact enumeration, no Monte-Carlo error), swap the two models' predictions
   (all seeds together) within the selected test steps and recompute Δ = mean_s AP_A,s − mean_s AP_B,s;
   p = share of patterns with \|Δ\| ≥ \|Δ_obs\|. It keeps the primary estimand (pooled AP, single-model seed mean)
   and tests the sharp null that the two models' predictions are exchangeable within each step; it is exact under that
   null regardless of dependence between steps. Caveats: it tests a sharp null, not "equal expected AP"; pooled AP of a
   swapped set mixes the two models' score scales. PF7 would swap all levels and realisations of a step jointly. The
   bootstrap percentile CI stays the effect-size interval, labelled as possibly too narrow. Cost: about 330,000 AP
   evaluations per contrast (minutes).
2. Exact sign-flip test on per-step ΔAP: near-nominal size, but changes the estimand to macro AP.
3. Keep the bootstrap with t₁₄ studentisation: still liberal (0.078) in this study.

No alternative was implemented as a primary analysis; the existing code is unchanged in what it pre-registers.

## 14. Phase 6A status (synthetic calibration; nothing frozen)

- Implemented and validated against sklearn: vectorised AP (`statistics.fast_ap`), Method A (exhaustive step-level
  randomization with complement symmetry; Monte-Carlo variant), Method B (contiguous blocks L = 2, 3, 5; remainder as one
  shorter final block), Method C (paired moving-block bootstrap L = 1, 2, 3, 5, identical to `paired_bootstrap` on the
  same draws), PF7 variants of A and C (one swap/draw applied jointly to clean and all perturbed conditions, same
  perturbation identities, seeds and grid; NOT_ESTIMABLE under FAILED_REWIRING; nominal vs realised comparisons still
  refused).
- Non-estimable PF hypotheses: raw p NOT_ESTIMABLE, Holm bookkeeping p = 1, no significance claim (D-66, unchanged).
- Calibration (STATISTICAL_CALIBRATION_REPORT, criteria pre-specified in commit `7a0346e`): no candidate test is
  calibrated for the process-level null of equal expected pooled AP across the scenarios; Method A is calibrated only
  for its sharp null; block tests lack p-value resolution; bootstrap intervals under-cover (0.70–0.92).
- Method status: Method A **VALIDATED_CANDIDATE (sharp-null interpretation only)**; Methods B and C **not recommended
  as confirmatory tests**; Method D **PROPOSED as primary** (§15). None is APPROVED_PRIMARY; the user decides before the
  Phase 6C freeze (D-73, D-82). The pre-registered SAP percentile p-value (§7) is liberal in every scenario and should not
  support confirmatory language.

## 15. Alternative SAP: estimation-focused analysis (Method D; PROPOSED, user approval required)

Applies if the user accepts the D-82 recommendation; it replaces the confirmatory reading of §7, not the estimands.

1. **Primary family kept.** PF1–PF8 stay the pre-registered contrasts with the same estimands (pooled-AP seed-mean
   contrasts; PF7 −ΔRDA on the nominal grid). No hypothesis is added, removed or redirected; α = 0.05 is not used for
   significance claims.
2. **Reported per contrast:** the paired effect Δ; the five per-seed effects with SD, range and sign agreement (seed
   variability, §4); a temporal uncertainty interval from the paired step bootstrap (L = 1, B = 10,000), labelled
   "nominal 95 %; synthetic coverage 0.84–0.92 without strong dependence, lower with dependence"; per-step performance
   of both models and per-step differences; for PF7 additionally Δ clean AP and Δ mean perturbed AP (§6.1 rule).
3. **Sensitivity analyses (pre-specified):** block bootstrap L = 2 and 3; exhaustive step-level randomization p-value
   with the explicit sharp-null interpretation ("the two models' predictions are not exchangeable within steps"), with
   Holm adjustment over PF1–PF8 reported descriptively; pre/post-step-43 strata; macro AP (labelled, never substituted).
4. **Language:** "the point estimate favours A by Δ; the temporal interval [l, u] includes/excludes 0; the effect is
   consistent/inconsistent across seeds and steps". No statement of statistical significance; all inference is
   exploratory. Differences whose interval includes 0 are "not distinguishable at this sample size".
5. **Unchanged:** RDA definitions, FAILED_REWIRING handling, D-48 comparability, the robustness interpretation rule, the
   seed policy, the test lock and the single test campaign.

## 16. Phase 6B status: Method D approved as the intended primary analysis (not frozen)

**User decision (FAZ 6B instruction, D-83).** Method D (§15) is approved as the **intended** primary analysis for the
FAZ 6C protocol freeze. The original protocol text (§1–§14) and its revision history are kept unchanged above.

**Primary analysis.**
- Estimation-focused, with the PF1–PF8 contrasts and their original estimands.
- Pooled AP is preserved.
- Per-seed effects, plus the mean and standard deviation across seeds.
- Paired model differences.
- Snapshot-level performance.
- Temporal sensitivity analysis.
- No confirmatory significance claims.

**Bootstrap intervals.**
- L = 1 gives the nominal 95 % bootstrap uncertainty interval; L = 2 and L = 3 are temporal block sensitivity analyses.
- The empirical under-coverage from the Phase 6A calibration is disclosed explicitly.
- No claim of validated nominal 95 % coverage.

**Exhaustive snapshot randomization.**
- Secondary exploratory analysis only, with the sharp-null interpretation and explicit exchangeability assumptions.
- Holm bookkeeping is kept for the eight predefined contrasts.
- No confirmatory rejection or superiority claims.
- Exhaustive enumeration gives exactness only for the sharp null of within-step exchangeability. It does not give
  unconditional exact validity for equal expected AP (T42).

**Status.** The primary method is **not FROZEN**; freezing happens only in FAZ 6C. The additional 2,000-repetition
calibration campaign was not authorised and was not run. The existing calibration results, the pre-result design
commit (`7a0346e`) and their limitations are unchanged.

**Pilot results played no part.** This decision was made by the user before the pilot ran. No pilot performance number
was used to change the statistical policy.

## 17. FROZEN primary analysis (FAZ 6C, protocol v1.0.0): Method D

**Approved and frozen (D-92).** §15–§16 define Method D; this section freezes its operational details. Machine-readable
version: `protocol_policies_v1.0.0.yaml`, section `statistical_analysis`. The original §1–§14 stay as history. The
confirmatory reading of §7 (Holm-adjusted rejection at α = 0.05) is replaced by estimation; the estimands are not
replaced.

**Primary analysis.**
- Estimation-focused, covering PF1–PF8 with their original estimands: pooled-AP seed-mean contrasts and, for PF7,
  −ΔRDA on the nominal grid.
- Primary metric: pooled AP.
- Per final seed: model metrics and paired per-seed differences.
- Across the five seeds: mean, standard deviation and median.
- Snapshot-level: per-step AP of both models and per-step differences.

**Temporal bootstrap.**
- **Unit:** test snapshot (15 steps); B = 10,000 resamples; bootstrap seed 42.
- **Common draws:** the same step indices are used for every model, seed and contrast (one draw sequence).
- **Inside each resample:** every (model, seed) pooled AP is recomputed on the drawn steps, the seed-specific
  differences are formed, then averaged over seeds, as the estimand prescribes. Seeds are never resampled, so seed
  variability (§4) is reported separately from temporal uncertainty.
- **Primary interval:** L = 1, labelled "nominal 95 % bootstrap uncertainty interval". The Phase 6A calibration
  failed its coverage criterion: synthetic coverage was 0.84–0.92 without strong dependence and lower with
  dependence. This is disclosed next to every interval. **No validated 95 % coverage is claimed.**
- **Sensitivity:** moving-block bootstrap with L = 2 and L = 3.
- **Block construction:** starts are uniform in [0, n − L]; ⌈n / L⌉ blocks are concatenated and truncated to n = 15
  (non-circular, no wrap-around at the boundary).
- **Invalid replicates:** a draw whose pooled labelled set lacks either class is redrawn, bounded by 10 × B attempts;
  valid and invalid counts are reported. Fewer than B valid replicates gives `INSUFFICIENT_VALID_REPLICATES` and no
  interval.
- **Undefined metrics:** single-class AP and similar cases are NaN, excluded and counted (§3); they are never set
  to 0.

**Exploratory randomization.**
- Exhaustive step-level swap test.
- Its p-value is exact only for the sharp null that the paired predictions are exchangeable within each step. That
  exchangeability is an assumption, not a property of equal expected AP (T42).
- Enumeration being exhaustive does **not** make the p-value unconditionally valid.
- Holm adjustment over PF1–PF8 is kept as descriptive bookkeeping.
- No confirmatory rejection and no statistical superiority claim.

**Not done.** There is no additional calibration campaign. The Phase 6A calibration, its pre-result design commit
(`7a0346e`) and its limitations stand.

**Language.** As in §15.4: no statement of statistical significance; all inference is exploratory.
