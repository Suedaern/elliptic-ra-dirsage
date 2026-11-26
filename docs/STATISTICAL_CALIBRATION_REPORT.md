# Statistical Calibration Report (Phase 6A)

Synthetic data only. No real model result exists or is used. §1–§4 (design and acceptance criteria) were written
and committed **before** any simulation of the Phase 6A campaign was run; results are added in §6 onwards without
changing §1–§4.

## 1. Purpose

FAZ 5 found that the bootstrap p-values (SAP percentile and centred) reject a true null about twice as often as
nominal in one synthetic design (STATISTICAL_ANALYSIS_PLAN §13). Phase 6A evaluates candidate methods for the primary
family PF1–PF8 over a broader set of synthetic scenarios and recommends a method (D-73). Nothing is frozen without user
approval; α = 0.05, the PF1–PF8 family, the test direction (two-sided) and the candidate block lengths are fixed.

## 2. Estimand

For models A and B with the same S seeds: Δ = (1/S) Σ_s [AP_pooled(A, s) − AP_pooled(B, s)] over the labelled nodes of
the 15 evaluation steps (SAP §5). PF7 uses −ΔRDA with the nominal grid (SAP §6). No method may silently replace pooled AP
by macro (per-step) AP.

## 3. Candidate methods

| ID | Method | Inference target |
|---|---|---|
| A | Step-level paired randomization: swap the two models' prediction vectors within a subset of steps; the same swap for every seed (and, for PF7, for clean and every perturbed condition); Δ recomputed with the same estimand; two-sided p = share of patterns with \|Δ_π\| ≥ \|Δ_obs\|. Exhaustive over 2¹⁵ = 32,768 patterns in the analysis; in the campaign a Monte-Carlo randomization test with R random patterns plus the identity, p = (1 + #)/(R + 1), which is a valid test of the same sharp null; agreement with exhaustive enumeration is checked on a subset | sharp null: the two models' predictions are exchangeable within each step |
| B | Contiguous block randomization: steps split into consecutive blocks of length L ∈ {2, 3, 5} starting at the first step; a remainder forms one shorter final block (L = 2: 7 × 2 + 1 = 8 blocks; L = 3: 5 blocks; L = 5: 3 blocks); all 2^blocks patterns enumerated | sharp null of exchangeability within blocks |
| C | Paired moving-block bootstrap percentile CI with L ∈ {1, 2, 3, 5} (L = 1 is the iid step bootstrap); one draw shared by both models and all seeds; B replicates; invalid (one-class) replicates redrawn (D-65). Also gives the SAP percentile and centred p-values | interval for Δ; p-values for reference |
| D | Estimation-focused analysis (no confirmatory p-value): paired effects, seed-level effects, temporal intervals, per-step performance, sensitivity analyses | — |

**Exact enumeration vs exact validity.** Enumerating all 2¹⁵ patterns removes Monte-Carlo error from the p-value; it
does not make the test valid for the hypothesis of equal expected AP. Exact finite-sample validity holds only for the
sharp null of within-step (Method A) or within-block (Method B) exchangeability of the paired predictions.

## 4. Synthetic design and acceptance criteria (pre-specified)

### 4.1 Data-generating mechanism

15 steps. Step t has n_t labelled nodes and illicit prevalence π_t. Labels y ~ Bernoulli(π_t); a step that would have no
positive or no negative node keeps it as drawn (one-class steps occur in the rare-positive scenario). Score of node i in
step t for model m ∈ {A, B} and seed k:

    score = (s_t + δ_m + c_m · d_t) · y_i + σ_sh · e_i + σ_id · e_{i,m} + σ_seed · e_{i,m,k}

- s_t = 1 + u_t, u_t a stationary AR(1) process (coefficient φ_s, marginal SD 0.4): step difficulty shared by both models.
- d_t: a stationary AR(1) process (coefficient φ_d, marginal SD τ): the per-step advantage of A over B; c_A = +½,
  c_B = −½. With δ_A = δ_B the two models have equal expected pooled AP **by symmetry**, but for τ > 0 they are not
  exchangeable within a step (A is better in some steps, B in others; with φ_d > 0 these steps cluster in time).
- e_i shared noise (prediction dependence between models through σ_sh), e_{i,m} model noise, e_{i,m,k} seed noise.
- Alternative: δ_A − δ_B = 0.3 (signal units). The true Δ of each scenario is estimated by 20,000 independent draws
  (used for interval coverage).

### 4.2 Scenarios

Base: n_t = 60, π_t ~ U(0.03, 0.20), σ_sh = 0.5, σ_id = 0.5, σ_seed = 0.15, S = 3 seeds, φ_s = 0.3.

| ID | Variation from base | Null type |
|---|---|---|
| S1 | τ = 0, φ_s = 0 (independent steps) | sharp null (exchangeable) |
| S2 | τ = 0.6, φ_d = 0 | equal expected AP, non-exchangeable, independent |
| S3 | τ = 0.6, φ_d = 0.3 | weak temporal dependence |
| S4 | τ = 0.6, φ_d = 0.6, φ_s = 0.6 | moderate temporal dependence |
| S5 | τ = 0.6, φ_d = 0.9, φ_s = 0.9 | strong temporal dependence |
| S6 | S3 + prevalence trend 0.20 → 0.02 over the 15 steps | nonstationary prevalence |
| S7 | S3 + n_t log-normal (median 60, range ≈ 15–300) | unequal snapshot sizes |
| S8 | S3 + π_t ~ U(0.005, 0.03), n_t = 150 | rare positive class |
| S9 | S3 + σ_sh = 1.0, σ_id = 0.25 | strongly correlated predictions |
| S10 | S3 + S = 5 seeds, σ_seed = 0.3 | multiple, noisier seeds |
| S11 | τ = 0, φ_s = 0.3; B as base; A has per-step score offsets o_t ~ N(0, 0.6) (cross-step miscalibration) and a larger signal tuned numerically so that E[AP_A] = E[AP_B] | equal expected AP, non-exchangeable (different score laws) |
| R1 | PF7: clean + 3 levels × 3 realisations; perturbed signal (s_t + …) · (1 − κ_m ρ) + realisation noise; per-step degradation heterogeneity with φ = 0.3; null κ_A = κ_B = 1, alternative κ_A = 0.5 | equal expected RDA |

Monte-Carlo repetitions (target; reduced only if the benchmark in §5 shows the budget would be exceeded, and then
reported): 2,000 for the null of S1, S3, S4 and S11 (primary scenarios); 1,000 for the other null scenarios; 500 per
alternative; 500/300 for R1 null/alternative. Bootstrap B = 999; Monte-Carlo randomization R = 999.

### 4.3 Acceptance criteria (fixed before results)

- **C1 Estimand compatibility:** the method tests or estimates the pooled-AP seed-mean contrast (A, B, C qualify).
- **C2 Type I error:** in every null scenario except S5, the Wilson 95 % Monte-Carlo upper bound of the rejection
  rate at α = 0.05 is ≤ 0.075 and the point estimate is ≤ 0.065 in the primary scenarios S1, S3, S4, S11. S5 (strong
  dependence) is reported; exceeding the bound there classifies the method as dependence-sensitive, not invalid.
- **C3 Resolution:** the smallest attainable two-sided p-value is ≤ α/8 = 0.00625, so that a hypothesis can be
  rejected at the first Holm step of the 8-test family.
- **C4 Interval coverage (Method C):** in null and alternative scenarios except S5, nominal 95 % coverage with point
  estimate ≥ 0.925 and Wilson lower bound ≥ 0.90.
- **C5 Power:** reported for all methods; used only to choose among methods that satisfy C1–C4.
- **C6 Compute:** the full PF1–PF8 analysis at real scale (≈ 15 steps, ≈ 15,000 labelled nodes, 5 seeds; PF7 with 10
  conditions) must finish within 24 hours on the project machine.
- **Decision rule:** the recommended primary test is a method satisfying C1, C2, C3 and C6 with the highest power; the
  recommended interval satisfies C4. If no test satisfies C2 and C3, the estimation-focused analysis (Method D) is
  recommended and no confirmatory significance claim is planned. Holm behaviour is reported as the rejection rate at
  α/8 = 0.00625.

## 5. Compute feasibility benchmark and campaign budget (recorded before the campaign)

Benchmark on the project machine (i5-10300H, single process, B = R = 999): about 2.2 s per repetition for the base
scenarios (Method A Monte-Carlo, Method B L = 2/3/5 exhaustive, Method C L = 1/2/3/5), 3.5 s with 5 seeds, 6.0 s for the
rare-positive scenario (150 nodes/step) and 6.8 s for R1 (PF7, 10 conditions). Memory stays below 0.5 GB per process.
The full §4.2 targets would need ≈ 16 CPU-hours (≈ 4–5 h wall with 4 processes). Exhaustive Method A at real scale
(15,000 labelled nodes, 5 seeds): ≈ 5 min per ΔAP contrast and ≈ 50 min for PF7, ≈ 1.5 h for PF1–PF8 (C6 satisfied).

Without user approval for a long campaign, a **bounded campaign (≤ about 1 h wall, 6 parallel processes)** is run:
B = R = 499; null repetitions 1,000 for S1, S3, S4, S11 and 500 for the other scenarios; 300 per alternative; R1 200 null /
150 alternative; plus an exhaustive-vs-Monte-Carlo cross-check of Method A on 100 repetitions. With 1,000 repetitions
the Monte-Carlo SE of a 0.05 rejection rate is 0.0069, enough to apply criterion C2. The full 2,000-repetition campaign
is proposed separately for approval.

## 6. Campaign execution (deviation from §5)

The bounded campaign ran with the parameters of §5 but took **1 h 42 min wall** (22:54–00:36 local time) instead of
the planned ≈ 1 h, because six processes shared four cores with the development work. No parameter was changed after
results became visible. Repetitions: S1, S3, S4, S11 1,000 null; S2, S5–S10 500 null; 300 per alternative; R1 200/150.
Invalid (one-class) bootstrap replicates: 0 in every scenario. S11 tuned residual E[Δ] = −0.0034 (the null of S11 is
approximate). Results: `artifacts/metrics/phase6a/calibration/*.json`; summary: `elliptic-gnn statistics calibration-report`.

## 7. Type I error (α = 0.05; Wilson 95 % Monte-Carlo interval)

| Scenario | A step randomization | B block-2 randomization | C SAP percentile (L = 1) | C centred (L = 1) | C SAP percentile (L = 3) |
|---|---|---|---|---|---|
| S1 sharp null | **0.041** [0.030, 0.055] | 0.045 [0.034, 0.060] | 0.082 [0.067, 0.101] | 0.075 [0.060, 0.093] | 0.128 |
| S2 non-exchangeable, independent | 0.068 [0.049, 0.094] | 0.076 [0.056, 0.103] | 0.112 | 0.126 | 0.204 |
| S3 weak dependence | 0.094 [0.077, 0.114] | 0.054 [0.042, 0.070] | 0.159 | 0.163 | 0.181 |
| S4 moderate dependence | 0.228 [0.203, 0.255] | 0.141 [0.121, 0.164] | 0.296 | 0.299 | 0.304 |
| S5 strong dependence | 0.520 | 0.420 | 0.604 | 0.598 | 0.584 |
| S6 nonstationary prevalence | 0.100 | 0.056 | 0.172 | 0.186 | 0.174 |
| S7 unequal sizes | 0.100 | 0.064 | 0.158 | 0.158 | 0.198 |
| S8 rare positives | 0.108 | 0.070 | 0.148 | 0.130 | 0.208 |
| S9 correlated predictions | 0.118 | 0.088 | 0.166 | 0.170 | 0.194 |
| S10 five seeds | 0.114 | 0.078 | 0.192 | 0.200 | 0.202 |
| S11 equal AP, different score laws | 0.061 [0.048, 0.078] | 0.047 | 0.108 | 0.115 | 0.166 |
| R1 PF7 (−ΔRDA) | 0.080 [0.050, 0.126] | 0.065 | 0.110 | 0.070 | 0.175 |

Block-3 and block-5 randomization never reject (resolution, §9).

## 8. Power, interval coverage and width

Power at α = 0.05 (in brackets: rejection at the first Holm step, α/8), alternatives with true Δ ≈ 0.09–0.14:

| Scenario | A | B block-2 | C SAP L = 1 | 95 % CI coverage L = 1 / 2 / 3 / 5 | mean width L = 1 |
|---|---|---|---|---|---|
| S1 | 0.803 (0.423) | 0.707 (0.000) | 0.890 (0.707) | 0.910 / 0.890 / 0.860 / 0.757 | 0.165 |
| S2 | 0.267 (0.063) | 0.243 (0.000) | 0.390 (0.197) | 0.900 / 0.880 / 0.843 / 0.773 | 0.307 |
| S3 | 0.307 (0.100) | 0.233 (0.000) | 0.413 (0.223) | 0.843 / 0.843 / 0.800 / 0.740 | 0.306 |
| S4 | 0.370 (0.147) | 0.257 (0.000) | 0.427 (0.293) | 0.690 / 0.707 / 0.700 / 0.633 | 0.291 |
| S5 | 0.590 (0.427) | 0.490 (0.000) | 0.653 (0.543) | 0.473 / 0.493 / 0.523 / 0.450 | 0.226 |
| S6–S10 | 0.25–0.35 | 0.18–0.27 | 0.34–0.45 | 0.82–0.86 (L = 1) | 0.21–0.35 |
| S11 | 0.283 (0.120) | 0.237 (0.000) | 0.513 (0.330) | 0.870 / 0.850 / 0.823 / 0.747 | 0.241 |
| R1 | 0.867 (0.520) | 0.807 (0.000) | 0.913 (0.687) | 0.927 / – / 0.847 / – | 0.060 |

Null-scenario coverage of the same intervals (true Δ = 0): L = 1 0.918 (S1), 0.88–0.89 (S2, S11), 0.81–0.85 (S3, S6–S10),
0.70 (S4), 0.39 (S5). Longer blocks lower coverage with 15 steps (fewer effective resampling units).

## 9. P-value resolution and multiplicity

| Method | Units | Patterns | Smallest attainable p | Can reject at α? | At the first Holm step (α/8 = 0.00625)? |
|---|---|---|---|---|---|
| A exhaustive | 15 steps | 32,768 | 6.1e-5 | yes | yes |
| B L = 2 | 8 blocks | 256 | 0.0078 | yes | **no** |
| B L = 3 | 5 blocks | 32 | 0.0625 | **no** | no |
| B L = 5 | 3 blocks | 8 | 0.25 | **no** | no |
| C (B = 10,000 in the analysis) | 15 steps | — | 1/(B + 1) | yes | yes |

Exhaustive vs Monte-Carlo randomization (S3, 100 repetitions, R = 499): mean |Δp| 0.011, maximum 0.044, decision
agreement at α 0.97, consistent with Monte-Carlo error of R = 499.

## 10. Assessment against the pre-specified criteria

| Criterion | A | B L = 2 | B L = 3/5 | C (all L) |
|---|---|---|---|---|
| C1 estimand | yes | yes | yes | yes |
| C2 Type I error (all nulls except S5) | **no** (passes S1 only; S2 0.068, S3 0.094, S6–S10 ≈ 0.10–0.12, S11 bound 0.078) | no (S2, S8–S10 bounds > 0.075; S4 0.141) | trivially (never rejects) | **no** (0.075–0.30) |
| C3 resolution | yes | **no** | **no** | yes |
| C4 coverage (C only) | – | – | – | **no** (best: 0.918 in S1; 0.81–0.89 elsewhere) |
| C6 compute | yes (≈ 1.5 h for PF1–PF8) | yes | yes | yes |

**Pre-specified decision rule applied:** no test satisfies C2 and C3, and no interval satisfies C4. The recommended
analysis is therefore the **estimation-focused analysis (Method D)**, without a planned confirmatory significance claim
(D-73 recommendation; user decision required).

## 11. Why the methods fail: equal expected AP is not exchangeability

- The null of interest in the SAP is **equal expected pooled AP** over the temporal process (the 15 test steps as a
  sample of periods). The randomization tests test the **sharp null of within-step exchangeability**: in every step the
  two models' prediction vectors are interchangeable. Exchangeability implies equal expected AP; the converse is false.
- In S2–S10 the models have equal expected AP by symmetry, but in each realised set of 15 steps one model is better in
  some steps and worse in others (τ = 0.6). The sharp null is false in every repetition, so Method A rejects more often
  than α; temporal dependence (φ) clusters the per-step advantages and makes this worse (S3 → S5). In S11 the models
  have different score laws (per-step offsets): swapping mixes score scales across steps in the pooled ranking.
- The step bootstrap targets the right (process-level) null but with 15 steps it underestimates the variability of the
  pooled-AP contrast (small sample, non-linear statistic, heterogeneous step effects); moving blocks reduce the number
  of effective units further and lower coverage. Centring does not repair this.
- Consequence: with 15 dependent test steps, none of the candidate tests is calibrated for the process-level null in
  these scenarios. Method A is calibrated for its sharp null (S1: 0.041) and can be reported with that interpretation.

## 12. Limitations

Bounded repetitions (Monte-Carlo SE ≈ 0.007 at 1,000 and ≈ 0.01 at 500); B = R = 499 in the campaign (≥ 10,000 in the
analysis); one synthetic score model with chosen heterogeneity (τ = 0.6) and dependence levels; real Elliptic models may
show more or less step heterogeneity. The S11 null is approximate (E[Δ] = −0.0034). These results do not describe
Elliptic results and were obtained without any real model output.
