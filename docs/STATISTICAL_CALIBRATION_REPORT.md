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
