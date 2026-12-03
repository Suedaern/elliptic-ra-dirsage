# Randomization Enumeration Audit (FAZ 11)

Status: **RESOLVED: wording only; no implementation discrepancy.** The FAZ 10 documents describe the exploratory
randomization test both as "exhaustive enumeration of 2^15 = 32,768 configurations" and as "16,384 patterns". Both
are correct: the frozen code evaluates 16,384 patterns that represent all 32,768 configurations exactly through the
complement symmetry. The real analysis was not rerun; the evidence is the frozen source, the stored outputs, a
mathematical argument and an isolated synthetic check.

## 1. Sources inspected

| Source | Content |
|---|---|
| `src/elliptic_gnn/statistics/randomization.py` (bound by freeze v1.0.6; unchanged by amendment v1.0.6, `git diff 1e31f0b 28002a8`) | `swap_patterns`, `_delta_for_patterns`, `_p`, `randomization_test`, `randomization_test_rda`, `min_attainable_p` |
| `src/elliptic_gnn/analysis/method_d.py::randomization` (v1.0.6 orchestration) | calls `randomization_test(..., exhaustive=True)` / `randomization_test_rda(..., exhaustive=True)`; records `n_patterns`, `patterns_evaluated = n_patterns // 2` |
| STATISTICAL_ANALYSIS_PLAN.md §5 (Method A) and STATISTICAL_CALIBRATION_REPORT.md §8 | "each of the 2^15 = 32,768 swap patterns (exact enumeration)"; Method A "exhaustive randomization with complement symmetry"; minimum p 6.1e-5 for 32,768 patterns |
| `artifacts/analysis/FAZ10/results.json` (`primary.PF*.randomization`, `holm`) | stored statistic, p-values and pattern counts |

## 2. Procedure as implemented

| Item | Frozen implementation |
|---|---|
| Units | 15 test steps (L = 1); `block_units(15, None)` |
| Configuration | a boolean swap vector π ∈ {0,1}^15; in every selected step the two models' prediction vectors are exchanged, with the **same** π for every model seed and, for PF7, for the clean graph and every perturbed condition |
| Statistic | Δ_π = mean over seeds of [AP_pooled(A after swap) − AP_pooled(B after swap)] (PF7: −(mean RDA_A − mean RDA_B) after the swap) |
| Observed statistic | Δ_obs = Δ of the identity pattern (row 0 of the evaluated set) |
| Evaluated set | `swap_patterns(15, exhaustive=True)`: all 2^14 = **16,384** vectors with the first step unswapped |
| Represented set | all 2^15 = **32,768** vectors (each evaluated π and its complement) |
| Tail | two-sided: \|Δ_π\| ≥ \|Δ_obs\| − 1e-12 |
| Ties | counted as extreme (non-strict inequality with a 1e-12 tolerance for floating-point equality) |
| Numerator | k = #{evaluated π : \|Δ_π\| ≥ \|Δ_obs\|}, identity included |
| Denominator | 16,384 (evaluated patterns) |
| p-value | p = k / 16,384 |
| Recorded counts | `n_patterns` = 32,768 (= 2 × evaluated), `patterns_evaluated` = 16,384, `min_attainable_p` = 2 / 32,768 = 6.10e-5 |
| Holm input | the stored raw p-values of PF1–PF8 |

## 3. Mathematical equivalence

Let π̄ = 1 − π be the complement of π. Exchanging predictions in the steps of π̄ gives model slot A the original B
predictions in the steps of π and the original A predictions elsewhere, i.e. exactly the predictions that slot B
receives under π, and vice versa. Pooled AP is a function of the score vector and the labels only, so for every seed
AP_A(π̄) = AP_B(π) and AP_B(π̄) = AP_A(π), hence Δ(π̄) = −Δ(π) exactly. The same argument applies to every perturbed
condition and therefore to RDA, so it also holds for PF7. (In floating point the identity is exact, because the same
two AP values are subtracted in the opposite order and IEEE subtraction satisfies x − y = −(y − x).)

The 32,768 configurations split into 16,384 complement pairs, and each pair contains exactly one vector with the
first step unswapped. Since \|Δ(π̄)\| = \|Δ(π)\|, the full count is K = 2k and the full p-value is
K / 32,768 = 2k / 32,768 = k / 16,384. The half enumeration is therefore **identical** to the frozen
full-enumeration procedure, not an approximation. The identity pattern and its complement (the full swap, Δ = −Δ_obs)
are always extreme, hence p ≥ 2 / 32,768.

## 4. Verification

**Stored outputs.** For each of PF1–PF8: `n_patterns = 32768`, `patterns_evaluated = 16384`, `n_units = 15`,
`min_attainable_p = 6.103515625e-05`, and p × 16,384 is an integer:

| PF | Observed Δ | p | k = p × 16,384 | K = 2k of 32,768 | Holm (stored) |
|---|---|---|---|---|---|
| PF1 | +0.039365 | 0.676514 | 11,084 | 22,168 | 1.000000 |
| PF2 | −0.046145 | 0.735474 | 12,050 | 24,100 | 1.000000 |
| PF3 | +0.093868 | 0.023438 | 384 | 768 | 0.140625 |
| PF4 | +0.082549 | 0.034851 | 571 | 1,142 | 0.174255 |
| PF5 | −0.056446 | 0.000244 | 4 | 8 | 0.001953 |
| PF6 | +0.019378 | 0.254700 | 4,173 | 8,346 | 1.000000 |
| PF7 | −0.003148 | 0.707520 | 11,592 | 23,184 | 1.000000 |
| PF8 | −0.068465 | 0.004578 | 75 | 150 | 0.032043 |

The observed statistics equal the L = 1 point estimates of the bootstrap (same estimand). Holm recomputed by hand from
the stored raw p-values (sorted: PF5 × 8, PF8 × 7, PF3 × 6, PF4 × 5, PF6 × 4 capped at 1, then monotone) reproduces
every stored adjusted value.

**Isolated synthetic check** (`paper/tools/randomization_symmetry_check.py`, output in
`paper/tools/evidence/randomization_symmetry_check.out`). Synthetic labels and scores (8, 9, 10 and 12 steps; 3–5
seeds; rounded scores to create ties) were passed through the frozen functions twice: once with the frozen half
enumeration and once with all 2^n patterns (`_delta_for_patterns` directly, and `randomization_test_rda` with
`swap_patterns` replaced by the full product). In all four cases the observed statistics and p-values were identical
for ΔAP and for −ΔRDA, and max \|Δ(π) + Δ(π̄)\| = 0.0 exactly. No real data were read.

## 5. Conclusion and wording

No material statistical implementation discrepancy exists; no result changes. Correct wording, used in the manuscript:
"All 2^15 = 32,768 configurations are represented; because exchanging the complement of a subset negates the
statistic exactly, the implementation evaluates the 16,384 configurations with the first step unexchanged and obtains
the same two-sided p-value." The p-value is valid only for the sharp null of within-step exchangeability.
