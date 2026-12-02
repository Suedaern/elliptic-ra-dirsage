# Research Question Answers (RQ1–RQ6)

Status: FAZ 10. Answers to the frozen research questions (RESEARCH_PROTOCOL.md §2) from the single locked test
evaluation (steps 35–49, 16,670 labelled nodes, 1,083 illicit) and the Method D analysis. Evidence:
PF1_PF8_RESULTS.md, FINAL_SCIENTIFIC_ANALYSIS.md, tables T04–T16. All answers are **exploratory and descriptive**:
nominal intervals (coverage not validated), sharp-null randomization p-values, Holm as bookkeeping, five training
seeds, one dataset. "Supported" / "not supported" below describe the direction and stability of the point estimates;
they are not confirmatory decisions about the pre-registered null hypotheses.

## RQ1 Topology utility

**(a) PF1, Dir-SAGE − XGBoost (validation-selected best GNN vs best tabular), TX.** Δ = +0.039, interval
[−0.126, +0.156], seeds 3/5, p = 0.68. The direction is not stable: XGBoost varies strongly between seeds
(SD 0.135), and the interval covers zero at every block length. **Answer: no consistent advantage of the best GNN
over the best tabular model on TX.** Descriptively, RF has the highest TX test AP of all models (0.508, SD 0.004)
and has the highest seed mean; single seeds of Dir-SAGE-G (2/5, up to 0.536), SP-DirSAGE (2/5) and MLP (2/5)
exceed RF's lowest seed, so the ordering is not uniform across seeds. RF was not the validation-selected tabular model, so this is reported as a fact,
not as a PF1 result.

**(b) PF2, GraphSAGE real − rewired (E2-TOPO), TX.** Δ = −0.046, interval [−0.255, +0.153], seeds 1/5, p = 0.74.
**Answer: no evidence that GraphSAGE benefits from the real topology over a degree-preserving rewired topology**; the
point estimate favours the rewired graph. Secondary: Dir-SAGE real − rewired +0.124 (5/5, interval
[−0.047, +0.240]). One rewiring realisation; about 99 % of edges rewired, not 100 %.

## RQ2 Directional and adaptive aggregation

**(a) PF3, Dir-SAGE − GraphSAGE.** Δ = +0.094, interval [+0.012, +0.142], 5/5 seeds, p = 0.023 (Holm 0.14).
**(b) PF4, Dir-SAGE-G − Dir-SAGE.** Δ = +0.083, interval [+0.042, +0.128], 3/5 seeds, p = 0.035 (Holm 0.17).
**Answer: on TX, directional aggregation and node-specific gating are associated with higher pooled test AP;** the
directional effect is positive in every seed, the gating effect is positive on average but negative in two seeds.
Learned gating over masked uniform fusion: +0.157 (5/5). On LOCAL the directional effect is also positive
(+0.111, 5/5); on FULL it is negative (−0.058, 0/5), and gating is near zero on LOCAL and FULL, so the pattern is
feature-set dependent.

## RQ3 Reliability conditioning

**(a) PF5, RA-DirSAGE − Dir-SAGE-G.** Δ = −0.056, interval [−0.089, −0.027], 2/5 seeds, p = 0.0002 (Holm 0.002).
**(b) PF6, RA-DirSAGE − RI-DirSAGE-G.** Δ = +0.019, interval [−0.011, +0.046], 3/5 seeds, p = 0.25.
**(c) PF8, RA-DirSAGE − SP-DirSAGE.** Δ = −0.068, interval [−0.085, −0.035], 1/5 seeds, p = 0.005 (Holm 0.03).
**Answer: not supported.** Conditioning the directional gates on the label-free reliability proxies did not improve
on the gated control or on the shuffled-proxy control; the point estimates are below both, and RA-DirSAGE is only
close to the input-feature proxy control. Seed results are mixed for PF5 (2/5 positive), so the effect is not stable
across training seeds, but no seed-mean or interval evidence favours RA-DirSAGE. The proxies are not measured
reliability, and the SP control can change proxy correspondence and add noise; no mechanism is inferred.

## RQ4 Structural robustness

**PF7, −ΔRDA under P2 (RA-DirSAGE vs Dir-SAGE-G).** Δ = −0.003, interval [−0.011, +0.006], 1/5 seeds, p = 0.71.
RDA_P2: RA 0.0515, Dir-SAGE-G 0.0484; mean perturbed AP: RA 0.350, Dir-SAGE-G 0.410. The SAP §6.1 joint criterion
(lower RDA and mean perturbed AP not lower) is **not met** on both parts. **Answer: not supported; RA-DirSAGE does not
retain stronger performance under P2 rewiring.** Under P1 deletion, RA-DirSAGE has higher RDA than Dir-SAGE-G
(0.0205 vs 0.0071). Descriptively, RA-DirSAGE has lower RDA than Dir-SAGE under P1 and P2 (secondary contrasts,
criterion met as a point estimate); this is a comparison with the ungated model and does not answer RQ4.

## RQ5 Chronological benchmark performance (descriptive)

Every model is much weaker after the pre-registered step-43 boundary: e.g. RF 0.658 (steps 35–42) vs 0.073 (43–49),
Dir-SAGE-G 0.533 vs 0.061, RA-DirSAGE 0.495 vs 0.051 (T14; per-step AP of the seed mean). Post-43 steps have 2–56
illicit nodes each, so per-step AP is highly variable and prevalence-dependent. **Answer: performance degrades
sharply over the test period for all model families, with the largest drop at the step-43 boundary.** No causal
attribution to external events is made.

## RQ6 Feature-set sensitivity (descriptive)

Pooled test AP changes strongly with the feature set (T05): RF 0.508 / 0.776 / 0.784 (TX / LOCAL / FULL); XGBoost
0.342 / 0.734 / 0.774; GNNs gain less from LOCAL and lose from LOCAL to FULL (e.g. Dir-SAGE 0.381 / 0.561 / 0.349).
Rankings agree weakly: Kendall τ TX–LOCAL 0.238, TX–FULL 0.143, LOCAL–FULL 0.143 (bootstrap intervals wide).
Tree ensembles lead on LOCAL and FULL. **Answer: both performance and model ranking depend on the feature set.**
The TX–LOCAL difference is **not** a leakage-inflation estimate (LOCAL contains address aggregates computed after the
test period; RQ6 interpretation rule).

## Summary

| RQ | Answer (exploratory) |
|---|---|
| RQ1 | (a) no consistent GNN advantage over the validation-selected tabular model; RF highest on TX; (b) no benefit of real over rewired topology for GraphSAGE |
| RQ2 | directional aggregation (5/5) and gating (3/5) associated with higher TX AP; feature-set dependent |
| RQ3 | not supported: RA-DirSAGE below Dir-SAGE-G and SP-DirSAGE, close to RI-DirSAGE-G |
| RQ4 | not supported: higher RDA and lower perturbed AP than Dir-SAGE-G under P2 |
| RQ5 | sharp degradation over time, strongest after step 43, for all models |
| RQ6 | performance and rankings change strongly across TX / LOCAL / FULL |
