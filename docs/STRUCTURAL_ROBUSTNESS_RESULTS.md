# Structural Robustness Results (E5-ROB, FAZ 8)

**DEVELOPMENT / VALIDATION only** (F3 validation steps 29–34; not test evidence; descriptive; no significance claims;
five model seeds; perturbation realisations are fixed Monte-Carlo replicates, not independent data). Sources:
`phase8_summary_FAZ8-ROB.json`, `robustness_prediction_manifest_FAZ8-ROB.json`, run records; tables
`artifacts/metrics/phase8/phase8_tables.json`; figures `p1_ap_curves.png`, `p2_ap_curves.png`,
`absolute_degradation.png`, `rda.png`, `mean_perturbed_ap.png`, `worst_case_ap.png`, `threshold_f1_fpr.png`,
`ra_paired_differences.png`, `achieved_vs_nominal.png` (all under `artifacts/metrics/phase8/figures/`).

## 1. Execution and integrity

- 540/540 E5-ROB inference jobs completed (0 failed, 0 aborted, 0 retries): GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE,
  RI-DirSAGE-G, SP-DirSAGE × 5 seeds × P1/P2 × ρ ∈ {0.10, 0.25, 0.50} × perturbation seeds {101, 202, 303}.
  Checkpoints: FAZ 7B TX slots (hash-verified against the bound main manifests) and the FAZ 8 RI / SP controls.
- No retraining, no adaptation; frozen clean-validation thresholds (0.5, F1-optimal, low-FPR), verified bound to each
  checkpoint; never retuned.
- Shared perturbed graphs from the perturbation manifest (verified by store content hash in the adapter); proxies
  recomputed on the active graph through the float64 path with the clean training proxy scaler; SP permutations
  unchanged across levels (SP manifest).
- Perturbation integrity (all 540 records): P1 deletes only (every active edge is a clean edge, degrees never
  increase); P2 preserves every node's in- and out-degree; proxy source hash equals the active edge hash.
- Conditions: all 18 ACHIEVED under the frozen rule (no snapshot below target). Pooled realised ratios: P1 0.1000 /
  0.2500 / 0.4999 (exact deletion counts); P2 0.1003–0.1004 / 0.2501–0.2503 / 0.5001–0.5003. Hence every nominal RDA
  is estimable (60/60 seed-level RDA values `NOMINAL`; no realised-ratio sensitivity needed).
- Aggregation order (frozen): AP per level = mean over the three realisations → per-seed curve with the clean AP at
  ρ = 0 → RDA = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50) per seed → seed summaries.

## 2. AP-corruption curves (mean over seeds; SD in parentheses for summary metrics)

| Model | Clean AP | P1 0.10 | P1 0.25 | P1 0.50 | P2 0.10 | P2 0.25 | P2 0.50 |
|---|---|---|---|---|---|---|---|
| GraphSAGE | 0.7483 (0.0480) | 0.7287 | 0.7065 | 0.6572 | 0.7191 | 0.6655 | 0.5973 |
| Dir-SAGE | 0.7978 (0.0184) | 0.7798 | 0.7484 | 0.6889 | 0.7505 | 0.6733 | 0.5807 |
| Dir-SAGE-G | 0.7800 (0.0090) | 0.7600 | 0.7334 | 0.6758 | 0.7407 | 0.6808 | 0.5955 |
| RA-DirSAGE | 0.7811 (0.0196) | 0.7576 | 0.7209 | 0.6578 | 0.7372 | 0.6723 | 0.5839 |
| RI-DirSAGE-G | 0.7818 (0.0227) | 0.7590 | 0.7165 | 0.6298 | 0.7302 | 0.6564 | 0.5569 |
| SP-DirSAGE | 0.7725 (0.0127) | 0.7499 | 0.7162 | 0.6575 | 0.7310 | 0.6703 | 0.5871 |

## 3. Summary metrics (mean (SD) over 5 seeds; RDA range)

| Model | P1 mean perturbed AP | P1 worst AP | P1 RDA | P2 mean perturbed AP | P2 worst AP | P2 RDA |
|---|---|---|---|---|---|---|
| GraphSAGE | 0.6974 (0.0509) | 0.6572 (0.0548) | 0.0445 (0.0027) [0.041, 0.047] | 0.6606 (0.0413) | 0.5973 (0.0386) | 0.0782 (0.0071) [0.068, 0.086] |
| Dir-SAGE | 0.7390 (0.0159) | 0.6889 (0.0149) | 0.0515 (0.0031) [0.047, 0.055] | 0.6682 (0.0159) | 0.5807 (0.0160) | 0.1159 (0.0041) [0.111, 0.121] |
| Dir-SAGE-G | 0.7231 (0.0129) | 0.6758 (0.0164) | 0.0497 (0.0061) [0.042, 0.059] | 0.6724 (0.0083) | 0.5955 (0.0143) | 0.0956 (0.0108) [0.085, 0.109] |
| RA-DirSAGE | 0.7121 (0.0257) | 0.6578 (0.0321) | 0.0608 (0.0090) [0.051, 0.073] | 0.6645 (0.0168) | 0.5839 (0.0161) | 0.1038 (0.0037) [0.099, 0.107] |
| RI-DirSAGE-G | 0.7017 (0.0170) | 0.6298 (0.0178) | 0.0698 (0.0106) [0.056, 0.083] | 0.6478 (0.0178) | 0.5569 (0.0176) | 0.1193 (0.0090) [0.111, 0.133] |
| SP-DirSAGE | 0.7078 (0.0140) | 0.6575 (0.0197) | 0.0570 (0.0084) [0.051, 0.071] | 0.6628 (0.0105) | 0.5871 (0.0121) | 0.0976 (0.0094) [0.090, 0.109] |

Absolute degradation grows with ρ for every model; P2 (rewiring) degrades AP about twice as much as P1 (deletion) at
equal ρ. Relative degradation and macro time-step AP per level are in `phase8_tables.json`.

## 4. Paired RA-DirSAGE comparisons (per-seed differences RA − control; mean, SD, sign count)

| Control | P1 RDA | P1 mean perturbed AP | P2 RDA | P2 mean perturbed AP |
|---|---|---|---|---|
| GraphSAGE | +0.0163 (0.0094), 5/5 higher | +0.0147 (0.0426), 3/5 higher | +0.0256 (0.0069), 5/5 higher | +0.0038 (0.0351), 3/5 higher |
| Dir-SAGE | +0.0093 (0.0096), 4/5 higher | −0.0269 (0.0228), 0/5 higher | −0.0121 (0.0015), 0/5 higher | −0.0037 (0.0166), 3/5 higher |
| Dir-SAGE-G | +0.0112 (0.0114), 5/5 higher | −0.0110 (0.0307), 2/5 higher | +0.0082 (0.0118), 4/5 higher | −0.0079 (0.0196), 1/5 higher |
| RI-DirSAGE-G | −0.0090 (0.0096), 0/5 higher | +0.0104 (0.0267), 3/5 higher | −0.0155 (0.0101), 0/5 higher | +0.0167 (0.0197), 4/5 higher |
| SP-DirSAGE | +0.0038 (0.0030), 4/5 higher | +0.0043 (0.0213), 3/5 higher | +0.0062 (0.0083), 3/5 higher | +0.0016 (0.0227), 1/5 higher |

Lower RDA is better; the frozen robustness claim requires lower RDA **and** mean perturbed AP not lower.

## 5. Description

- RA-DirSAGE does not show greater structural robustness than the plain or gated directional baselines in this
  development design. Under P1 its RDA is higher (more degradation) than GraphSAGE, Dir-SAGE (4/5 seeds) and
  Dir-SAGE-G (5/5), and its mean perturbed AP is below Dir-SAGE in all five seeds. Under P2 its RDA is lower than
  Dir-SAGE in all five seeds, but its mean perturbed AP is not higher (−0.004, mixed signs), because Dir-SAGE starts
  from a higher clean AP.
- Against the reliability-input control RI-DirSAGE-G, RA-DirSAGE has lower RDA in all five seeds under both P1 and P2
  and a higher mean perturbed AP on average (P1 3/5, P2 4/5 seeds). This is the only contrast where both frozen
  robustness criteria point the same way on average; it is a development observation, and the sign of the mean
  perturbed AP difference is not consistent across seeds.
- Against the shuffled-proxy control SP-DirSAGE, the differences are small (RDA +0.004 / +0.006, mean perturbed AP
  +0.004 / +0.002) with mixed signs: aligned versus permuted proxies in the gate make no clear difference under
  perturbation.
- GraphSAGE has the lowest RDA under both perturbations but also the lowest clean AP; lower RDA alone does not
  establish superior robustness (frozen claim boundary), and absolute perturbed AP is reported alongside.
- RI-DirSAGE-G degrades most at ρ = 0.50 under both perturbations (worst AP 0.630 / 0.557).

## 6. Threshold behaviour (frozen clean-validation thresholds; mean over seeds and realisations)

- Illicit F1 at the F1-optimal threshold falls with ρ for every model (e.g. RA-DirSAGE P1 0.696 → 0.573, P2 0.689 →
  0.549; GraphSAGE keeps the highest F1 at P1 0.50, 0.660).
- Actual FPR at the low-FPR threshold (validation target 0.01, no guarantee under shift): under P1 it falls below the
  target for GraphSAGE, Dir-SAGE, Dir-SAGE-G and RI-DirSAGE-G (fewer edges → lower scores) but rises for RA-DirSAGE
  (0.0117 → 0.0197) and SP-DirSAGE (0.0109 → 0.0180); under P2 it rises above the target for all models (0.0197–0.0234
  at ρ = 0.50, i.e. 19.7–23.4 false positives per 1,000 licit nodes). Fixed thresholds therefore do not keep their
  validation operating point under structural shift.
- MCC, balanced accuracy, precision, recall and ROC-AUC per level are tabulated in `phase8_tables.json`
  (`secondary_metrics_by_level`).
