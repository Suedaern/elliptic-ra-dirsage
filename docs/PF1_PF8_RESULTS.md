# PF1–PF8 Results (locked test, steps 35–49; Method D)

Status: FAZ 10, executed once under analysis authorisation `FAZ10-ANALYSIS` on the immutable FAZ9-FINAL artifacts
(METHOD_D_EXECUTION_REPORT.md). Source: `artifacts/analysis/FAZ10/results.json` (`primary`, `holm`), tables
T12 / T13, figure F14. **All inference is exploratory.** Intervals are nominal 95 % uncertainty intervals of a paired
time-step bootstrap whose synthetic coverage was 0.84–0.92 without strong dependence and lower with dependence
(STATISTICAL_CALIBRATION_REPORT.md); p-values are exact only for the sharp null of within-step exchangeability of the
paired predictions; Holm-adjusted values are descriptive bookkeeping. No confirmatory significance, superiority,
equivalence or non-inferiority claim is made, and no result is described as "significant".

## 1. Definitions (frozen; SAP §7)

Δ = seed mean of the five paired per-seed differences (A − B) of pooled test AP on TX, seeds paired by index
(42, 123, 2026, 3407, 5678). PF7 uses −ΔRDA under P2 (positive favours lower degradation of RA-DirSAGE). PF1 was
resolved from validation AP only (F3 validation, steps 29–34): Dir-SAGE 0.7978 (best GNN) versus XGBoost 0.6371
(best tabular); no test value entered the choice. The validation rule is kept even though RF has the highest test AP
among tabular models (§4).

## 2. Results (L = 1 primary)

| PF | RQ | A − B | Δ | Nominal 95 % interval | Seeds A > B | p (rand.) | Holm (descr.) |
|---|---|---|---|---|---|---|---|
| PF1 | RQ1(a) | Dir-SAGE − XGBoost | +0.0394 | [−0.1259, +0.1563] | 3/5 | 0.6765 | 1.0000 |
| PF2 | RQ1(b) | GraphSAGE real − rewired (E2-TOPO) | −0.0461 | [−0.2545, +0.1526] | 1/5 | 0.7355 | 1.0000 |
| PF3 | RQ2(a) | Dir-SAGE − GraphSAGE | +0.0939 | [+0.0123, +0.1416] | 5/5 | 0.0234 | 0.1406 |
| PF4 | RQ2(b) | Dir-SAGE-G − Dir-SAGE | +0.0825 | [+0.0423, +0.1280] | 3/5 | 0.0349 | 0.1743 |
| PF5 | RQ3(a) | RA-DirSAGE − Dir-SAGE-G | −0.0564 | [−0.0889, −0.0267] | 2/5 | 0.0002 | 0.0020 |
| PF6 | RQ3(b) | RA-DirSAGE − RI-DirSAGE-G | +0.0194 | [−0.0110, +0.0460] | 3/5 | 0.2547 | 1.0000 |
| PF7 | RQ4 | −ΔRDA_P2 (RA-DirSAGE vs Dir-SAGE-G) | −0.0031 | [−0.0107, +0.0060] | 1/5 | 0.7075 | 1.0000 |
| PF8 | RQ3(c) | RA-DirSAGE − SP-DirSAGE | −0.0685 | [−0.0846, −0.0353] | 1/5 | 0.0046 | 0.0320 |

p (rand.): exhaustive enumeration of all 2^15 step-level swap patterns (16,384 evaluated through complement
symmetry), two-sided tail |Δπ| ≥ |Δobs| with the identity pattern included; smallest attainable value 2/32768 =
6.1 × 10⁻⁵. No contrast was non-estimable; no p = 1 placeholder was used (all eight raw values are estimated). Holm
was applied over the whole family of eight.

Per-seed differences (A − B; seeds 42 / 123 / 2026 / 3407 / 5678):

| PF | 42 | 123 | 2026 | 3407 | 5678 | Seed SD |
|---|---|---|---|---|---|---|
| PF1 | −0.1639 | +0.1603 | −0.0883 | +0.1168 | +0.1719 | 0.1548 |
| PF2 | −0.1324 | −0.0967 | +0.0222 | −0.0119 | −0.0120 | 0.0652 |
| PF3 | +0.1057 | +0.1782 | +0.0511 | +0.0223 | +0.1120 | 0.0603 |
| PF4 | +0.1907 | −0.0131 | +0.1317 | +0.1063 | −0.0029 | 0.0882 |
| PF5 | −0.2023 | +0.0728 | −0.0670 | −0.1540 | +0.0683 | 0.1257 |
| PF6 | −0.1082 | +0.1220 | +0.0220 | −0.1148 | +0.1759 | 0.1316 |
| PF7 (−ΔRDA) | −0.0028 | +0.0114 | −0.0045 | −0.0169 | −0.0029 | 0.0100 |
| PF8 | −0.1237 | +0.0159 | −0.0605 | −0.1239 | −0.0501 | 0.0584 |

## 3. PF7 companions (SAP §6.1 interpretation rule)

| Quantity | RA-DirSAGE | Dir-SAGE-G | Difference (RA − G) |
|---|---|---|---|
| RDA under P2 (nominal grid) | 0.0515 | 0.0484 | +0.0031 (RA degrades more) |
| Clean AP | 0.4072 | 0.4636 | −0.0564, interval [−0.0889, −0.0267] |
| Mean perturbed AP (P2) | 0.3498 | 0.4099 | −0.0601, interval [−0.0875, −0.0316] |

All three P2 levels ACHIEVED for every seed. Joint descriptive criterion "lower RDA AND mean perturbed AP not lower":
**NOT MET** on both parts. Under SAP §6.1 no robustness statement in favour of RA-DirSAGE is made. The negative
direction is preserved as reported.

## 4. Reading the results

- **Uncertainty sources.** Intervals and p-values describe variability over the 15 test steps of the seed-mean
  contrast; seed variability is reported separately (per-seed table, seed SD, sign counts). The hierarchical seed
  bootstrap of `research_protocol_v1.0.0` `statistics.seed_handling` was not executed (pending user decision). For
  PF4 (3/5) and PF5 (2/5) the interval excludes zero although the seeds disagree in sign: the seed-mean contrast is
  stable over test steps, but the effect is not stable over training seeds. Both facts are reported together.
- **PF1 and RF.** RF has the highest TX test AP (0.5078; T04). PF1 compares Dir-SAGE with XGBoost because the frozen
  rule selects by validation AP; the RF − Dir-SAGE difference is a descriptive fact, not a replacement contrast.
- **Direction labels.** "Favours A" / "favours B" describe the sign of the point estimate; they are not claims of
  superiority.
- **Sensitivity.** With L = 2 and L = 3 every interval keeps the same position relative to zero
  (BOOTSTRAP_SENSITIVITY_RESULTS.md).
