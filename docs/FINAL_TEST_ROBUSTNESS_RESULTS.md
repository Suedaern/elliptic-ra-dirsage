# Final Test Robustness Results (E5-ROB on the locked test)

**LOCKED TEST — descriptive.** 540/540 evaluations: six models × five seeds × P1/P2 × ρ ∈ {0.10, 0.25, 0.50} ×
perturbation seeds {101, 202, 303}; clean-trained checkpoints, frozen thresholds, proxies recomputed on the active graph
with the training proxy scaler, SP permutations by the frozen derivation. Aggregation order: realisation mean per level
→ per-seed curve with the clean test AP at ρ = 0 → RDA = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50) → seed
summaries. Figures `test_p1_curves.png`, `test_p2_curves.png`, `test_rda.png`.

## 1. Perturbation integrity

18/18 conditions **ACHIEVED** (no snapshot below target): P1 pooled realised ratio 0.100 / 0.250 / 0.500 (exact
deletion counts); P2 0.1002 / 0.2501–0.2502 / 0.5001. Every nominal RDA is estimable (60/60 seed-level values
`NOMINAL`); no realised-ratio sensitivity needed. Manifest `test_perturbation_manifest.json` (`ec90eac6…`).

## 2. AP per level and summary metrics (mean over seeds)

| Model | Clean | P1 0.10 / 0.25 / 0.50 | P1 mean / worst | P1 RDA (SD) | P2 0.10 / 0.25 / 0.50 | P2 mean / worst | P2 RDA (SD) |
|---|---|---|---|---|---|---|---|
| GraphSAGE | 0.2872 | 0.278 / 0.265 / 0.245 | 0.263 / 0.245 | 0.0217 (0.0082) | 0.273 / 0.255 / 0.233 | 0.254 / 0.233 | 0.0300 (0.0091) |
| Dir-SAGE | 0.3811 | 0.368 / 0.347 / 0.297 | 0.337 / 0.297 | 0.0380 (0.0061) | 0.359 / 0.319 / 0.280 | 0.319 / 0.280 | 0.0556 (0.0064) |
| Dir-SAGE-G | 0.4636 | 0.463 / 0.458 / 0.445 | 0.455 / 0.442 | 0.0071 (0.0130) | 0.444 / 0.410 / 0.376 | 0.410 / 0.376 | 0.0484 (0.0079) |
| RA-DirSAGE | 0.4072 | 0.400 / 0.391 / 0.358 | 0.383 / 0.358 | 0.0205 (0.0208) | 0.385 / 0.350 / 0.314 | 0.350 / 0.314 | 0.0515 (0.0082) |
| RI-DirSAGE-G | 0.3878 | 0.381 / 0.366 / 0.329 | 0.359 / 0.329 | 0.0251 (0.0203) | 0.369 / 0.335 / 0.302 | 0.335 / 0.302 | 0.0475 (0.0063) |
| SP-DirSAGE | 0.4756 | 0.475 / 0.470 / 0.445 | 0.463 / 0.443 | 0.0103 (0.0229) | 0.456 / 0.421 / 0.384 | 0.420 / 0.384 | 0.0496 (0.0066) |

Absolute and relative degradation per level and fixed-threshold metrics per level are in `final_test_tables.json`.

## 3. Paired RA-DirSAGE comparisons and the frozen joint criterion

The frozen descriptive robustness criterion requires lower RDA **and** mean perturbed AP not lower.

| Control | P1 ΔRDA (seeds RA higher) | P1 Δ mean perturbed AP (seeds RA higher) | P1 joint | P2 ΔRDA | P2 Δ mean perturbed AP | P2 joint |
|---|---|---|---|---|---|---|
| GraphSAGE | −0.0013 (2/5) | +0.1205 (4/5) | met | +0.0215 (5/5) | +0.0962 (4/5) | not met |
| Dir-SAGE | −0.0175 (1/5) | +0.0459 (4/5) | met | −0.0040 (2/5) | +0.0305 (4/5) | met |
| Dir-SAGE-G | +0.0134 (4/5) | −0.0722 (2/5) | not met | +0.0031 (4/5) | −0.0601 (2/5) | not met |
| RI-DirSAGE-G | −0.0046 (3/5) | +0.0244 (3/5) | met | +0.0040 (4/5) | +0.0147 (3/5) | not met |
| SP-DirSAGE | +0.0102 (4/5) | −0.0800 (1/5) | not met | +0.0020 (3/5) | −0.0706 (1/5) | not met |

"Met" means the seed means satisfy both conditions; it is not a significance statement. PF7 (RA-DirSAGE vs Dir-SAGE-G,
−ΔRDA on P2) is **not met descriptively** (RA-DirSAGE has the higher P2 RDA and the lower mean perturbed AP).

## 4. Description

- P2 rewiring degrades every model more than P1 deletion at the same level.
- Dir-SAGE-G and SP-DirSAGE combine the highest clean and perturbed AP with low P1 degradation; RA-DirSAGE is below
  both under both perturbations.
- RA-DirSAGE meets the joint criterion only against Dir-SAGE (P1, P2), GraphSAGE (P1) and RI-DirSAGE-G (P1): models
  with lower clean test AP. It does not meet it against Dir-SAGE-G or the shuffled-proxy control under either perturbation.
- GraphSAGE has the lowest RDA but also the lowest AP; lower RDA alone is not superior robustness.
