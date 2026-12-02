# Negative Results and Interpretation

Status: FAZ 10. The proposed model (RA-DirSAGE) did not show the hypothesised advantages on the locked test. These
results are preserved and reported with the same prominence as the positive ones; methodology, thresholds,
hypotheses and the experiment matrix were not changed in response (D-106, D-108, D-110, D-111).

## 1. Negative and null results

| Result | Evidence | Status |
|---|---|---|
| RA-DirSAGE below the gated control | PF5 −0.056 [−0.089, −0.027], 2/5 seeds | negative point estimate; not stable across seeds |
| RA-DirSAGE below the shuffled-proxy control | PF8 −0.068 [−0.085, −0.035], 1/5 seeds | negative; aligned proxies did not help relative to shuffled ones |
| RA-DirSAGE vs input-feature proxy control | PF6 +0.019 [−0.011, +0.046], 3/5 | null; large seed spread |
| RA-DirSAGE not more robust under P2 | PF7 −ΔRDA −0.003 [−0.011, +0.006]; RDA 0.0515 vs 0.0484; perturbed AP 0.350 vs 0.410 | joint criterion NOT MET (both parts) |
| RA-DirSAGE less robust under P1 | RDA 0.0205 vs 0.0071 (S-PF7-P1 −0.013, 1/5) | negative |
| No GNN advantage over the validation-selected tabular model | PF1 +0.039 [−0.126, +0.156] | null |
| RF highest TX test AP | 0.508 (SD 0.004) vs best GNN Dir-SAGE-G 0.464 | every GNN seed mean below RF on TX, LOCAL and FULL (single gated-GNN seeds exceed RF's lowest seed on TX) |
| No real-topology benefit for GraphSAGE | PF2 −0.046 [−0.255, +0.153], 1/5 | null / negative point estimate |
| Validation ranking did not transfer | Dir-SAGE 1st on validation, 5th on test; RF 6th → 1st (T06) | validation-to-test shift |
| Sharp post-43 degradation | all models, e.g. RF 0.658 → 0.073 | temporal shift |
| Negative per-seed RDA | 4 of 60 records (P1; Dir-SAGE-G s123, RA s123, SP s123 and s42) | kept untruncated |

## 2. Interpretation limits

- **What the data allow.** On this dataset, period and protocol, the reliability-conditioned gate as specified did
  not improve AP or robustness relative to its controls. This is a statement about this design, not about
  reliability-aware message passing in general.
- **What they do not allow.** No mechanism is inferred. The proxies are label-free structural statistics, not
  measured neighbour reliability; gate weights are descriptive, not causal (FINAL_TEST_GATE_DIAGNOSTICS.md). The SP
  control changes proxy correspondence and may act as noise regularisation; the RI control differs in more than one
  respect (indirect gating, neighbour propagation). Absence of a positive effect is not evidence of no effect
  (five seeds, 15 test steps, nominal intervals).
- **Possible contributors (not tested).** Distribution shift between validation (29–34) and test (35–49); low
  post-43 support (2–56 illicit nodes per step); seed instability of the gated models (SD 0.065–0.083 vs RF 0.004);
  the selection of one shared GNN configuration (GNN-C6) by HPO. None of these was tested, and none is used to excuse
  the result.
- **Positive results in context.** Directional aggregation (+0.094, 5/5) and learned gating over uniform fusion
  (+0.157, 5/5) are the most stable positive findings; they hold on TX and partly on LOCAL, not on FULL.

## 3. Reporting rule for FAZ 11

The manuscript reports RA-DirSAGE as the proposed model whose hypotheses were not supported. It does not bold RA
because it is proposed, does not move PF5 / PF7 / PF8 to a supplement, does not reframe RQ3 / RQ4 after the fact, and
does not present the descriptive RA vs Dir-SAGE robustness comparison as an answer to RQ4.
