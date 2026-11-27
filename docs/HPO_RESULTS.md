# HPO Results: FINAL (FAZ 7A, completed in FAZ 7A-R2)

**DEVELOPMENT / HPO.** These are validation-fold results. They are not test evidence, the three overlapping
rolling-origin folds are not independent replicates, and no statistical superiority is claimed. Sources:
`artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json` (immutable selection manifest, `8d3a07e4…`),
`artifacts/metrics/phase7a/hpo_job_results.json` and `hpo_campaign_summary.json` (aggregate values only), figures in
`artifacts/metrics/phase7a/figures/`.

## 1. Campaign disposition

| Item | Count |
|---|---|
| Planned logical HPO jobs | 132 |
| Logical jobs with an eligible result | **132** (131 original COMPLETED attempts + 1 recovered: J125) |
| Actual HPO training attempts | **132** (125 under v1.0.1, 7 under v1.0.2; no replacement) |
| Historical FAILED attempts | 1 (J125, preserved; recovered by validation inference, not retrained) |
| Aborted / retried / unauthorised | 0 / 0 / 0 |
| Numerical (job-level) failures under v1.0.2 | 0 |

Execution: v1.0.1 jobs J001–J125 on 2026-11-27 11:30–12:21 UTC (2,994 s of orchestrated job time); J125 recovery
assessment 8.0 s; J126–J132 19:39–19:43 UTC (222 s). Devices as required: RF and XGBoost on CPU, neural models on
CUDA, no fallback. Every completed job passed the fold checks; no validation snapshot was excluded. The numerical
acceptance criterion differs between the two parts (v1.0.1: 1e-6 for every path; v1.0.2: 1e-5 for CUDA
message-passing models); every v1.0.1 job also satisfies the v1.0.2 policy.

## 2. Pooled validation AP per candidate (F1 / F2 / F3 → mean of the three)

All 44 candidates are eligible (three completed, finite folds each). Selection: equal-weight mean; ties within
0.002 broken by fewer parameters, lower learning rate, lower candidate number. RA-DirSAGE GNN-C5 / F2 is the recovered
J125 result (original saved predictions).

**Random Forest.** Selected **RF-C3** (raw highest RF-C3; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| RF-C1 | 0.4409 | 0.7202 | 0.5279 | 0.5630 | yes | - | - |
| RF-C2 | 0.4049 | 0.7087 | 0.5153 | 0.5430 | yes | - | - |
| **RF-C3** | 0.5550 | 0.7171 | 0.6063 | **0.6261** | yes | - | - |
| RF-C4 | 0.3616 | 0.7026 | 0.4456 | 0.5033 | yes | - | - |
| RF-C5 | 0.5011 | 0.7077 | 0.5432 | 0.5840 | yes | - | - |
| RF-C6 | 0.4217 | 0.7095 | 0.5164 | 0.5492 | yes | - | - |

**XGBoost.** Selected **XGB-C2** (raw highest XGB-C2; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| XGB-C1 | 0.4437 | 0.7261 | 0.6920 | 0.6206 | yes | - | 0.05 |
| **XGB-C2** | 0.5285 | 0.7228 | 0.6920 | **0.6477** | yes | - | 0.1 |
| XGB-C3 | 0.4629 | 0.7092 | 0.6398 | 0.6040 | yes | - | 0.1 |
| XGB-C4 | 0.5202 | 0.7206 | 0.6750 | 0.6386 | yes | - | 0.03 |
| XGB-C5 | 0.4688 | 0.7223 | 0.6034 | 0.5982 | yes | - | 0.05 |
| XGB-C6 | 0.5202 | 0.7209 | 0.6910 | 0.6440 | yes | - | 0.1 |
| XGB-C7 | 0.4629 | 0.7132 | 0.6164 | 0.5975 | yes | - | 0.05 |
| XGB-C8 | 0.5608 | 0.7226 | 0.4902 | 0.5912 | yes | - | 0.05 |

**MLP.** Selected **MLP-C6** (raw highest MLP-C6; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| MLP-C1 | 0.1550 | 0.3890 | 0.5893 | 0.3778 | yes | 35969 | 0.0003 |
| MLP-C2 | 0.1270 | 0.5016 | 0.6138 | 0.4141 | yes | 2849 | 0.003 |
| MLP-C3 | 0.1556 | 0.3853 | 0.5596 | 0.3668 | yes | 35969 | 0.001 |
| MLP-C4 | 0.1557 | 0.3399 | 0.5451 | 0.3469 | yes | 9793 | 0.001 |
| MLP-C5 | 0.1589 | 0.3548 | 0.5672 | 0.3603 | yes | 2849 | 0.001 |
| **MLP-C6** | 0.1565 | 0.6403 | 0.6640 | **0.4870** | yes | 9793 | 0.003 |

**GraphSAGE.** Selected **GNN-C6** (raw highest GNN-C6; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| GNN-C1 | 0.3736 | 0.6789 | 0.6186 | 0.5571 | yes | 68737 | 0.0003 |
| GNN-C2 | 0.3200 | 0.6689 | 0.6172 | 0.5354 | yes | 4897 | 0.003 |
| GNN-C3 | 0.3330 | 0.7133 | 0.6049 | 0.5504 | yes | 4897 | 0.001 |
| GNN-C4 | 0.3431 | 0.6667 | 0.6202 | 0.5433 | yes | 17985 | 0.0003 |
| GNN-C5 | 0.3608 | 0.6677 | 0.6320 | 0.5535 | yes | 17985 | 0.001 |
| **GNN-C6** | 0.4368 | 0.7321 | 0.7074 | **0.6254** | yes | 68737 | 0.003 |

**Dir-SAGE.** Selected **GNN-C6** (raw highest GNN-C6; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| GNN-C1 | 0.4762 | 0.6860 | 0.5978 | 0.5866 | yes | 101505 | 0.0003 |
| GNN-C2 | 0.3945 | 0.7039 | 0.7362 | 0.6115 | yes | 6945 | 0.003 |
| GNN-C3 | 0.3517 | 0.6906 | 0.7090 | 0.5838 | yes | 6945 | 0.001 |
| GNN-C4 | 0.4889 | 0.7088 | 0.7414 | 0.6464 | yes | 26177 | 0.0003 |
| GNN-C5 | 0.4703 | 0.7128 | 0.7385 | 0.6405 | yes | 26177 | 0.001 |
| **GNN-C6** | 0.4732 | 0.7249 | 0.7702 | **0.6561** | yes | 101505 | 0.003 |

**Dir-SAGE-G.** Selected **GNN-C6** (raw highest GNN-C6; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| GNN-C1 | 0.4682 | 0.7075 | 0.6358 | 0.6038 | yes | 103815 | 0.0003 |
| GNN-C2 | 0.3119 | 0.7464 | 0.8010 | 0.6198 | yes | 7527 | 0.003 |
| GNN-C3 | 0.3520 | 0.6840 | 0.5966 | 0.5442 | yes | 7527 | 0.001 |
| GNN-C4 | 0.4888 | 0.6967 | 0.7271 | 0.6375 | yes | 27335 | 0.0003 |
| GNN-C5 | 0.4748 | 0.7600 | 0.7644 | 0.6664 | yes | 27335 | 0.001 |
| **GNN-C6** | 0.4693 | 0.7935 | 0.7687 | **0.6772** | yes | 103815 | 0.003 |

**RA-DirSAGE.** Selected **GNN-C6** (raw highest GNN-C6; no tie within 0.002).

| Candidate | F1 | F2 | F3 | Mean | Eligible | Parameters | lr |
|---|---|---|---|---|---|---|---|
| GNN-C1 | 0.4900 | 0.5859 | 0.6127 | 0.5629 | yes | 103839 | 0.0003 |
| GNN-C2 | 0.3628 | 0.7634 | 0.7789 | 0.6350 | yes | 7551 | 0.003 |
| GNN-C3 | 0.3467 | 0.6691 | 0.6911 | 0.5690 | yes | 7551 | 0.001 |
| GNN-C4 | 0.4923 | 0.6332 | 0.6618 | 0.5958 | yes | 27359 | 0.0003 |
| GNN-C5 | 0.5169 | 0.7565 | 0.7423 | 0.6719 | yes | 27359 | 0.001 |
| **GNN-C6** | 0.4825 | 0.7815 | 0.7658 | **0.6766** | yes | 103839 | 0.003 |
## 3. Selected configurations (fold-level, overlapping folds)

| Model | Selected | F1 | F2 | F3 | Mean | Runner-up (mean) | Margin |
|---|---|---|---|---|---|---|---|
| RF | RF-C3 | 0.5550 | 0.7171 | 0.6063 | 0.6261 | RF-C5 (0.5840) | 0.0421 |
| XGBoost | XGB-C2 | 0.5285 | 0.7228 | 0.6920 | 0.6477 | XGB-C6 (0.6440) | 0.0037 |
| MLP | MLP-C6 | 0.1565 | 0.6403 | 0.6640 | 0.4870 | MLP-C2 (0.4141) | 0.0729 |
| GraphSAGE | GNN-C6 | 0.4368 | 0.7321 | 0.7074 | 0.6254 | GNN-C1 (0.5571) | 0.0683 |
| Dir-SAGE | GNN-C6 | 0.4732 | 0.7249 | 0.7702 | 0.6561 | GNN-C4 (0.6464) | 0.0097 |
| Dir-SAGE-G | GNN-C6 | 0.4693 | 0.7935 | 0.7687 | 0.6772 | GNN-C5 (0.6664) | 0.0108 |
| RA-DirSAGE | GNN-C6 | 0.4825 | 0.7815 | 0.7658 | 0.6766 | GNN-C5 (0.6719) | 0.0047 |

Every margin exceeds the 0.002 tie tolerance; the raw highest candidate is the selected one for all seven models.
F1 is the lowest fold for every model (training steps 1–16, validation 17–22).

## 4. RA-DirSAGE (development observations only)

- RA-DirSAGE selected the same shared configuration (GNN-C6: hidden 128, lr 3e-3, dropout 0.2, no weight decay) as
  the other three GNNs.
- Its mean (0.6766) is 0.0006 below Dir-SAGE-G (0.6772) and above Dir-SAGE (0.6561) and GraphSAGE (0.6254); per
  fold it is higher than Dir-SAGE-G on F1 and lower on F2 and F3. These HPO differences are small, come from one seed
  on overlapping folds, and support no ranking claim; the comparison is the job of the frozen FAZ 7B/9 design.
- The recovered GNN-C5 result (F2 0.7565) entered the selection exactly once; GNN-C6 would be selected with or
  without it.
- The model, its checks and the research questions are unchanged.

## 5. Training and resources (jobs with a run record; J125 has none)

| Model | Jobs | Median training (s) | Training sum (s) | Best epoch / round (range) | Stopping (range) | At cap | Peak RSS | Peak GPU reserved |
|---|---|---|---|---|---|---|---|---|
| RF | 18 | 3.2 | 60 | – (500 trees) | – | – | 0.74 GB | – (CPU) |
| XGBoost | 24 | 0.4 | 15 | 0–274 | 51–325 | 0 of 24 (2,000) | 0.68 GB | – (CPU) |
| MLP | 18 | 2.2 | 56 | 1–171 | 26–196 | 0 of 18 | 1.29 GB | 0.11 GB |
| GraphSAGE | 18 | 16.6 | 520 | 2–292 | 27–300 | 2 of 18 | 1.31 GB | 0.23 GB |
| Dir-SAGE | 18 | 9.3 | 192 | 7–300 | 32–300 | 1 of 18 | 1.30 GB | 0.22 GB |
| Dir-SAGE-G | 18 | 12.2 | 267 | 4–299 | 29–300 | 2 of 18 | 1.37 GB | 0.47 GB |
| RA-DirSAGE | 17 | 11.9 | 194 | 3–254 | 28–279 | 0 of 17 | 1.56 GB | 0.47 GB |

- RA-DirSAGE proxy preparation: median 5.1 s per job. J125: best epoch 287, stopping epoch 300 (inferred).
- Round-trip differences: 0 for RF, XGBoost and the MLP (RF ≤ 3.3e-16); maximum 2.3e-7 (GraphSAGE), 3.7e-7
  (Dir-SAGE), 5.9e-7 (Dir-SAGE-G), 4.9e-7 (RA-DirSAGE completed jobs), 1.70e-6 (J125, recovered). Figure
  `roundtrip_differences.png`.
- Campaign artifact disk usage: 614 MB (RF checkpoints about 525 MB).

## 6. Runtime against the FAZ 6C projection

Total orchestrated HPO job time 3,216 s (53.6 min) for 132 jobs: above the central projection (about 42 min for
HPO-B + HPO-G) and well inside the conservative one (about 103 min). The remaining FAZ 7B projection is unchanged
apart from the seven F3 reuses all being eligible (PHASE_7A_R2_REPORT).
