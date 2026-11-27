# HPO Results: INTERIM (FAZ 7A-R1; campaign halted at J125)

**DEVELOPMENT / HPO.** These are validation-fold results. They are not test evidence, and the three overlapping
rolling-origin folds are not independent replicates. Source: `artifacts/metrics/phase7a/hpo_interim_results.json`
(aggregate values only).

**Not produced yet.** No selection manifest was written: it is write-once and would lock RA-DirSAGE as
`SELECTION_FAILED`. The reuse audit and the figures are also pending. The rule outcomes below come from applying the
frozen selection rule (`hpo_selection.select_configuration`) in memory and are **not** the authoritative selection.

## 1. Campaign status

| Item | Count |
|---|---|
| Authorised | 132 |
| Attempted | 125 |
| Completed | 124 |
| Failed (J125, systemic integrity stop) | 1 |
| Aborted | 0 |
| Never attempted (J126–J132, RA-DirSAGE) | 7 |
| Retries | 0 |

Campaign window: 11:30–12:21 UTC; 2,994 s of job wall time. Devices as required: RF and XGBoost on CPU, neural models
on CUDA, no fallback. Every completed job passed the fold checks (frozen folds, disjoint populations, scalers fitted
on training snapshots only, approved TX columns). No validation snapshot was excluded.

## 2. Pooled validation AP per candidate (F1 / F2 / F3 → mean)

**Random Forest.** Rule outcome (interim): **RF-C3** (raw highest = selected; no tie).

| Candidate | F1 | F2 | F3 | Mean |
|---|---|---|---|---|
| RF-C1 | 0.4409 | 0.7202 | 0.5279 | 0.5630 |
| RF-C2 | 0.4049 | 0.7087 | 0.5153 | 0.5430 |
| **RF-C3** | 0.5550 | 0.7171 | 0.6063 | **0.6261** |
| RF-C4 | 0.3616 | 0.7026 | 0.4456 | 0.5033 |
| RF-C5 | 0.5011 | 0.7077 | 0.5432 | 0.5840 |
| RF-C6 | 0.4217 | 0.7095 | 0.5164 | 0.5492 |

**XGBoost.** Rule outcome (interim): **XGB-C2**.

| Candidate | F1 | F2 | F3 | Mean |
|---|---|---|---|---|
| XGB-C1 | 0.4437 | 0.7261 | 0.6920 | 0.6206 |
| **XGB-C2** | 0.5285 | 0.7228 | 0.6920 | **0.6477** |
| XGB-C3 | 0.4629 | 0.7092 | 0.6398 | 0.6040 |
| XGB-C4 | 0.5202 | 0.7206 | 0.6750 | 0.6386 |
| XGB-C5 | 0.4688 | 0.7223 | 0.6034 | 0.5982 |
| XGB-C6 | 0.5202 | 0.7209 | 0.6910 | 0.6440 |
| XGB-C7 | 0.4629 | 0.7132 | 0.6164 | 0.5975 |
| XGB-C8 | 0.5608 | 0.7226 | 0.4902 | 0.5912 |

**MLP.** Rule outcome (interim): **MLP-C6**.

| Candidate | F1 | F2 | F3 | Mean |
|---|---|---|---|---|
| MLP-C1 | 0.1550 | 0.3890 | 0.5893 | 0.3778 |
| MLP-C2 | 0.1270 | 0.5016 | 0.6138 | 0.4141 |
| MLP-C3 | 0.1556 | 0.3853 | 0.5596 | 0.3668 |
| MLP-C4 (anchor) | 0.1557 | 0.3399 | 0.5451 | 0.3469 |
| MLP-C5 | 0.1589 | 0.3548 | 0.5672 | 0.3603 |
| **MLP-C6** | 0.1565 | 0.6403 | 0.6640 | **0.4870** |

**Shared GNN candidates (mean AP).**

| Candidate | GraphSAGE | Dir-SAGE | Dir-SAGE-G | RA-DirSAGE (F1 / F2 only) |
|---|---|---|---|---|
| GNN-C1 | 0.5571 | 0.5866 | 0.6038 | 0.4900 / 0.5859 / – |
| GNN-C2 | 0.5354 | 0.6115 | 0.6198 | 0.3628 / 0.7634 / – |
| GNN-C3 | 0.5504 | 0.5838 | 0.5442 | 0.3467 / 0.6691 / – |
| GNN-C4 | 0.5433 | 0.6464 | 0.6375 | 0.4923 / 0.6332 / – |
| GNN-C5 (anchor) | 0.5535 | 0.6405 | 0.6664 | 0.5169 / FAILED / – |
| GNN-C6 | **0.6254** | **0.6561** | **0.6772** | 0.4825 / – / – |

**Fold-level AP for GNN-C6.**

| Model | F1 | F2 | F3 |
|---|---|---|---|
| GraphSAGE | 0.4368 | 0.7321 | 0.7074 |
| Dir-SAGE | 0.4732 | 0.7249 | 0.7702 |
| Dir-SAGE-G | 0.4693 | 0.7935 | 0.7687 |

**Interim rule outcomes.** GraphSAGE, Dir-SAGE and Dir-SAGE-G: **GNN-C6**, each without a tie (the runner-up is more
than 0.002 below). RA-DirSAGE: **SELECTION_FAILED (interim)**. No candidate has three completed folds yet, so it
cannot be compared, and nothing is concluded about it.

## 3. Training and resources (completed jobs)

| Model | Median training (s) | Training sum (s) | Best / stopping epoch or round (range) | Stopped at the cap | Peak RSS | Peak GPU reserved |
|---|---|---|---|---|---|---|
| RF | 3.2 | 60 | – (500 trees) | – | 0.74 GB | – |
| XGB | 0.42 | 15 | 0–274 / 51–325 | 0 of 24 | 0.68 GB | – |
| MLP | 2.2 | 56 | 1–171 / 26–196 | 0 of 18 | 1.29 GB | 0.11 GB |
| GraphSAGE | 16.6 | 520 | 2–292 / 27–300 | 2 of 18 | 1.31 GB | 0.23 GB |
| Dir-SAGE | 9.3 | 192 | 7–300 / 32–300 | 1 of 18 | 1.30 GB | 0.22 GB |
| Dir-SAGE-G | 12.2 | 267 | 4–299 / 29–300 | 2 of 18 | 1.37 GB | 0.47 GB |
| RA-DirSAGE (10) | 9.2 | 98 | 3–254 / 28–279 | 0 of 10 | 1.53 GB | 0.47 GB |

- Proxy preparation for RA-DirSAGE: median 5.1 s per job.
- Campaign artifact disk usage: 609 MB, of which the RF checkpoints are 525 MB.
- Five neural runs stopped at the 300-epoch cap (recorded; the policy is unchanged).

## 4. Runtime against the FAZ 6C projection

The observed HPO job time was about 50 minutes for 125 jobs, or about 53 minutes extrapolated to 132. That is above
the central projection (about 42 minutes for HPO-B + HPO-G) and well inside the conservative one (about 103 minutes
under the FAZ 6C v2 scenario).
