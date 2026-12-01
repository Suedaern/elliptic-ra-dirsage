# Final Test Computational Profiling (FAZ9-FINAL)

Same hardware and environment as FAZ 8 (GTX 1650 4 GB; environment fingerprint unchanged). Existing profiling
definitions; no additional profiling jobs.

## 1. Campaign

| Item | Observed | FAZ 9A estimate (optimistic / central / conservative) |
|---|---|---|
| Total wall time (first operation start → last completion) | 18:04 → 23:20 UTC, **5 h 16 min** | 7.5 / 9.7 / 13.9 h |
| Process wall, sum of 673 operations | 18,894 s (5.25 h) | – |
| Median process wall per operation | 27.7 s | 30–60 s |
| Test graph construction (TX/LOCAL/FULL features, proxies) | 34.8 s | 2–15 min |
| E2 test graphs | 44.6 s | 0.5–5 min |
| Test perturbations (18 conditions) | 30.1 s | 1–10 min |

The campaign was faster than estimated because the stored float64 standardised test features make proxy
recomputation per evaluation cheap (≈ 0.2 s fold construction) and per-process verification dominated (≈ 25 s).

## 2. Per model (medians over that model's evaluations)

| Model | Job body wall | Fold construction | Peak RSS | Peak CUDA reserved |
|---|---|---|---|---|
| RF (CPU) | 2.4 s | 0.3 s | 677 MiB | – |
| XGBoost (CPU) | 0.5 s | 0.4 s | 638 MiB | – |
| MLP | 0.5 s | 0.3 s | 781 MiB | 44 MiB |
| GraphSAGE | 0.4 s | 0.2 s | 889 MiB | 90 MiB |
| Dir-SAGE | 0.3 s | 0.2 s | 826 MiB | 84 MiB |
| Dir-SAGE-G / uniform | 0.4–0.5 s | 0.1–0.2 s | 862–1,025 MiB | 200 MiB |
| RA-DirSAGE / RI / SP | 0.6 s | 0.2 s | ≈ 1,027 MiB | 200 MiB |

Peak memory stayed well inside the preflight margins (RAM available 4.2 GB, VRAM 3.2 GB free). Disk: test graph store
and 670 run directories (git-ignored). Model-only latency on the validation fold is reported in COMPUTATIONAL_PROFILING_8.md (S-COST).
