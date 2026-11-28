# Computational Profiling (FAZ 7B)

Source: `artifacts/metrics/phase7b/main_profiling.json` (aggregated from the run records; frozen profiling
methodology: resource monitor sampling during `fit`, CUDA synchronised timing, 2 warm-up and 5 timed repetitions for the
inference benchmark on the 19,736 validation nodes). Figures: `training_duration.png`, `inference_latency.png`,
`memory.png`. **Only the 98 newly trained jobs** are summarised; the 7 reused seed-42 TX slots cost no training here
(their historical HPO training times are in HPO_RESULTS.md and are not counted as zero-cost training).

## 1. Totals

- Campaign: 98 jobs, 4,047 s of orchestrated job time (67 min, 11:20–12:27 UTC on 2026-11-28), sequential, one
  process per job; 7 reuse registrations before the first job.
- Devices: RF and XGBoost CPU; neural models CUDA (GTX 1650, 4 GB); no fallback.

## 2. Per model and feature set (median training time; maximum memory)

| Model | TX train (s) | LOCAL train (s) | FULL train (s) | Peak RSS (GB, max) | Peak GPU reserved (GB, max) | End-to-end latency (ms, median TX / LOCAL / FULL) |
|---|---|---|---|---|---|---|
| RF | 3.0 | 5.4 | 7.6 | 0.78 | – | 679 / 727 / 714 |
| XGBoost | 0.5 | 2.7 | 6.6 | 0.94 | – | 10 / 27 / 49 |
| MLP | 1.8 | 11.6 | 16.6 | 1.38 | 0.11 | 7 / 10 / 14 |
| GraphSAGE | 36.0 | 77.7 | 41.4 | 1.38 | 0.24 | 39 / 45 / 48 |
| Dir-SAGE | 26.2 | 26.2 | 21.6 | 1.36 | 0.23 | 12 / 17 / 19 |
| Dir-SAGE-G | 11.9 | 22.3 | 17.5 | 1.42 | 0.48 | 16 / 21 / 25 |
| RA-DirSAGE | 13.1 | 33.8 | 24.0 | 1.61 | 0.48 | 17 / 21 / 25 |

- RA-DirSAGE proxy preparation: median 5.0–5.2 s per job (float64 path, then float32).
- Neural early stopping: no run reached the 300-epoch cap; XGBoost used 51–462 boosting rounds (cap 2,000).
- Model-only latency is recorded for neural models (MLP 1 ms; GNNs 6–11 ms on TX); tree models report end-to-end only.

## 3. Limitations

- GPU figures are PyTorch allocator peaks (allocated / reserved), not total device memory; the CUDA context is not
  included.
- Times include the shared machine's background load; neural training time depends on the epoch at which early
  stopping fired, so medians mix different numbers of epochs.
