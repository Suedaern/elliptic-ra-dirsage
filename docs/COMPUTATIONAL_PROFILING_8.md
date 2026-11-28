# Computational Profiling (FAZ 8)

Hardware and environment unchanged (GTX 1650 4 GB, CUDA; Python 3.12, torch 2.6, PyG 2.7; environment fingerprint
`6c7472f8…`). Development measurements on F3 validation (19,736 nodes in steps 29–34); not a benchmark claim. Source:
run records, `progress.jsonl` of each campaign, `s_cost` and `inference_wall_s` in
`artifacts/metrics/phase8/phase8_tables.json`; figure `computational_cost.png`.

## 1. Campaign wall clock

| Campaign | Operations | Process wall total | Median per operation | Window (UTC) |
|---|---|---|---|---|
| FAZ8-GRAPH (E2-TOPO graphs) | 1 | 60 s (body 32.5 s) | – | 2026-11-28 17:35–17:36 |
| FAZ8-CTRL (controlled training) | 25 | 1,420 s | 47.8 s (max 100.9) | 17:39–18:03 |
| FAZ8-ROB (E5-ROB + S-COST) | 549 | 17,569 s (4.9 h) | 33.5 s (max 42.0) | 18:09–23:02 |

Inference job bodies took 1,865 s in total (median 1.18 s); the remainder of each ~30 s inference process is
per-process provenance, preflight, authorisation-context and checkpoint/threshold verification (every operation
re-verifies its checkpoint source and the live bindings before any model code runs). The E2-TOPO generator used its
full budget of 15,684,300 swap attempts (100 × 156,843 edges).

## 2. Controlled training (25 jobs)

| Group | Mean training wall | Total | Seconds per epoch | Peak CUDA reserved | Peak RSS |
|---|---|---|---|---|---|
| E2-TOPO GraphSAGE | 63.6 s | 318 s | 0.344 | 220 MiB | 1,209 MiB |
| E2-TOPO Dir-SAGE | 6.7 s | 33 s | 0.131 | 210 MiB | 1,220 MiB |
| E4-REL RI-DirSAGE-G | 18.9 s | 95 s | 0.186 | 444 MiB | 1,448 MiB |
| E4-SP SP-DirSAGE | 11.8 s | 59 s | 0.194 | 444 MiB | 1,456 MiB |
| E-UNI uniform Dir-SAGE | 23.4 s | 117 s | 0.146 | 286 MiB | 1,230 MiB |

Parameter counts: RI-DirSAGE-G 104,327 (25-dimensional input: features + 4 proxies), SP-DirSAGE 103,839 (= RA-DirSAGE),
uniform Dir-SAGE 101,505 (no gate parameters).

## 3. S-COST (9 jobs, seed-42 TX checkpoints, clean F3 validation)

| Model | Device | End-to-end latency | Model-only latency | Throughput (nodes/s) | Proxy preparation | Fold construction | Peak CUDA reserved | Peak RSS | Checkpoint |
|---|---|---|---|---|---|---|---|---|---|
| RF | CPU | 670.4 ms | – | 29,441 | – | 0.25 s | – | 678 MiB | 29.9 MB |
| XGBoost | CPU | 8.9 ms | – | 2,210,970 | – | 0.24 s | – | 631 MiB | 0.32 MB |
| MLP | CUDA | 6.4 ms | 1.0 ms | 3,095,212 | – | 0.24 s | 22 MiB | 776 MiB | 0.04 MB |
| GraphSAGE | CUDA | 38.9 ms | 5.8 ms | 507,240 | – | 0.23 s | 60 MiB | 902 MiB | 0.28 MB |
| Dir-SAGE | CUDA | 12.4 ms | 7.4 ms | 1,597,410 | – | 0.23 s | 84 MiB | 839 MiB | 0.41 MB |
| Dir-SAGE-G | CUDA | 17.4 ms | 11.7 ms | 1,134,481 | – | 0.23 s | 128 MiB | 1,036 MiB | 0.42 MB |
| RA-DirSAGE | CUDA | 17.9 ms | 12.1 ms | 1,103,118 | 4.96 s | 5.29 s | 128 MiB | 1,347 MiB | 0.42 MB |
| RI-DirSAGE-G | CUDA | 17.7 ms | 11.8 ms | 1,113,619 | 4.92 s | 5.22 s | 128 MiB | 1,348 MiB | 0.42 MB |
| SP-DirSAGE | CUDA | 21.3 ms | 10.7 ms | 928,395 | 4.95 s | 5.32 s | 128 MiB | 1,348 MiB | 0.42 MB |

Latencies are medians of 5 timed repetitions after 2 warm-up runs (`benchmark_inference`); model-only latency is
reported for neural models only. The proxy-based models need about 5 s of float64 proxy computation and validation for
the six validation snapshots before inference; at inference time itself they cost about the same as Dir-SAGE-G. The
GraphSAGE end-to-end latency includes undirected graph preparation. Robustness inference showed the same profile
(median job body 1.18 s).

## 4. Remaining runtime estimates

FAZ 9 (670 locked-test evaluations, same per-process verification): about 670 × 30 s ≈ 5.6 h plus test graph,
perturbation and E2 test-graph construction (≈ 0.5 h); FAZ 10 analysis ≈ 1–2 h. No further training is planned.
