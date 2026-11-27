# Resource Profiling

Status: **APPLIED IN PHASE 1**. Code: `src/elliptic_gnn/infrastructure/resources.py`, `environment.py`.
No benchmark timings or training-time estimates are produced in Phase 1. Those come from the Phase 6 pilot.

## 1. Measurements (`ResourceMonitor` context manager)

| Field | Source | Semantics |
|---|---|---|
| `wall_time_s` | `time.perf_counter` | elapsed real time of the block |
| `cpu_process_time_s` | `time.process_time` | user + system CPU time of the whole process (all threads) |
| `rss_start_bytes`, `rss_end_bytes` | `psutil.Process().memory_info().rss` | resident set size at the start and end |
| `peak_sampled_rss_bytes`, `rss_samples` | background thread, every `sample_interval_s` (default 0.05 s) | maximum of the samples: a **lower bound** of the true continuous peak, because spikes between samples are missed |
| `os_peak_rss_bytes` | Windows `peak_wset` | the OS lifetime peak of the *whole process*, not of the block; `None` where unavailable |
| `gpu_allocated_start/end_bytes`, `gpu_reserved_end_bytes` | `torch.cuda.memory_allocated` / `memory_reserved` | caching-allocator figures |
| `gpu_peak_allocated_bytes`, `gpu_peak_reserved_bytes` | `max_memory_allocated` / `max_memory_reserved` after `reset_peak_memory_stats` | peak within the block |

## 2. GPU synchronisation policy

When a CUDA device is monitored, `torch.cuda.synchronize(device)` runs **at the start**, before the peak counters
are reset, and **at the end**, before the timers stop and the memory is read. Queued kernels are therefore counted in
both time and memory.

The CUDA context, cuDNN workspaces outside the caching allocator, and other processes are not included. The future
inference benchmark (S-COST) adds warm-up runs and repetitions (RESEARCH_PROTOCOL §9).

## 3. CPU and GPU are separate; unavailable means `None`

- CPU fields are always measured.
- GPU fields are `None`, never `0`, when the block is monitored on the CPU.
- Requesting a CUDA device without CUDA raises an error: there is no silent fallback.
- `gpu_synchronized` records whether synchronisation was applied.

## 4. Hardware metadata

`hardware_metadata()` records:
- the platform and CPU model;
- the logical and physical core counts and the total RAM;
- CUDA availability, the CUDA runtime and the cuDNN version;
- the GPU name, count, total memory and compute capability;
- the torch architecture list;
- the NVIDIA driver (from `nvidia-smi`; `None` if unavailable).

`environment_fingerprint()` adds the package versions and a SHA-256 over everything. The fingerprint is stored with
every ledger attempt.

## 5. Tests (synthetic tensors only)

- A CPU block with a NumPy matrix product: positive times, peak ≥ start and end, GPU fields `None`.
- A GPU block with a 16 MiB allocation: synchronised; peak allocated ≥ 16 MiB; peak reserved ≥ peak allocated.
- Error paths: an invalid interval, an unsupported device, CUDA unavailable, and reading the report before the block ends.

## 6. Phase 4: training and inference profiling (synthetic)

The synthetic runner (`training/runner.py`) records the following.

- **Fit:** wall time, CPU process time and peak sampled RSS from `ResourceMonitor`. For CUDA neural runs it also
  records the peak allocated and reserved GPU memory. For XGBoost, GPU memory is not sampled; the field is `None`.
- **Inference (`benchmark_inference`):**
  - 2 warm-up passes, which are discarded;
  - 5 timed repetitions, reported as the median;
  - `torch.cuda.synchronize()` before and after each timed region on CUDA;
  - **end-to-end latency** (`model.predict`, including batching, host–device transfer and probability conversion)
    and, for neural models, **model-only latency** (forward passes on pre-built device tensors);
  - throughput in nodes per second.
- **Checkpoints:** size and load time.
- **Complexity:** see BASELINE_MODELS §7.

These numbers describe a tiny synthetic fold and are **not** performance or efficiency results. Real-data profiling
starts with authorised training (Phase 6 onwards).

## 7. Phase 6A: hardware readiness and Phase 6B measurement plan

Hardware: Intel Core i5-10300H (4 cores / 8 threads), ≈ 16 GB RAM, NVIDIA GTX 1650 (4 GB). RF and XGBoost run on CPU (XGBoost
CPU-only, D-60/D-72); neural models on CUDA. No global environment, driver or dependency change.

Development artifact footprint (no model; `research adapter-validate`): F3/TX arrays 17.4 MB (F1/TX 12.8 MB, F2/TX
14.9 MB, F3/LOCAL 56.6 MB, F3/FULL 95.9 MB); F3/TX tensors on the GPU 16.2 MB allocated. These are data sizes only;
activations, gradients and optimizer state are measured in the pilot. No training-time estimate is derived from
synthetic runs.

Fields recorded for every Phase 6B run: data loading time, graph preparation time, proxy preparation time, training wall
time, time per epoch, best (early-stopping) epoch and epochs run, CPU time, peak process RSS, peak GPU allocated and
reserved memory, model-only inference latency, end-to-end inference latency, checkpoint size. OOM handling:
RESEARCH_EXECUTION_POLICY §6 (FAILED with GPU diagnostics, no retry, no batch change, no CPU fallback).

## 8. Phase 6B: measured pilot resources (F3/TX, seed 42)

Source: `artifacts/metrics/phase6b/pilot_records.json`. Each job ran in its own process, so the OS peak RSS is per job.

**CUDA measurement scope.**
- Torch caching-allocator peaks (`max_memory_allocated` / `max_memory_reserved`) are reset at the start of each
  measured window and the device is synchronised at both ends.
- Allocated and reserved memory are reported separately.
- Memory held by the CUDA context and by other processes is excluded.

**Latency definitions.** Measured on the 19,736 validation nodes, 2 warm-up runs discarded, median of 5 repetitions.
- End-to-end latency: `predict()` including host-device copies and the sigmoid.
- Model-only latency: forward passes of pre-built device batches.

| Run | Model | Data / graph / proxy prep (s) | Training wall (s) | CPU (s) | s per epoch (round) | Peak RSS (MB) | GPU alloc / reserved (MB) | Latency end-to-end / model-only (ms) | Checkpoint (bytes) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | RF | 0.19 / 0.09 / – | 3.46 | 22.08 | – | 720 | – | 682.9 / – | 55,458,997 |
| 2 | XGBoost | 0.19 / 0.09 / – | 0.50 | 3.33 | (0.0061) | 653 | – | 11.3 / – | 259,611 |
| 3 | MLP | 0.20 / 0.10 / – | 2.18 | 2.14 | 0.047 | 1,282 | 70 / 88 | 6.5 / 0.94 | 41,984 |
| 4 | GraphSAGE | 0.21 / 0.11 / – | 10.59 | 10.47 | 0.311 | 1,269 | 86 / 103 | 39.7 / 7.06 | 75,384 |
| 5 | Dir-SAGE | 0.20 / 0.10 / – | 8.96 | 8.69 | 0.080 | 1,262 | 97 / 111 | 8.6 / 2.94 | 108,786 |
| 6 | Dir-SAGE-G | 0.18 / 0.09 / – | 14.59 | 14.30 | 0.118 | 1,327 | 199 / 239 | 13.7 / 5.49 | 114,662 |
| 7 | RA-DirSAGE | 0.19 / 0.11 / 5.38 | 8.30 | 8.30 | 0.122 | 1,546 | 200 / 239 | 13.3 / 5.68 | 114,726 |
| 8 | RI-DirSAGE-G | 0.22 / 0.12 / 5.48 | 4.30 | 4.23 | 0.123 | 1,517 | 202 / 260 | 13.4 / 5.57 | 115,686 |
| 9 | SP-DirSAGE | 0.18 / 0.15 / 5.69 | 14.11 | 13.84 | 0.119 | 1,515 | 200 / 239 | 16.2 / 5.59 | 114,726 |
| 10 | RA-DirSAGE (repeat) | 0.18 / 0.09 / 5.20 | 8.09 | 8.06 | 0.119 | 1,514 | 200 / 239 | 13.5 / 5.80 | 114,726 |

Every validation prediction artifact is about 497 KB.

**Proxy preparation cost.** Proxy preparation (5.2–5.7 s) is the float64 path of D-74: reading the raw development
features once and recomputing the proxies for the consistency check. It is a separate, per-job overhead and is not
part of training. Efficiency is not inferred from parameter counts: RA-DirSAGE and Dir-SAGE-G have almost equal
parameter counts but differ in epochs run.

**Perturbation evaluations.**

| Evaluation | Inference wall | GPU peak allocated | Fold construction (float64 proxies on the perturbed graph) |
|---|---|---|---|
| P2 | 0.152 s | 47.5 MB | 5.34 s |
| P1 | 0.149 s | 47.2 MB | 5.46 s |

**Projection.** The extrapolation to the full matrix is in COMPUTATIONAL_FEASIBILITY.
