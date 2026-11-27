# Computational Feasibility (Phase 6B)

Source: `artifacts/metrics/phase6b/runtime_projection.json`, produced by `elliptic_gnn.experiments.pilot_analysis`.

**This is an extrapolation from one F3/TX pilot per model** (hidden 64, seed 42, GTX 1650 4 GB, i5-10300H). It is not
an exact estimate for F1/F2, LOCAL/FULL, other hidden sizes or other learning rates. All factors are stated in §3.

## 1. Observed pilot costs (F3/TX)

| Model | Device | Training wall (s) | Epochs / rounds | s per epoch / round | Job wall (s) |
|---|---|---|---|---|---|
| RF | CPU (8 threads) | 3.5 (22.1 CPU-s) | 500 trees | – | 23.0 |
| XGBoost | CPU | 0.50 | 82 rounds (best 31) | 0.0061 | 12.4 |
| MLP | CUDA | 2.2 | 46 | 0.047 | 13.4 |
| GraphSAGE | CUDA | 10.6 | 34 | 0.311 | 22.6 |
| Dir-SAGE | CUDA | 9.0 | 112 | 0.080 | 20.7 |
| Dir-SAGE-G | CUDA | 14.6 | 124 | 0.118 | 26.1 |
| RA-DirSAGE | CUDA | 8.3 | 68 | 0.122 | 25.9 |
| RI-DirSAGE-G | CUDA | 4.3 | 35 | 0.123 | 21.9 |
| SP-DirSAGE | CUDA | 14.1 | 119 | 0.119 | 31.6 |

**How the job wall time breaks down.**
- About 10–12 s of each job is process start, imports and artifact verification.
- Proxy models add about 5.2–5.7 s for the float64 proxy path, which reads the raw development features (D-74).
- Training itself is short.
- GraphSAGE is the slowest per epoch because its undirected view is rebuilt for every batch.

## 2. Projection for the remaining matrix

255 training jobs remain; the 10 pilot jobs are excluded and the 7 reuse jobs train nothing.

| Group | Jobs | Lower (min) | Central (min) | Conservative (min) |
|---|---|---|---|---|
| HPO-B (RF, XGB, MLP; F1–F3) | 60 | 14.9 | 16.0 | 30.2 |
| HPO-G (SAGE, Dir-SAGE, Dir-SAGE-G, RA; F1–F3) | 72 | 17.0 | 26.4 | 139.8 |
| E1-TX (main TX experiments) | 28 | 6.9 | 9.5 | 42.2 |
| E2-TOPO (graphs deferred, D-61) | 10 | 2.3 | 3.6 | 27.0 |
| E4-REL / E4-SP (controlled ablations) | 10 | 3.1 | 4.4 | 18.2 |
| E-UNI (uniform fusion control) | 5 | 1.0 | 2.2 | 8.4 |
| E7-FS (LOCAL/FULL secondary experiments) | 70 | 18.9 | 27.3 | 141.0 |
| **Training subtotal** | **255** | **64** | **89** | **407** |
| E5-ROB robustness inference | 540 | 4.1 | 149.1 | 223.6 |
| S-COST timing inference | 9 | 0.1 | 2.3 | 5.5 |
| Locked test inference (Phase 9) | 670 | 3.4 | 188.4 | 316.5 |
| Statistical analysis (Method D plus exploratory randomization) | – | 60 | 120 | 240 |
| **Total** | | **≈ 2.2 h** | **≈ 9.2 h** | **≈ 19.9 h** |

The total is well inside any practical budget; the 7,200 s per-run limit is never close. The central inference figures
assume one process per evaluation, as in the pilot (≈ 16.6 s each, dominated by fold construction and the float64
proxy path). Caching the fold across evaluations, which is a FAZ 6C implementation choice, would bring them close to
the lower bound.

## 3. Scaling assumptions

**Neural models.**
- Cost per job = s/epoch from the pilot × (fold nodes / F3 nodes: F1 0.735, F2 0.855) × the target network's
  parameter count relative to the TX hidden-64 network (a dense-compute proxy for feature set and hidden size) × epochs.
- Lower scenario: hidden 32 and the shortest observed pilot epoch count (34).
- Central scenario: hidden 64 and the model's own observed epochs.
- Conservative scenario: hidden 128 and the 200-epoch cap.
- Learning-rate effects on convergence are covered only by this epoch range.

**RF.** Pilot time × labelled-sample ratio × √d split cost. HPO `max_features = 0.3` adds a factor of 1.37; the
conservative scenario uses 0.3·d features × 1.5.

**XGBoost.** Pilot s/round × labelled-sample ratio × d/21 (histogram cost is linear in the number of features).
- Rounds: as observed in the central scenario, the 2,000-round cap in the conservative one.
- Depth-8 allowance: ×1.33.

**Fixed overhead per job.** Orchestrator wall time minus training time, as measured.

**Inference.**
- E5-ROB: as measured in the two perturbation jobs.
- Locked test: the same overhead plus a forward pass scaled by 67,504 test nodes / 19,736 F3 validation nodes. The
  test-node count comes from the size of the test ID list; no test data was read.

**Statistical analysis.** Phase 6A benchmark: exhaustive randomization for PF1–PF8 takes about 1.5 h; bootstrap
intervals take minutes.

## 4. Memory and disk

| Resource | Observed | Extrapolation |
|---|---|---|
| Peak process RSS | 0.65–0.72 GB (RF/XGB), 1.26–1.33 GB (neural without proxies), 1.51–1.55 GB (proxy models: raw features for the float64 path) | FULL adds about 0.1 GB of feature arrays; RAM is 16 GB |
| Peak GPU allocated / reserved (training) | 70/88 MB (MLP), 86/103 MB (SAGE), 97/111 MB (Dir-SAGE), about 200/239–260 MB (gated models) | Hidden 128 and FULL inputs: well below 1 GB; the device has 4 GB |
| Checkpoint size | RF 55.5 MB; XGB 0.26 MB; neural 0.04–0.12 MB | About 1.8 GB for all remaining checkpoints, dominated by the RF forests |
| Validation predictions | 0.50 MB per run | 0.13 GB (255 runs) + 0.27 GB (E5-ROB) + about 1.1 GB (locked test) |
| **Total disk** | | **≈ 3.3 GB central, ≈ 6.7 GB conservative** |

## 5. Conclusion

The full matrix of 265 training runs plus the inference work is computationally feasible on the project machine:
- central about 9 h, conservative about 20 h of sequential compute;
- no memory risk was observed;
- the projection does **not** justify any budget change, and none is proposed.

Two uncertainties remain:
- the effect of the lr = 3e-4 candidates on epoch counts (the conservative scenario covers them with the 200-epoch cap);
- the cost of building E2-TOPO graphs (deferred, D-61).

## 6. FAZ 6C update (300 epochs, patience 25, determinism policy, synthetic h128)

Source: `artifacts/metrics/phase6c/runtime_projection.json`.

**Inputs.**

| Input | Type |
|---|---|
| FAZ 6B pilot measurements (F3/TX, hidden 64): seconds per epoch or round, epochs, process start-up, proxy preparation and artifact overhead | Observed |
| FAZ 6C synthetic hidden-128 / hidden-64 runtime ratios in default mode: MLP 1.20, SAGE 1.01, Dir-SAGE 1.51, Dir-SAGE-G 1.56, RA 1.55, RI 1.55, SP 1.53, uniform 1.59 | Observed (synthetic) |
| Feature-set and fold scaling, epoch counts of other configurations | Extrapolation |

**Scenarios.**
- **Optimistic:** hidden 32 and the shortest pilot epochs; inference with fold and graph caching.
- **Central:** hidden 64 and each model's pilot epochs; one process per job, as in the pilot.
- **Conservative:** the measured hidden-128 ratio and the full 300-epoch cap; XGBoost at 2,000 rounds.

| Scope | Optimistic | Central | Conservative |
|---|---|---|---|
| Remaining 255 training jobs (existing CUDA policy) | 1.1 h | 1.5 h | 4.3 h |
| Inference (E5-ROB 540, S-COST 9, locked test 670) | 0.1 h | 5.7 h | 9.1 h |
| Statistical analysis | 1.0 h | 2.0 h | 4.0 h |
| **Total (selected policy)** | **2.2 h** | **9.2 h** | **17.4 h** |
| Total if deterministic mode were chosen (neural training × 4.82) | 2.5 h | 11.0 h | 27.9 h |

**Why the conservative total fell from 19.9 h.** The FAZ 6B conservative figure assumed that runtime scales with the
parameter count at hidden 128 (about 3×). The measured synthetic runtime ratio is 1.0–1.6×, which more than offsets the
higher epoch cap (300 instead of 200).

**Resources.**
- Disk: about 3.3 GB central and 6.7 GB conservative, unchanged.
- RAM: at most 1.55 GB observed, of 16 GB.
- VRAM: at most 0.26 GB in the pilot and 0.32 GB in the synthetic hidden-128 runs under the default policy (0.86 GB in
  deterministic mode), of 4 GB.

**Uncertainty.** FULL inputs and hidden 128 on real graphs remain extrapolations; no real-data training was run for
this projection. The seven reuse jobs train nothing. The budget stays at 265 runs; no change is proposed.
