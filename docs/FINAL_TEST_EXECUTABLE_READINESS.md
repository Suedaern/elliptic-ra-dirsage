# Final Test Executable Readiness (FAZ 9A, protocol v1.0.5)

Executable readiness means an end-to-end path from authorisation through the production runner to registered
artifacts that has been exercised (synthetically for the test period). No real test feature, label or graph tensor was
accessed; no real test graph or perturbation was generated; no real test inference ran; the real lock is LOCKED 0/1.

## 1. T1–T10 status

| # | Component | Status | Evidence |
|---|---|---|---|
| T1 | Test checkpoint dependencies | IMPLEMENTED | `finaltest/plan.py`; real dry run: 130/130 eligible slots (strict reload, threshold provenance), 670/670 specifications |
| T2 | Locked test data adapter | IMPLEMENTED (synthetic-validated) | `finaltest/data.load_test_view` (live grant, dataset manifest verified, audited); F3 training-only scalers |
| T3 | Test graph generation | IMPLEMENTED (synthetic-validated) | `build_test_graphs` with the frozen `build_snapshot(..., grant=...)`; write-once store, hash manifest |
| T4 | E2 test graph policy | IMPLEMENTED (synthetic-validated) | `build_e2_test_graphs` (frozen rule; one realisation; statuses) |
| T5 | Test perturbations | IMPLEMENTED (synthetic-validated) | `build_test_perturbations` (18 conditions, `classify_condition`) |
| T6 | Clean and perturbed test inference | IMPLEMENTED (synthetic-validated) | `finaltest/campaign.inference_body`; frozen thresholds; fit refused |
| T7 | Single-campaign authorisation and interruption | IMPLEMENTED (synthetic-validated) | lock lifecycle (FINAL_TEST_LOCK_LIFECYCLE.md); `final-test-campaign-authorization/v1`; interruption and continuation tested |
| T8 | Method D orchestration | IMPLEMENTED (v1.0.6) and EXECUTED (FAZ 10) | `analysis/method_d.py`, `analysis/runner.py`; METHOD_D_EXECUTION_REPORT.md |
| T9 | PF1–PF8 analysis | IMPLEMENTED (v1.0.6) and EXECUTED (FAZ 10) | `analysis/contrasts.py` (PF1 by the validation rule); METHOD_D_EXECUTION_REPORT.md |
| T10 | Final artifact manifests | IMPLEMENTED (synthetic-validated) | `write_final_manifests` (prediction and metric manifests, write-once) |

## 2. Final checkpoint readiness

130/130 slots eligible (`final_checkpoint_manifest.json`): TX 60 (35 FAZ 7B incl. 7 reuses, 25 FAZ 8 controls), LOCAL
35, FULL 35; graph condition clean 120, E2 rewired 10. Each slot binds model, feature set, seed, fold F3, training graph
condition, configuration source and hash, checkpoint and original prediction hashes, training run and attempt,
historical authorisation, original freeze record (in the verified chain) and the frozen thresholds (bound to the
checkpoint and to the canonical validation predictions), and was reloaded strictly (parameter and buffer integrity).

## 3. Executable dry run (real repository)

`research final-plan-validate`: PASSED. 130 clean (by feature set TX 60 / LOCAL 35 / FULL 35; by graph condition clean
120 / E2 10) + 540 robustness = 670 inference specifications, 3 graph operations; CPU 30, CUDA 640; 673 unique
destinations; 130/130 eligible checkpoints; 130/130 valid thresholds; test graphs, E2 test graphs and perturbations are
generation dependencies (not yet built). No test data accessed; no model executed.

## 4. Synthetic end-to-end validation

SYNTHETIC_FINAL_TEST_CAMPAIGN.md.

## 5. Runtime and storage estimates (from FAZ 8 measurements; no real test operation was run)

Sizes from recorded aggregates (dataset manifest minus development totals): test period 67,504 nodes and 77,512
edges in 15 snapshots, about 3.4 × the F3 validation fold (19,736 nodes, 6 snapshots). FAZ 8: ≈ 29–34 s per inference
process, of which ≈ 1.2 s job body; proxy preparation ≈ 5 s on validation; peak RSS ≈ 1.4 GB; CUDA reserved ≤ 134 MiB.

| Item | Optimistic | Central | Conservative |
|---|---|---|---|
| Test graph construction (3 feature sets, proxies) | 2 min | 5 min | 15 min |
| E2 test graphs (≈ 7.8 M swap attempts; FAZ 8: 15.7 M in 33 s) | 0.5 min | 1 min | 5 min |
| Test perturbations (18 × 15 snapshots) | 1 min | 2 min | 10 min |
| 375 non-proxy inferences (overhead + body) | 33 s each, 3.4 h | 40 s, 4.2 h | 50 s, 5.2 h |
| 295 proxy-model inferences (proxy recomputation ≈ 3.4 × 5 s) | 45 s each, 3.7 h | 60 s, 4.9 h | 90 s, 7.4 h |
| Aggregation, audits, verification | 0.3 h | 0.5 h | 1 h |
| **Total** | **≈ 7.5 h** | **≈ 9.7 h** | **≈ 13.9 h** |

Peak RAM ≈ 2–4 GB (raw CSV parsing during test graph construction, then ≈ 3 × the FAZ 8 inference RSS); CUDA reserved
≈ 0.5 GB (fits the 4 GB GTX 1650); disk ≈ 0.3 GB test graphs (float32 and float64 features of three feature sets,
perturbations, E2 graphs) + ≈ 1.2 GB predictions and records (670 × ≈ 1.7 MB) ≈ 1.5–2 GB. Recommended authorisation
validity: **48 h** (conservative runtime plus margin for an interruption and continuation within the same window).

## 6. FAZ 10 readiness inventory and plan

Historical pre-FAZ 10 inventory. Status after FAZ 10: all components implemented in amendment v1.0.6 and executed
once under `FAZ10-ANALYSIS` (AMENDMENT_IMPLEMENTATION_v1.0.6.md, METHOD_D_EXECUTION_REPORT.md, PHASE_10_REPORT.md).

| Component | Status | Existing | Missing | Plan |
|---|---|---|---|---|
| Method D orchestration | PARTIAL | `statistics/bootstrap` (paired time-step bootstrap, `draw_steps`, p-values), calibration campaign (Phase 6A) | entry point over the final metric / prediction manifests | `analysis/method_d.py`: load test predictions per slot, paired time-step bootstrap per frozen contrast, block-length sensitivity |
| PF1–PF8 contrasts | PARTIAL | `statistics/effects` (`paired_effect`, `seed_summary`) | contrast table builder from the frozen PF definitions (SAP §5) | `analysis/contrasts.py` mapping PF1–PF8 to slot pairs |
| Paired seed-level effects | IMPLEMENTED (functions) | `paired_effect` | orchestration | with contrasts |
| Temporal bootstrap, block-length sensitivity | PARTIAL | `bootstrap`, `randomization.block_units` | orchestration | with Method D |
| Exploratory randomization, Holm | PARTIAL | `randomization`, `effects.holm_family` | family bookkeeping per SAP | `analysis/exploratory.py` |
| Undefined metrics | IMPLEMENTED | `evaluate` excluded snapshots, `NOT_ESTIMABLE` | – | carried through |
| RDA analysis | PARTIAL | `robustness`, `rda_bootstrap.paired_rda_bootstrap` | test-period orchestration | `analysis/robustness.py` |
| Final aggregate tables, publication figures | MISSING | phase figure scripts (scratch) | reproducible entry point | `analysis/report.py` + `visualization` |

All of it reads only the immutable FAZ 9 manifests; the frozen statistical methodology is unchanged. Estimated effort:
2–3 days of implementation and synthetic validation (an implementation amendment, v1.0.6), runtime 1–2 h.
