# Remaining-Phase Executable Readiness (FAZ 8–11)

Status: inspection only (FAZ 7B-R1 §15, 2026-11-28, source state of protocol v1.0.3). Nothing below was
implemented or executed; no locked-test feature, label or graph tensor was accessed. **Executable readiness** means
an end-to-end path from an authorisation through the production runner to registered artifacts exists and has been
exercised; a guard, a CLI stub or an isolated, unit-tested function is not readiness (lesson of E-09 and E-12).

Legend: **IMPLEMENTED** (executable end to end), **PARTIAL** (building blocks exist and are tested; the
campaign path is missing), **MISSING**. Effort: S ≈ ≤ 1 day, M ≈ 1–3 days, L ≈ > 3 days of implementation and
testing (estimates).

## FAZ 8: controlled ablations and development robustness (25 training jobs, 549 development inference jobs)

| Component | Status | Existing module / entry point | Missing for execution | Future amendment | Effort |
|---|---|---|---|---|---|
| E2-TOPO graph generation (degree-preserving rewiring of training and validation graphs) | PARTIAL | `graphs/perturb.py` (`rewire_edges`, `topology_ablation_rng`); `graphs/pipeline.py` builds only the F3 *validation* P1/P2 perturbations | rewired training-graph artifacts (`p2_max_rewired`, D-61 deferred), their manifest and hashes, proxy recomputation on rewired graphs; plan dependency `artifact:p2_max_rewired_graphs` has no producer | yes | M–L |
| E2-TOPO training (SAGE, Dir-SAGE × 5 seeds = 10 jobs) | MISSING | job body trains on any fold, but the adapter (`models/adapter.py`) applies perturbations only to the validation split | adapter/source support for a rewired training graph; campaign kind; artifact registration | yes | M |
| RI-DirSAGE-G (E4-REL), SP-DirSAGE (E4-SP), uniform fusion (E-UNI) training (15 jobs) | PARTIAL | models exist (Phase 5, synthetic checks A1–A12); SP permutations built (`graphs/permutation.py`, SP manifest); job body raises for `gate_shuffled` (SP) jobs | `inherits:<model>` configuration resolution (v1.0.3 resolves only `selected:`); SP permutation path in the campaign job body; FAZ 8 campaign kind | yes | M |
| Selected-configuration inheritance | PARTIAL | `main_campaign.adapt_selected_config` (v1.0.3) | inheritance rule for derived models (from the frozen `hpo_selection.inheritance` policy) | yes | S |
| Proxy recomputation on perturbed graphs | PARTIAL | adapter recomputes proxies for validation perturbations (float64 path, D-74); pilot evaluations exercised it on real data (FAZ 6B eval-1/eval-2) | campaign integration for 540 evaluations | yes (with E5-ROB) | S |
| P1/P2 validation perturbation inference (E5-ROB, 540) | PARTIAL | adapter `AdapterRequest.perturbation`; pilot runner perturbed-evaluation body (`pilot_runner`, 2 real pilot evaluations) | inference campaign kind (checkpoint references `checkpoint:<model>:s<seed>` from the main checkpoint manifest), inference authorisation and ledger stage, aggregation | yes | M |
| Clean-threshold reuse | IMPLEMENTED (data) | v1.0.3 validation threshold manifest (per slot) | consumption by the inference campaign | with E5-ROB | S |
| RDA, mean perturbed AP, worst-case AP | PARTIAL | `statistics/robustness.py` (`rda_nominal`, `rda_realised`, `robustness_summary`), unit-tested | aggregation over registered perturbed predictions | with E5-ROB | S |
| Gate diagnostics on perturbed graphs | PARTIAL | `gate_diagnostics`, pilot evaluation extras | campaign integration | with E5-ROB | S |
| Computational cost analysis (S-COST, 9) | PARTIAL | `training/runner.benchmark_inference`; per-job profiling in run records | S-COST inference jobs and aggregation | yes | S |
| Artifact registration and campaign authorisation | PARTIAL | campaign-kind registry (v1.0.3), main-campaign schema; generic engine | FAZ 8 kinds (training with inheritance and rewired graphs; inference) and a schema for inference operations | yes | M |

## FAZ 9: final test (130 final checkpoints, 670 test inference jobs)

| Component | Status | Existing module / entry point | Missing for execution | Future amendment | Effort |
|---|---|---|---|---|---|
| Final test authorisation | IMPLEMENTED (guard) | `infrastructure/test_access.py` (HMAC-signed authorisation, `phase9_final_test`, audit log) | link to the campaign engine | yes | S |
| Single-campaign test lock | IMPLEMENTED | `TestAccessGuard` (campaigns_allowed 1, consumed registry); LOCKED 0/1 verified in every audit | – | no | – |
| Test artifact construction (steps 35–49) | MISSING | `data/access.load_development_data` refuses steps ≥ 35 by design; `GraphPipeline.refuse_test_graph` | an authorised, audited test-data loader and test snapshot construction | yes | M |
| Training-only scaler application to test | PARTIAL | fold scalers (F3, training steps only) stored with hashes | application inside the test loader | with the loader | S |
| Test proxy computation | PARTIAL | proxy path and F3 proxy scalers | test-graph integration | with the loader | S |
| Test perturbation generation | MISSING | perturbation generators (validation only) | test-graph perturbation after authorisation (seeds frozen) | yes | M |
| Clean and perturbed test inference | MISSING | prediction and checkpoint code exist; no test inference campaign | test inference campaign kind under the test-access grant | yes | M |
| Frozen threshold application | PARTIAL | validation threshold manifest (v1.0.3) | application in the test evaluation | with the campaign | S |
| Checkpoint and prediction alignment | PARTIAL | alignment checks used for validation | test populations | with the campaign | S |
| Final test artifact preservation | PARTIAL | write-once artifacts, hashes, ledger | test-stage ledger use and archive manifest | with the campaign | S |

## FAZ 10: analysis

| Component | Status | Existing module | Missing | Future amendment | Effort |
|---|---|---|---|---|---|
| Method D (estimation-focused) | PARTIAL | `statistics/bootstrap.py` (paired time-step bootstrap), calibration campaign (Phase 6A) | orchestration over final test prediction artifacts | yes | M |
| PF1–PF8 contrasts, paired seed effects | PARTIAL | `statistics/effects.py` (`paired_effect`, `seed_summary`, Holm) | contrast table builder | yes | S–M |
| Temporal bootstrap, block-length sensitivity | PARTIAL | `bootstrap.py`, `randomization.fast_block_bootstrap` (L parameter) | orchestration | with the above | S |
| Exploratory randomization, Holm bookkeeping | PARTIAL | `randomization.randomization_test`, `effects.holm_family` | orchestration | with the above | S |
| Undefined-metric handling | IMPLEMENTED (functions) | `effects.NOT_ESTIMABLE`, excluded snapshots in `evaluate` | – | no | – |
| RDA comparisons | PARTIAL | `rda_bootstrap.paired_rda_bootstrap`, `randomization_test_rda` | orchestration | with the above | S |
| Final aggregate tables and figures | MISSING | – (`visualization` package is empty; phase figures are produced by scratch scripts) | a reproducible analysis entry point | yes | M |

## FAZ 11: reproducibility and paper

| Component | Status | Existing | Missing | Future amendment | Effort |
|---|---|---|---|---|---|
| Reproducibility manifests | PARTIAL | freeze records, compatibility chain, ledger export, environment fingerprint, REPRODUCIBILITY.md | one consolidated release manifest | yes | S |
| Environment records | IMPLEMENTED | ENVIRONMENT_REPORT.md, environment fingerprint, pinned dependencies | – | no | – |
| Aggregate result exports | PARTIAL | phase metric JSONs (HPO, main manifests) | final export set | yes | S |
| Licence-compliant packaging (CC BY-NC-ND; no data redistribution) | PARTIAL | licence record, git-ignore rules for restricted artifacts | packaging script and check | yes | S |
| IEEE paper result dependencies | MISSING | – | mapping from paper tables to result artifacts | yes | S |

## Summary

- No remaining phase is executable end to end today. FAZ 8 needs at least: rewired training graphs (E2-TOPO),
  `inherits:` configuration resolution and the SP path for ablation training, and an inference campaign kind for
  E5-ROB/S-COST. FAZ 9 needs an authorised test-data loader and a test inference campaign. FAZ 10 needs an analysis
  orchestration entry point. FAZ 11 needs packaging.
- The v1.0.3 infrastructure (campaign kinds, main-campaign authorisation, compatibility chain, threshold and checkpoint
  manifests) is designed to host these kinds, but none of them is registered or tested.
- Recommendation: a single scoped amendment request for FAZ 8 (graphs, inheritance, inference kind) before FAZ 8
  is authorised, with a synthetic end-to-end campaign and a full real-plan dry run as acceptance gates, as done for
  v1.0.3.
