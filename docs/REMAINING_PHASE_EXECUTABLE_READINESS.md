# Remaining-Phase Executable Readiness (FAZ 8–11)

Status: inspection only (FAZ 7B-R1 §15, 2026-11-28, source state of protocol v1.0.3); FAZ 8 section and FAZ 9/10 plan updated in FAZ 8 (protocol v1.0.4). Nothing below was
implemented or executed; no locked-test feature, label or graph tensor was accessed. **Executable readiness** means
an end-to-end path from an authorisation through the production runner to registered artifacts exists and has been
exercised; a guard, a CLI stub or an isolated, unit-tested function is not readiness (lesson of E-09 and E-12).

Legend: **IMPLEMENTED** (executable end to end), **PARTIAL** (building blocks exist and are tested; the
campaign path is missing), **MISSING**. Effort: S ≈ ≤ 1 day, M ≈ 1–3 days, L ≈ > 3 days of implementation and
testing (estimates).

## FAZ 8: controlled ablations and development robustness — IMPLEMENTED AND EXECUTED (v1.0.4)

Update 2026-11-28 (FAZ 8): every FAZ 8 blocker above was resolved by amendment v1.0.4 (AMENDMENT_IMPLEMENTATION_v1.0.4,
items R1–R11) and exercised end to end (synthetic CLI campaign, full real-plan dry run, then real execution): E2-TOPO
graphs 1/1, controlled training 25/25, robustness and cost inference (PHASE_8_REPORT.md). The pre-FAZ 8 inventory
table is superseded; it remains in the git history of this file (commit `ae0bfbf`).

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


## FAZ 9 / FAZ 10: concrete implementation plan (update after FAZ 8)

Nothing below is implemented or executed; no locked-test feature, label or graph tensor was accessed and no test graph
was generated. Each step needs its own amendment (v1.0.5 suggested: test infrastructure only, no methodology change),
synthetic end-to-end acceptance and user approval before the single FAZ 9 campaign is authorised.

| # | Component | Exact requirement | Planned implementation | Acceptance gate | Effort |
|---|---|---|---|---|---|
| T1 | Test checkpoint dependencies | 670 evaluations: 130 clean (one per final slot: 105 main + 25 controls) and 540 perturbed (sage, dirsage, dirsage_g, ra_dirsage, ri_dirsage_g, sp_dirsage × 5 seeds × P1/P2 × 0.10/0.25/0.50 × seeds 101/202/303, TX) | test-inference spec builder resolving every slot from the bound main and FAZ 8 checkpoint/threshold manifests (reuse `phase8_campaign.resolve_checkpoint`) | dry run resolves 670/670 with verified hashes | S |
| T2 | Locked test data adapter | steps 35–49, only inside an HMAC-signed `phase9_final_test` grant (`TestAccessGuard`); training-fitted F3 feature and proxy scalers applied, never refitted | `data/test_access_loader.py` behind `assert_test_access`; audit-logged reads; refuses any second campaign | refusal tests without grant; synthetic grant on synthetic data | M |
| T3 | Test graph generation | test snapshots 35–49 built with the frozen graph construction; written write-once outside the development store index; hashes recorded | `graphs` test-snapshot builder invoked only by T2 (no change to development artifacts) | synthetic build; real build only inside the authorised campaign | M |
| T4 | E2 test graph policy | E2-TOPO models evaluated on test graphs rewired with the frozen generator, seed 404, target 1.0, 100 × E (frozen `test_period_graphs: constructed_only_in_phase9_under_test_authorisation`) | extend `e2_topo.build_e2_graphs` to steps 35–49 only under the test grant | invariant checks; development graphs untouched | S |
| T5 | Test perturbations | P1/P2 at the frozen levels and seeds on test snapshots, generated once after authorisation, shared by all models; ACHIEVED / PARTIAL / FAILED_REWIRING status | reuse `graphs.perturb` with `perturbation_rng`; test perturbation manifest | statuses and hashes recorded; nominal RDA withheld for FAILED_REWIRING | M |
| T6 | Clean and perturbed test inference | frozen thresholds; proxies on the active graph with training scalers; predictions write-once; no retuning | test kind in the campaign registry; inference body generalised from `phase8_campaign.inference_job_body` with a test grant | synthetic test campaign end to end through the CLI | M |
| T7 | Single-campaign authorisation and interruption | one campaign (`campaigns_allowed` 1); interruption leaves the lock consumed; resume only of never-attempted operations under the same grant, no retry of attempted ones | operations authorisation with `scope: final_test`, bound to the test grant; resume semantics as `execute_phase8` (never-attempted only) | negative tests: second campaign, retry, expired grant | M |
| T8 | Method D orchestration | estimation-focused analysis (paired time-step bootstrap, block-length sensitivity) over test prediction artifacts | `statistics.bootstrap` / `rda_bootstrap` orchestration entry point reading only the test prediction manifest | synthetic predictions reproduce known effects | M |
| T9 | PF1–PF8 analysis | frozen contrasts, seed-paired effects, Holm bookkeeping for exploratory tests | contrast table builder over T8 outputs (`statistics.effects`) | table schema test; no significance language outside the plan | S–M |
| T10 | Final artifact manifests | immutable test prediction, metric and analysis manifests; release manifest binding freeze chain, ledger export and environment | `phase9` manifest writer (pattern of `write_phase8_manifests`) | self-hash and write-once tests | S |

Order: T1 → T2/T3 → T4/T5 → T6/T7 → synthetic campaign → dry run → amendment freeze → user approval → single
FAZ 9 campaign → T8–T10 (FAZ 10). Runtime estimate: test inference about 670 × 30 s ≈ 5.6 h on the GTX 1650
(FAZ 8 measured ≈ 29 s per evaluation including per-process verification); analysis ≈ 1–2 h.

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
