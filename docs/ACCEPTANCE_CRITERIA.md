# Acceptance Criteria (all phases)

Status: **DRAFT** (revised in Phase 0-R1, Phase 1 and Phase 1-R1). A phase is PASSED only when every criterion is met. Otherwise it is
PARTIAL, BLOCKED or FAILED, with the reasons stated.

## Phase 0 / 0-R1: Research design
- [ ] Environment audited from real command output; Phase 1 installation plan checked against official compatibility sources
- [ ] Dataset source and licence researched; licence evidence level recorded honestly
- [ ] Literature review (including the targeted review) with verification tags; counts derived from the tags
- [ ] Closest prior work for Dir-SAGE-G and RA-DirSAGE compared (RELATED_METHODS_COMPARISON)
- [ ] Novelty claims classified; safe and unsafe claims listed
- [ ] RQs, hypotheses, primary comparisons and metrics defined; RQ-to-experiment mapping complete
- [ ] Temporal protocol, model-selection procedure, test lock, leakage and claim scope defined
- [ ] Structural robustness protocol defined
- [ ] Experiment matrix with recomputed totals; mandatory and optional scope separated; no duplicate training configurations
- [ ] Statistical plan covers the dependency structure (steps, seeds, realisations)
- [ ] `scripts/validate_docs.py` passes
- [ ] No user files lost; no data downloaded; no experiments run; no dependencies installed; next phase not started

## Phase 1: Infrastructure (status after Phase 1: see PHASE_1_REPORT)
- [x] `.venv` (Python 3.12.3) inside the repository; global Python, user-site torch and Anaconda untouched
- [x] torch 2.6.0+cu124 and torch_geometric 2.7.0 installed and locked; `cuda.is_available()`; `get_arch_list()` contains `sm_75`; GPU and PyG smoke checks pass (16/16)
- [x] Editable install; `ruff check`, `ruff format --check` and `mypy --strict` clean; `pytest` passes; coverage ≥ 90% on implemented modules; `scripts/validate_docs.py` passes
- [x] Deterministic config hashing; ledger lifecycle with FAILED persistence and duplicate detection; artifact integrity and no-overwrite; path-traversal prevention; test-access guard fail-closed (8 synthetic scenarios); seeding; resource monitor; logging redaction; CLI exit codes (all tested)
- [x] Validator negative tests run on temporary copies (13 cases)

## Phase 1: Academic gates (Phase 2 readiness)
- [x] Seed-vs-ensemble protocol revised (D-28); capacity control planned (D-29); robustness metrics defined (D-30); budget recomputed (D-31)
- [x] L09 assessed from the full text (LEAKAGE_PAPER_ASSESSMENT)
- [x] **D-37 decided by the user** (Phase 1-R1: TX primary; R1–R4 approved)
- [x] Critical literature methods verified (L01, L09, L10, L17, L21, L32, L33, L37); SimP-GCN (L34) and DEDGAT (L42) still abstract-level
- [x] Licence evidence recorded (template, API metadata); [ ] official-page confirmation (required before Phase 2)

## Phase 1-R1: Leakage-conscious protocol revision
- [x] TX primary, LOCAL/FULL secondary, in the protocol, matrix, typed schema and documents
- [x] TX index mapping documented (published ↔ CSV ↔ zero-based) and schema-checked; marked provisional
- [x] M1 equivalence shown mathematically with assumptions A1–A5; synthetic test (positive and negative cases)
- [x] RQ1–RQ6 revised; PF family aligned with TX (PF1–PF8)
- [x] SP-DirSAGE permutation policy pre-registered; RI kept
- [x] RDA definition verified (synthetic test against `numpy.trapezoid`); realised-ratio policy defined
- [x] Budget 250–300 (260) with category totals recomputed; duplicate check passes
- [x] All earlier tests still pass; new tests for the changed configuration fields
- [x] Licence evidence: replaced in Phase 2 by verifiable official API metadata (D-44; `CONFIRMED_OFFICIAL_API`)

## Phase 2: Dataset (status after Phase 2: see PHASE_2_REPORT)
- [x] Licence record exists and verifies **before** download (`CONFIRMED_OFFICIAL_API`, evidence hash re-checked)
- [x] Files obtained from the official source; archive and file SHA-256 recorded in `dataset_manifest.json`; no raw data committed
- [x] Every integrity check run and reported (33/33); statistics computed independently and matching the literature; feature count resolved (167 = txId + 166); entity identifiers verified absent
- [x] TX/LOCAL/FULL mapping verified structurally; L09 signatures hold; semantics marked not independently verifiable
- [x] Partition manifest hashed; ID lists git-ignored; fold class counts reported (D-05: all validation folds ≥ 513 illicit)
- [x] Development-only EDA; no test-period EDA; test lock LOCKED; integrity-only access audited
- [x] Quality gates pass; no model, graph or training code

## Phase 3: Graphs, proxies, perturbations, leakage (status after Phase 3: see PHASE_3_REPORT)
- [x] In/out orientation verified on synthetic graphs (directed chain) and on real edges (txId1 -> txId2); no cross-snapshot edges
- [x] Scalers (feature and proxy) fitted on training snapshots only (S2, S5, S12)
- [x] Proxies match hand-computed references; recomputed on perturbed graphs; masks from the active graph
- [x] P1/P2 deterministic given the seed; P2 preserves every node's in/out-degree exactly; no self-loops or duplicates; realised ratios recorded; ACHIEVED/PARTIAL/FAILED reported; clean graph unchanged (S7)
- [x] Test-period access impossible without a grant (S8); no final-test graph artifacts
- [x] Leakage sentinels S1–S12 pass; quality gates pass; no model code or training

## Phase 4: Baselines and evaluation code (status after Phase 4: see PHASE_4_REPORT)
- [x] RF, XGBoost, MLP, GraphSAGE and Dir-SAGE run through the unified interface on synthetic data (CPU; neural models also on CUDA; XGBoost CUDA fails closed in this environment)
- [x] AP equals sklearn on known inputs; undefined-metric policy tested; the bootstrap and RDA give known values on synthetic data
- [x] Model-layer sentinels M1–M13 pass; real-data training and the final test are denied by the authorisation guard

## Phase 5: Directional models (status after Phase 5: see PHASE_5_REPORT)
- [x] Gate properties (α ≥ 0, Σ = 1, masked channels at exactly 0 with zero gradient, isolated node → (1, 0, 0), no NaN/Inf)
- [x] Constant-logit gate equals uniform fusion; no label reaches a gate input (test)
- [x] Parameter counts reported for all models; gate export per node and per layer works
- [x] Synthetic CPU/CUDA training, checkpoint round trip and gate diagnostics pass for the four models and the uniform mode; architecture sentinels A1–A12 pass

## Phase 6A: Pre-pilot readiness (status after Phase 6A: see PHASE_6A_REPORT)
- [x] Initial verification before any modification; existing artifacts preserved
- [x] Real development adapter implemented and validated without model execution; proxy consistency resolved (D-74)
- [x] Execution plan for 265 runs; machine-readable pilot plan; pilot-authorisation mechanism validated with synthetic fixtures
- [x] Statistical alternatives implemented and calibrated (bounded campaign); D-73 recommendation documented; readiness sentinels R1–R14 pass

## Phase 6B: Real-data pilots (status after Phase 6B: see PHASE_6B_REPORT)
- [x] Initial verification before execution; exact approved pilot plan (`55b81e77…`) under a sealed, narrowed authorisation
- [x] 10/10 planned training jobs and 2/2 perturbation evaluations accounted for; no unauthorised job; no retry
- [x] Valid checkpoints, predictions and resource profiles; ledger and authorisation audit passed; authorisation closed and revoked
- [x] Determinism (run 7 vs run 10), resource profiling and remaining-workload feasibility assessed; regression suite passed; test lock LOCKED

## Phase 6C: Protocol freeze (status after Phase 6C: see PHASE_6C_REPORT)
- [x] Technical defects resolved (coverage exclusions, test artifact isolation, provenance, XGBoost diagnostic); historical artifacts preserved
- [x] Final HPO candidate lists validated (132 fits); selection policy frozen; determinism policy resolved by the pre-specified rule
- [x] Method D frozen; robustness, E2-TOPO, threshold, checkpoint and seed policies frozen; matrix v1.0.0 validated (265 runs)
- [x] Updated computational projection; protocol freeze manifest verified; FAZ 7 authorisation infrastructure tested with synthetic fixtures only
- [x] No real-data execution; test lock LOCKED

## Phase 6: Pilot and freeze
- [ ] 10 pilot fits and the perturbation dry run complete; pilot artifacts isolated
- [ ] Time and memory per family measured; total runtime estimate computed from the measurements
- [ ] Determinism check reported; search spaces, early stopping and thresholds frozen (hash); user approval recorded

## Phase 7–8: Development
- [ ] HPO within budget; all trials logged; seed-42 F3 checkpoints reused (hash-verified)
- [ ] Mandatory groups complete; failures reported; test access log empty

## Phase 9: Locked test
- [ ] Explicit approval stored with the manifest hash; perturbed test graphs generated after authorisation with the frozen seeds
- [ ] Single campaign; every frozen configuration evaluated; predictions archived with hashes; no changes after unlock

## Phase 10: Analysis
- [ ] PF1–PF7 with Holm correction, as pre-registered; deviations recorded in ERRATA; negative results reported; no causal claims

## Phase 11: Paper
- [ ] Every number traceable to the ledger; claims match the approved novelty wording and the claim scope
- [ ] References verified (no V-SECONDARY, PARTIAL or snippet-level entries cited unchecked)
- [ ] Reproduction instructions rebuild from the official source without redistributing data
