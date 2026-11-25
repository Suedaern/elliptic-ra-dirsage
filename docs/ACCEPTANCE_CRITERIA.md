# Acceptance Criteria (all phases)

Status: **DRAFT** (revised in Phase 0-R1). A phase is PASSED only when every criterion is met. Otherwise it is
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

## Phase 1: Infrastructure
- [ ] `.venv` (Python 3.12.3) inside the repository; global Python, user-site torch and Anaconda untouched
- [ ] torch 2.6.0+cu124 and torch_geometric 2.7.x installed and locked; `cuda.is_available()`; `get_arch_list()` contains `sm_75`; GPU matmul and SAGEConv forward pass succeed. Otherwise the CPU fallback is documented in ERRATA.
- [ ] Package skeleton; `ruff check` is clean; `pytest` runs; `scripts/validate_docs.py` still passes
- [ ] Deterministic config hashing (test); append-only ledger with FAILED status (test); artifact no-overwrite (test); test-access guard raises without a token (test)

## Phase 2: Dataset
- [ ] Licence record (screenshot + `license_record.json`) exists **before** download
- [ ] Files obtained from the official source; SHA-256 manifest committed; no raw data committed
- [ ] Every integrity check run and reported; feature count and time column resolved; presence or absence of entity identifiers documented
- [ ] Feature sets defined from verified indices; split manifests hashed; fold class counts reported (D-05 check)

## Phase 3: Graphs, proxies, perturbations, leakage
- [ ] In/out orientation verified on synthetic graphs; no cross-split message passing (sentinel)
- [ ] Scalers (feature and proxy) fitted on the training range only (test)
- [ ] Proxies match a brute-force reference; recomputed on perturbed graphs
- [ ] P1/P2 are deterministic given the seed; P2 preserves every node's in/out-degree (assertion); no self-loops or duplicates; realised ratios recorded; manifest hashes stable across runs; clean graph unchanged
- [ ] Test-period access is impossible without a token (test)

## Phase 4: Baselines and evaluation code
- [ ] RF, XGBoost, MLP and GraphSAGE run through the unified interface on synthetic or tiny data
- [ ] AP equals sklearn on known inputs; undefined-metric policy tested; the bootstrap and RDA give known values on synthetic data

## Phase 5: Directional models
- [ ] Gate properties (α ≥ 0, Σ = 1, masked channels at exactly 0 with zero gradient, isolated node → (1, 0, 0), no NaN/Inf)
- [ ] Constant-logit gate equals uniform fusion; no label reaches a gate input (test)
- [ ] Parameter counts reported for all models; gate export per node and per layer works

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
