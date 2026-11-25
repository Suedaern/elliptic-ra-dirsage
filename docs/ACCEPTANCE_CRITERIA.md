# Acceptance Criteria (all phases)

Status: **DRAFT**. A phase is marked PASSED only when every criterion is met. Otherwise it is PARTIAL, BLOCKED or FAILED, with reasons.

## Phase 0: Research design
- [ ] Environment audit complete with real command output
- [ ] Hardware constraints identified
- [ ] Dataset source and licence researched (licence status recorded honestly)
- [ ] Literature review based on verifiable sources, with verification levels
- [ ] Closest prior work to the proposed architecture examined
- [ ] Novelty claims classified realistically
- [ ] RQs, hypotheses and the RQ-to-experiment mapping defined
- [ ] Temporal protocol, leakage risks, test lock and fairness policy defined
- [ ] Experiment matrix with MVP and extended scope
- [ ] Statistical analysis plan, reproducibility requirements, criteria for all phases
- [ ] Documentation consistency checks pass (YAML parses, unique IDs, RQ coverage, file references)
- [ ] No user files lost; no experiments run; next phase not started

## Phase 1: Infrastructure
- [ ] Project venv (Python 3.12) created inside the repository directory; no global changes
- [ ] Dependencies pinned and locked; GPU smoke test (CUDA available, tensor operation on the GTX 1650) passes, or the CPU fallback is documented
- [ ] PyG import and a tiny SAGEConv forward pass on the GPU succeed
- [ ] Package skeleton matches the approved structure; `ruff check` is clean; `pytest` runs (the infrastructure tests pass)
- [ ] Config loading plus hashing is deterministic (test)
- [ ] Ledger: append-only; a failed run is recorded as FAILED (test)
- [ ] Artifact manager refuses to overwrite (test)
- [ ] Test-access guard raises without a token (test)

## Phase 2: Dataset
- [ ] Files obtained from the official source; licence recorded; SHA-256 manifest committed
- [ ] All integrity checks in DATASET_SPECIFICATION §7 run, with results reported (no silent fixes)
- [ ] Feature count and time-column position verified; feature sets defined from verified indices
- [ ] Split manifests produced and hashed; class counts per fold reported
- [ ] EDA covers the development period only (plus approved aggregate test counts)
- [ ] Dataset report written

## Phase 3: Graphs and leakage
- [ ] In/out orientation verified on synthetic graphs
- [ ] No cross-split edges or message passing (sentinel test)
- [ ] Scalers and class weights fitted on the training range only (test)
- [ ] Unknown nodes absent from the loss and metric masks (test)
- [ ] Test-period access is impossible without a token (test)

## Phase 4: Baselines
- [ ] Six baselines train and evaluate through one interface on synthetic or tiny data
- [ ] Metric functions are validated against sklearn on known inputs; undefined-metric policy tested
- [ ] No model trained on the real development data beyond smoke-size runs without approval

## Phase 5: Proposed architecture
- [ ] Gate: non-negative, sums to 1, masked channels at exactly 0, isolated node → (1, 0, 0), no NaN/Inf (tests)
- [ ] Masked channels receive zero gradient for that node (test)
- [ ] Uniform control equals the gated model with constant logits (test)
- [ ] Parameter counts reported; parameter-matched width computed
- [ ] Gate weights can be exported per node and per layer

## Phase 6: Pilot and freeze
- [ ] Pilot fits run as planned and stored under `artifacts/pilots/`
- [ ] Time and memory profiles per family recorded; total campaign estimate computed from the measurements
- [ ] Determinism check reported
- [ ] HPO spaces, early stopping, thresholds and protocol frozen (hash); user approval recorded

## Phase 7: Main development experiments
- [ ] HPO completed within the budget; all trials (including failed) logged
- [ ] E1 development runs complete; failures reported
- [ ] Selected configurations hashed; test still locked (access log empty)

## Phase 8: Ablations
- [ ] E2–E5 (and approved E9) development runs complete; reuse documented
- [ ] Development-only analysis written; test still locked

## Phase 9: Locked test
- [ ] Explicit user approval stored with the manifest hash
- [ ] Single campaign executed; every frozen configuration evaluated; predictions archived with hashes
- [ ] No configuration change after unlock (git diff check)

## Phase 10: Analysis
- [ ] Every SAP analysis executed as specified; deviations listed in ERRATA
- [ ] Negative results reported; no causal claims from shift association or gates

## Phase 11: Paper
- [ ] Every number traceable to ledger runs; no unexecuted experiments described as done
- [ ] Novelty wording matches NOVELTY_ASSESSMENT as approved
- [ ] References verified (no V-SECONDARY or PARTIAL entries cited without checking)
- [ ] Reproduction instructions tested on a clean checkout
