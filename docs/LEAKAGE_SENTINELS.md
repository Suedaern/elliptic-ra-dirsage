# Leakage Sentinels S1–S12

Status: **ALL PASSED on the real development artifacts (Phase 3, 2026-11-26).** Code: `src/elliptic_gnn/graphs/sentinels.py`.
Results: `artifacts/manifests/graphs/leakage_sentinels.json`. Command: `elliptic-gnn graph leakage-check`.
Each sentinel is also exercised by synthetic mutation tests (`tests/unit/test_graphs_phase3.py`), including tests that
make it fail.

| ID | Property | How it is checked (real data) | Result |
|---|---|---|---|
| S1 | Temporal isolation | All snapshots and artifact keys are ≤ 34. Development IDs are intersected with the 67,504-ID locked test list (integrity-only access, audited) | PASS (overlap 0) |
| S2 | Fold isolation | Every scaler's training steps equal the fold's training range; fit-population hash and count equal the training snapshots | PASS |
| S3 | Feature isolation | Stored TX proxies are reproduced from TX columns alone, and they differ from LOCAL-based proxies | PASS |
| S4 | Label isolation | With labels shuffled, the topology, scaler and proxy hashes are unchanged (the label hash changes) | PASS |
| S5 | Validation influence | Validation features shifted by +100 leave the scaler statistics and the training tensors unchanged | PASS |
| S6 | Perturbation isolation | Regenerating after relabelling gives identical P1/P2 edge sets; the generator signature excludes labels, models and results | PASS |
| S7 | Graph integrity | Stored topology hashes equal the construction-time hashes and are unchanged after perturbation generation | PASS |
| S8 | Test access | Graph construction for step 35 and `load_development_data(max_step=35)` are both refused (and audited) | PASS (2/2) |
| S9 | Identifier exclusion | Feature widths are 21/93/165; no column is constant within every snapshot (time-step-like); no column is rank-identical to txId | PASS |
| S10 | Cross-fold cache isolation | Loading an F1 feature artifact under an F3 key raises `StaleCacheError` | PASS |
| S11 | Unknown-label exclusion | No −1 inside labelled masks; labelled = positive ∪ negative | PASS |
| S12 | Proxy-scaler isolation | The stored proxy scaler equals a clean training-only fit and differs from fits that add validation or perturbed values | PASS |

**Limits.**
- The sentinels test the pipeline's own behaviour. They cannot detect leakage that is built into the released features
  (L09 M2/M3), which is handled by the TX policy and the claim scope.
- The application-level controls do not stop a user who reads the raw files directly (TEST_ACCESS_POLICY §1).

## Model/evaluation-layer sentinels M1–M13 (Phase 4, synthetic data)

`elliptic-gnn models validate` (`training/sentinels.py`). All 13 PASS.

| ID | Property | Check | Result |
|---|---|---|---|
| M1 | Unknown labels excluded from the loss | RF and MLP fits identical when unknown-node features change | PASS |
| M2 | Unknown labels excluded from metrics | AP unchanged when unknown-node scores change | PASS |
| M3 | Training-only class weights | `pos_weight` and `scale_pos_weight` unchanged when validation labels change | PASS |
| M4 | Validation-only thresholds | threshold selection refuses non-validation predictions | PASS |
| M5 | Validation-only checkpoint selection | best epoch = first maximum of validation AP | PASS |
| M6 | No test access | a `test` split cannot be constructed | PASS |
| M7 | Same evaluation population | all five baselines predict the same (snapshot, node) population | PASS |
| M8 | Positive-class semantics | probabilities refer to class 1 (illicit); AP above chance on a learnable task | PASS |
| M9 | Prediction alignment | missing rows are detected | PASS |
| M10 | Fold-specific checkpoints | loading under another fold is refused | PASS |
| M11 | Shared perturbation graphs | perturbation keys independent of model, fold and feature set | PASS |
| M12 | Synthetic-only authorisation | real fit/inference/HPO/final test denied (4/4); a "synthetic" fold carrying a dataset hash is refused | PASS |
| M13 | Training artifacts isolated | training population hash and class weights unchanged after a validation-label mutation | PASS |

## Architecture sentinels A1–A12 (Phase 5, synthetic data)

`elliptic-gnn models validate` runs M1–M13 and A1–A12 (`training/architecture_sentinels.py`). All 25 PASS; the
graph-layer sentinels S1–S12 also PASS (`elliptic-gnn graph leakage-check`). Label mutations are applied to the inputs
of the gate and of the proxy computation; that the training loss changes with labels is expected and is not leakage.

| ID | Property | Check | Result |
|---|---|---|---|
| A1 | No labels in the gate | forward signatures contain no label argument; flipping every label leaves all fusion weights of a fitted RA model unchanged | PASS |
| A2 | No labels in the proxies | flipping every label leaves all proxies and the proxy-scaler hash unchanged | PASS |
| A3 | Feature-set isolation | TX config with 93 or 25 inputs refused; a TX model refuses a LOCAL fold (fit and predict) | PASS |
| A4 | Proxy scaler fitted on clean training snapshots only | changing validation features/edges or perturbing validation graphs leaves the scaler hash unchanged | PASS |
| A5 | No future-snapshot access | changing the last snapshot leaves every other snapshot's proxies unchanged | PASS |
| A6 | Correct availability masking | network masks equal `graphs.snapshot.availability_masks`; masked weights exactly 0; isolated nodes (1, 0, 0) | PASS |
| A7 | SP permutation scope | rows jointly permuted within each snapshot; `derive_seed(seed, "sp", t)`; label-independent; identical on clean and perturbed graphs; edges (hence masks) untouched | PASS |
| A8 | Equal RA/SP parameters | identical counts (synthetic config) and identical parameter names and shapes | PASS |
| A9 | Shared perturbation graph identity | same snapshot graph + (type, level, base seed) gives identical perturbed edge sets for TX and LOCAL inputs | PASS |
| A10 | Active graph–proxy consistency | proxies paired with another edge index refused; P2 keeps degree proxies exactly; P1 changes them | PASS |
| A11 | Real-data execution denied | fit / predict / gate diagnostics on a development fold and the adapter on a development source denied (4/4); no artifact accessed | PASS |
| A12 | Final-test execution denied | final-test authorisation, a `test` split and a test-period adapter request refused | PASS |

## Readiness sentinels R1–R14 (Phase 6A, synthetic fixtures)

`elliptic-gnn research readiness-validate` (`training/readiness_sentinels.py`). All 14 PASS. Existing S1–S12, M1–M13
and A1–A12 also PASS (51 sentinels in total).

| ID | Property | Check | Result |
|---|---|---|---|
| R1 | Unauthorised pilot execution denied | no authorisation → `NO_PILOT_AUTHORIZATION`; dry run executes 0 pilot jobs; expired → `EXPIRED`; edited → `TAMPERED` | PASS |
| R2 | Pilot authorisation cannot authorise HPO | HPO job → `SCOPE` | PASS |
| R3 | … nor main experiments | E1-TX job → `SCOPE` | PASS |
| R4 | … nor the final test | `authorize_request("final_test")` → `SCOPE`; global policy denies `final_test` | PASS |
| R5 | Adapter validation cannot authorise a model forward | development fold built with `adapter_validation`; fit and predict refused | PASS |
| R6 | Invalid dataset or graph hash denied | `DATASET_HASH`, `GRAPH_HASH` | PASS |
| R7 | Wrong fold denied | `FOLD` | PASS |
| R8 | Wrong feature set denied | `FEATURE_SET` | PASS |
| R9 | Wrong seed denied | `SEED` | PASS |
| R10 | Duplicate execution denied | guard `DUPLICATE`; ledger refuses a second synthetic execution | PASS |
| R11 | Unauthorised training count denied | 10/10 consumed → `TRAINING_COUNT` | PASS |
| R12 | Dry run produces no training records | 821 jobs; no ledger file created or changed | PASS |
| R13 | Clean/perturbed proxy computation consistency | common path reproduces stored proxies; P2 keeps degree proxies | PASS |
| R14 | Shared model and perturbation identities | all 6 robustness models share the identical (seed, perturbation) set; 540 evaluations | PASS |

## Phase 6C freeze and authorisation sentinels F1–F13 (`research freeze-validate`)

| ID | Check |
|---|---|
| F1 | The protocol freeze manifest verifies: every bound hash, the source fingerprint and the environment |
| F2 | The freeze grants no execution: the authorised requests are unchanged and the dry run executes nothing |
| F3 | A campaign authorisation is bound to the protocol hash; a changed protocol hash is refused |
| F4 | A job outside the allowlist, a wrong configuration hash or a wrong device is refused |
| F5 | The final test and cross-scope jobs (dev under an HPO authorisation) are refused |
| F6 | Expired, revoked and edited (tampered) authorisations are refused |
| F7 | Unmet dependencies are refused; satisfied dependencies are allowed |
| F8 | Completed, already-attempted and over-budget jobs are refused |
| F9 | All 132 HPO jobs resolve to the frozen candidate lists (6/6/6/8 candidates) |
| F10 | Provenance separates source, configuration, approved runtime and other changes |
| F11 | Audit-log redirection is scoped to the real repository root |
| F12 | A candidate with a failed fold is ineligible, never averaged over its successful folds |
| F13 | Plan counts equal the frozen matrix (265 / 10 / 132 / 123 / 7 / 549 / 130 / 670 / 2); job IDs are unique; every group has an RQ |

Together with S1–S12, M1–M13, A1–A12 and R1–R14 there are **64 sentinels**.

## Amendment v1.0.1 campaign sentinels F14–F16 (`research freeze-validate`)

| ID | Check |
|---|---|
| F14 | A legacy `campaign-authorization/v1` record cannot authorise new execution (LEGACY_SCHEMA) |
| F15 | A v2 record without a mandatory binding is invalid; a context without the matrix, source or environment binding refuses |
| F16 | A job whose model, fold, feature set or seed differs from its authorised binding is refused (JOB_BINDING) |

Together with S1–S12, M1–M13, A1–A12, R1–R14 and F1–F13 there are **67 sentinels**.

## Amendment v1.0.2 continuation and numerical-policy sentinels F17–F20 (`research freeze-validate`)

| ID | Check |
|---|---|
| F17 | A continuation authorises only never-attempted jobs: a completed job is refused (DUPLICATE), a failed or other job is refused (JOB), and the parent authorisation must be revoked (PARENT_NOT_REVOKED) |
| F18 | The single replacement runs only after a non-systemic recovery failure: refused while recovery is pending, after a successful recovery, after a systemic finding, and after its one use (REPLACEMENT_LIMIT) |
| F19 | The recovery assessment runs once, only on the bound FAILED attempt (DUPLICATE_RECOVERY, RECOVERY_SCOPE) |
| F20 | The 1e-5 tolerance applies only to CUDA message-passing models (1e-6 for RF, XGBoost, the MLP and CPU paths); an integrity failure is systemic even with zero prediction difference |

Together with S1–S12, M1–M13, A1–A12, R1–R14 and F1–F16 there are **71 sentinels**.

## Amendment v1.0.3 main-campaign sentinels F21–F24 (`research freeze-validate`)

| ID | Check |
|---|---|
| F21 | A selected configuration may change only its input dimension (to the feature set's dimension), the feature-set identity and the seed; any other change or a wrong dimension is refused |
| F22 | A training job is refused while `selection:<model>` is unsatisfied (DEPENDENCY) or when the live selection manifest differs from the authorised one (SELECTION_MANIFEST) |
| F23 | A reuse slot is registered once (DUPLICATE_REUSE) and only when authorised (REUSE_SLOT); a main-campaign authorisation never covers the final test (SCOPE) |
| F24 | A missing or different compatibility-chain head refuses execution (COMPATIBILITY) |

Together with S1–S12, M1–M13, A1–A12, R1–R14 and F1–F20 there are **75 sentinels**.

## Amendment v1.0.4 operations-campaign sentinels F25–F28 (`research freeze-validate`)

| ID | Check |
|---|---|
| F25 | An operation whose perturbation (PERTURBATION), checkpoint hash (CHECKPOINT) or graph variant (JOB_BINDING) differs from the authorised operation is refused |
| F26 | An operation with unmet dependencies (DEPENDENCY), an already attempted operation (NOT_RETRIED) and an exhausted per-type limit (COUNT) are refused |
| F27 | An operations authorisation never covers the final test (SCOPE); an edited record (TAMPERED) and a changed main checkpoint or perturbation manifest (MAIN_MANIFEST, PERTURBATION_MANIFEST) refuse execution |
| F28 | E2-TOPO graphs: degree-preserving, loop-free and duplicate-free rewirings are accepted, violations refused; only development steps (< 35) are rewired |
