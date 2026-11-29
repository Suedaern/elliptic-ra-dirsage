# Synthetic Final Test Campaign (FAZ 9A acceptance)

`tests/integration/test_final_test_synthetic.py` (2 tests, GPU, ≈ 38 min). Isolated synthetic repository: real
Phase 2/3 pipelines on synthetic raw data with steps 1–49; synthetic HMAC key in a separate temporary directory outside
the repository; synthetic ledger, lock registry and authorisations. Real Elliptic data, the real ledger, the real lock
and real authorisations were never touched; synthetic jobs do not count toward the research budget.

## 1. Repository history (same production code, several freeze eras)

1. HPO campaign (one candidate per model, seven models, F1–F3; "1.0.1" era), selection, eras 1.0.2 and 1.0.3.
2. Main campaign `FAZ7B-MAIN` in the 1.0.3 era: TX, LOCAL and FULL seed-123 training (21 jobs) and seven seed-42
   HPO checkpoint reuses (historical checkpoints across compatibility versions); manifests; closure.
3. 1.0.4 era: FAZ 8 E2-TOPO graphs and the seed-42 controls (E2-TOPO GraphSAGE / Dir-SAGE, RI-DirSAGE-G, SP-DirSAGE,
   uniform Dir-SAGE); manifests; closure.
4. `research final-plan-write --allow-incomplete` (synthetic subset of the 130 slots), then the 1.0.5 era freeze
   binding the final checkpoint manifest and plan.

## 2. End-to-end campaign (production CLI and child processes)

| Step | Verified |
|---|---|
| `final-plan-validate` | all slot specifications and 540 robustness specifications resolve; no test data, no model execution |
| `final-sign`, `final-authorize` | signed test-access authorisation (git-ignored) and sealed final-test authorisation: 3 graph operations, 15+ clean evaluations (all seven primary families, TX / LOCAL / FULL, seeds 42 and 123, CPU and CUDA, RI, SP, uniform and both E2-TOPO checkpoints), 3 perturbed evaluations (P1 and P2) |
| `final-dry-run` | every operation `WOULD_EXECUTE_AFTER_LOCK_OPEN`; lock LOCKED |
| `final-execute --stop-after 8` | lock opened atomically (campaign identity fixed); test graphs, E2 test graphs, test perturbations and five inferences completed; operator interruption; lock stays OPEN |
| `final-execute` (continuation) | the eight completed operations are `ALREADY_COMPLETED`; only never-attempted operations run; all complete |
| Records | checkpoint hash and frozen thresholds equal the final checkpoint manifest; `evaluation_period: locked test steps 35-49`; no training mode; active graph hashes for all 15 test snapshots; confusion counts at every threshold; E2 status for E2-TOPO checkpoints; ACHIEVED / PARTIAL / FAILED_REWIRING for perturbed graphs; SP permutation hashes for all 15 steps; valid gate diagnostics for gated models; `fitted_on_test: false` |
| `final-aggregate` | write-once prediction and metric manifests (a second aggregation is refused); one result per operation |
| `final-audit` | PASSED; classification `AUTHORIZED_TEST` = number of operations, UNAUTHORIZED 0, UNKNOWN 0 |
| `final-close`, `final-lock-close` | authorisation revoked; lock `LOCKED_CAMPAIGN_LIMIT_REACHED` |
| Historical audits after closure | `final-audit`, `main-audit FAZ7B-MAIN` (original freeze 1.0.3), `phase8-audit FAZ8-CTRL` (1.0.4), `campaign-audit FAZ7A-HPO` all PASSED |
| Second campaign | a new signed authorisation and final-test authorisation for another campaign are refused (`LOCK_CLOSED`) |
| Immutability | every pre-existing artifact unchanged |

## 3. Negative paths

Refused before any data or model code: no final-test authorisation; a historical (FAZ 8) authorisation
(`CAMPAIGN_TYPE`); test data without a grant; authorisation creation without the signed file or with an operation
outside the plan; any operation while the lock is LOCKED (`LOCK_NOT_OPEN`); a replaced signed authorisation
(`TEST_ACCESS_AUTHORIZATION`); another campaign while the lock is OPEN (`CAMPAIGN_IDENTITY`) and opening a second
campaign; inference before the test graphs exist (`DEPENDENCY`); a duplicate (`DUPLICATE`) and a failed operation
(`NOT_RETRIED`); a corrupted checkpoint (`CHECKPOINT`); a continuation outside the predecessor's allowlist; a revoked
(`REVOKED`) and an expired continuation (`EXPIRED`) authorisation; access after lock closure. Also verified: the test
path runs to completion while scaler fitting, proxy-scaler fitting and threshold selection are forbidden; test graph
artifacts are never rebuilt; `fit` under the inference grant raises `TrainingNotAuthorizedError`; a corrupted test
graph artifact fails the operation, which is then not retried.

## 4. Defects found and fixed by this campaign (before the freeze)

- Historical audits required the lock to be LOCKED 0/1 even after an authorised campaign → `lock_consistent`.
- Closure timestamps truncated to seconds could precede an attempt started in the same second → sub-second closure
  timestamps.
- Test-fixture issues (missing commit, key inside the repository) corrected; the key-location refusal itself worked.
