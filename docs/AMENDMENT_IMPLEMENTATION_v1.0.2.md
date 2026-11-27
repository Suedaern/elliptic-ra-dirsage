# Amendment Implementation v1.0.2 (numerical validation, recovery, continuation)

Status: **IMPLEMENTED and FROZEN** (protocol v1.0.2; record `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.2.json`,
see PROTOCOL_FREEZE_v1.0.2.md). Request: AMENDMENT_REQUEST_v1.0.2.md, conditionally approved in the FAZ 7A-R2
instruction (D-100). Amendment record: `configs/protocols/amendment_v1.0.2.yaml`.

**Scientific training methodology changed: NO. Numerical validation policy changed: YES.**

## 1. Scope

Implementation only, plus one change of an acceptance criterion:

| Area | Change |
|---|---|
| Numerical validation | Round trip validated by `experiments/numerical_validation.py`: explicit integrity requirements (systemic) separated from the numerical tolerance; 1e-5 for CUDA message-passing models only, 1e-6 elsewhere; diagnostics recorded |
| Failure classification | `NUMERICAL_TOLERANCE` (job-level, exit 10) only when every integrity requirement passes; review stop at the second numerical failure |
| Pilot audit | `no_unauthorized_stages` classifies every ledger attempt by its authority (`cross_version.classify_ledger_attempts`), never by stage name |
| Recovery | One artifact-recovery assessment of one historical FAILED attempt (`hpo_continuation.assess_recovery`); write-once record plus append-only ledger event (`Ledger.record_recovery`); the FAILED attempt is never changed |
| Replacement | At most one replacement attempt, only after `RECOVERY_FAILED`; unique attempt (ledger `retry_of`) and directory (`<job>_replacement1`) |
| Continuation | `campaign-continuation/v1` authorisation (`training/continuation_authorization.py`): revoked parent, never-attempted jobs only, recovery and replacement specifications, all bindings |
| Cross-version provenance | `experiments/cross_version.py`: compatibility record, sealed authorities with their issued hashes, job provenance at execution time, historical inventory |
| HPO layer | Aggregation, selection manifest, reuse audit and campaign audit accept compatible historical artifacts through the compatibility record and the authority that was valid when each job started; exactly one result per logical job |
| Freeze | v1.0.2 record supersedes v1.0.1 (`config/freeze.py`); amendment record bound as `numerical_validation_amendment` |
| CLI | `numerical-assess`, `compatibility-build`, `compatibility-verify`, `continuation-authorize`, `continuation-dry-run`, `campaign-recover`, `continuation-execute`, `continuation-run`, `continuation-status`, `continuation-close`, `historical-inventory` |
| Sentinels | F17 continuation never-attempted only; F18 single replacement after a non-systemic recovery failure; F19 single recovery; F20 numerical policy scoped (20 sentinels in total) |

Unchanged: `src/elliptic_gnn/models` (architecture fingerprint `e567a7e1…`), the training engine, the data
adapter, graph and feature processing, dataset and splits, seeds, metrics and AP, thresholds, the selection rule,
the 44 candidates, the plan and every protocol policy (CROSS_VERSION_PROVENANCE_AUDIT.md).

## 2. Numerical validation

See NUMERICAL_VALIDATION_ASSESSMENT.md for the evidence. Implementation:

- `inputs_sha256` hashes the exact validation inputs (steps, transaction IDs, features, edges, labels, proxies)
  before the first and before the second inference.
- `integrity_checks` returns one boolean per requirement; `decide` returns `SYSTEMIC` if any is false, then `PASS`
  or `NUMERICAL_TOLERANCE` from the tolerance of the execution path (`tolerance_for`).
- `roundtrip_validation` raises `IntegrityError` (systemic) or `NumericalToleranceError` (job-level, carries the
  diagnostics into `failure.json`). The run record keeps the v1.0.1 keys (`max_abs_score_diff`, `tolerance`,
  `parameters_bitwise_equal`, `alignment_equal`) and adds `policy`, `integrity_checks`, `diagnostics`, `decision`.
- The first inference stays the canonical prediction.

## 3. Recovery, replacement and continuation

1. The parent authorisation is revoked first (`campaign-close`); its issued copy and a revocation record are kept
   under `artifacts/manifests/authorizations/`.
2. After the v1.0.2 freeze and the compatibility record, `continuation-authorize` seals the continuation. It
   refuses unless the freeze and compatibility records verify, the tree is clean and the parent is revoked. The
   allowlist is computed from the ledger (never-attempted jobs only); the recovery specification binds the FAILED
   attempt's checkpoint and prediction hashes, configuration hash and failure reason.
3. `campaign-recover` performs the single recovery assessment: complete artifacts, checkpoint and prediction
   hashes, checkpoint metadata against the frozen job, prediction metadata against the checkpoint and the original
   attempt, the original inputs against the current fold (dataset, graph root, preprocessing, training
   population), fold checks, two independent checkpoint loads, repeated inference with and without reload, all
   integrity requirements, alignment with the fold, gate diagnostics, and metrics recomputed from the original saved
   predictions. Outcomes: `RECOVERED_VALIDATED`, `RECOVERY_FAILED`, `RECOVERY_SYSTEMIC_FAILURE`.
4. `continuation-execute` runs the replacement (only after `RECOVERY_FAILED`), then the never-attempted jobs in
   their original relative order, one process each, never retried.
5. `continuation-close` revokes and closes the continuation.

## 4. Acceptance evidence

- Synthetic numerical validation: 110/110 injected cases classified as expected; natural variability ≤ 6.8e-8
  (NUMERICAL_VALIDATION_ASSESSMENT.md).
- Synthetic continuation campaigns through the production runner and the CLI
  (`tests/integration/test_continuation_synthetic.py`): recovery path, replacement path and systemic-recovery path.
- Unit tests: `tests/unit/test_numerical_validation.py`, `tests/unit/test_continuation_authorization.py`,
  `tests/unit/test_cross_version.py`.
- Quality gates, coverage and the final regression counts: PHASE_7A_R2_REPORT.md.
