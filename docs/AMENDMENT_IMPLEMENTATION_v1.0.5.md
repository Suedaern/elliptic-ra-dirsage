# Amendment Implementation v1.0.5 (final test infrastructure; ERRATA E-16)

Status: implementation only (D-109, ERRATA E-16 resolution, E-17). Bound by `protocol_freeze_v1.0.5.json` with
`configs/protocols/amendment_v1.0.5.yaml`. Unchanged: `src/elliptic_gnn/models`, `graphs`, `data`, `statistics`,
`evaluation` (metrics, predictions, thresholds), training engine, runner and checkpoint format, protocol policies,
experiment matrix, HPO selections, numerical validation policy (all 14 semantic scope categories identical).

## 1. Items

| Item | Resolution | Module |
|---|---|---|
| E-16 | historical-audit semantics separate from active execution (HISTORICAL_AUDIT_CORRECTION_E16.md) | `experiments/historical_audit.py`; `audit_main`, `audit_phase8` |
| T1 | final checkpoint manifest (130 slots, bindings, strict reload, threshold provenance) and 673 operation specifications from `phase9_test_evals` | `finaltest/plan.py` |
| T2 | fail-closed locked-test data path (live grant, dataset manifest verified, audited) | `finaltest/data.load_test_view` |
| T3 | test snapshots with the frozen graph construction (grant-gated `build_snapshot`), F3 training-only feature and proxy scalers, write-once hash-manifested store | `finaltest/data.build_test_graphs` |
| T4 | E2 test graphs (frozen rule) | `build_e2_test_graphs` |
| T5 | 18 P1/P2 test conditions | `build_test_perturbations` |
| T6 | clean and perturbed inference, frozen thresholds, evaluation mode only | `finaltest/campaign.inference_body` |
| T7 | single-campaign lock lifecycle (open / continue / close) and `final-test-campaign-authorization/v1` with continuation | `infrastructure/test_access.py`, `training/final_test_authorization.py`, `finaltest/campaign.py` |
| T10 | write-once final prediction and metric manifests | `finaltest/campaign.write_final_manifests` |
| T8, T9 | Method D and PF1–PF8 orchestration: FAZ 10, planned (FINAL_TEST_EXECUTABLE_READINESS.md §6) | – |

## 2. Integration with the shared engine

- Campaign kind `FAZ_9` (`campaign_kinds.py`): stage `test`, scope `final_test`; operations run through
  `execute_authorized_job` / `launch_job_process` (clean source, preflight, ledger, context event, one process per
  operation, no retry) with a test-stage ledger identity.
- `cross_version`: final-test authorities; classification `AUTHORIZED_TEST` (a test-stage attempt is authorised only
  by a sealed final-test authority; without context it stays UNAUTHORIZED); pilot, HPO, main and FAZ 8 audits accept
  test attempts only when they are `AUTHORIZED_TEST`.
- `training/authorization.assert_fold_allowed`: `fit` requires a training grant (stricter; closes the case of a fit
  under an inference-only grant).
- `campaign_runner.runtime_paths`: the lock registry `artifacts/manifests/test_campaigns.json` is an approved runtime
  path.
- CLI: `final-plan-validate`, `final-plan-write`, `final-sign`, `final-authorize`, `final-dry-run`, `final-execute`
  (`--stop-after` for an operator interruption), `final-run`, `final-status`, `final-aggregate`, `final-audit`,
  `final-close`, `final-lock-close`.
- Sentinels F29–F32; freeze record binds `final_checkpoint_manifest.json` and `final_test_plan.json`.
- Historical audits after an authorised final campaign (found by the synthetic campaign): the pilot, HPO, main and
  FAZ 8 audits required the lock to be LOCKED 0/1, which can never hold after FAZ 9B. `historical_audit.lock_consistent`
  accepts an untouched lock or a lock used within the campaign limit by test attempts that are all `AUTHORIZED_TEST`
  (no unauthorised attempt).
- Closure timestamps keep sub-second resolution (all close functions): with second truncation, an authorisation
  closed within the same second as an attempt's start made that attempt look as if it had started after revocation
  (seen only in the synthetic campaign, where closure follows immediately; historical records unaffected).

## 3. Disclosed constraint

The frozen model code accepts only the split names `train` / `val`; test snapshots are evaluated through its
evaluation entry point under the name `val` (identified as the test period by provenance, artifact root, run record
and prediction metadata). Changing `models/` would have changed a frozen semantic category; it was not done.

## 4. Acceptance gates

Unit tests (lock lifecycle, final-test authorisation, historical audit, final plan on the real repository), synthetic
end-to-end final campaign and negative paths (`tests/integration/test_final_test_synthetic.py`), real executable dry
run (670/670), scientific equivalence (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.5.md), freeze v1.0.5, regression before and
after the freeze (PHASE_9A_REPORT.md).
