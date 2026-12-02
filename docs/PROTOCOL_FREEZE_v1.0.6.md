# Protocol Freeze v1.0.6 (implementation amendment: FAZ 10 analysis orchestration)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.6.json`,
`manifest_sha256` `a0d2bd8caf85e06affcfd8bb6288209aeb55333c7b478ca358ea570069b7d956` (file `10eb89a0…`). It supersedes
`protocol_freeze_v1.0.5.json` (`279debc7…`, file `a2a6b05c…`) and records the hashes of every earlier record; every
earlier record and every historical authorisation is kept unchanged. Decision D-111; amendment record
`configs/protocols/amendment_v1.0.6.yaml`.

## 1. What changed

**Implementation only** (AMENDMENT_IMPLEMENTATION_v1.0.6.md): new package `src/elliptic_gnn/analysis/` (10 files),
`research analysis-*` CLI commands, freeze bindings, and the E-18 formatting of four files. The record newly binds:

| Artifact | Path | File SHA-256 |
|---|---|---|
| Final metric manifest | `artifacts/manifests/finaltest/final_metric_manifest_FAZ9-FINAL-A1.json` | `c5470277…` |
| Final prediction manifest | `artifacts/manifests/finaltest/final_prediction_manifest_FAZ9-FINAL-A1.json` | `e22a327e…` |
| FAZ 10 analysis-input manifest | `artifacts/manifests/finaltest/faz10_analysis_input_manifest.json` | `2409699c…` |
| Analysis plan | `artifacts/manifests/analysis/faz10_analysis_plan.json` (`plan_sha256` `12f91323…`) | `327e1f26…` |

in addition to the final checkpoint manifest, the final test plan, the HPO selection manifest and the three FAZ 7B
manifests.

**Not changed.** All 14 semantic scope categories are byte-identical; `src/elliptic_gnn/statistics` is byte-identical;
architecture fingerprint, parameter counts, environment and numerical validation policy unchanged
(SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.6.md).

## 2. Compatibility

`compatibility_v1.0.5_v1.0.6.json` (`record_sha256` `76ce961b…`): compatible; scientifically equivalent; 14/14
semantic categories identical. Verified chain v1.0.1 → v1.0.2 → v1.0.3 → v1.0.4 → v1.0.5 → v1.0.6 (five links).

## 3. Verification after the freeze commit

Freeze commit `28002a8`. `freeze-verify` PASSED (`environment_changed: false`, `grants_execution_authorization:
false`); `compatibility-chain` PASSED (five links); `analysis-plan-validate` PASSED; ruff, ruff format, mypy strict,
pip check and `validate_docs` PASSED; frozen-state regression and historical audits: 783/783 passed; all historical audits PASSED; inventory unchanged.

The freeze grants no execution authorisation. The analysis ran under the separate analysis-only authorisation
`FAZ10-ANALYSIS` (METHOD_D_EXECUTION_REPORT.md), which grants no training, model execution, graph generation or test
access.
