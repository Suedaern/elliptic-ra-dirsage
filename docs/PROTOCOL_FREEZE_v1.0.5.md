# Protocol Freeze v1.0.5 (implementation amendment: final test infrastructure)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.5.json`,
`manifest_sha256` `279debc71700337194bc5f9389b51fabb3b6fb819abd5adf915f9f037f86b4ab`. It supersedes
`protocol_freeze_v1.0.4.json` (`ff0bf224…`) and records the hashes of v1.0.3, v1.0.2, v1.0.1, v1.0.0_r2 and v1.0.0;
every earlier record and every historical authorisation is kept unchanged. Decision D-109; amendment record
`configs/protocols/amendment_v1.0.5.yaml`.

## 1. What changed

**Implementation only** (AMENDMENT_IMPLEMENTATION_v1.0.5.md). New modules: `experiments/historical_audit.py`,
`finaltest/plan.py`, `finaltest/data.py`, `finaltest/campaign.py`, `training/final_test_authorization.py`; changed:
`infrastructure/test_access.py` (lock lifecycle), `training/authorization.py` (fit needs a training grant),
cross-version classification, audits, campaign kinds, runtime paths, freeze, CLI, sentinels F29–F32. The record newly
binds `artifacts/manifests/finaltest/final_checkpoint_manifest.json` (file `fdbe46d7…`, manifest `c3704a02…`, 130/130
eligible slots) and `final_test_plan.json` (file `f845dae6…`, manifest `7ff0f636…`, 3 + 130 + 540 operations), in
addition to the HPO selection manifest and the three FAZ 7B manifests.

**Not changed.** All 14 semantic scope categories are byte-identical (models, training loop, checkpoint format, data
adapter, features / proxies / graphs, dataset and splits, seeds, metrics, thresholds, HPO rule and candidates, plan and
matrix, configuration schema, protocol and policies); architecture fingerprint and parameter counts unchanged; numerical
validation policy unchanged. `research freeze-compare` against v1.0.4: scientifically equivalent = true
(`scientific_equivalence_v1.0.4_to_v1.0.5.json`).

## 2. Compatibility

`compatibility_v1.0.4_v1.0.5.json` (`record_sha256` `a7a28cd4…`): compatible; 14/14 semantic categories identical.
Verified chain v1.0.1 → v1.0.2 → v1.0.3 → v1.0.4 → v1.0.5 (four links).

## 3. Verification after the freeze commit

Implementation `3445373`, final plan `2c2c979`, freeze `6044c4c`. `freeze-verify` PASSED; `compatibility-chain`
PASSED (4 links); `freeze-validate` (F1–F32) PASSED; `readiness-validate` PASSED; `pilot-audit`, `campaign-audit
FAZ7A-HPO`, **`main-audit FAZ7B-MAIN` (E-16 resolved)**, `phase8-audit` FAZ8-GRAPH / FAZ8-CTRL / FAZ8-ROB PASSED;
`e2-verify` PASSED; `phase8-plan-validate` and `final-plan-validate` (670/670, 130/130, 130/130) PASSED; dataset intact;
616 development graph artifacts verified; final test lock LOCKED 0/1; no signed test-access authorisation, no
final-test authorisation and no key exist for the real repository.

The freeze grants no execution authorisation. FAZ 9B requires separate explicit approval.
