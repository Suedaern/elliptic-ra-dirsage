# Protocol Freeze v1.0.4 (implementation amendment: FAZ 8 execution)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.4.json`,
`manifest_sha256` `ff0bf224579fc0c0e024087d0febca45779822af50112fa03dfcf8ec931df474`. It supersedes
`protocol_freeze_v1.0.3.json` (`3622e9e4…`, file `d161d2a5…`) and records the hashes of v1.0.2, v1.0.1, v1.0.0_r2 and
v1.0.0; every earlier record is kept unchanged. Decision D-107; amendment record
`configs/protocols/amendment_v1.0.4.yaml` (`364eff7c…`).

## 1. What changed

**Implementation only.** Source fingerprint `fbd58a7b…` (v1.0.3: `9b3fc597…`). New modules `experiments/e2_topo.py`
(`9ab25e14…`), `experiments/phase8_campaign.py` (`33f59704…`), `training/operations_authorization.py` (`1e9a5925…`);
changed modules listed in AMENDMENT_IMPLEMENTATION_v1.0.4.md. The record newly binds the FAZ 7B manifests
(`bound_artifacts`): main checkpoint manifest (file `ebdf9692…`), validation threshold manifest (file `bae8a8aa…`) and
main development summary (file `20d118d7…`), in addition to the HPO selection manifest (file `41ab2a9a…`).

**Not changed.** Scientific protocol version 1.0.0; research protocol, matrix, policy sections, HPO candidates, dataset,
partition and graph manifests (616 artifacts, index `ba0c8e1c…`) and the 11 bound documents are byte-identical; the
architecture fingerprint `e567a7e1…` and parameter counts are unchanged; the v1.0.2 numerical validation policy is
unchanged. `research freeze-compare` against v1.0.3: scientifically equivalent = true
(`scientific_equivalence_v1.0.3_to_v1.0.4.json`).

## 2. Compatibility

Compatibility record v1.0.3 → v1.0.4: `compatibility_v1.0.3_v1.0.4.json` (`record_sha256` `6f1bb6fb…`), compatible;
all 14 semantic scope categories identical (models, training loop, data adapter, dataset and splits, feature / proxy /
graph construction, configuration schema, checkpoint format, metrics, thresholds, seeds, HPO rule and candidates,
plan and matrix, protocol and policies). Verified chain: v1.0.1 → v1.0.2 → v1.0.3 → v1.0.4. Historical authorisation
records keep their original serialized hashes.

## 3. Verification

Implementation commit `af86554`; freeze commit `5171abf`. After the freeze commit: `freeze-verify` PASSED,
`compatibility-chain` PASSED (3 links), `freeze-validate` (F1–F28) PASSED, `readiness-validate` PASSED,
`pilot-audit` PASSED, `campaign-audit FAZ7A-HPO` PASSED, `phase8-plan-validate` PASSED (1 / 25 / 540 / 9 operations,
130 final checkpoint slots), dataset manifest intact, 616 graph artifacts verified, test lock LOCKED 0/1.
`main-audit FAZ7B-MAIN`: strict check `authorization` fails only because the revoked FAZ 7B authorisation is bound to
v1.0.3; all integrity checks pass and the equivalent cross-version verification passes (ERRATA E-16,
`artifacts/metrics/phase8/main_cross_version_audit.json`).

The freeze grants no execution authorisation; FAZ 8 operations need their own sealed operations authorisations.
