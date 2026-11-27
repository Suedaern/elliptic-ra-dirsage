# Protocol Freeze v1.0.1 (implementation amendment)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.1.json`,
`manifest_sha256` `34fb394ade6f0364ed33e8a65e4aa8e9821b8c3b54a2235e117a3bfeb25001fa`. It supersedes
`protocol_freeze_v1.0.0_r2.json` (`c9d8c754…`, file hash `d4f9581b…`) and `protocol_freeze_v1.0.0.json` (file hash
`d3fe118b…`). Both earlier records are kept unchanged. Decision D-98; amendment record
`configs/protocols/amendment_v1.0.1.yaml` (`d087d5c5…`).

## 1. What changed

**Implementation only.**
- Source fingerprint `a82d8f57…` (r2: `0506c83f…`).
- The record now also binds the hashes of the implementation files (campaign runner, HPO campaign, campaign
  authorisation, ledger, freeze, CLI) and the amendment record.

**Not changed.**
- The scientific protocol version stays **1.0.0**: research protocol and matrix files, all policy sections, the HPO
  candidate lists (`b40c7378…`), the dataset and graph manifests and the 11 bound documents are byte-identical to r2.
- The architecture fingerprint `e567a7e1…` and the parameter counts are unchanged.

Details: SCIENTIFIC_EQUIVALENCE_AUDIT; structured comparison in `artifacts/manifests/protocol_freeze/scientific_equivalence_r2_to_v1.0.1.json` (`research freeze-compare`: scientifically equivalent = true).

## 2. Verification and relationship to git

- The record names no commit (no circular dependency).
- It was built after the implementation commit `f60aea0` and committed in the freeze commit.
- `research freeze-verify` recomputes every hash and must pass after that commit. Only then may a real-data
  campaign be authorised.
- The record grants no execution authorisation.
