# Protocol Freeze v1.0.3 (implementation amendment: main-development campaign execution)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.3.json`,
`manifest_sha256` `3622e9e4ad24aded285ea81decf0ea5c96fd6e73e55c604f587fba14f87fc5db`. It supersedes
`protocol_freeze_v1.0.2.json` (`87af1817…`) and records the hashes of v1.0.1, v1.0.0_r2 and v1.0.0; every earlier
record is kept unchanged. Decision D-105; amendment record `configs/protocols/amendment_v1.0.3.yaml`.

## 1. What changed

**Implementation only.** Source fingerprint `9b3fc597…` (v1.0.2: `dec4aa55…`). New and changed modules: campaign-kind
registry, main campaign, main-campaign authorisation, compatibility chain, chain-aware HPO audits, main-attempt
classification, freeze, CLI, sentinels F21–F24 (AMENDMENT_IMPLEMENTATION_v1.0.3.md). The record binds the
implementation files, the new amendment record (`main_campaign_amendment`) and, newly, the HPO selection manifest
(`bound_artifacts.hpo_selection_manifest`, file `41ab2a9a…`, manifest `8d3a07e4…`).

**Not changed.** Scientific protocol version 1.0.0; research protocol, matrix, policy sections, HPO candidates
(`b40c7378…`), dataset, partition and graph manifests (616 artifacts) and the 11 bound documents are byte-identical;
the architecture fingerprint `e567a7e1…` and parameter counts are unchanged; the v1.0.2 numerical validation policy is
unchanged. `research freeze-compare` against v1.0.2: scientifically equivalent = true
(`artifacts/manifests/protocol_freeze/scientific_equivalence_v1.0.2_to_v1.0.3.json`).

## 2. Compatibility

Compatibility record v1.0.2 → v1.0.3: `compatibility_v1.0.2_v1.0.3.json` (`record_sha256` `7fdf7150…`); the verified
chain is v1.0.1 → v1.0.2 → v1.0.3 (COMPATIBILITY_CHAIN_AUDIT.md).

## 3. Verification

The record names no commit; it was built after the implementation commit `434fadd` and committed in the freeze
commit. `research freeze-verify` and `research compatibility-chain` must pass after that commit before any real-data
authorisation. The record grants no execution authorisation.
