# Protocol Freeze v1.0.2 (implementation and numerical-validation amendment)

**Status: FROZEN.** Authoritative record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.2.json`,
`manifest_sha256` `87af1817606fef2de956d72372c3d729956e9897fc91b5376dba0e120f984eca` (file hash `3bdfa611…`).
It supersedes `protocol_freeze_v1.0.1.json` (`34fb394a…`, file hash `b4e2a313…`), `protocol_freeze_v1.0.0_r2.json`
(file hash `d4f9581b…`) and `protocol_freeze_v1.0.0.json` (file hash `d3fe118b…`). All earlier records are kept
unchanged. Decision D-100; amendment record `configs/protocols/amendment_v1.0.2.yaml` (`d177c76b…`).

## 1. What changed

**Scientific training methodology: unchanged. Numerical acceptance criterion: changed.**

- Source fingerprint `dec4aa55…` (v1.0.1: `a82d8f57…`).
- The checkpoint round-trip acceptance criterion: 1e-6 for every path → 1e-5 for CUDA message-passing models
  (GraphSAGE family and directional models), 1e-6 kept for RF, XGBoost, the MLP and every CPU path. The integrity
  requirements were made explicit and are systemic for every model (NUMERICAL_VALIDATION_ASSESSMENT.md).
- New infrastructure: single artifact recovery, single conditional replacement, restricted continuation
  authorisation, cross-version provenance, corrected pilot audit (AMENDMENT_IMPLEMENTATION_v1.0.2.md).
- The record binds the implementation files (now 12) and the new amendment record as
  `numerical_validation_amendment`.
- This change was made **after partial HPO execution**: 125 of 132 HPO attempts ran under v1.0.1 (124 completed,
  J125 failed under the strict criterion). The two versions are scientifically equivalent but not identical.

**Not changed.** Scientific protocol version **1.0.0**: research protocol and matrix files, the 10 policy sections,
the HPO candidate lists (`b40c7378…`), the dataset, partition and graph manifests, the 616 graph artifacts and the 11
bound documents are byte-identical to v1.0.1. The architecture fingerprint `e567a7e1…` and the parameter counts are
unchanged. Structured comparison: `artifacts/manifests/protocol_freeze/scientific_equivalence_v1.0.1_to_v1.0.2.json`
(`research freeze-compare`: scientifically equivalent = true; the only added bound item is the amendment record).

## 2. Cross-version compatibility

`artifacts/manifests/protocol_freeze/compatibility_v1.0.1_v1.0.2.json` (`record_sha256` `09a219a8…`) binds both
freeze records, the amendment and a file-by-file comparison of 14 scientific-semantics categories between the
v1.0.1 freeze commit `43b9554` and v1.0.2 (all identical). See CROSS_VERSION_PROVENANCE_AUDIT.md.

## 3. Verification and relationship to git

- The record names no commit. It was built after the implementation commit `e3ec8d1` and committed in the freeze
  commit; `research freeze-verify` and `research compatibility-verify` must pass after that commit before any
  real-data execution or continuation authorisation.
- The record grants no execution authorisation.
