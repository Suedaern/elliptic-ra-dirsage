# Scientific Equivalence Audit v1.0.2 → v1.0.3

Result: **scientifically equivalent; methodology unchanged.** Structured comparison:
`artifacts/manifests/protocol_freeze/scientific_equivalence_v1.0.2_to_v1.0.3.json` (`research freeze-compare`);
file-level semantic comparison: `compatibility_v1.0.2_v1.0.3.json`.

## 1. File-level hash equality (freeze records)

- All bound scientific files identical: research protocol and experiment matrix v1.0.0 (FROZEN), HPO candidate lists,
  protocol policies, project configuration, executed pilot plan, dataset manifest, licence record, feature mapping,
  temporal partitions, graph construction, scaler, proxy-scaler, perturbation and SP manifests, both earlier
  amendment records.
- All 11 bound documents identical; all 10 policy sections identical (training limits, HPO selection, thresholds,
  final checkpoints, seeds, determinism, statistics, robustness, E2-TOPO, claim boundaries).
- Graph artifacts (root, index, 616 artifacts), HPO candidates hash, architecture fingerprint and parameter counts,
  environment fingerprint: equal.
- Added: the amendment record `main_campaign_amendment` and the bound HPO selection manifest. Removed: nothing.

## 2. Semantic equivalence (source files)

The 14 scientific-semantics categories are byte-identical between the v1.0.2 freeze commit and v1.0.3 (list in
COMPATIBILITY_CHAIN_AUDIT.md §2). The changed files are campaign infrastructure only.

## 3. Checklist (FAZ 7B-R1 §16)

| Item | Unchanged |
|---|---|
| RQ1–RQ6, PF1–PF8 | yes (research protocol and SAP files identical) |
| Model architectures, training objective, optimiser | yes (models, engine) |
| Dataset and feature processing, proxy definitions, temporal partitions | yes |
| Selected HPO configurations | yes (manifest `8d3a07e4…` bound by hash; resolution adapts only `in_dim`, directional feature set and seed) |
| Seed policy, threshold policy, numerical acceptance policy | yes |
| Robustness protocol, E2-TOPO protocol, Method D | yes |
| Experiment matrix and total research training budget (265) | yes |
| Scientific claim boundaries | yes |

Semantic equivalence is asserted from the identical scientific files and sources; it does not rely on the source
fingerprint, which changed by design.
