# Compatibility Chain Audit (v1.0.1 → v1.0.2 → v1.0.3)

Status: **VERIFIED** (`research compatibility-chain`). Implementation: `cross_version.compatibility_chain`,
`cross_version.verify_link`.

## 1. Links

| Transition | Record | record_sha256 | Kind | Verified |
|---|---|---|---|---|
| v1.0.2 → v1.0.3 | `compatibility_v1.0.2_v1.0.3.json` | `7fdf7150…` | implementation only; numerical policy unchanged | yes |
| v1.0.1 → v1.0.2 | `compatibility_v1.0.1_v1.0.2.json` | `09a219a8…` | implementation and numerical validation (1e-5 for CUDA message passing) | yes |

Accepted freeze records: v1.0.3 `3622e9e4…`, v1.0.2 `87af1817…`, v1.0.1 `34fb394a…`.

## 2. What each transition must satisfy (verified separately; compatibility is not assumed transitive)

- The record's self-hash; the hashes of both freeze record files; the newer record supersedes the older one.
- The amendment named by the record is the one bound by the newer freeze record (otherwise: unapproved transition),
  and its file is unchanged.
- Scientific equivalence of the two freeze records (`compare_freeze_records`).
- The 14 scientific-semantics categories (models, training loop, checkpoint format, adapter, graphs and features,
  dataset and splits, seeds, metrics, thresholds, selection rule, candidates, plan and matrix, configuration schema,
  protocol and policies) are byte-identical between the two freeze commits; for the newest link, between the v1.0.2
  freeze commit and the working tree. Both links: 14/14 identical.
- Missing links, corrupted or unreadable records, cycles and branching (two records ending at one freeze record) fail
  the chain (unit and synthetic tests).

## 3. Distinctions kept

| Aspect | v1.0.1 → v1.0.2 | v1.0.2 → v1.0.3 |
|---|---|---|
| Scientific training equivalence | yes | yes |
| Operational source differences | 11 files | 10 files |
| Numerical acceptance policy | changed (1e-6 → 1e-5 for CUDA message passing, after partial HPO execution) | unchanged |
| Artifact-specific compatibility | historical HPO jobs accepted through the authority valid when they started | the same; 6 of the 7 reuse sources were trained under v1.0.1, 1 under v1.0.2 |

## 4. Historical provenance and audits

- Historical source fingerprints, authorisation references and the J125 failure and recovery records are unchanged.
- The FAZ 7A campaign audit and the reuse audit now accept earlier freeze records through the verified chain; the
  historical audit no longer needs a new active authorisation (the E-11 limitation). With v1.0.3 frozen,
  `research campaign-audit --campaign FAZ7A-HPO` passes with every authorisation revoked.
