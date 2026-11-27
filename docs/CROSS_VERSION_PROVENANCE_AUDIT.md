# Cross-Version Provenance Audit (v1.0.1 → v1.0.2)

Status: **COMPATIBLE.** Record: `artifacts/manifests/protocol_freeze/compatibility_v1.0.1_v1.0.2.json`
(`record_sha256` `09a219a8dfb1713a0709ea6a7bfb9afb4c8487f18c3dd10590ae1b6c6fadef1a`; `research compatibility-verify`
recomputes it). Implementation: `src/elliptic_gnn/experiments/cross_version.py`.

## 1. Versions bound

| | v1.0.1 | v1.0.2 |
|---|---|---|
| Freeze record | `34fb394a…` (file `b4e2a313…`) | `87af1817…` (file `3bdfa611…`) |
| Source fingerprint | `a82d8f57…` | `dec4aa55…` |
| Freeze commit | `43b9554` | freeze commit of FAZ 7A-R2 |
| Jobs executed | 125 attempts (124 COMPLETED, J125 FAILED) | continuation (PHASE_7A_R2_REPORT) |

Amendment record: `configs/protocols/amendment_v1.0.2.yaml` (`d177c76b…`).

## 2. Scientific semantics: file-by-file comparison

Each category was hashed file by file (LF-normalised) at the v1.0.1 freeze commit and in v1.0.2. All 14 categories
are byte-identical:

| Category | Files | Identical |
|---|---|---|
| Model implementation (`src/elliptic_gnn/models/`) | 16 | yes |
| Training objective, optimiser and loop (`training/engine.py`, `training/runner.py`) | 2 | yes |
| Checkpoint format and selection (`training/checkpoints.py`) | 1 | yes |
| Data adapter (`models/adapter.py`, `models/pipeline_source.py`) | 2 | yes |
| Feature, proxy and graph construction (`src/elliptic_gnn/graphs/`) | 10 | yes |
| Dataset and splits (`src/elliptic_gnn/data/` and the dataset, partition and feature manifests) | 14 | yes |
| Seed policy (`infrastructure/seeds.py`) | 1 | yes |
| AP and metrics (`evaluation/metrics.py`, `evaluation/predictions.py`) | 2 | yes |
| Threshold policy (`evaluation/thresholds.py`) | 1 | yes |
| HPO selection rule (`experiments/hpo_selection.py`) | 1 | yes |
| Candidate configurations (`experiments/hpo_candidates.py`, `hpo_candidates_final.yaml`) | 2 | yes |
| Experiment plan and matrix (`experiments/plan.py`, matrix v1.0.0) | 2 | yes |
| Configuration schema and hashing | 2 | yes |
| Research protocol and policies (v1.0.0 files) | 2 | yes |

The freeze comparison is scientifically equivalent: every bound file, bound document and policy section is identical;
graph artifacts, candidate hash, architecture fingerprint and parameter counts are equal; the environment fingerprint
is equal.

## 3. What did change (implementation only)

Eleven source files differ: the CLI, the freeze module, the campaign runner, the HPO campaign module, the pilot audit,
the ledger, the freeze sentinels and four new modules (numerical validation, continuation, cross-version provenance,
continuation authorisation). In the campaign runner the training path up to the checkpoint round trip is unchanged;
the round-trip block now calls the numerical validation module, and the job executor and process launcher were
factored out without changing their checks. **The numerical acceptance criterion changed after partial HPO
execution** (124 jobs were validated under the strict 1e-6 criterion; every one of them also satisfies the new
policy, maximum 5.9e-7).

## 4. Provenance of historical artifacts

- The 124 completed v1.0.1 jobs keep their recorded source fingerprint (`a82d8f57…`), freeze record (`34fb394a…`) and
  authorisation reference (`9b5e04e0…`, the hash of `FAZ7A-HPO.json` as issued). Nothing was rewritten.
- A record is accepted only if the authority it names exists and is sealed, the job is in its allowlist (or is its
  single replacement), the recorded freeze record, source and environment fingerprints are the ones that authority
  bound, and the attempt started inside the authority's validity window and before its revocation
  (`job_provenance`). The revoked FAZ7A-HPO authorisation still supports jobs completed before 17:46:52 UTC on
  2026-11-27; it supports nothing after that.
- The reuse audit accepts the v1.0.1 freeze record only through a verified compatibility record; otherwise only the
  current record.
- Ledger attempts are classified by authority, never by stage name: with the real ledger 12 PILOT, 125
  AUTHORIZED_HPO, 0 UNAUTHORIZED, 0 UNKNOWN before the continuation (the final counts are in PHASE_7A_R2_REPORT).

## 5. Verdict

Scientific and training semantics did not change between v1.0.1 and v1.0.2, so the historical artifacts are
compatible and the campaign may continue under v1.0.2 with the cross-version provenance checks enabled. Had any
scientific-semantics file differed, `compatibility-build` would have refused and the phase would have stopped.
