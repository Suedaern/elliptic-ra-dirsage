# Protocol Freeze (v1.0.0, FAZ 6C)

**Status: FROZEN.** Authoritative freeze record: `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0_r2.json`,
`manifest_sha256` `c9d8c754c7fc90815f663563c2a615359ebef5c45afd62f6dc3b1e4ca50003e7`. It supersedes the first record
`protocol_freeze_v1.0.0.json` (`c97d8579…`); see §5. Code: `src/elliptic_gnn/config/freeze.py`.
Commands: `research freeze-build` (once) and `research freeze-verify`.

## 1. What the manifest binds

Files are hashed with SHA-256 after normalising line endings to LF.

| Group | Bound items (hash prefix) |
|---|---|
| Protocol | research protocol v1.0.0 `b61623bb…`, experiment matrix v1.0.0 `14c4fb57…`, protocol policies v1.0.0 `86627538…`, HPO candidate lists `139a194f…` (candidates_sha256 `b40c7378…`), project configuration `bb4be9e9…`, executed pilot plan `8c0169d7…` |
| Policy sections (hashed separately) | training limits `eb5d12ab…`, HPO selection `c268d62d…`, thresholds `91b8c411…`, final checkpoints `560c5537…`, seeds `2208cbc6…`, determinism `614de222…`, statistical analysis `d0857abe…`, robustness `0e52716a…`, E2-TOPO `72b05048…`, claim boundaries `ea7e3741…` |
| Data | dataset manifest `1c087f76…`, licence record `46732a4a…`, feature mapping `fb8a39a1…`, temporal partitions `e1b63fc5…` |
| Graphs | root `artifacts/graphs/629a2117083fbf1e`, index `ba0c8e1c…`, 616 artifacts; construction `42cc4d26…`, scaler `86ed5c6a…`, proxy scaler `c851fc47…`, perturbation `7e4ae203…` and SP permutation `92ee03ad…` manifests |
| Documents | RESEARCH_PROTOCOL, STATISTICAL_ANALYSIS_PLAN, STRUCTURAL_ROBUSTNESS_PROTOCOL, HPO_PROTOCOL, HPO_CANDIDATE_MATRIX, EXPERIMENT_MATRIX, CUDA_DETERMINISM_ASSESSMENT, PROPOSED_ARCHITECTURE, CONTROLLED_ABLATION_MODELS, EVALUATION_METRICS, THRESHOLD_SELECTION |
| Architecture | fingerprint of `src/elliptic_gnn/models` (`e567a7e1…`); trainable parameters at TX, hidden 64: MLP 9,793, SAGE 17,985, Dir-SAGE 26,177, Dir-SAGE-G 27,335, RA 27,359, RI 27,591, SP 27,359, uniform 26,177 |
| Code and environment | source fingerprint of `src/` (`0506c83f…`, r2); environment fingerprint `6c7472f8…` |
| Approvals | D-04, D-18, D-56, D-69, D-73, D-74, D-80, D-82, D-83, D-85, D-88 and D-89–D-94 |

**The manifest grants no execution authorisation** (`grants_execution_authorization: false`; sentinel F2). FAZ 7 jobs
need a campaign authorisation (RESEARCH_EXECUTION_POLICY §9).

## 2. Relationship to git

The manifest lives outside `src/` and `configs/`, so neither fingerprint includes it, and it names no commit. This
avoids a circular dependency: the manifest cannot contain the hash of the commit that contains it. The final local FAZ
6C commit contains the manifest and every file it binds. Anyone can check that the committed tree still matches with
`research freeze-verify`, which recomputes every hash from the working tree.

Documents that are not bound may change after the freeze without a version change. They are this file, the phase
reports, README, DECISION_LOG, ERRATA, THREATS_TO_VALIDITY, LEAKAGE_SENTINELS, RESEARCH_EXECUTION_POLICY,
COMPUTATIONAL_FEASIBILITY, PHASE_PLAN and ACCEPTANCE_CRITERIA. They are logs and descriptions, not protocol.

## 3. Verification

`research freeze-verify` checks:
- the manifest self-hash;
- the protocol and matrix status (FROZEN, 1.0.0);
- every bound file, document and policy section;
- the HPO candidate hash;
- the graph artifacts;
- the model architecture specifications;
- the source fingerprint;
- the absence of any execution grant;
- the environment fingerprint, which can be skipped with `--ignore-environment` only when the hardware or driver
  changes, and must then be reported.

`scripts/validate_docs.py` accepts FROZEN protocol and matrix files only if the manifest binds exactly their content.
Sentinel F1 runs the verification.

## 4. Change control after the freeze

Any modification of a bound item needs:
1. an explicit change request;
2. a justification;
3. an impact analysis on budget, comparability and completed runs;
4. a version increment (1.0.1 for clarifications, 1.1.0 for methodological changes);
5. user approval;
6. an ERRATA or protocol amendment record.

A new version gets a new manifest file. `protocol_freeze_v1.0.0.json` is never overwritten: the build refuses an
existing file.

## 5. Freeze record revision r2 (ERRATA E-08)

**Defect.** Right after the first FAZ 6C commit, `research freeze-verify` failed on the source fingerprint. The first
record (`protocol_freeze_v1.0.0.json`, `c97d8579…`) computed that fingerprint with `git ls-files`, so it covered only
files already tracked. Six new FAZ 6C modules were still untracked when the record was built and were left out:
`config/freeze.py`, `experiments/determinism.py`, `experiments/hpo_selection.py`, `infrastructure/provenance.py`,
`training/campaign_authorization.py` and `training/freeze_sentinels.py`. Committing them changed the value.

**Fix.** The fingerprint now covers tracked **and** untracked files that git does not ignore, so it no longer depends
on commit state. A regression test covers this.

**New record.** The corrected record `protocol_freeze_v1.0.0_r2.json` (`c9d8c754…`) was written as a new file.
- Every bound protocol file, document, policy section, the graph artifacts and the architecture specification are
  **identical** to the first record; only the source fingerprint differs.
- The first record is kept unchanged as history. r2 records its SHA-256 (`d3fe118b…`) in `supersedes`, and
  verification fails if it is modified.
- The protocol content and version (1.0.0) did not change.

**Approval.** The correction was made within FAZ 6C, before the completion report, and is presented for your
acknowledgement.
