# Synthetic Main Campaign Validation (amendment v1.0.3)

Status: **PASSED** (`tests/integration/test_main_campaign_synthetic.py`, run with `--require-gpu`). No real Elliptic
model forward, backward, training or inference; the real repository, ledger and authorisations are never touched.
Synthetic jobs do not count toward the research budget.

## 1. Setting

- A synthetic repository built by the real Phase 2/3 pipelines from a synthetic raw dataset (TX 21, LOCAL 93, FULL
  165 features; frozen F3 scalers and proxy scalers for every feature set). Real `configs/authorizations` are removed
  from the copy.
- Three freeze eras with a compatibility record per transition: **1.0.1 → 1.0.2 → 1.0.3** (a non-semantic source
  change per era). The HPO campaign (one candidate per model, all seven models, F1–F3, 21 jobs) runs in the 1.0.1
  era; its selection manifest is written and its authorisation revoked before the transitions.
- The production CLI and runner are used for the main campaign: `compatibility-chain`, `main-plan-validate`,
  `main-authorize`, `main-dry-run`, `main-execute` (reuses in process, training jobs as child processes),
  `main-status`, `main-aggregate`, `main-audit`, `main-close`; then the historical `campaign-audit` of the HPO campaign.

## 2. End-to-end result

| Check | Result |
|---|---|
| Compatibility chain | 2 links verified (1.0.2→1.0.3, 1.0.1→1.0.2); 3 accepted freeze records |
| Plan readiness | 98 training specs, 7/7 reuses eligible, 105 logical slots; input dimensions TX 21, LOCAL 93, FULL 165 (none for RF/XGBoost) |
| Authorised subset | 28 training jobs (TX seed 123; LOCAL seeds 42 and 123; FULL seed 42) + 7 reuse slots |
| Dry run | 28 WOULD_EXECUTE, 7 WOULD_REGISTER |
| Execution | 7 reuses REGISTERED (sources from the 1.0.1 era, through the two-link chain); 28 COMPLETED |
| Devices | RF and XGBoost CPU; MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE CUDA |
| Records | F3 fold checks pass; RA-DirSAGE `in_dim` 21/93/165 by feature set; thresholds bound to the checkpoint |
| Aggregation | 35/35 slots eligible (28 COMPLETED, 7 REUSED); exactly one result per slot; TX groups complete (seeds 42, 123); paired differences and Kendall's tau computed where seed sets match; the manifests are never overwritten |
| Threshold manifest | 35 entries; bound checkpoint = slot checkpoint; target FPR 0.01; policy section hash recorded |
| Audits | `main-audit` PASSED; historical `campaign-audit` of the HPO campaign PASSED without any new HPO authorisation |
| Ledger classification | 28 AUTHORIZED_MAIN, 21 AUTHORIZED_HPO, 0 UNAUTHORIZED |
| Closure | `main-close`; dry run afterwards: 28 REVOKED |
| Historical artifacts | unchanged (inventory before vs after) |

## 3. Negative paths (production execution path; the model body is a spy that fails if reached)

| Case | Outcome |
|---|---|
| Missing authorisation | NO_CAMPAIGN_AUTHORIZATION |
| Wrong campaign type (an HPO authorisation) | CAMPAIGN_TYPE |
| Second authorisation | refused (never overwritten) |
| Job outside the allowlist / unknown job | JOB |
| Unauthorised reuse slot | REUSE_SLOT |
| Incompatible historical checkpoint (edited source configuration) | REUSE_INELIGIBLE |
| Duplicate reuse | DUPLICATE_REUSE |
| Duplicate training | DUPLICATE |
| Failed job rerun | NOT_RETRIED |
| Interrupted campaign | resume runs only the never-attempted job (ALREADY_REGISTERED, ALREADY_COMPLETED, NOT_RETRIED, COMPLETED) |
| Missing seed result | group marked incomplete (2 of 3 seeds); FAILED slot counted, not hidden |
| Corrupted checkpoint | INTEGRITY_FAILED (artifact hash mismatch) |
| Invalid threshold provenance | "threshold record is not bound to this checkpoint" |
| Corrupted selection manifest | refused (self-hash); no dependency satisfied |
| Missing selection manifest | refused |
| Older compatibility link missing | chain verifies to 1.0.2 only; 1.0.1-era reuse sources refused |
| Head compatibility link missing | chain fails; execution refused (COMPATIBILITY) |
| Duplicate logical result (second completed attempt) | slot INTEGRITY_FAILED ("more than one completed attempt") |
| Final test request | SCOPE |
| Revoked authorisation | REVOKED |

Unit tests cover the remaining guard and schema refusals (wrong configuration hash, device, seed, feature set, fold,
destination, dependency, training-count and reuse-count overflow, expiry, tampering, every binding), unauthorised
configuration changes and input dimensions, and chain refusals (missing link, corrupted record, cycle, ambiguity,
unreadable record).
