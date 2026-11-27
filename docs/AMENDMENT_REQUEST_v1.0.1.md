# Amendment Request: protocol v1.0.1 (campaign execution runner)

Status: **REQUESTED, awaiting user approval.** Raised in FAZ 7A on 2026-11-27, before any real-data execution. Nothing
described here has been implemented. The frozen source, configurations, documents and freeze record r2
(`c9d8c754…`) are unchanged.

## 1. Finding (blocks FAZ 7A)

The frozen source has no executor that can run the authorised HPO matrix.

1. **The pilot runner covers the pilot only.** `experiments/pilot_runner.py` is the only real-data training path. It is
   hard-wired to the FAZ 6B pilot:
   - fold `F3` and feature set `TX` are fixed in fold construction, correctness checks, the expected scaler identity,
     checkpoint expectations and prediction metadata (lines 497, 605–606, 648–649, 697–698, 718–719);
   - only the experiment IDs `PIL`, `PIL-REPEAT` and `PIL-PERT` are known.

   HPO needs F1 (train 1–16, validation 17–22) and F2 (train 1–22, validation 23–28).
2. **The adapter cannot load development data for HPO.** Its `training` purpose maps to `real_fit`, which is denied by
   design. Only the grant-gated `pilot` purpose can load development artifacts.
3. **No campaign tooling exists.** Missing pieces:
   - a command to create a `campaign-authorization/v1` file;
   - a ledger context builder for campaigns;
   - a sequential campaign executor;
   - an aggregator that turns ledger results into `hpo_selection.select_configuration` inputs;
   - a writer for the immutable selection manifest;
   - a reuse-audit tool.

   The guard (`CampaignGuard`), the selection rule and `reuse_allowed` exist, but nothing connects them to execution.
4. **The authorisation schema lacks three bindings FAZ 7A requires.** `CampaignAuthorization` binds the protocol, plan,
   dataset and graph hashes, the job allowlist, configuration hashes and devices. It has no field for the frozen matrix
   hash, the source fingerprint or the environment fingerprint.

Adding any of these changes the source fingerprint bound by freeze record r2. Under the change-control rule
(PROTOCOL_FREEZE §4) and the FAZ 7A instruction, I stopped. No authorisation was created and no job was attempted.

**Own error.** The FAZ 6C report said FAZ 7 was "ready". That was wrong for execution: the authorisation guard existed,
but the executor did not (ERRATA E-09).

## 2. Proposed change (implementation only; no methodological change)

| Item | Change |
|---|---|
| New `experiments/campaign_runner.py` | Fold-parametrised version of the pilot job body (any of F1/F2/F3; TX). Reused unchanged: authorisation per job (`CampaignGuard`), resource preflight, `require_clean_for_campaign` with explicit runtime paths (audit log, ledger export, campaign output directory), ledger PLANNED → RUNNING → COMPLETED/FAILED, one process per job with the 7,200 s limit, the failure classes (job-level vs systemic), no retry, write-once artifact directories, metrics, thresholds, checkpoint round trip (1e-6 / bitwise parameters), XGBoost iteration diagnostics, gate diagnostics, recorded actual device |
| New `experiments/hpo_campaign.py` | Ordered job list (plan order; outcome-independent; written before the first job); aggregation of ledger results into `CandidateResult` (neural parameter count = trainable parameters; RF and XGBoost: no parameter count and no learning rate where the frozen rule says "skip"); writer for the immutable selection manifest; F3 reuse audit via `reuse_allowed` |
| `training/campaign_authorization.py` | Optional fields `matrix_sha256`, `source_fingerprint`, `environment_fingerprint`; checked by the guard when present (codes MATRIX_HASH, SOURCE_FINGERPRINT, ENVIRONMENT) |
| `cli/main.py` | `research campaign-authorize`, `campaign-execute`, `campaign-run`, `campaign-status`, `campaign-audit`, `campaign-close`, `hpo-select`, `reuse-audit` |
| Adapter (`models/adapter.py`) | **Unchanged.** The runner uses the existing grant-gated purpose (named `pilot`, meaning "development load inside an active grant"); the documentation states this. The architecture fingerprint (`src/elliptic_gnn/models`) stays unchanged |
| Tests | Synthetic rehearsal on F1/F2/F3 with a fake development source, temporary ledger and authorisation: authorisation per job, every refusal code, failure classes, no retry, resume of never-attempted jobs only, aggregation, ties, `SELECTION_FAILED`, manifest write-once, reuse audit. All 585 existing tests stay unchanged |

**Unchanged:** every methodological element, namely:
- the HPO candidate lists and hashes, the training limits and the selection policy;
- the models and architecture;
- Method D, the matrix (265 runs) and the thresholds;
- the CUDA policy, the data artifacts and all bound documents.

## 3. Impact

- **Bound hashes.** Only the source fingerprint changes. The bound protocol files, documents, policy sections, graph
  artifacts and the architecture fingerprint stay identical; a new freeze record would show this, as r2 did.
- **Budget.** 265 runs, unchanged; FAZ 7A stays at 132 HPO jobs.
- **Comparability.** No completed run is affected, and the pilot records are untouched.
- **Risk.** The new code repeats logic of the pilot job body with the fold as a parameter. The rehearsal and the
  existing pilot rehearsal test both paths.

## 4. Versioning options (your decision)

| Option | Mechanics | Assessment |
|---|---|---|
| **A (recommended): protocol v1.0.1, implementation amendment** | New freeze record `protocol_freeze_v1.0.1.json`, written after the runner is committed. It binds the same protocol and policy files (content unchanged), adds an amendment record, and lists r2 under `supersedes`. The version label becomes 1.0.1 | Complies with "version increment" in change control; the protocol content stays identical |
| B: freeze record revision r3 for v1.0.0 | Same as A without a version increment (like E-08) | Smaller change, but E-08 was a defect in the record itself, whereas this adds capability; weaker fit with the rule |
| C: runner outside `src/` (for example `scripts/`) | No change to the source fingerprint | **Not recommended.** It would sidestep the purpose of the source binding, and the provenance rules classify `scripts/` as source |

## 5. Verification after approval

1. Implement and test (synthetic only); full regression and coverage gates.
2. Commit; build the new freeze record; run `freeze-verify` after the commit.
3. Only then create the FAZ 7A campaign authorisation and run the 132 HPO jobs as instructed.
