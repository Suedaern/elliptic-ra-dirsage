# Configuration Schema

Status: **APPLIED IN PHASE 1** (D-36). Code: `src/elliptic_gnn/config/`.

## 1. Files and schemas

| File | Schema | Purpose |
|---|---|---|
| `configs/project.yaml` | `ResearchConfig` (`config/schema.py`) | project, environment, artifact locations, logging, test-access policy, references to the protocol files |
| `configs/protocols/research_protocol_draft.yaml` | `ProtocolDocument` (`config/protocol.py`) | the research protocol (every key modelled) |
| `configs/experiments/experiment_matrix_draft.yaml` | `ExperimentMatrixDocument` (`config/protocol.py`) | experiment groups, budget totals (every key modelled) |
| `data/manifests/license_record.json` (Phase 2) | `LicenseRecord` (`config/license.py`) | dataset licence evidence; template in `data/manifests/license_record.template.json` |

Typed components built from the protocol documents (single source of truth, no duplicated values):

| Component | Built by |
|---|---|
| `TemporalProtocol`, `Fold`, `StepRange` | `ProtocolDocument.temporal_protocol()` |
| `FeatureSetSpec` | `ProtocolDocument.feature_set_specs()` |
| `SeedConfig` | `ProtocolDocument.seed_config()` |
| `EvaluationConfig` | `ProtocolDocument.evaluation_config()` |
| `DatasetSpec` | the `dataset` section |
| `ExperimentSpec`, `ExperimentSuite` | `ExperimentMatrixDocument.experiment_suite()` |
| `ModelConfig` | model metadata. Hyperparameter values are frozen in Phase 6. |
| `TestAccessPolicy`, `ArtifactConfig`, `EnvironmentConfig`, `LoggingConfig` | `ResearchConfig` |

## 2. Fail-closed rules (all tested)

- **Unknown fields are rejected** at every level (`extra="forbid"`). Models are immutable.
- **Duplicate YAML keys are rejected.** Plain `yaml.safe_load` silently keeps the last value; the loader raises instead.
  Only the safe YAML subset is accepted, so `!!python/...` tags are refused.
- **Missing required fields** are rejected.
- **Seeds:** integers in [0, 2³²−1] in strict mode, so `"42"` and `True` are rejected. No duplicates. The selection
  seed must be a final seed.
- **Time-step ranges:** within 1–49, with start ≤ end.
- **Folds:**
  - training and validation must not overlap, and validation must start right after training;
  - no fold may touch the locked test range;
  - fold IDs must be unique, and the final fold must exist.
- **Feature sets:** only `LOCAL`, `FULL`, `LOCAL_T`, `FULL_T`.
  - `txId` and `time_step` must be excluded from the primary inputs.
  - A primary set may not include the time step.
- **Experiment IDs** must be unique across groups and optional groups.
- **Test-stage configuration:**
  - An `ExperimentSpec` with `stage: test` validates only inside a validation context with
    `test_stage_authorized=True`, which only an issued test-access grant should set. It also needs a `campaign_id`.
  - The matrix contains no test-stage specs.
- **Artifact paths:**
  - relative POSIX paths only;
  - rejected: absolute paths, drive letters, `..`, backslashes, `~`, reserved Windows device names, and non-canonical
    forms (`./a`, `a//b`).
- **Budget arithmetic:**
  - every group's `training_fits` is recomputed from its train keys, and `inference_evals` from its evaluation factors;
  - the category totals, final checkpoints and Phase 9 counts are recomputed.
- **Statistical choices that the user fixed are encoded as literals**, so a change needs a schema change:
  - `seed_handling.primary = per_seed_metrics`, `ensemble = secondary`;
  - `test_lock.campaigns_allowed = 1`;
  - `redistribution_allowed = false`;
  - the RDA trapezoid weights must equal the weights derived from the levels.
- **Cross-document checks** (`cross_validate`):
  - folds and feature sets used by the matrix exist in the protocol;
  - final seeds and the final fold agree;
  - the capacity control is mandatory and inherits from `ra_dirsage`.

## 3. Canonical hashing

`config_hash(obj)` is the SHA-256 of the canonical JSON:
- keys sorted, no whitespace, UTF-8, NaN/Infinity rejected;
- tuples treated as lists, and sets sorted;
- `-0.0` normalised to `0.0`;
- paths as POSIX strings;
- pydantic models via `model_dump(mode="json")`.

Integers and floats stay distinct. Key order, process and `PYTHONHASHSEED` do not change the hash (tested in a
subprocess).

## 4. Migration from 0.2.0-draft to 0.3.0-draft (Phase 1)

The draft files were validated as they were. Then the following changes were made, all recorded in DECISION_LOG:
- `statistics.model_seed_handling: probability_average_ensemble` became the `statistics.seed_handling` block
  (per-seed primary, ensemble secondary; D-28).
- `thresholds.source` became per-seed. The ensemble thresholds were moved to `ensemble_source_secondary`.
- `metrics.robustness_reported` and the `metrics.rda` definition were added (D-30).
- The `capacity_control` section was added (renamed in 0.4.0, see §4a). In the matrix, the parameter-matched control became mandatory, `O-PM` was removed and the
  totals were recomputed (D-29, D-31).
- `test_lock`: the mechanism became `hmac_signed_authorization_fail_closed`, and the authorisation file moved from the
  tracked `artifacts/manifests/test_authorization.json` to the git-ignored `artifacts/test_access/` (D-33).
- `splits.final_fold`, `model_selection.full_config_optimality_claimed: false` and `per_architecture_selection: true`
  were made explicit.

Both documents remain `PENDING_APPROVAL` with `frozen: false`. Freezing happens before Phase 6.

## 4a. Migration from 0.3.0-draft to 0.4.0-draft (Phase 1-R1, D-37)

- `TX` was added to the feature-set registry. `feature_sets` gained a `secondary` block: TX is primary, and LOCAL and
  FULL are secondary. `proxy_source: active_feature_set` was added.
- A new `tx_feature_mapping` section (`TxFeatureMapping`) records the provisional correspondence between the published
  numbering, the zero-based CSV columns and the array indices. It checks internal consistency, rejects overlap with the
  excluded address aggregates, and encodes `leakage_free_claimed: false`.
- `capacity_control` was replaced by `shuffled_proxy_control` (`ShuffledProxyControl`, model `sp_dirsage`). The
  permutation policy is encoded as literals: within-snapshot, joint over all four dimensions, no cross-snapshot or
  label-conditioned permutation, recompute-then-permute on perturbed graphs, separate manifests, no test-driven
  selection, and no pure-causal-isolation claim.
- `model_selection`: `hpo_feature_set: TX`, `secondary_config_policy: controlled_transfer_from_primary`,
  `secondary_optimality_claimed: false`.
- `reliability_proxies`: `computed_on: active_feature_set_on_active_graph`, `cross_feature_set_proxies: false`.
- Primary family: PF1–PF8.
- Matrix:
  - new categories: `primary_main`, `secondary_benchmark`, `shuffled_proxy_control`;
  - new totals fields; `conventions.primary_feature_set: TX`;
  - RQ6;
  - cross-checks that all HPO runs use the protocol HPO feature set and that the matrix and protocol agree on the
    primary feature set.

## 5. CLI

```powershell
elliptic-gnn config validate [configs/project.yaml]
elliptic-gnn config hash <file> [--kind raw|project|protocol|matrix]
elliptic-gnn protocol validate [--protocol P] [--matrix M]
```
