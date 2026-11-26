# Artifact Management

Status: **APPLIED IN PHASE 1**. Code: `src/elliptic_gnn/infrastructure/artifacts.py`, `atomic.py`, `paths.py`.

## 1. Layout

```
artifacts/<kind>/<phase>/<experiment_id>/<run_id>/
    artifact_manifest.json      # written last; lists every file
    ...                          # artifacts, relative paths only
```

- `kind` is one of checkpoints, predictions, metrics, pilots or perturbations.
- `phase` is one of pilot, hpo, dev or final.
- Run directories are created exclusively. An existing directory raises `ArtifactExistsError`.

## 2. Writing

- **Atomic and without overwrite:**
  - The data goes to a temporary file in the target directory and is flushed and fsynced.
  - It is then published with `os.link`, which fails if the destination exists. A reader therefore sees no file or the
    complete file, and an existing file is never replaced.
  - If the file system lacks hard links, an exclusive create (`open(..., "xb")`) is used. That fallback is exclusive
    but not atomic for readers.
  - `overwrite=True` (atomic `replace`) is used only for derived files such as the ledger export.
- **Paths:**
  - Artifact paths are validated relative POSIX paths, resolved inside the run directory. Symbolic links and junctions
    that escape the directory are rejected (tested with a Windows directory junction).
  - The manifest name is reserved.

## 3. Manifest and integrity

The manifest (`artifact-manifest/v1`) records, for each file:
- the relative path;
- the SHA-256;
- the size;
- the kind (checkpoint, prediction, metric, config, log or other);
- typed metadata where applicable.

`write_manifest` refuses to write if any listed file is missing or differs from its entry. `verify` recomputes every
hash and reports:
- missing files;
- hash mismatches;
- size mismatches;
- unlisted extra files;
- a malformed or absent manifest.

Any finding fails verification. CLI: `elliptic-gnn artifacts verify <run_dir> [--json]` (exit code 1 on failure).

## 4. Metadata schemas

| Schema | Required fields |
|---|---|
| `checkpoint/v1` | model_id, config_hash, framework (torch / xgboost / sklearn), framework_version, n_parameters, epoch, fold, seed, feature_set, graph_variant |
| `prediction/v1` | model_id, seed, split (train / val / test), sorted unique time steps, n_nodes, `probability_of = illicit`, graph_variant. **Test-split predictions require the authorised `campaign_id`**, and non-test predictions must not carry one. |
| `metric/v1` | split, metric names, aggregation levels (pooled / timestep_macro / per_timestep) |

## 5. Resume eligibility

`check_resume_eligibility(attempt, expected_identity, store, run_dir)` allows skipping a run only if all of these hold:
- the previous attempt is COMPLETED;
- every identity field matches: configuration hash, dataset hash, split-manifest hash, seed, fold, model, feature set,
  graph variant, experiment and stage;
- the artifacts verify.

Otherwise it lists the reasons. Mismatches are reported, never silently re-run (REPRODUCIBILITY §3).

## 6. Version control and licence

- Checkpoints, predictions, perturbed graphs and binary formats (`*.pt`, `*.npz`, `*.parquet` and others) are
  git-ignored.
- Manifests, metrics, tables and figures are small and committed.
- Under the precautionary licence policy (D-21), data-derived artifacts are not redistributed without user approval.
