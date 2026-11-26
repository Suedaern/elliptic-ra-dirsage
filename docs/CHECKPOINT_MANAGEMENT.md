# Checkpoint Management (Phase 4)

Code: `src/elliptic_gnn/training/checkpoints.py`. Checkpoints are restricted artifacts and are git-ignored
(`artifacts/checkpoints/`, `artifacts/**/*.pt|*.pkl|...`). Synthetic checks write them to temporary directories.

## 1. Formats (D-58)

| Model | Format | Loading |
|---|---|---|
| MLP / GraphSAGE / Dir-SAGE | `state_dict` via `torch.save` (`.pt`) | `torch.load(weights_only=True)` (restricted unpickler) into a network rebuilt from the stored config, `load_state_dict(strict=True)` |
| XGBoost | native UBJSON (`.ubj`, `save_model`) | `XGBClassifier.load_model` |
| Random Forest | `pickle` (`.pkl`) | **trusted local files only**; the SHA-256 is verified before unpickling |

**RF caveat:** scikit-learn has no pickle-free model format in the pinned environment. `skops` is not installed,
and it is not added without approval. Pickle can execute code when loaded. The mitigation is that only files
written by this project are loaded, and only after the hash recorded at save time matches. RF checkpoints from
other sources must never be loaded (T35).

## 2. Metadata (`<name>.meta.json`, schema `baseline-checkpoint/v1`)

- model ID, full config and config hash;
- feature set, fold and seed;
- fit status and best epoch;
- training-population hash and preprocessing hash;
- synthetic flag, git commit, environment fingerprint;
- format, artifact file name, artifact SHA-256 and size.

## 3. Integrity rules

- **No overwrite:** an existing checkpoint or metadata file is never replaced; saving raises `FileExistsError`.
- **Expected fields:** `load_checkpoint(meta, expected={...})` compares each field (typically `model_id`,
  `feature_set`, `fold`, `config_hash`) and raises `CheckpointMismatchError` on any difference. This blocks loading
  a checkpoint under another fold (sentinel M10), feature set or model.
- **File hash:** the artifact hash is verified before deserialisation. A modified file is refused.
- **Neural configs:** the stored config must reproduce its stored hash. A state dict that does not fit the rebuilt
  architecture is refused.
- **Unfitted models:** a tabular model that is not fitted cannot be saved.
- **Equivalence:** the synthetic runner reloads every checkpoint and compares validation predictions. Observed
  maximum absolute differences were 0 on CPU and ≤ 1.4e-8 on CUDA.
