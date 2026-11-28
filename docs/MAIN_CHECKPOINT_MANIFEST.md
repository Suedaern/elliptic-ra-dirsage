# Main Checkpoint Manifest (FAZ 7B)

Immutable manifest: `artifacts/manifests/main/main_checkpoint_manifest_FAZ7B-MAIN.json` (`manifest_sha256`
`af0e1ad5…`, written once by `research main-aggregate`; grants nothing). Checkpoints and predictions themselves are
git-ignored restricted artifacts under `artifacts/campaigns/` and are referenced by hash only.

| Item | Value |
|---|---|
| Logical slots | 105 (TX 35, LOCAL 35, FULL 35; 7 models × 5 seeds 42, 123, 2026, 3407, 5678) |
| Newly trained | 98 (`artifacts/campaigns/FAZ7B-MAIN/M001…M098_*`), authorisation `FAZ7B-MAIN` (protocol v1.0.3) |
| Reused | 7 TX/F3/seed-42 HPO checkpoints (`artifacts/campaigns/FAZ7A-HPO/…`); write-once reuse records in `artifacts/campaigns/FAZ7B-MAIN/reuse/`; no copy, no training fit |
| Eligible | 105/105; exactly one result per slot |
| Per slot | slot ID, kind (trained / reused), status, model, feature set, fold F3, seed, selected candidate, configuration hash, attempt ID, run directory, source HPO job (reused), checkpoint SHA-256 and size, prediction SHA-256 and size, freeze record of the training run, actual device, parameter count, ledger attempt history |

Reuse sources (selected configuration's F3 seed-42 HPO run):

| Model | Source job | Freeze record of training |
|---|---|---|
| RF | J015 | v1.0.1 |
| XGBoost | J036 | v1.0.1 |
| MLP | J060 | v1.0.1 |
| GraphSAGE | J078 | v1.0.1 |
| Dir-SAGE | J096 | v1.0.1 |
| Dir-SAGE-G | J114 | v1.0.1 |
| RA-DirSAGE | J132 | v1.0.2 |

Every checkpoint and prediction hash was re-verified during aggregation and by `research main-audit` (PASSED). The 105
checkpoints are the planned seed-level final checkpoints of E1-TX and E7-FS for the later phases; they are not test
evidence.
