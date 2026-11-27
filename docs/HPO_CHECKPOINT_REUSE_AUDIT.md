# HPO Checkpoint Reuse Audit (FAZ 7A)

**Result: 7 of 7 planned F3 seed-42 reuses ELIGIBLE** (`research reuse-audit --campaign FAZ7A-HPO`). No replacement
main-training job is needed and none was run. **DEVELOPMENT / HPO** provenance check only.

## 1. What is checked (per model)

For the F3 checkpoint of the selected configuration (selection manifest `8d3a07e4…`):

- the run record and the checkpoint and prediction artifacts verify against their recorded SHA-256 hashes;
- the checkpoint identity equals the planned final-checkpoint identity (`plan.reuse_allowed`): model, TX, F3, seed
  42, selected configuration hash, clean graph, dataset manifest and graph artifact root;
- the configuration hash equals the selected configuration hash; prediction alignment passed;
- for neural models, the architecture rebuilt from the recorded configuration has the recorded parameter count;
- **original authorisation provenance** (amendment v1.0.2): the authority named in the record exists and is sealed,
  covered the job, bound the recorded freeze record, source and environment fingerprints, and was valid (not yet
  revoked) when the job started;
- the recorded freeze record is the current one or the v1.0.1 record accepted through the verified compatibility
  record (never on the strength of a changed source fingerprint alone);
- all selected F3 checkpoints were trained on the same F3 training population.

## 2. Results

| Model | Selected | F3 job | Attempt | Version | Status |
|---|---|---|---|---|---|
| RF | RF-C3 | J015 | `20261127T113639801401Z-3cab1167e542` | v1.0.1 | ELIGIBLE |
| XGBoost | XGB-C2 | J036 | `20261127T114200171040Z-6f209ae4f6ca` | v1.0.1 | ELIGIBLE |
| MLP | MLP-C6 | J060 | `20261127T114752797493Z-398ac249f29d` | v1.0.1 | ELIGIBLE |
| GraphSAGE | GNN-C6 | J078 | `20261127T120020917622Z-293bf5d82a7d` | v1.0.1 | ELIGIBLE |
| Dir-SAGE | GNN-C6 | J096 | `20261127T120716275558Z-e71ce371f826` | v1.0.1 | ELIGIBLE |
| Dir-SAGE-G | GNN-C6 | J114 | `20261127T121528729916Z-aeb379ed2105` | v1.0.1 | ELIGIBLE |
| RA-DirSAGE | GNN-C6 | J132 | `20261127T194251531709Z-3ab55184ec4b` | v1.0.2 | ELIGIBLE |

Six reuse sources were trained under v1.0.1 and are accepted through the revoked parent authorisation as issued and
the compatibility record; the RA-DirSAGE source was trained under v1.0.2 through the continuation authorisation.

## 3. Budget impact

Eligible reuses 7 of 7, so the frozen budget stands: 265 logical research training runs, of which 132 HPO (done)
and 123 main development runs plus the 10 pilot runs already counted; the seven seed-42 F3 final checkpoints come
from these HPO runs. Actual research training attempts so far: pilot 10 + HPO 132 = 142 of the 265 planned (the
optional replacement attempt was not needed).
