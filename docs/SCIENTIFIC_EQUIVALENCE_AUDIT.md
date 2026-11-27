# Scientific Equivalence Audit: v1.0.0 r2 → v1.0.1

Method: `config.freeze.compare_freeze_records`; command `research freeze-compare --old
artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0_r2.json`. The comparison has two layers. File-level hash
equality is reported separately from semantic equality, and the implementation-only differences are listed on their
own.

## 1. Result

**Scientifically equivalent: YES.**

| Scientific element | Bound evidence | v1.0.0 r2 → v1.0.1 |
|---|---|---|
| RQ1–RQ6, PF1–PF8, claim boundaries | research protocol v1.0.0 file; RESEARCH_PROTOCOL.md; policy section `claim_boundaries` | identical file hashes |
| Model architectures and parameter counts | fingerprint of `src/elliptic_gnn/models`; parameter counts of 8 models | identical |
| TX/LOCAL/FULL policy, dataset, splits | dataset manifest, licence, feature mapping, partition manifest | identical |
| Graph artifacts | root `629a2117083fbf1e`, index hash, 616 artifacts, five graph manifests | identical |
| HPO candidate combinations | `hpo_candidates_final.yaml`, candidates_sha256 `b40c7378…` | identical |
| HPO selection, training, seed, threshold, final-checkpoint, determinism, robustness and E2-TOPO policies; Method D | 10 policy-section hashes; SAP, robustness and HPO documents | identical |
| Experiment budget | matrix v1.0.0 file (265 runs; HPO 132) | identical |
| Bound documents (11) | file hashes | identical |
| Protocol and matrix status | `["FROZEN", "1.0.0", true]` | identical |

## 2. Implementation-only differences (expected)

- The source fingerprint changed (new campaign infrastructure).
- New bound file: `configs/protocols/amendment_v1.0.1.yaml`.
- No bound file was removed.
- Record version 1.0.0 → 1.0.1; the scientific protocol version stays 1.0.0.
- New: hashes of the implementation files; the records r2 and v1.0.0 are listed under `supersedes`.

## 3. Conclusion

No scientific policy changed, so FAZ 7A could proceed on the v1.0.1 record.
