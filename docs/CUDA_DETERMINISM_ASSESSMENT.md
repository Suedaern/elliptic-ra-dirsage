# CUDA Determinism Assessment (FAZ 6C; synthetic only)

Code: `src/elliptic_gnn/experiments/determinism.py` (`research determinism-assess`). Results:
`artifacts/metrics/phase6c/determinism/` (the per-mode JSON files and `determinism_assessment.json`). No real data was
used.

## 1. Design

**Fold.** A synthetic F3-sized fold with 28 training and 6 validation snapshots of 4,000 nodes each, 21 features
(TX width), about 2 out-edges per node, and proxies.

**Models and sizes.**
- All eight neural families: MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G, SP-DirSAGE and the
  uniform-fusion control.
- Hidden sizes 64 and 128.
- 30 training epochs with early stopping disabled, two repeats per setting.

**Modes.** Each mode runs in a fresh process.
- `default` is the existing policy: `seed_everything(42)`, deterministic algorithms off, cuDNN benchmark off.
- `deterministic` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialises, calls
  `torch.use_deterministic_algorithms(True, warn_only=False)` and sets cuDNN to deterministic with benchmark off.
- `warn_only=False` means any operation without a deterministic kernel raises an error instead of being silently
  tolerated.
- The flag is re-applied after every model re-seed and was verified to be on during every fit.

**Covered operations.** PyG message passing, scatter mean aggregation, masked softmax gates, forward and backward
passes and Adam updates are all exercised. Everything runs on CUDA (GTX 1650, torch 2.6, PyG 2.7).

**Decision rule.** Pre-specified in FAZ 6C §7. Deterministic mode is enabled only if all four conditions hold:
- every operation is supported;
- no silent fallback is needed;
- the repeats are bitwise identical;
- the median runtime overhead is ≤ 25 % and peak reserved memory is ≤ 3 GB.

Above either limit, the decision goes to explicit user review and the existing policy stays.

## 2. Results

**Measurement scope.** Peak reserved memory is the caching-allocator peak within one process, so later models include
memory reserved by earlier ones. These figures are an upper bound.

| Model / hidden | Deterministic: supported, params identical, prediction diff | Default: params identical, max prediction diff | Overhead | Peak reserved, det / default (MB) |
|---|---|---|---|---|
| MLP / 64 | yes, yes, 0 | yes, 0 | +4.7 % | 110 / 66 |
| MLP / 128 | yes, yes, 0 | yes, 0 | +6.6 % | 150 / 106 |
| GraphSAGE / 64 | yes, yes, 0 | no, 5.6e-5 | +37.9 % | 440 / 108 |
| GraphSAGE / 128 | yes, yes, 0 | no, 2.7e-4 | +101.4 % | 820 / 140 |
| Dir-SAGE / 64 | yes, yes, 0 | no, 1.3e-4 | +462.7 % | 820 / 140 |
| Dir-SAGE / 128 | yes, yes, 0 | no, 3.3e-4 | +588.1 % | 820 / 160 |
| Dir-SAGE-G / 64 | yes, yes, 0 | no, 3.3e-5 | +350.4 % | 820 / 172 |
| Dir-SAGE-G / 128 | yes, yes, 0 | no, 7.1e-5 | +422.5 % | 820 / 316 |
| RA-DirSAGE / 64 | yes, yes, 0 | no, 3.5e-5 | +342.8 % | 820 / 316 |
| RA-DirSAGE / 128 | yes, yes, 0 | no, 6.1e-5 | +417.0 % | 820 / 316 |
| RI-DirSAGE-G / 64 | yes, yes, 0 | no, 1.4e-5 | +347.8 % | 820 / 316 |
| RI-DirSAGE-G / 128 | yes, yes, 0 | no, 6.2e-5 | +421.3 % | 820 / 316 |
| SP-DirSAGE / 64 | yes, yes, 0 | no, 1.4e-5 | +333.6 % | 820 / 316 |
| SP-DirSAGE / 128 | yes, yes, 0 | no, 7.5e-5 | +413.6 % | 820 / 316 |
| Uniform fusion / 64 | yes, yes, 0 | no, 2.6e-6 | +448.0 % | 820 / 316 |
| Uniform fusion / 128 | yes, yes, 0 | no, 4.4e-5 | +529.6 % | 820 / 316 |

**Summary.**
- **Support.** Deterministic mode works for every family: there is no unsupported operation, no exception and no
  warning, and every repeat is bitwise identical.
- **Default-mode reproducibility.** In the default mode only the MLP reproduces exactly. Every graph model differs
  between repeats (CUDA atomic scatter-add order), matching the pilot's run-7 vs run-10 finding.
- **Overhead.** The median runtime overhead is **+382 %** (about 4.8×), with a maximum of +588 % for Dir-SAGE at hidden
  128.
- **Memory.** Peak reserved memory reaches 0.86 GB, which is below the 3 GB limit.
- **Hidden-size cost.** The hidden-128 to hidden-64 runtime ratio in the default mode is 1.0–1.6. COMPUTATIONAL_FEASIBILITY
  uses this ratio for its conservative scenario.

## 3. Decision (D-91)

**Assessment outcome: `USER_REVIEW_REQUIRED`.** Deterministic mode is supported and reproducible, but its overhead is
about 15 times the 25 % limit.

**Selected policy for protocol v1.0.0: keep the existing CUDA policy.**
- `seed_everything(seed)`, deterministic algorithms off, cuDNN benchmark off, mixed precision off.
- The replication unit is the model seed.
- Run-to-run differences on CUDA are documented (T45) and are expected to be small compared with seed-to-seed
  variation. That variation is not measured yet.
- The pilot results remain valid under their original documented policy.
- `warn_only` mode is never used as a claim of determinism.

**Cost of the alternative.** The user may still choose deterministic mode in a future protocol amendment (version
increment). COMPUTATIONAL_FEASIBILITY §6 gives its cost: the central training time grows from about 1.5 h to about
3.3 h, and the conservative total from about 17 h to about 28 h. The deterministic neural configuration flag was not
implemented, so no configuration hash changed.
