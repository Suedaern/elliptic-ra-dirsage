# Shared Neural Training Engine (Phases 4–5)

Code: `src/elliptic_gnn/training/engine.py`. It is used by MLP, GraphSAGE, Dir-SAGE and, since Phase 5, by
Dir-SAGE-G, RA-DirSAGE, SP-DirSAGE, RI-DirSAGE-G and the masked-uniform mode, with no separate training loop. It
has been exercised on synthetic data only.

## 1. Snapshot batching

- Training snapshots are processed in groups of `batch_snapshots` (default 4). Each group is a **disjoint union**:
  node indices are offset per snapshot, and every edge is checked to stay inside one snapshot. A cross-snapshot
  edge raises `IntegrityError`.
- GraphSAGE receives the undirected view per snapshot (D-53), Dir-SAGE the directed edges, and the MLP no edges.
- Each node carries its snapshot index, so predictions are split back per snapshot.
- **Proxies (Phase 5):** a network that declares `uses_proxies = True` (RA, SP, RI) receives the snapshots'
  normalised proxy matrices stacked in the same disjoint-union order (`Batch.proxies`); a snapshot without
  proxies is refused. All other networks are called exactly as in Phase 4. SP-DirSAGE's permutation is applied
  to the model inputs before batching (`DirectionalModel.model_inputs`), so the engine never sees labels or
  permutation logic.

## 2. Loss and its reduction (D-57)

- **Loss:** `BCEWithLogitsLoss(pos_weight = n_neg / n_pos, reduction="sum")` over the **labelled** nodes of the
  group. Unknown nodes stay in the graph as message-passing context but never enter the loss (tested: changing the
  features of unknown nodes leaves an MLP fit bit-identical).
- **Reduction:** each group's sum is divided by N_lab, the number of labelled training nodes in the whole fold.
  Gradients accumulate over groups and there is **one optimizer step per epoch**.
- **Consequence:** the update is the gradient of the node-level mean over all labelled training nodes, which is
  identical to full-batch training and independent of the grouping. The test compares groupings 1, 4 and 6
  snapshots: equal epoch loss to 1e-5 relative, and equal parameters after one step.
- **Edge cases:** a group without labelled nodes contributes nothing; a fold without labelled nodes of both
  classes is an error.
- **Reported epoch loss:** the same node-level mean, never an unweighted mean of per-snapshot means.

## 3. Optimisation

- Adam; lr from the config; weight decay 5e-4.
- Seeds are set with `seed_everything(config.seed)` before building and before fitting.
- Loss and gradients are checked every epoch; a non-finite value raises `TrainingFailureError`.

## 4. Early stopping and checkpoint selection

- **Monitored metric:** validation AP pooled over the labelled nodes of all validation snapshots (unknown nodes
  excluded), computed on logits after each epoch.
- **Improvement rule:** AP > best + `min_delta` (default 0). **Ties keep the earlier epoch**, so the first maximum
  wins.
- **Stopping:** after `patience` epochs without improvement (placeholder 20), or at `max_epochs` (placeholder 200).
  Both values are frozen in Phase 6.
- **Restoration:** the best state dict is restored at the end; the test checks that the restored weights equal
  those of the selected epoch.
- If validation labels contain a single class, AP is undefined and training stops with `TrainingFailureError`.
  It is never treated as 0.
- **Recorded fields:** best epoch, best validation AP, epochs run, early-stopped flag, `pos_weight`, number of
  labelled training nodes, per-epoch history and wall time.

## 5. Devices and memory

- `resolve_device("cuda")` raises if CUDA is unavailable; there is no silent CPU fallback.
- An out-of-memory error propagates. It is not caught and the batch size is not reduced automatically. The runner
  records it as FAILED in the ledger.
- `batch_snapshots` is a configuration value. Changing it does not change the gradient (§2), only peak memory.

## 6. Synthetic end-to-end runner (`training/runner.py`)

`run_synthetic_check(model_id, workdir, device)` performs 11 steps:

1. config validation;
2. synthetic fold;
3. fit;
4. validation prediction;
5. metrics;
6. thresholds;
7. checkpoint save;
8. reload;
9. prediction-equivalence check;
10. resource profiling;
11. ledger completion.

Runs go to a **separate synthetic ledger** (`ledger_synthetic.sqlite` in the work directory; experiment IDs
`SYNTH-<model>`). They never touch `artifacts/manifests/ledger.sqlite` and do not count towards the 260 planned
runs. On any exception the attempt is marked FAILED with the reason and the location of partial artifacts, and the
exception is re-raised. CLI: `elliptic-gnn models synthetic-check [--device cpu|cuda] [--model ID]` runs in a
temporary directory.

## 7. Gradient accumulation and full-batch equivalence (Phase 5 note)

With N_lab labelled training nodes in the fold and groups G_1..G_K, the accumulated gradient is
Σ_k ∇(Σ_{i ∈ G_k} ℓ_i / N_lab) = ∇((1/N_lab) Σ_i ℓ_i), the gradient of the full-batch node-level mean, because no edge
crosses snapshots and each node's logit depends only on its own snapshot. One optimizer step per epoch then equals one
full-batch step. The equivalence is mathematical, not bitwise: dropout masks are drawn per group (a different random
stream than one full-batch pass), CUDA scatter reductions are nondeterministic, and floating-point summation order
depends on the grouping. Tests therefore compare with tolerances (1e-5 relative). The same holds for the Phase 5
models; the training-authorisation guard still denies every real-data fit.
