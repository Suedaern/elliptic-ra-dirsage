# Gate Diagnostics (Phase 5)

Code: `src/elliptic_gnn/models/gnn/diagnostics.py`, `DirectionalModel.gate_diagnostics(fold, split)`. Descriptive
support for S-GATE (EXPERIMENT_MATRIX §4; STATISTICAL_ANALYSIS_PLAN §10). **No Elliptic gate analysis has been run.**

## 1. Export

- Produced only on request: `DirectionalNet.forward(..., return_gates=True)` returns the logits and a `GateTrace`
  (detached per-layer weights and the mask). The default forward pass returns logits only and stores nothing, so the
  training path has no extra memory overhead.
- `gate_diagnostics` runs in inference mode (dropout off, `torch.no_grad`) with the same model inputs as `predict`
  (for SP-DirSAGE: the permuted proxies) and returns `GateDiagnostics`: model ID, fusion, steps and node IDs (same
  order as the `PredictionSet`), the mask (n, 3) and the weights (L, n, 3) as float64.
- Gate export is defined for `gate` and `uniform` fusion (uniform weights are m / Σm).

## 2. Validation (`GateDiagnostics.validate`)

Masked channels exactly 0; weights in [0, 1]; available weights sum to 1 (max deviation reported, tolerance 1e-6);
isolated nodes have weight 1 on self; all values finite. Validation runs in every synthetic end-to-end check, on clean
and perturbed graphs, and after checkpoint reload (reloaded weights are identical).

## 3. Aggregates (`GateDiagnostics.summary`)

Per layer and channel: mean, median, standard deviation, and the mean over nodes where that channel is available.
Per availability pattern (self only, self+in, self+out, self+in+out): the mean weight of each channel and the node
count. Isolated-node behaviour: count and maximum |α_self − 1|.

**Entropy and availability.** H = −Σ_c α_c log α_c over the available channels. Its maximum is log k for k available
channels, so raw entropies of nodes with different k are not comparable. The summary reports the normalised entropy
H / log k for k ≥ 2 (overall and separately for k = 2 and k = 3) and only counts the nodes with k = 1, whose entropy is
0 by construction.

## 4. Interpretation rules

- Fusion weights describe how a fitted model mixed its channels. They are **not** causal feature importances and
  **not** verified reliability scores.
- Nodes with masked channels have weights fixed by construction and are analysed separately (SAP §10).
- Under perturbation, shifts in mean weights per degree bin are descriptive; no causal claim is made.
- Synthetic summaries (Phase 5 checks) carry no information about Elliptic.
