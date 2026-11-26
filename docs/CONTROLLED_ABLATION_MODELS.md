# Controlled Ablation Models (Phase 5)

Status: **implemented; synthetic data only.** Dir-SAGE-G, RI-DirSAGE-G and SP-DirSAGE are mandatory models
(MODEL_DESIGN §1.1); the masked-uniform fusion mode is an optional control (O-UNI, not in the 260-run budget).
All share the directional layer of MASKED_DIRECTIONAL_GATING.md, the skeleton of MODEL_DESIGN §2 and the Phase 4
training engine. Parameter counts: PROPOSED_ARCHITECTURE §6 (TX, d = 64).

## 1. Dir-SAGE-G (`dirsage_g`) — plain gated directional GraphSAGE

    g = W_g [z_self || z_in || z_out] + b_g        alpha = masked_softmax(g, [1, a_in, a_out])
    h' = ReLU( sum_c alpha_c z_c + b )

- **Role:** the baseline of RA-DirSAGE (PF5, PF7). It is RA-DirSAGE without proxy columns in the gate.
- **Pseudocode:** PROPOSED_ARCHITECTURE §2 with `g = W_g flatten(z) + b_g`.
- **Parameters:** 27,335 (TX, d = 64); gate 579 per layer.
- **Complexity:** as RA-DirSAGE minus 4 gate inputs.
- **Proxies:** none. The model accepts a `proxies` argument only so that the call signature is shared; it never
  reaches a parameter (proxy changes leave its output unchanged, check S4).
- **Limitations:** isolated nodes have fixed weights; the gate is conditioned on representations that it also shapes.

## 2. RI-DirSAGE-G (`ri_dirsage_g`) — reliability-input control (C7)

    x'_v = [x̃_v || r_v]   (21 + 4 = 25 inputs for TX; 97 LOCAL; 169 FULL)
    then Dir-SAGE-G unchanged: the gate sees [z_self || z_in || z_out] only

- **Role:** separates "the proxies carry predictive information" from "using the proxies in the gate helps" (PF6).
- **Parameters:** 27,591 (TX, d = 64): +256 vs Dir-SAGE-G (input projection 4 · 64), +232 vs RA-DirSAGE. The
  message-passing layers are identical to Dir-SAGE-G.
- **Configuration:** `in_dim` is the base dimension (21 for TX); the network adds the 4 proxy columns. A config
  with `in_dim = 25` is refused (sentinel A3).
- **Limitation (not a single-variable causal contrast):** in RI the proxies enter every node's representation and
  therefore also reach the gate indirectly through z_self, and neighbours' proxies reach z_in and z_out by message
  passing. RA vs RI contrasts "explicit per-layer gate conditioning" with "proxies available as features"; the
  input dimension and parameter count also differ (T39).

## 3. SP-DirSAGE (`sp_dirsage`) — shuffled-proxy control (D-29)

- **Architecture:** RA-DirSAGE's network (`DirectionalNet("sp_dirsage")` builds the identical module). Same
  configuration, initialisation policy (same seed → identical initial parameters, test
  `test_ra_and_sp_share_initialisation`), optimizer, hidden size, dropout, loss and training policy. Parameter count
  27,359 = RA (sentinel A8).
- **Only intended difference:** each snapshot's proxy rows are jointly permuted by
  π_{s,t} = `default_rng(derive_seed(model_seed, "sp", t)).permutation(n_t)` (Phase 3 `graphs.permutation`), applied
  in `DirectionalModel.model_inputs` via `models.proxy_inputs.sp_shuffle`.
  - all four columns move together; within one snapshot only; π ignores labels;
  - availability masks are derived from the real active graph and are never permuted (T33);
  - on a perturbed graph: (1) recompute proxies on the active graph, (2) apply the training scaler, (3) apply the
    same π as on the clean snapshot (π depends only on seed, step and node count), (4) feed the gate. Verified in
    `test_sp_shuffle_policy` and the integration test on perturbed graphs.
- **Identity check:** with the identity permutation SP and RA produce identical outputs under identical parameters
  (check E2).
- **Limitations:** shuffled proxies keep the marginal distribution but are structured noise; the model may learn
  to ignore them, use them as regularisation, or be harmed (MODEL_DESIGN §5.1). Pure causal isolation is not claimed.

## 4. Masked-uniform fusion (`dirsage_uniform`) — controlled normalisation mode

    alpha_c = m_c / sum(m)      h' = ReLU( sum_c alpha_c z_c + b )

- **Why:** Dir-SAGE (Phase 4) uses sum fusion, which is not the same function as a normalised mixture: a node with
  all three channels gets z_self + z_in + z_out, whereas any gated model's output is a convex combination. Comparing
  Dir-SAGE-G with Dir-SAGE therefore mixes "adaptive weights" with "normalisation". The uniform mode keeps the
  gated models' transforms, activation and availability policy and removes only the adaptivity.
- **Implemented as** `fusion="uniform"` of the shared layer; the Phase 4 Dir-SAGE baseline is **unchanged**
  (`fusion="sum"` of the shared layer reproduces `DirSAGEConv` exactly, check E0).
- **Verified:** equal gate logits reproduce masked-uniform fusion (check E3); masked channels are excluded; isolated
  nodes use only z_self (E4); sum and uniform fusion differ whenever more than one channel is available
  (`test_directional_means_and_masks_match_brute_force` and E0/E3).
- **Parameters:** 26,177 (TX, d = 64), identical to Dir-SAGE (no gate).

### 4.1 Minimum-cost proposal for using it (no budget change made)

| Option | Extra training fits | Supports | Reuse | Note |
|---|---|---|---|---|
| A (recommended if approved) | **5** (TX, F3, final seeds 42/123/2026/3407/5678; Dir-SAGE-G's selected configuration, no HPO) — the existing optional group O-UNI | RQ2 (PF4 interpretation: adaptive weights vs normalisation) | no HPO; Dir-SAGE-G's configuration and checkpoints' thresholds policy reused; clean F3 evaluation only | budget 260 → 265; descriptive contrast, outside the Holm family |
| B (zero training) | 0 | RQ2, descriptive only | evaluate the five Dir-SAGE-G checkpoints with their gate forced to uniform weights (inference only, 5 dev evaluations) | not a trained control: the transforms were learned with adaptive weights |
| C | 0 | none | — | keep the mode implemented but unused; state the sum/uniform caveat in the paper |

Recommendation: A, as a secondary, unadjusted analysis, if the user approves 5 extra fits; otherwise C with the caveat
stated. No experiment was added and the 260-run budget is unchanged.

## 5. Summary of intended differences

| Contrast | Intended difference | Unintended differences (reported) |
|---|---|---|
| RA vs Dir-SAGE-G (PF5, PF7) | proxy columns in the gate | +24 parameters |
| RA vs SP (PF8) | aligned vs within-snapshot permuted proxies | none (identical architecture); SP's proxy–mask inconsistency (T33) |
| RA vs RI (PF6) | gate conditioning vs input features | input dimension (+4), parameters (+232 for RI), indirect proxy paths (T39) |
| Dir-SAGE-G vs uniform (optional) | adaptive vs uniform weights | +1,158 gate parameters |
| Dir-SAGE-G vs Dir-SAGE (PF4) | adaptive normalised weights vs sum fusion | normalisation (the uniform mode isolates it) and gate parameters |

## 6. Phase 6A note

Option A was approved (D-69): the masked-uniform control is the mandatory group E-UNI (5 fits, TX, F3, five final seeds,
Dir-SAGE-G's selected configuration, descriptive RQ2 analysis outside PF1–PF8). Gate-specific parameters and adaptive
gate diagnostics are marked not applicable for this model. Budget: 265 runs (EXPERIMENT_MATRIX §9).
