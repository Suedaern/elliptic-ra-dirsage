# FAZ 10 Analysis Input Readiness

Status: inputs complete and frozen; **FAZ 10 not started** (requires separate approval and an implementation amendment,
suggested v1.0.6, which also normalises the E-18 formatting).

## 1. Analysis-input manifest

`artifacts/manifests/finaltest/faz10_analysis_input_manifest.json` (`manifest_sha256` `c1ed4a90…`, write-once):

- references and hashes of the final metric manifest (`73467523…`), final prediction manifest (`3f5b2b63…`), final
  checkpoint manifest (`c3704a02…`) and final test plan (`7ff0f636…`);
- 670 entries (all eligible): operation, model, feature set, model seed, graph condition, perturbation seed, slot,
  checkpoint hash, canonical prediction file (git-ignored run directory) and its SHA-256, active graph hashes,
  threshold provenance (three thresholds, low-FPR status, validation prediction hash, bound checkpoint), undefined-step
  statuses (none) and perturbation condition status (all ACHIEVED);
- labels, steps and node order are stored in each prediction artifact (alignment verified per operation);
- RDA dependencies (clean reference slot, levels, frozen weights, condition statuses);
- PF1–PF8 inputs, with PF1 resolved by the frozen rule from **validation** only: best GNN Dir-SAGE (mean F3 validation
  AP 0.7978) vs best tabular XGBoost (0.6371); PF2 GraphSAGE real vs E2 rewired; PF3–PF6, PF8 ΔAP; PF7 −ΔRDA (P2);
- Method D inputs: per model seed, per-step test predictions for the paired time-step bootstrap over steps 35–49,
  block-length sensitivity and pre/post-43 strata.

## 2. What FAZ 10 must (and must not) do

- Use only the stored prediction artifacts; no further inference, no retraining, no threshold change.
- Implement orchestration (FINAL_TEST_EXECUTABLE_READINESS.md §6) over the frozen `statistics` modules without changing
  them: Method D (paired time-step bootstrap), PF1–PF8 with Holm over 8 tests, secondary contrasts (LOCAL / FULL, P1,
  pre/post-43, macro AP, operating points), RDA bootstrap, exploratory randomization, feature-set τ distributions,
  shift measures (PSI, Wasserstein) after unlock, and the final tables and figures.
- Interpretation rule (SAP §7): "improvement" only when the Holm-adjusted test rejects and the CI excludes 0.

## 3. Blockers

None for the inputs. Implementation of the FAZ 10 orchestration (T8, T9) and its synthetic validation remain to be done
under a separate authorisation.
