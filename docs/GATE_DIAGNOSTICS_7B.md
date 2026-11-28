# Gate Diagnostics (FAZ 7B, Dir-SAGE-G and RA-DirSAGE)

**DEVELOPMENT / VALIDATION; descriptive.** Gate weights are fusion weights of the self, incoming and outgoing channels
on clean F3 validation graphs; they are not causal explanations or verified reliability scores. Source:
`artifacts/metrics/phase7b/gate_diagnostics.json` (per model, feature set, seed and layer; 60 layer-records) and the
run records; figure `gate_availability.png`.

## 1. Integrity checks (all 30 runs × 2 layers)

Masked (unavailable) channels exactly 0, weights in [0, 1], weight sums 1 (maximum deviation 1.45e-7), finite values,
isolated nodes self-weight 1: passed for every record.

## 2. Availability patterns (F3 validation, identical for all runs)

Nodes with self + in + out: 10,333; self + in only: 3,738; self + out only: 5,665; self only: 0.

## 3. Summaries

Mean layer-1 normalised entropy over seeds (k ≥ 2 available channels; 1 = uniform weights):

| Model | TX | LOCAL | FULL |
|---|---|---|---|
| Dir-SAGE-G | 0.610 | 0.597 | 0.502 |
| RA-DirSAGE | 0.752 | 0.606 | 0.564 |

- Layer 1, availability-conditioned (figure): averaged over seeds, the self channel carries the largest mean weight
  in every availability pattern for both models; per seed, another channel exceeds the self channel in 7 of the
  pattern summaries (mostly RA-DirSAGE on TX, seeds 123 and 3407). On TX RA-DirSAGE spreads weight more evenly across available channels than Dir-SAGE-G (higher
  entropy), while on LOCAL and FULL both concentrate more on the self channel.
- Per-layer channel means, medians and SDs, saturation, availability-conditioned means and the masking checks are
  stored per seed in the JSON file. Per-time-step gate summaries are not part of the frozen gate summary and are not
  reported.
- Reliability proxies of RA-DirSAGE are computed from the active feature set with its own training-only proxy scaler
  (TX, LOCAL and FULL each); their distributions are recorded in the proxy-scaler manifest. Proxy definitions were not
  changed.
