# Robustness Gate Diagnostics (FAZ 8)

**DEVELOPMENT / VALIDATION; descriptive.** Gate weights are fusion weights of the self, incoming and outgoing channels;
they are not causal explanations, and the reliability proxies are not verified measures of true neighbour
reliability. Sources: gate diagnostics in every gated E5-ROB run record (Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G,
SP-DirSAGE; 360 records, two layers each), clean references from the FAZ 7B and FAZ 8 training records, perturbation
checks in each record; table `gates_layer1` and `proxy_mean_shift_ra_dirsage` in
`artifacts/metrics/phase8/phase8_tables.json`; figure `gate_changes.png`.

## 1. Integrity (all 360 perturbed records × 2 layers)

Masked (unavailable) channels exactly 0, weights in [0, 1], weight sums 1 (sum error within numerical precision),
finite values, isolated nodes use the self channel only (self weight 1): passed for every record. The availability
masks are those of the active (perturbed) graph (`mask_equals_active_graph_availability`).

## 2. Layer-1 means (over 5 seeds × 3 realisations; clean = clean validation of the same checkpoints)

| Model | Condition | Entropy (k ≥ 2) | Self | In | Out | Saturated |
|---|---|---|---|---|---|---|
| Dir-SAGE-G | clean | 0.610 | 0.652 | 0.094 | 0.255 | 0.155 |
| Dir-SAGE-G | P1 0.50 | 0.614 | 0.796 | 0.055 | 0.149 | 0.152 |
| Dir-SAGE-G | P2 0.50 | 0.603 | 0.664 | 0.085 | 0.251 | 0.151 |
| RA-DirSAGE | clean | 0.752 | 0.468 | 0.218 | 0.315 | 0.081 |
| RA-DirSAGE | P1 0.50 | 0.768 | 0.677 | 0.123 | 0.200 | 0.076 |
| RA-DirSAGE | P2 0.50 | 0.749 | 0.474 | 0.206 | 0.320 | 0.077 |
| RI-DirSAGE-G | clean | 0.702 | 0.489 | 0.231 | 0.280 | 0.092 |
| RI-DirSAGE-G | P1 0.50 | 0.718 | 0.702 | 0.132 | 0.166 | 0.085 |
| RI-DirSAGE-G | P2 0.50 | 0.704 | 0.502 | 0.213 | 0.286 | 0.090 |
| SP-DirSAGE | clean | 0.757 | 0.495 | 0.223 | 0.282 | 0.074 |
| SP-DirSAGE | P1 0.50 | 0.770 | 0.687 | 0.128 | 0.185 | 0.071 |
| SP-DirSAGE | P2 0.50 | 0.757 | 0.500 | 0.217 | 0.283 | 0.070 |

All levels (0.10, 0.25, 0.50) are in the JSON table; the per-record availability-conditioned means, medians, SDs,
saturation and masking checks are in the run records, identifiable by model seed, perturbation type, level, seed and
layer.

## 3. Description (separating the mechanisms named in the frozen protocol)

- **Availability pattern changes (mechanical masking).** P1 deletes edges, so nodes lose incoming or outgoing
  channels; their weight moves to the remaining channels by construction. The large rise of the self-channel mean
  under P1 (e.g. RA-DirSAGE 0.468 → 0.677 at ρ = 0.50) is the same in RA-DirSAGE, RI-DirSAGE-G and SP-DirSAGE and is
  dominated by this masking effect. Channel availability (perturbation checks, validation nodes): incoming
  0.717 → 0.651 / 0.552 / 0.379 and outgoing 0.805 → 0.742 / 0.637 / 0.449 under P1 at ρ = 0.10 / 0.25 / 0.50;
  unchanged under P2 (degrees preserved).
- **Changes within unchanged patterns / learned weight changes.** Under P2 the availability patterns are unchanged and
  the mean weights move very little (RA-DirSAGE self 0.468 → 0.474, entropy 0.752 → 0.749 at ρ = 0.50). The gates
  therefore do not visibly reallocate weight in response to rewired neighbourhoods, although AP falls substantially.
- **Proxy distribution changes.** RA-DirSAGE proxy means (normalised with the clean training scaler) shift with
  corruption. The four proxies are log(1 + in-degree), log(1 + out-degree) and the incoming / outgoing neighbour
  similarity. Under P1 the degree proxies fall (ρ = 0.50: −0.57 and −0.77 scaler units) and the similarity proxies
  slightly (−0.05); under P2 the degree proxies are unchanged (0.00, preserved degrees, as required) while the
  similarity proxies fall (−0.21 / −0.20 at ρ = 0.50).
- RA-DirSAGE (aligned proxies) and SP-DirSAGE (permuted proxies) have almost identical gate summaries in every
  condition, consistent with the robustness results: the alignment of proxies to nodes is not visibly used by the gate
  under corruption in this development design.
