# Topology Experiment Results (E2-TOPO, FAZ 8)

**DEVELOPMENT / VALIDATION only** (F3 validation steps 29–34; not test evidence; no significance claims; five model
seeds are not independent node-level samples). Sources: `phase8_summary_FAZ8-CTRL.json` (rewired runs),
`main_development_summary_FAZ7B-MAIN.json` (clean TX runs of the same selected configurations), E2-TOPO manifest;
figure `artifacts/metrics/phase8/figures/e2_topology.png`; tables `artifacts/metrics/phase8/phase8_tables.json`.

## 1. Intervention and graph integrity

Every development snapshot (training 1–28 and validation 29–34) was replaced by one shared directed
degree-preserving rewiring (frozen `e2_topo_protocol`: `rewire_edges`, seed 404, target 1.0, 100 × |E_t| swap
attempts). Features, labels, node sets, scalers and configurations are those of the clean runs; only the edge index
differs. This is a training-topology intervention, distinct from the inference-time P2 robustness experiment.

- 34/34 snapshots generated; all invariants hold (edge count, node range, in- and out-degree per node, no self loops,
  no duplicates); original graph artifacts and the graph store index unchanged; no test-period graph.
- Achieved replaced fraction: pooled edge-weighted **0.9941** (156,843 edges); per snapshot 0.9748–0.9988. No snapshot
  reached exactly 1.0 within the attempt budget (15,684,300 attempts used, the full budget), so all 34 are recorded
  as `BELOW_TARGET`; the frozen policy reports a low achieved ratio instead of hiding it (nothing failed).
- Manifest `e2_topo_manifest.json` (git-ignored with the graphs; hash in the FAZ8-GRAPH run record and manifests).

## 2. Results (validation pooled AP)

| Model | Topology | Mean | SD | Median | Min | Max | Seeds 42 / 123 / 2026 / 3407 / 5678 |
|---|---|---|---|---|---|---|---|
| GraphSAGE | clean | 0.7483 | 0.0480 | 0.7362 | 0.7033 | 0.8143 | 0.7074 / 0.7033 / 0.7362 / 0.8143 / 0.7804 |
| GraphSAGE | E2 rewired | 0.6352 | 0.0062 | 0.6336 | 0.6277 | 0.6420 | 0.6336 / 0.6420 / 0.6316 / 0.6413 / 0.6277 |
| Dir-SAGE | clean | 0.7978 | 0.0184 | 0.8035 | 0.7702 | 0.8195 | 0.7702 / 0.8035 / 0.7911 / 0.8195 / 0.8047 |
| Dir-SAGE | E2 rewired | 0.5186 | 0.0126 | 0.5247 | 0.5042 | 0.5304 | 0.5042 / 0.5280 / 0.5304 / 0.5059 / 0.5247 |

Seed-paired differences (mean, SD, range; sign count):

| Contrast | Mean | SD | Min | Max | Positive seeds |
|---|---|---|---|---|---|
| GraphSAGE rewired − clean | −0.1131 | 0.0486 | −0.1731 | −0.0613 | 0/5 |
| Dir-SAGE rewired − clean | −0.2792 | 0.0207 | −0.3136 | −0.2607 | 0/5 |
| Dir-SAGE − GraphSAGE, clean | +0.0494 | 0.0367 | +0.0051 | +0.1001 | 5/5 |
| Dir-SAGE − GraphSAGE, rewired | −0.1166 | 0.0154 | −0.1354 | −0.1012 | 0/5 |

## 3. Description

- Replacing the observed transaction graph by a degree-preserving random rewiring lowered validation AP for both
  models in every seed. The drop is larger for Dir-SAGE (−0.28) than for GraphSAGE (−0.11).
- On the clean graph Dir-SAGE is above GraphSAGE in all five seeds; on the rewired graph it is below GraphSAGE in all
  five seeds. Within this development design, the clean-graph advantage of the directional model therefore depends on
  the observed edge structure beyond the degree sequence; once that structure is randomised, separating incoming and
  outgoing channels no longer helps and its training stopped early (epochs 48–53, patience 25) at a lower AP.
- Degree information is preserved by construction, so the remaining AP on rewired graphs reflects node features and
  degree-related signal, not the specific neighbourhoods.
- These are descriptive development observations under one rewiring realisation; they are not confirmatory evidence
  (PF2 is evaluated only on the locked test in FAZ 9/10).
