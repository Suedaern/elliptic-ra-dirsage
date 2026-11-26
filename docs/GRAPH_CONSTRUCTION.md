# Graph Construction (development snapshots 1–34)

Status: **DONE (Phase 3, 2026-11-26).** Code: `src/elliptic_gnn/graphs/snapshot.py`, `pipeline.py`.
Machine-readable: `artifacts/manifests/graphs/graph_construction_manifest.json`, `graph_validation.json`.

## 1. Data entry (access boundary, E-06)

- Graph construction receives data only through `elliptic_gnn.data.access.load_development_data`. That function:
  - refuses any `max_step >= 35` (`refused_locked_step` is audited);
  - verifies the dataset manifest and the SHA-256 of every raw file (`refused_integrity` on any mismatch, fail closed);
  - reads the features file in chunks and **discards locked-period rows at parse time**; they are never stored or
    returned;
  - filters labels and edges to development transactions;
  - writes a `development_access` event to the audit log.
- The `elliptic_gnn.graphs` package never imports the raw reader. A static AST test enforces this
  (`test_graphs_package_never_imports_raw_reader`).

## 2. Snapshot structure

One independent graph per time step t = 1…34 (`SnapshotGraph`):

| Field | Definition |
|---|---|
| `tx_ids` | original transaction IDs (int64), **sorted ascending**. The local node index i corresponds to `tx_ids[i]`, so the mapping is explicit and stored, and no row positions are assumed. |
| `step` | time step |
| `edge_index` | int64 (2, E). PyG convention: **row 0 = source, row 1 = target**. The original direction `txId1 → txId2` is preserved. Edges are sorted by (source, target). |
| `labels` | int8: illicit **1**, licit **0**, unknown **−1** (a sentinel, never a negative label) |
| masks | `labeled_mask` (= positive ∪ negative), `unknown_mask`, `positive_mask`, `negative_mask` |
| availability | `self` (always true), `incoming` (in-degree > 0), `outgoing` (out-degree > 0), always from the active graph |

**Construction refuses:**
- duplicate IDs and unexpected class codes;
- edges with an endpoint outside the snapshot (cross-snapshot);
- self-loops and duplicate directed edges;
- any step ≥ 35 without a Phase 9 test-access grant.

**Verification on a synthetic chain.** With transactions a(30) → b(10) → c(20), the stored edges are `[[0, 2], [1, 0]]`:
local 2 → 0 and 0 → 1. b's in-neighbour is a, and its out-neighbour is c.

## 3. Results (real development data)

| Quantity | Value | Reference |
|---|---|---|
| Snapshots | 34 | steps 1–34 |
| Nodes | 136,265 | = Phase 2 EDA |
| Directed edges | 156,843 | = Phase 2 EDA |
| Undirected arcs (both directions) | 313,686 = 2 × 156,843 | no reciprocal pairs exist |
| Labels (illicit / licit / unknown) | 3,462 / 26,432 / 106,371 | = Phase 2 EDA |
| Isolated nodes | 0 | = Phase 2 |
| Nodes without in-edges / out-edges | 34,738 / 24,018 | = Phase 2 EDA |
| Validation | **PASSED, 26/26 checks** | `graph_validation.json` |

The 26 checks cover:
- artifact hashes, counts, local indices, sorted unique IDs and masks;
- the edge direction against the raw `txId1 → txId2` pairs; no self-loops, duplicates or cross-snapshot edges;
- feature dimensions (21/93/165, float32) and finite features;
- finite proxies, with unavailable similarities equal to 0;
- availability equal to degree > 0;
- fold-local inverse consistency: inverse-transformed F1 and F3 features of step 10 recover the same raw values, and TX
  equals the first 21 LOCAL columns;
- the perturbation invariants (PERTURBATION_GENERATOR_VALIDATION).

**No final-test graph was built.** S1 checks that none of the 67,504 IDs of the locked test partition appear in any
development artifact.
