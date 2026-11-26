# Graph Representations

Status: **DONE (Phase 3).** Code: `src/elliptic_gnn/graphs/representations.py`.

All views derive deterministically from **one immutable directed edge index** per snapshot. No view modifies it.

| View | Definition | Use |
|---|---|---|
| Directed (stored) | `edge_index` = [source; target], `txId1 → txId2` | Dir-SAGE family |
| Incoming view | `edge_index` itself: aggregating at the target collects **in-neighbours** | in-channel |
| Outgoing view | `edge_index[::-1]`: aggregating at the new target collects **out-neighbours** | out-channel |
| Undirected | both directions of every directed edge; reciprocal duplicates collapsed with `np.unique` on (source, target) pairs; sorted lexicographically; **no self-loops added** | GraphSAGE |

- The reversed index is a computational view. It is **not** a new real connection.
- Self representation is handled later in the model layer (Phase 5), not by adding self-loops.

**Edge counts (development):** 156,843 directed edges become 313,686 undirected arcs (156,843 unordered pairs). Since
there are no reciprocal pairs, none were collapsed (`collapsed_reciprocal = 0`).

**Perturbed graphs.**
- The undirected view of a perturbed graph is derived from the perturbed **directed** graph.
- The effective undirected corruption (the fraction of original unordered pairs that are absent) is reported
  separately, per record. For the development validation snapshots it equals the directed ratio to within ±0.0005.
- P2 preserves directed in- and out-degrees. That is **not** a guarantee of undirected degree preservation.

The undirected representation is derived on load and is not stored (it is cheap and deterministic).
