# Novelty Assessment (Phase 0.3)

Status: **PENDING_APPROVAL**. The final scope of the novelty claims is decided by the user.

## 1. The proposed model compared with its closest relatives

Per layer, with `h_v` the node state:

| Model | Self term | In-neighbours | Out-neighbours | Combination |
|---|---|---|---|---|
| GraphSAGE (L13), mean, undirected | `W_self h_v` | merged | merged | sum / concat, fixed |
| R-GCN (L15) with relations {fwd, inv} | `W_0 h_v` | `W_inv` sum (normalised) | `W_fwd` sum (normalised) | fixed sum |
| edGNN (L16) | yes | separate W | separate W | fixed sum |
| **Dir-SAGE (L17)** | `Ω h_v` | `W_in · mean` | `W_out · mean` | fixed sum; optional *global scalar* α, grid-searched |
| Reverse MP for AML (L08) | yes | separate | separate | fixed (MPNN combine) |
| ACM-GNN (L21) | identity channel | low-pass channel (undirected) | high-pass channel (undirected) | **node-wise adaptive mixing** |
| Dir-Poly (L18) | yes | directed GAT | directed GAT | feature-wise sigmoid gate; per-layer β; no softmax over directions |
| **DA-Gated GraphSAGE (ours)** | `W_self h_v` | `W_in · mean` | `W_out · mean` | **node-wise masked softmax over {self, in, out}** |

Our "Direction-Aware GraphSAGE" is **Dir-SAGE**. "DA-Gated GraphSAGE" is **Dir-SAGE with ACM-style node-wise
channel mixing, where the channels are directions instead of frequency bands**, plus masking of empty
neighbourhoods.

## 2. Novelty matrix

Categories: Existing method · Existing method in a different setting · Incremental architectural adaptation ·
Experimental contribution · Methodological contribution · Potentially novel contribution · Insufficient evidence.

| # | Dimension | Closest prior work | Category | Notes |
|---|---|---|---|---|
| N1 | Separate incoming/outgoing aggregation | L15, L16, L17, L08 | **Existing method** | Dir-SAGE is the same structure. L08 already applies it to AML graphs. |
| N2 | Separate self-information channel | L13, L17 (Ω), L22 | **Existing method** | Standard. |
| N3 | Node-specific adaptive gating over channels | L21 (ACM), L23 (head gates) | **Existing method in a different setting** | ACM mixes identity/low/high-pass channels node-wise. |
| N4 | N3 applied to direction channels (self/in/out) | L17 + L21 | **Incremental architectural adaptation** | No exact match found in the searched literature. The search was limited, so the absence of such work is not established. |
| N5 | Missing-neighbourhood masking in the gate | L17 (zero aggregation for nodes without in-edges) | **Incremental architectural adaptation** | Engineering detail. Worth testing, but not a headline claim. |
| N6 | Directed GNN on Elliptic specifically | L08 (synthetic AML), L10 (undirected), L11 (undirected) | **Insufficient evidence** | We found no Dir-SAGE results on Elliptic. Possible empirical gap; must not be called "first". |
| N7 | Temporal generalisation evaluation on Elliptic | L01, L10 | **Existing method** (as a setting) | Our addition is the protocol: test lock, rolling-origin validation, temporal-block statistics. |
| N8 | Local versus aggregated feature isolation | L01 (AF vs LF), L10 | **Existing method** | Our addition is crossing it with topology randomisation. |
| N9 | Topology randomisation control | L10 (undirected edge shuffling) | **Methodological contribution (incremental)** | Ours: per-snapshot, directed, in/out-degree-preserving, with LOCAL features held fixed. |
| N10 | Parameter-matched and uniform-fusion ablation of the gate | general practice | **Experimental contribution** | Isolates gating from capacity. Rare in this domain, not new in ML. |
| N11 | Gate behaviour analysis (degree/class/time/error) | L21 analyses mixing weights on generic benchmarks | **Potentially novel contribution** (descriptive, domain-specific) | Value depends on the results. Descriptive only, not causal. |
| N12 | Test-locked, pre-registered, block-bootstrap evaluation | L25, L26, L31 | **Methodological contribution** | Contrasts with row-level bootstrap in L10. |

## 3. Defensible academic contributions (recommended framing)

1. **Controlled empirical study (primary contribution).** Under a fixed chronological protocol with a
   locked test set, we separate the contributions of local features, pre-aggregated features, real versus
   degree-preserving randomised directed topology, edge direction and adaptive fusion, against strong
   tabular baselines (RQ1–RQ3, RQ5).
2. **Capacity-controlled evaluation of node-wise direction gating (secondary contribution).** An
   ACM-style gate applied to Dir-SAGE's direction channels, tested against uniform fusion and a
   parameter-matched control (RQ4). Presented as an *adaptation*, with negative results reported as such.
3. **Descriptive gate analysis (tertiary contribution).** How learned self/in/out weights relate to degree,
   class, time and error type (C4).
4. **Evaluation methodology.** Temporal-block uncertainty, an undefined-metric policy, validation-frozen
   operating thresholds, and an explicit snapshot-level versus real-time distinction.

## 4. Recommended final research focus

Retitle so that the paper leads with the evaluation, for example:

> *Does Direction Matter? A Test-Locked Evaluation of Direction-Aware and Node-wise Gated GraphSAGE for
> Illicit Transaction Classification under Temporal Shift*

Rename the model to avoid implying a new architecture family, for example **Dir-SAGE + node-wise gate
("Dir-SAGE-G")**, and cite L17 and L21 as its components.

**Do not claim:** "first", "novel architecture", "state of the art", or real-time detection.

**Expected-results caution.** L01 and L10 both found RF ahead of GNNs under the temporal split, and L10 found
shuffled edges ahead of the real graph. A negative answer to RQ1 and RQ4 is a realistic outcome; the design
is built to make it publishable.

## 5. Open uncertainties

- L09 (Elliptic leakage) has not been read in full. If it shows that the time-step split itself leaks
  (for example, through address reuse), the claims we can make about temporal generalisation are limited,
  and a mitigation (or an explicit caveat) is needed.
- The ACM mixing equation (L21) has not been read in detail. If it is structurally identical to our gate
  (softmax over channel-transformed features), N4 moves closer to "existing method in a different setting".
- The literature search was not exhaustive (no access to Scopus/IEEE Xplore full search). A targeted
  search for "direction gate", "in/out attention" and "bidirectional attention GNN" is to be repeated
  before the paper is written.
