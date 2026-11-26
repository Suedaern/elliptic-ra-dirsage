# Novelty Assessment

Status: **PENDING_APPROVAL** (revised in Phase 0-R1). The Phase 0 version, at commit `1096794`, assessed only
Dir-SAGE-G. This version adds RA-DirSAGE. Detailed per-feature comparison: RELATED_METHODS_COMPARISON.md.

## 1. Models assessed

| Model | Short description | Category |
|---|---|---|
| GraphSAGE | L13 | **Existing method** |
| Dir-SAGE | = Dir-SAGE of L17 (also edGNN L16, R-GCN with inverse relations L15, reverse MP L08) | **Existing method** |
| Dir-SAGE-G | Dir-SAGE + node-wise masked-softmax mixing of self/in/out channels (ACM-style, L21) | **Incremental architectural adaptation** (existing mechanism in a different channel setting) |
| RA-DirSAGE | Dir-SAGE-G whose gate also takes label-free, direction-specific neighbourhood proxies (log-degree, input-space cosine similarity) | **Incremental architectural adaptation**; potentially novel *combination*, with insufficient evidence for a stronger claim |

## 2. Novelty matrix (updated)

| # | Dimension | Closest prior work | Category |
|---|---|---|---|
| N1 | Separate in/out aggregation | L15, L16, L17, L08, L42 | Existing method |
| N2 | Separate self channel | L13, L17, L22 | Existing method |
| N3 | Node-wise adaptive channel mixing | L21 (ACM), L37 (Mowst, expert level), L23 | Existing method in a different setting |
| N4 | N3 over direction channels | L17 + L21 | Incremental architectural adaptation |
| N5 | Masking of empty direction channels in the gate | L17 (implicit zero aggregation) | Incremental (engineering detail) |
| N6 | Degree as a conditioning signal | L38 (Tail-GNN), DEMO-Net (cited in L38) | Existing method in a different setting |
| N7 | Feature similarity as a reliability signal | L33 (GNNGuard, hidden-state cosine, edge-level), L34 (SimP-GCN), L35 (CARE-GNN, label-aware), L43 | Existing method in a different setting |
| N8 | Dispersion as a gating signal | L37 (logit dispersion) | Existing method in a different setting (optional in our design) |
| N9 | **Label-free, direction-specific proxies conditioning a node-wise self/in/out gate** | none found with this exact form | **Potentially novel combination; insufficient evidence** (limited search; ACM's exact gate inputs not read) |
| N10 | Reliability-input vs reliability-gate control (C7) | general ablation practice | Experimental contribution |
| N11 | Inference-time directed perturbation (deletion; in/out-degree-preserving rewiring) on Elliptic | L10 (undirected edge shuffling at training time); L33/L40 (adversarial robustness on citation graphs) | Methodological contribution (incremental) |
| N12 | Combining temporal shift with structural perturbation on a directed financial graph | L10 (temporal + shuffle, undirected) | Experimental contribution |
| N13 | Test-locked protocol; time-step bootstrap; hierarchical seed/realisation handling | L25, L26, L31 | Methodological contribution |
| N14 | Gate behaviour under perturbation and over time (descriptive) | L21 analyses mixing weights on generic benchmarks | Potentially novel (descriptive, domain-specific) |

## 3. Answers to the seven questions

1. **Has RA-DirSAGE been proposed in the same mathematical form?** Not in any work found. No searched paper feeds
   label-free degree and similarity descriptors per direction into a node-wise softmax gate over separate
   self/in/out transforms. The search was targeted, not exhaustive (no Scopus or IEEE Xplore full-text search), and
   ACM-GNN's (L21) exact gate inputs were not read. **Absence is not established.**
2. **Is it an existing model under a new name?** No single existing model matches it. However, **every component
   exists**:
   - the channel structure: Dir-SAGE (L17);
   - node-wise channel mixing: ACM (L21);
   - similarity or degree used as reliability signals: GNNGuard (L33), SimP-GCN (L34), Tail-GNN (L38), Mowst (L37).
   It is a **recombination**.
3. **Is the architectural difference defensible?** Only narrowly. It conditions *channel-level, direction-specific*
   reliance on *explicit, label-free* descriptors. GNNGuard weights edges, Mowst gates whole experts, and ACM mixes
   frequency channels. That is a real but small difference.
4. **Is it an incremental architectural contribution?** Yes, at most. It must be presented as such.
5. **Does the originality come mainly from the experimental protocol?** Yes. The stronger contribution is the
   controlled question:
   - real vs rewired topology;
   - direction;
   - gating;
   - reliability-in-gate vs reliability-as-input;
   - inference-time structural perturbation crossed with temporal shift on a directed financial graph;
   - all under a test-locked protocol with step-level statistics.
6. **How does this complement Maganti 2026 (L10)?** L10 (a preprint) reports that, under its protocol, RF beats all
   GNNs and that shuffled edges beat the real graph. Its setting:
   - undirected graphs, with training-time shuffling;
   - F1 as the primary metric;
   - a row-level bootstrap.

   This study:
   - (i) tests whether the topology finding **replicates** under a different protocol: directed graphs, a
     degree-preserving rewiring control (E2-TOPO), AP, and step-level CIs;
   - (ii) separates training-time topology utility (RQ1) from inference-time robustness (RQ4);
   - (iii) tests whether a model that can **down-weight neighbourhood channels per node** reduces any harm (RQ3–RQ4).

   A non-replication would also be informative.
7. **Contribution claims safe for a strong conference paper** (wording to be adjusted to the results):
   - "We present a test-locked, controlled evaluation of directional and gated message passing for illicit
     transaction classification on Elliptic, separating local features, precomputed neighbourhood features,
     real vs degree-preserving rewired topology, edge direction, and adaptive fusion."
   - "We evaluate a reliability-conditioned variant of directional gating (RA-DirSAGE), an incremental combination
     of Dir-SAGE and node-wise channel mixing conditioned on label-free neighbourhood descriptors, against a control
     that supplies the same descriptors as input features."
   - "We introduce an inference-time structural perturbation protocol (directed edge deletion, in/out-degree-
     preserving rewiring) and report robustness jointly with temporal degradation, using step-level paired
     bootstrap inference."
   - "We report negative results where present."

   **Not safe:**
   - "first", "novel architecture", "state of the art";
   - "solves harmful topology";
   - "reliability" presented as validated;
   - entity-disjoint or real-time generalisation;
   - causal readings of gate weights.

## 4. Fallback if novelty proves weaker (decision for the user)

If ACM-GNN's (L21) gate turns out to take node descriptors as inputs, or a closer method appears, then:

- **Closest method:** "ACM-style mixing over direction channels with descriptor inputs".
- **Differences to show:** the direction channels, the specific label-free proxies, the masking, and the application and evaluation setting.
- **Alternative framing:** "a controlled adaptation of [closest method] to directed transaction graphs". The
  architecture is held fixed and the contribution rests on N10–N14.
- No further architectural invention is planned without user approval.

## 4a. Phase 1-R1 contribution boundaries (D-41, approved by the user)

1. Reliability-conditioned directional aggregation as an incremental architectural adaptation.
2. A controlled evaluation of reliability-proxy placement (gate vs input: RA vs RI) and alignment (true vs shuffled:
   RA vs SP).
3. A structural robustness evaluation under synthetic graph perturbations (TX).
4. A feature-set sensitivity analysis (TX / LOCAL / FULL) motivated by documented future-information leakage (L09).

**Prohibited claims:**
- leakage-free evaluation, or complete elimination of dataset leakage;
- entity-disjoint generalisation;
- strict temporal generalisation;
- real-time AML detection;
- a first-ever architecture;
- state-of-the-art performance without comparable evidence;
- a causal interpretation of gate weights.

Chronological results are described as *chronological partition performance on the published Elliptic benchmark*.
Comparisons with published Elliptic numbers (L01, L10, L32) are context only. Those works use LOCAL/FULL-type
features, other splits, or both.

## 5. Open uncertainties
- **Resolved in Phase 1 (full text read):**
  - ACM-GNN's (L21) gate takes only channel representations (sigmoid scores, W_Mix, temperature). It does not take
    exogenous node descriptors, so the RA-DirSAGE difference stands.
  - Mowst's (L37) gate is driven by the weak expert's prediction dispersion only.
  - GNNGuard (L33) uses dynamic, edge-level, hidden-space cosine similarity.
  - L10 symmetrises edges, and its shuffle keeps the edge count with random endpoints (not degree-preserving, §7.6).
    The protocol of its shuffle ablation is not restated in §7.6: the original-graph F1 there (0.290) is close to its
    transductive figure (0.294), not to the strict-inductive 0.689.
  - L09's mechanisms are documented in LEAKAGE_PAPER_ASSESSMENT.
- **Still open:** SimP-GCN (L34) and DEDGAT (L42) are at abstract or snippet level only.
- **New in Phase 1:** L09 affects the *empirical* contribution. Topology and direction findings concern a benchmark
  whose local features contain look-ahead address aggregates (T28, T31). The contribution wording must reflect D-37.
- The architectural verdict is unchanged: an incremental recombination; no "first" or "novel architecture" claims.
