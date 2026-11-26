# Leakage Paper Assessment: Šafář et al. 2026 (L09)

Status: **ASSESSMENT COMPLETE; D-37 DECIDED (Phase 1-R1); real-data checks added in Phase 2 (§11).** Written in Phase 1;
clarified in Phase 1-R1 (§0, §4, §9).

## 0. Mechanism-by-mechanism status after Phase 1-R1

| Mechanism | Our handling | Resolved? |
|---|---|---|
| **M1** dataset-wide z-score | fold-local re-standardisation (mandatory, R4) | **Removed exactly, under the assumptions A1–A5 of §4.** Not claimed unconditionally. |
| **M2** future address aggregates (Features 23–94) | excluded from the primary **TX** feature set (Features 2–22) | **Targeted for the primary analyses only.** TX addresses only this reported feature-construction mechanism. LOCAL and FULL (secondary) still contain it. TX is not called leakage-free. |
| **M3** address/entity overlap across splits | none possible: the anonymised release has no entity identifiers | **Not resolved.** Chronological splitting, bootstrap resampling and feature removal do not solve it. Label coupling through entities remains even in TX. No entity-disjoint claim. |
| **M4** truncated per-snapshot neighbourhoods | stated as a research limitation | **Not resolved.** Synthetic edge deletion (P1) is not a validated simulation of this mechanism. |


**Source.** M. Šafář, J. Pluskal, V. Veselý, O. Ryšavý, "The enemy of reproducibility is opacity: What's inside
the Elliptic bitcoin dataset (and why it is wrong)", *Forensic Science International: Digital Investigation* 57
(2026) 302124, DFRWS USA 2026. DOI 10.1016/j.fsidi.2026.302124. The article is open access under CC BY-NC-ND (page 1).

**How it was read.** The PDF was obtained legally in Phase 0-R1 from the authors' institutional repository (VUT FIT).
In Phase 1 the text was extracted with `pypdf` 7.1.1 (installed in the project venv, approved by the user). All 8 pages
were extracted and read in full. The PDF and the extracted text are kept outside the repository and are not
redistributed. The authors' companion repository (github.com/nesfit/DeanonymizedEllipticBitcoinDataset, README) was
read for the per-feature mapping. It contains feature semantics only, no data.

**Rule used below.** "Reported" means stated in the paper, with a page and section reference. "Our analysis" marks
inferences that the paper does not state. No mechanism that the paper does not report is presented as a finding.

---

## 1. What is the exact leakage mechanism?

The paper reports three leakage mechanisms and one related design problem.

| ID | Mechanism (reported) | Where | Kapoor & Narayanan category (as given in the paper) |
|---|---|---|---|
| **M1** | **Dataset-wide normalisation.** The released feature values are z-scores computed with the mean and standard deviation of the *entire* dataset, not of the training split. | §3.2 "Feature Anonymization", p. 3; §4.1, p. 4 | pre-processing on training and test sets |
| **M2** | **Temporal (look-ahead) leakage.** Only the first 21 "local" features are scoped to the transaction itself. The remaining local features are aggregates of the input and output **addresses**: total received and sent, balance, number of incoming and outgoing transactions, address lifetime. They are computed once, at a single reference time *t_f* (block height 575,059), which lies **after the end of the test period**. Training and validation transactions therefore encode address activity from the future, including activity from test-split transactions. | §3.2, p. 3–4; §4.2, p. 4–5; Fig. 2 | temporal leakage |
| **M3** | **Non-independence of training and test samples.** The address-level aggregates are identical for every transaction that touches the same address. Addresses recur across snapshots and **across the training, validation and test splits**. Labels are inherited from the input addresses' entity labels, so features *and* targets are coupled through shared entities. Models can partly "re-identify" addresses instead of generalising to unseen actors. | §4.3, p. 5; Fig. 3 | non-independence between training and test samples |
| M4 | **Truncated neighbourhoods** (not classified as leakage). Each time step holds only transactions from a < 3 h window, so some non-coinbase transactions have no in-edges and others have only part of their inputs. | §4.4, p. 5; Fig. 4 | n/a |

Related facts reported in §3.2 (p. 4): the 72 aggregated neighbourhood features aggregate volume, block height, fee, and
the number of inputs and outputs of predecessor and successor transactions. They are computed "from all neighboring
transactions available at the time of Elliptic dataset construction", not only from transactions in the release.

Per-feature mapping (companion repository README): Feature 1 = time step; Features 2–22 = transaction-scoped (the
meanings of 4, 8 and 16 were not recovered); **Features 23–94 = address-level aggregates "relative to a single fixed
reference point in time: Bitcoin block height 575,059"**; Features 95–166 = aggregated neighbourhood features.

**What the paper does not report (in the text read).**
- No count of addresses shared between the splits.
- No re-training experiment that measures how much performance is inflated.

The evidence is the reverse engineering, validated by exact end-to-end reconstruction of the features (§3.2,
"Validation", p. 4), together with the mechanism argument. **Neither the size of the overlap nor the size of the
inflation is known.**

## 2. Which Elliptic version or dataset was examined?

The Kaggle release `ellipticco/elliptic-data-set` (footnote 5, p. 1), which is the release this project plans to use.

- 203,769 transactions; 234,355 directed edges; 46,564 labelled transactions (§3, p. 2).
- 49 time steps covering 2016-01-01 to 2017-10-02 (§3, p. 3).
- 166 features: 94 local and 72 aggregated (§3.1, p. 3).

## 3. Which train/test protocols are affected?

The paper analyses the standard temporal 70:30 split of Weber et al. (L01): **train on steps 1–34, test on 35–49**.
It states: "we assume the same dataset split in our analysis" (§3, p. 3). The abstract refers to "commonly used
training and testing splits".

Our analysis of how the mechanisms carry over:
- **M2 and M3** are properties of the released feature vectors themselves. They therefore affect **every** split of
  those features: random, temporal or rolling-origin.
- **M1** affects every use of the released normalised values. Whether it matters depends on the preprocessing (§4).

## 4. Is a transaction-level chronological split affected?

**Yes.** The paper's analysis is exactly the transaction-level chronological split.

- Chronological ordering does not prevent M2. The leaking information is *inside* the feature vectors: for the
  address-level features the observation time is t_x = t_f > t_y (§4.2, p. 5, Eq. 1).
- Chronological ordering does not prevent M3. The same addresses appear before and after the split boundary
  (§4.3, Fig. 3).
- Our folds F1–F3 and the locked test range 35–49 therefore **inherit M2 and M3**. This holds for the LOCAL and FULL
  feature sets alike.

**M1 and fold-local re-standardisation (our analysis, not from the paper; conditional result).**

*Assumptions:*
- **A1** The release transformed each feature j by an affine map g_j(x) = a_j·x + b_j with a_j ≠ 0. The global
  z-score is a_j = 1/σ_all,j and b_j = −μ_all,j/σ_all,j (reported in L09 §3.2).
- **A2** No clipping, winsorising or other non-linear preprocessing was applied.
- **A3** No information-destroying rounding or quantisation beyond floating-point precision.
- **A4** The same transform g_j was applied to every row (all time steps and splits).
- **A5** The feature has non-zero variance in the training fold, or a constant feature is handled explicitly.

*Derivation.* Let T be the training-fold rows, and let m_T(·) and s_T(·) be the training mean and standard deviation.
For y = a x + b:
- m_T(y) = a·m_T(x) + b;
- s_T(y) = |a|·s_T(x).

Therefore:

```
(y − m_T(y)) / s_T(y) = (a x + b − a m_T(x) − b) / (|a| s_T(x)) = sign(a) · (x − m_T(x)) / s_T(x)
```

For the z-score, a = 1/σ_all > 0, so sign(a) = +1. Fold-local standardisation of the released values then equals
fold-local standardisation of the original values, and μ_all and σ_all cancel exactly, up to floating-point rounding.

*When an assumption fails:*
- If A2 or A3 fails (clipping, rounding), the composition is no longer affine and the equality breaks.
- If A4 fails, different rows had different (a, b).
- If A5 fails (s_T(x) = 0), both sides are undefined. Policy: a feature that is constant in the training fold is
  mapped to 0 and flagged in the Phase 2 report (it carries no training information).
- With a < 0 the result is only sign-flipped, which is irrelevant for linear and neural models; it does not occur for
  z-scores.
- Tree models (RF, XGBoost) are invariant to strictly monotone per-feature maps, so they are unaffected by M1 under
  A1–A4 even without re-standardisation.

*Verification.* `tests/unit/test_r1_protocol.py` checks on synthetic data that a global z-score followed by fold-local
z-scoring equals direct fold-local z-scoring within 1e-10. It also shows that the equivalence **fails** when clipping or
coarse rounding is inserted, and that a constant feature is handled explicitly.

**Conclusion.** M1 is removed for our inputs **if A1–A5 hold**. A1–A3 rest on L09's report. They cannot be fully
verified from the release, because the raw values are unknown. Phase 2 checks the visible consequences: zero mean and
unit variance over the whole dataset, and no visible clipping boundaries.

## 5. Is there leakage from feature construction?

**Yes: M2 is leakage from feature construction** (§4.2).

| Feature set | Composition | Contains M2 | Contains forward information |
|---|---|---|---|
| **LOCAL** (93) | Features 2–22: 21 transaction-scoped features. Features 23–94: 72 address-level aggregates at t_f. | **yes** (72 of 93 features) | yes, via address activity up to t_f |
| **FULL** (165) | LOCAL plus features 95–166: 72 neighbourhood aggregates | **yes** | yes (successor transactions; neighbours outside the release, p. 4) |

The index mapping is taken from the companion repository and must be verified against the CSV column order in Phase 2.

## 6. Is address or entity overlap actually reported?

**Qualitatively yes, quantitatively no.**
- The paper states that addresses "appear in multiple temporal snapshots and are shared across the training,
  validation, and test splits (see Fig. 3)" (§4.3, p. 5), from its identification of all transactions.
- It reports no overlap statistic: no number of shared addresses and no fraction of affected test transactions.

Phase 0-R1 listed address overlap as an *unverified* risk (T21). It is now a **reported mechanism with unknown
magnitude**.

## 7. Can the leakage be audited from the anonymous Elliptic CSV files?

**Not directly.**
- The CSVs contain no address or entity identifiers (§3, p. 3: the entity mapping is not released).
- The authors needed a public de-anonymisation mapping covering about 99.5% of transactions (footnote 11, p. 3), plus
  blockchain data from the Blockbook API (§3.2).
- The paper itself treats the transaction mapping as a derivative artifact of the dataset and does not redistribute it
  (§6, p. 7).
- Using such a mapping is **outside the approved scope** of this project and raises licence (NoDerivatives) and
  ethics questions, so it is **not proposed**.

What *could* be measured from the CSVs (our analysis; weak, indirect):
- **Exact-duplicate address sub-vectors.** Count transactions in different time steps that share an identical
  input-side address block (features 23–58) or output-side block (features 59–94). This is a heuristic indicator of
  shared addresses.
  - It is neither necessary nor sufficient: aggregates over several addresses rarely coincide, and distinct addresses
    can collide.
  - Across the train/test boundary it would read **test-period features** (not labels). That needs explicit user
    permission under the test lock (RESEARCH_PROTOCOL §5 allows only structural integrity checks and aggregate label
    counts before Phase 9).
- **M2 cannot be measured from the CSVs at all.** It would need address activity timestamps.

## 8. Which mitigations does the paper propose?

From §5 (p. 6–7) and §6 (p. 7):
1. Fit normalisation on the training split only.
2. Use **time-scoped address features**, computed as of the transaction's own time or with a fixed delay (§5; footnote 14).
3. Sample neighbourhoods by **hop distance** and release the hop metadata, instead of time-window snapshots.
4. Keep the splits **disconnected even after adding address nodes**: no address may appear in both training and test
   (Fig. 5).
5. Evaluate on an **independent test set** that shares no addresses with Elliptic or with the x-hop neighbourhoods of
   its transactions (§6).
6. The authors release a GPL-3 tool (BitcoinTxSubgraphBuilder) that builds such a dataset from blockchain data and
   labels (§5.2).

Mitigations 2–6 require rebuilding the dataset from raw blockchain data. That is **not feasible within the approved
scope**: no blockchain node, no new labels, and licence restrictions on derived datasets.

## 9. Which changes to our protocol are required?

The protocol is **not changed unilaterally**. These are proposals for the user (DECISION_LOG D-37).

**Decision (Phase 1-R1, D-37).** The user accepted option B with one change: **TX becomes the primary feature set**,
not a secondary sensitivity analysis. R1–R4 are approved. LOCAL and FULL remain secondary benchmark sets (RQ6). The
table below is kept as the record of the Phase 1 proposal.

**Assessment (Phase 1).**
- The pipeline itself introduces no leakage. Folds are disjoint, scalers and proxies are fold-scoped, and the test
  period is locked.
- However, the **released features** contain look-ahead information (M2) and entity coupling (M3) that no
  chronological protocol on these features can remove.
- This **invalidates any interpretation of our chronological evaluation as temporal or unseen-entity generalisation**,
  which is central to the planned framing ("under temporal distribution shift").

This is classified as a **critical validity issue for the temporal claims**. Phase 2 readiness is therefore BLOCKED
until the user decides.

**Minimum changes (recommended in every option):**
- **R1 Claim scope.** State that results describe a *chronological benchmark split of the released Elliptic features,
  which contain address-level aggregates computed after the test period and addresses shared across splits (L09)*.
  - No claims about deployment, real-time detection, unseen actors, or true temporal generalisation.
  - Absolute scores are not deployment estimates.
- **R2 RQ5 framing.** Make RQ5 a descriptive analysis of performance across the chronological test window.
  - Feature-shift measures computed on t_f-based features do not represent the information available at prediction
    time.
  - Interpretations of the post-43 drop are limited accordingly.
- **R3 Threats.** Update T21 to a reported mechanism of unknown size. Add T28 (look-ahead address features),
  T29 (truncated neighbourhoods and the degree proxies), T30 (dataset-wide normalisation, neutralised by fold
  re-standardisation) and T31 (leakage may favour some model families, biasing relative rankings).
  *Applied in THREATS_TO_VALIDITY.md as risk documentation; no protocol change.*
- **R4** Keep fold-train re-standardisation mandatory (D-06). It removes M1 (§4).

**Options for the feature-set question (D-37):**

| Option | Content | Budget | Effect |
|---|---|---|---|
| A (minimal) | R1–R4 only | +0 fits (225) | honest scope; M2 and M3 remain in every result |
| **B (recommended)** | A plus a pre-registered **leakage-sensitivity feature set `TX`**: features 2–22 (21 transaction-scoped; no address-level aggregates, no time step). Evaluated for rf, xgb, mlp, sage, dirsage, dirsage_g and ra_dirsage on F3 with inherited configurations, 5 seeds. Secondary analysis, outside the PF family. | +35 fits (260); +35 clean Phase 9 evaluations | removes M2 and the feature channel of M3; tests whether topology and direction help when address aggregates are absent (relevant to RQ1–RQ3); label-level entity coupling remains |
| C | B, with `TX` as a *primary* feature set (the PF family re-defined on TX) | +35 to +60 fits | stronger claims, but a larger protocol change that needs new pre-registration |
| D | Rebuild a leakage-resistant dataset with the authors' tool | out of scope | needs a blockchain node and new labels; licence restrictions |

The `TX` indices (2–22) come from the companion repository. They must be verified against the CSV header and
feature distributions in Phase 2 before they are frozen. Unknown features 4, 8 and 16 are kept, because the paper
classifies them as transaction-scoped (§3.2, p. 3).

## 10. Which academic claims must be limited?

- No "temporal generalisation" in a deployment sense, no "early" or "real-time detection", no "detection of unseen
  actors or entities".
- No comparison of absolute scores with deployment needs. Literature numbers (L01, L10 and others) come from the same
  leaky features and splits: context only.
- Topology, direction and reliability findings are findings **about this benchmark graph**. Because of M4, in-degree
  partly measures snapshot truncation. The degree proxies d_in and d_out are described as properties of the released
  graph, not of the transaction flow.
- Robustness (RQ4) results concern perturbations of the benchmark graph, not real-world graph corruption.
- The paper's threats section must cite L09 and state M1–M4 with their verification level, and say that their size is
  unknown.
- Any ranking of model families carries the T31 caveat: a model that exploits address-level aggregates may rank higher
  because of M2/M3.

## 11. Phase 2: checks against the real release

| Mechanism | What the real files show | Status |
|---|---|---|
| **M1** dataset-wide z-score | On development rows only, the feature means reach \|0.58\| and the SDs range from 0.24 to 1.22, so the values are not standardised on the development subset. This is **consistent with** a dataset-wide transform but **not proof**: means and SDs alone cannot establish it. Assumptions A1–A3 remain unverifiable without raw values. The count features (5, 6, 7, 15) lie exactly on integer lattices, which is evidence of an affine transform without rounding (A1, A3) for those columns. | Fold-local re-standardisation stays mandatory. No scaler fitted in Phase 2. |
| **M2** future address aggregates | Verified mapping: CSV columns 23–94 = Features 23–94. TX (columns 2–22) excludes them (`feature_mapping.json`). | Targeted for primary analyses; TX is **not** leakage-free. |
| **M3** entity overlap | The release has exactly three files. The features file holds txId, the time step and 165 anonymised numbers; classes and edges hold transaction IDs only. **There are no address IDs, entity IDs or entity-membership fields.** Unique transaction IDs say nothing about entity independence. | **NOT_AUDITABLE_FROM_RELEASED_DATA** |
| **M4** truncated neighbourhoods | Kaggle: each step is "a single connected component of transactions that appeared on the blockchain within less than three hours"; no cross-step edges (verified: 0). In development, 25.5% of transactions have no in-edges and 17.6% no out-edges, while 0 are isolated. The data cannot separate truncation from genuine flow structure. | Research limitation; graph construction is deferred to Phase 3. |

## Unresolved risks

- The magnitude of M2 and M3 is unknown, and the CSVs do not allow it to be measured.
- The TX index mapping still needs verification (Phase 2).
- Even with TX as the primary set, label coupling through entities remains (§4.3).
- Because the authors identified all transactions (§3.2), the dataset is effectively de-anonymisable. This is an
  ethics consideration for any appendix that discusses individual transactions: none is planned.
