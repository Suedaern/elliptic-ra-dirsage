# Literature Review (Phase 0.2)

Status: **DRAFT** (revised in Phase 0-R1 and Phase 1). Search dates: 2026-11-25 (Phase 0 and Phase 0-R1). Phase 1 (2026-11-26): full-text methodological verification of L01, L09, L10, L17, L21, L32, L33 and L37 (no new sources added).

## Method and verification levels

Sources were found by web search and, for the most important ones, by reading the paper text
(arXiv / ar5iv HTML). Each entry carries a verification level:

- **V-FULL**: paper text read; the facts listed here come from the paper. In Phase 1 the PDFs (arXiv, or the authors' repository for L09) were extracted with `pypdf` and the method and experiment sections were read. PDFs and extracted text are kept outside the repository.
- **V-META**: title, authors, venue and DOI/arXiv ID confirmed from the publisher, arXiv or an index;
  content details come from the abstract or a search summary only.
- **V-SECONDARY**: identified only through citations in another paper; must be checked before citing.
- **PARTIAL**: bibliographic record found, but the full text could not be accessed (HTTP 403).

Nothing here was filled in from memory without a source. Entries with no verifiable DOI show the arXiv ID
or the publisher URL. Gaps are written as "not verified".

**Counts (recounted in Phase 1 from the entry tags).** 44 sources: 9 V-FULL, 32 V-META, 2 V-SECONDARY (L20, L24), 1 PARTIAL (L12). Phase 1 upgraded L09, L10, L21, L32, L33 and L37 from V-META to V-FULL; L01 and L17 were re-checked. The Phase 0 report stated 25/3/3 for 31 sources; the tag-based recount for those 31 is 27 V-FULL/V-META, 2 V-SECONDARY, 2 PARTIAL (see ERRATA E-02).

---

## A. Elliptic dataset and financial graph learning

### L01. Weber et al., 2019 [V-FULL]
- **Title:** Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics
- **Authors (confirmed from the PDF in Phase 1):** Mark Weber, Giacomo Domeniconi, Jie Chen, Daniel Karl I. Weidele, Claudio Bellei, Tom Robinson, Charles E. Leiserson
- **Venue:** KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591. <https://arxiv.org/abs/1908.02591>
- **Dataset:** Introduces Elliptic: about 203k nodes, 234k directed edges, 166 features.
- **Facts read in the text:**
  - "The first 94 features represent local information about the transaction", and **the time step is included in these 94**.
  - The remaining 72 features are "obtained by aggregating transaction information one-hop backward/forward from the center node" (max, min, std, correlation coefficients).
  - 49 time steps, about two weeks apart. Each time step is a connected component of transactions that appeared within less than three hours of each other. **"there are no edges connecting different time steps."**
  - The abstract mentions features "based on non-public data", while §2.1 says features use "only publicly available information". The paper does not reconcile these.
- **Protocol:** 70:30 temporal split; train on steps 1–34, test on 35–49. Metric: illicit F1/precision/recall. Single run, no validation protocol described.
- **Findings:** Random Forest on all features (AF) is best (illicit F1 0.788; 0.796 with GCN embeddings). GCN F1 0.628, Skip-GCN 0.705, EvolveGCN 0.720. LF (94 local) is worse than AF for RF (0.694).
  - A dark market closure at **time step 43** makes all methods perform poorly afterwards.
- **Limitations:** single run, no confidence intervals, no validation set described, threshold not described. Table 2's "GCN" row equals Table 1's Skip-GCN row (unexplained).
- **Relevance:** benchmark origin; defines the feature split, the temporal split and the post-43 regime change used in our design.

### L02. Pareja et al., 2020 [V-META]
- **Title:** EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs
- **Venue:** AAAI 2020, 34(04):5363–5370. DOI 10.1609/aaai.v34i04.5984
- **Model:** RNN-evolved GCN weights. **Dataset:** Elliptic, among others.
- **Relevance:** temporal GNN on Elliptic. Temporal GNNs are out of scope here (§7 of the master instruction); cited for context.

### L03. Alarab, Prakoonwit & Nacer, 2020 [V-META]
- **Title:** Competence of graph convolutional networks for anti-money laundering in Bitcoin blockchain
- **Venue:** ICMLT 2020, ACM ICPS, pp. 23–27. DOI 10.1145/3409073.3409080
- **Relevance:** GCN variants on Elliptic. Details of its protocol are not verified.

### L04. Vassallo, Vella & Ellul, 2021 [V-META; Elliptic use V-SECONDARY]
- **Title:** Application of Gradient Boosting Algorithms for Anti-money Laundering in Cryptocurrencies
- **Venue:** SN Computer Science 2, 143. DOI 10.1007/s42979-021-00558-z
- **Findings (abstract):** gradient-boosted trees (incl. adapted XGBoost, ASXGB) outperform Random Forest at the transaction level. Its use of Elliptic is confirmed only by a secondary survey.
- **Relevance:** supports XGBoost as a strong tabular baseline.

### L05. Elmougy & Liu, 2023 [V-META]
- **Title:** Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics
- **Venue:** KDD 2023. DOI 10.1145/3580305.3599803. arXiv:2306.06108
- **Dataset:** Elliptic++ (adds about 822k wallet addresses). Models: RF, LR, MLP, LSTM, ensembles.
- **Relevance:** extended dataset; RF remains strong. We do **not** use Elliptic++ (out of scope).

### L06. Bellei et al., 2024 [V-META]
- **Title:** The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset
- **Venue:** KDD Workshop on Machine Learning in Finance (KDD MLF '24). arXiv:2404.19109
- **Relevance:** subgraph-level successor dataset; context only.

### L07. Altman et al., 2023 [V-META]
- **Title:** Realistic Synthetic Financial Transactions for Anti-Money Laundering Models
- **Venue:** NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.16424
- **Relevance:** synthetic AML graphs with ground truth; GNN and GBT baselines. A possible external-validity dataset (not in scope).

### L08. Egressy et al., 2024 [V-META]
- **Title:** Provably Powerful Graph Neural Networks for Directed Multigraphs
- **Venue:** AAAI 2024. arXiv:2306.11586
- **Model:** adds reverse message passing (separate in/out aggregation), port numbering and ego IDs to MPNNs.
- **Findings (abstract/summary):** large minority-class F1 gains on synthetic AML data. Reverse MP plus port numbering gives most of the gain.
- **Relevance:** **direction-aware message passing is already established for AML graphs.** Directly limits our novelty claim for C1.

### L09. Šafář, Pluskal, Veselý & Ryšavý, 2026 [V-FULL; full text read in Phase 1]
- **Title:** The Enemy of Reproducibility is Opacity: What's Inside the Elliptic Bitcoin Dataset (and Why It Is Wrong)
- **Venue:** DFRWS USA 2026; Forensic Science International: Digital Investigation 57 (2026) 302124. **DOI 10.1016/j.fsidi.2026.302124** (confirmed from the article's first page). Open access, CC BY-NC-ND.
- **Facts read in the text** (details and page references in LEAKAGE_PAPER_ASSESSMENT):
  - The released features are z-scores with dataset-wide statistics (§3.2, §4.1).
  - Only the first 21 local features are transaction-scoped. The other local features are address-level aggregates
    computed at block 575,059, after the test period: look-ahead leakage (§3.2, §4.2).
  - Addresses recur across the training, validation and test splits, and labels are inherited from entities:
    non-independence (§4.3).
  - Per-step neighbourhoods are truncated (§4.4).
  - Semantics were recovered for 91/94 local and 60/72 aggregated features. All transactions were identified.
  - The paper gives no overlap statistic and no re-training experiment that measures inflation.
- **Companion repository:** github.com/nesfit/DeanonymizedEllipticBitcoinDataset (feature semantics only, no data).
  It gives Features 2–22 as transaction-scoped and 23–94 as address-level, at block 575,059.
- **Relevance: decisive for validity.** It limits the temporal claims of any study on the released features,
  including this one (T21, T28–T31; D-37).

### L10. Maganti, 2026 [V-FULL, preprint, not peer-reviewed; methods read in Phase 1]
- **Title:** When Graph Structure Becomes a Liability: A Critical Re-Evaluation of Graph Neural Networks for Bitcoin Fraud Detection under Temporal Distribution Shift
- **Venue:** arXiv:2604.19514 (April 2026)
- **Protocol (partly from a model summary of the HTML):** train on steps 1–34, test on 35–49. Edges symmetrised. Strict inductive versus transductive. 10 seeds. Bootstrap CIs over test rows. Welch t-tests.
- **Findings (abstract):**
  - RF on raw features: F1 0.821, ahead of all GNNs. GraphSAGE: 0.689 ± 0.017 (inductive).
  - Transductive versus inductive gap: 39.5 F1 points.
  - **Shuffled edges beat the real graph** by 8.9 F1 points.
  - All models collapse after step 42.
- **Methods read in the text (Phase 1):**
  - Edges are treated as undirected ("following prior work").
  - Strict inductive protocol: the encoder is trained on the step ≤ 34 subgraph; 10 seeds.
  - 95% bootstrap CIs from 10,000 resamples of the **test-set rows**.
  - The shuffle ablation (§7.6, Table 9) uses "identical count, random endpoints": not degree-preserving.
    - Its original-graph GraphSAGE F1 is 0.290, close to the paper's transductive figure (0.294), not the
      strict-inductive 0.689.
    - The ablation's protocol is not restated in §7.6, so it is unverified whether the shuffle result holds under the
      strict-inductive protocol.
- **Limitations:** single dataset, undirected only, F1 as the primary metric, row-level bootstrap (ignores temporal
  dependence). Uses the same released features that L09 analyses.
- **Relevance: very high.** It already covers part of our C2 (edge shuffling) and C3 (temporal shift). Our study must position itself against it: directed and degree-preserving randomisation, AP as primary metric, temporal block statistics, gating.

### L11. Duy, Chien, Dev & Nijsse, 2026 [V-META]
- **Title:** Normalisation and Initialisation Strategies for Graph Neural Networks in Blockchain Anomaly Detection
- **Venue:** EANN 2026, Springer, pp. 313–326. DOI 10.1007/978-3-032-31141-2_22. arXiv:2602.23599
- **Protocol:** 29/10/10 time-step split. Edges symmetrised. Unknown nodes kept for message passing. Optuna (100 trials, validation AUPRC). Weighted BCE.
- **Findings:** GraphSAGE + Xavier: test AUPRC 0.668. Effects depend on the architecture.
- **Relevance:** recent precedent for AUPRC as primary metric, validation-based tuning, and unknown nodes kept for message passing.

### L12. "Revisiting Elliptic++ for Bitcoin Forensics: Feature Reconstruction and Leakage-Resistant Evaluation", 2026 [PARTIAL]
- arXiv:2611.04000. Authors not verified.
- **Content (search snippet):** reports future-information leakage in Elliptic++ address features.
- **Relevance:** supporting evidence on leakage. Must be read before citing.

## B. Core GNN architectures

### L13. Hamilton, Ying & Leskovec, 2017 [V-META]
- **Title:** Inductive Representation Learning on Large Graphs (GraphSAGE)
- **Venue:** NeurIPS 2017. arXiv:1706.02216
- **Relevance:** base architecture (mean aggregator, separate self/neighbour transforms).

### L14. Kipf & Welling, 2017 [V-META]
- **Title:** Semi-Supervised Classification with Graph Convolutional Networks
- **Venue:** ICLR 2017. arXiv:1609.02907
- **Relevance:** GCN baseline.

### L15. Schlichtkrull et al., 2018 [V-META]
- **Title:** Modeling Relational Data with Graph Convolutional Networks (R-GCN)
- **Venue:** ESWC 2018, LNCS 10843, pp. 593–607. DOI 10.1007/978-3-319-93417-4_38
- **Relevance:** relation-specific weights, with **inverse relations treated as separate types**. A directed edge plus its inverse gives in/out-specific weights, so this is a precursor of direction-aware aggregation.

### L16. Jaume et al., 2019 [V-META]
- **Title:** edGNN: a Simple and Powerful GNN for Directed Labeled Graphs
- **Venue:** ICLR 2019 workshop (RLGM). arXiv:1904.08745
- **Model (snippet):** separate weight matrices for incoming and outgoing neighbours in a GraphSAGE/GIN-style update.
- **Relevance:** **early direct precedent** for separate in/out aggregation.

### L17. Rossi et al., 2023 [V-FULL]
- **Title:** Edge Directionality Improves Learning on Heterophilic Graphs (Dir-GNN)
- **Venue:** LoG 2023, PMLR 231. arXiv:2305.10498
- **Model (read in the text):**
  - **Dir-SAGE:** `X' = σ(X Ω + D_out⁻¹ A X W_out + D_in⁻¹ Aᵀ X W_in)`, with a separate self matrix Ω.
  - A scalar α (convex combination of the two directions) is "learnable or tunable". In the experiments it is **grid-searched per dataset over {0, 0.5, 1}**; it is not node-specific.
  - Jumping knowledge is used.
- **Datasets:** heterophilic and homophilic benchmarks. No financial data.
- **Findings:** large gains on heterophilic graphs. Twice the parameters of the undirected counterpart. Many nodes have no in-edges (for example 62% on Chameleon).
- **Relevance: decisive.** Dir-SAGE is **identical in structure to this project's direction-aware reference model** (renamed Dir-SAGE in Phase 0-R1, D-02R). That reference model is therefore an existing method.

### L18. Gupta, Waghmare, Oberoi & Srivastava, 2025 [V-FULL, preprint]
- **Title:** Flow Matters: Directional and Expressive GNNs for Heterophilic Graphs
- **Venue:** arXiv:2509.00772
- **Model:** Poly / Dir-Poly. Feature-wise sigmoid gate and a per-layer interpolation coefficient. **No node-wise softmax over self/in/out channels.**
- **Findings:** direction helps only where direction is informative.
- **Relevance:** closest recent directional work; does not contain our gate.

### L19. Zhang et al., 2021 [V-META]
- **Title:** MagNet: A Neural Network for Directed Graphs
- **Venue:** NeurIPS 2021. arXiv:2102.11391
- **Relevance:** spectral directed GNN (magnetic Laplacian); alternative family, not used.

### L20. Tong et al., 2020 (DGCN arXiv:2004.13970; DiGCN, NeurIPS 2020) [V-SECONDARY]
- Spectral directed GCNs, cited via L18. Check before citing.

## C. Gating, adaptive aggregation and heterophily

### L21. Luan et al., 2022 [V-FULL; equations read in Phase 1]
- **Title:** Revisiting Heterophily for Graph Neural Networks (ACM-GNN)
- **Venue:** NeurIPS 2022. arXiv:2210.07606
- **Model (abstract):** **Adaptive Channel Mixing**, which mixes aggregation (low-pass), diversification (high-pass) and identity channels "adaptively, node-wisely and locally in each layer".
- **Equations read in the text (§4.2, p. 7; Appendix, p. 17):**
  - Per channel c ∈ {L, H, I}: α̃_c = Sigmoid(H_c W̃_c).
  - Mixing weights: [α_L, α_H, α_I] = Softmax(([α̃_L, α̃_H, α̃_I] / T) W_Mix), with T = 3 in the experiments and
    W_Mix ∈ R^{3×3}.
  - Output: H = ReLU(Σ_c diag(α_c) H_c).
  - A combined-feature variant (scores from [H_L ‖ H_H ‖ H_I]) shows no significant difference (Table 6).
  - Parameters per layer: 3F_{l−1}(F_l + 1) + 9.
- **Relevance: decisive for C1.** Node-wise mixing of an identity channel and neighbourhood channels already exists;
  Dir-SAGE-G applies it to direction channels. ACM's gate takes no exogenous node descriptors, which confirms the
  RA-DirSAGE difference (RELATED_METHODS_COMPARISON §2).

### L22. Zhu et al., 2020 [V-META]
- **Title:** Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs (H2GCN)
- **Venue:** NeurIPS 2020. arXiv:2006.11468
- **Relevance:** ego/neighbour embedding separation (the self channel).

### L23. Zhang et al., 2018 [V-META]
- **Title:** GaAN: Gated Attention Networks for Learning on Large and Spatiotemporal Graphs
- **Venue:** UAI 2018, PMLR R16. arXiv:1803.07294
- **Relevance:** learned soft gates over attention heads; gating precedent.

### L24. Li et al., 2016 [V-SECONDARY]
- **Title:** Gated Graph Sequence Neural Networks. arXiv:1511.05493 (ICLR 2016)
- Identified via L18. GRU-gated state updates; different from our channel gate.

## D. Evaluation, leakage, shift, imbalance, statistics

### L25. Shchur et al., 2018 [V-META]
- **Title:** Pitfalls of Graph Neural Network Evaluation
- **Venue:** NeurIPS 2018 R2L Workshop. arXiv:1811.05868
- **Relevance:** different splits change model rankings; simple models match complex ones with fair tuning. Supports our fairness and HPO-budget rules.

### L26. Kapoor & Narayanan, 2023 [V-META]
- **Title:** Leakage and the reproducibility crisis in machine-learning-based science
- **Venue:** Patterns 4(9):100804. DOI 10.1016/j.patter.2023.100804
- **Relevance:** leakage taxonomy, which our leakage checklist follows.

### L27. Gui et al., 2022 [V-META]
- **Title:** GOOD: A Graph Out-of-Distribution Benchmark
- **Venue:** NeurIPS 2022 Datasets and Benchmarks. arXiv:2206.08452
- **Relevance:** covariate shift versus concept shift, the vocabulary for RQ5.

### L28. Lin et al., 2017 [V-META]
- **Title:** Focal Loss for Dense Object Detection
- **Venue:** ICCV 2017, pp. 2980–2988. DOI 10.1109/ICCV.2017.324 (DOI from a secondary index; confirm on IEEE Xplore)
- **Relevance:** focal loss for RQ6.

### L29. Zhao, Zhang & Wang, 2021 [V-META]
- **Title:** GraphSMOTE: Imbalanced Node Classification on Graphs with Graph Neural Networks
- **Venue:** WSDM 2021, pp. 833–841. DOI 10.1145/3437963.3441720
- **Relevance:** graph imbalance context. SMOTE-style oversampling is excluded from the main GNN experiments.

### L30. Saito & Rehmsmeier, 2015 [V-META]
- **Title:** The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets
- **Venue:** PLOS ONE 10(3): e0118432. DOI 10.1371/journal.pone.0118432
- **Relevance:** justifies AP as the primary metric.

### L31. Künsch, 1989 [V-META]
- **Title:** The Jackknife and the Bootstrap for General Stationary Observations
- **Venue:** Annals of Statistics 17(3):1217–1241. DOI 10.1214/aos/1176347265
- **Relevance:** moving-block bootstrap for time-dependent evaluation units.

---

## E. Targeted review added in Phase 0-R1 (robustness, reliability, adaptive aggregation, fraud)

Search date: 2026-11-25. These sources are V-META unless marked. For most of them only abstracts, search summaries or snippets were read.

### L32. Tang, Hua, Gao, Zhao & Li, 2023 [V-FULL; setup read in Phase 1]
- **Title:** GADBench: Revisiting and Benchmarking Supervised Graph Anomaly Detection
- **Venue:** NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.12251
- **Dataset:** 10 datasets **including Elliptic** (confirmed from the repository's dataset list).
- **Finding:** tree ensembles with simple neighbourhood aggregation outperform GNNs built for graph anomaly detection.
- **Setup read in the text (Phase 1):**
  - Elliptic is listed with a 50% training ratio in the fully supervised setting (Table 3).
  - The text does not describe a temporal (time-step) split for Elliptic.
  - Metrics: AUROC, AUPRC (computed as average precision) and Rec@K. Ten random splits in the semi-supervised setting.
  - RF-Graph and XGB-Graph (trees with neighbour aggregation) lead most datasets.
- **Relevance:** independent support for strong tree baselines on Elliptic, which motivates RQ1. **Not directly
  comparable** to our chronological protocol.

### L33. Zhang & Zitnik, 2020 [V-FULL; method read in Phase 1]
- **Title:** GNNGuard: Defending Graph Neural Networks against Adversarial Attacks
- **Venue:** NeurIPS 2020. arXiv:2006.08149
- **Method (read in the text, §4.1–4.2):**
  - Per layer, cosine similarity of the hidden representations of incident nodes (Eq. 3), normalised into importance
    weights (Eq. 4).
  - Pruning when σ(c W) < P_0 (Eq. 5–6).
  - Layer-wise memory ω^k = β ω^{k−1} + (1 − β) α̂^k (Eq. 7).
- **Relevance:** closest prior work for **similarity-based reliability weighting**. Ours differs: input-space similarity, a channel-level direction gate, and evaluation under temporal shift.

### L34. Jin, Derr, Wang, Ma, Liu & Tang, 2021 [V-META]
- **Title:** Node Similarity Preserving Graph Convolutional Networks (SimP-GCN)
- **Venue:** WSDM 2021. DOI 10.1145/3437963.3441735. arXiv:2011.09643
- **Method:** adaptively balances graph structure and feature similarity. The exact node-wise mechanism was not read.
- **Relevance:** node-adaptive reliance on structure versus features.

### L35. Dou et al., 2020 [V-META]
- **Title:** Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters (CARE-GNN)
- **Venue:** CIKM 2020. DOI 10.1145/3340531.3411903. arXiv:2008.08692
- **Method:** **label-aware** similarity neighbour selector, RL-tuned thresholds, relation-wise aggregation.
- **Caveat:** the authors' repository lists errata (Table 2 similarity values).
- **Relevance:** fraud-domain neighbour reliability. Our proxies are deliberately label-free.

### L36. Liu, Ao, Qin, Chi, Feng, Yang & He, 2021 [V-META]
- **Title:** Pick and Choose: A GNN-based Imbalanced Learning Approach for Fraud Detection (PC-GNN)
- **Venue:** WWW 2021, pp. 3168–3177. DOI 10.1145/3442381.3449989
- **Relevance:** imbalance-aware neighbour selection in fraud graphs.

### L37. Zeng, Lyu, Hu, Xia & Luo, 2024 [V-FULL; method read in Phase 1]
- **Title:** Mixture of Weak & Strong Experts on Graphs (Mowst)
- **Venue:** ICLR 2024. arXiv:2311.05185
- **Method (read in the text, §2.1–2.5):**
  - A node-wise mixture of an MLP (weak) and a GNN (strong) expert.
  - Confidence C(p_v) = G(D(p_v)), where D is the dispersion (e.g. variance or negative entropy) of the **MLP's
    predicted distribution** and G is monotone and optionally learnable.
  - Mowst samples the MLP prediction with probability C (expected loss, Eq. 1).
  - Mowst\* uses the soft mixture C·p + (1 − C)·p′ (Eq. 3).
- **Relevance:** conceptually closest "neighbourhood-reliance gate". It is expert-level, not direction-channel-level.

### L38. Liu, Nguyen & Fang, 2021 [V-META]
- **Title:** Tail-GNN: Tail-Node Graph Neural Networks
- **Venue:** KDD 2021, pp. 1109–1119. DOI 10.1145/3447548.3467276
- **Relevance:** degree-conditioned neighbourhood handling for low-degree nodes; DEMO-Net is cited there as degree-specific.

### L39. Bo, Wang, Shi & Shen, 2021 [V-META]
- **Title:** Beyond Low-frequency Information in Graph Convolutional Networks (FAGCN)
- **Venue:** AAAI 2021, 35(5):3950–3957. DOI 10.1609/aaai.v35i5.16514
- **Method:** self-gating over low- and high-frequency signals during message passing.
- **Relevance:** adaptive filtering.

### L40. Jin, Ma, Liu, Tang, Wang & Tang, 2020 [V-META]
- **Title:** Graph Structure Learning for Robust Graph Neural Networks (Pro-GNN)
- **Venue:** KDD 2020. DOI 10.1145/3394486.3403049
- **Relevance:** structural robustness by structure learning. A heavier alternative, out of scope.

### L41. Zhu, Ponomareva, Han & Perozzi, 2021 [V-META]
- **Title:** Shift-Robust GNNs: Overcoming the Limitations of Localized Graph Training Data (SR-GNN)
- **Venue:** NeurIPS 2021. arXiv:2108.01099
- **Relevance:** distribution shift between biased training labels and inference; relevant to label-selection bias (T05).

### L42. DEDGAT, 2023 [V-META, snippet only; authors not verified]
- **Title:** Dual Embedding of Directed Graph Attention Networks for Detecting Financial Risk
- **Venue:** arXiv:2303.03933
- **Method:** separate in- and out-neighbour attention with direction-specific transforms; financial risk application.
- **Relevance:** directional attention in the financial domain; edge-level, with no node-wise channel gate seen.

### L43. HU-GNN, 2025 [V-META, preprint, snippet only]
- **Title:** Hierarchical Uncertainty-Aware Graph Neural Network
- **Venue:** arXiv:2504.19820
- **Method:** neighbour weighting by uncertainty and feature similarity.

### L44. DPR-GM, 2026 [V-META, preprint, snippet only]
- **Title:** Domain-Prior-Regularized Graph Modeling for Anomaly Detection in Cyber-Physical Systems
- **Venue:** arXiv:2607.23197
- **Method:** "CV-based node reliability weighting" on a weighted-GraphSAGE backbone.
- **Relevance:** **name and terminology check.** The phrase "reliability weighting" is in use; no "RA-DirSAGE" was found.

### Updates to earlier entries (Phase 0-R1)
- **L09** is upgraded from PARTIAL to **V-META**:
  - The VUT FIT institutional record confirms the authors (Šafář, Pluskal, Veselý, Ryšavý), *Forensic Science International: Digital Investigation* 57 (2026) 302124, and DOI 10.1016/j.fsidi.2026.302124.
  - The abstract confirms: the training and testing splits are "not properly isolated"; the authors recover "almost all" feature meanings; an open-source tool is released.
  - The institutional PDF (publicly served, no access control bypassed) was downloaded, but its text could not be reliably extracted with the standard library alone (embedded CID fonts). See the Phase 0-R1 report for the extraction outcome.
  - **The specific leakage mechanisms remain unverified by us.**
- **Dataset licence:** see DATASET_SPECIFICATION §2. This is not literature, but it was verified in the same pass.

**Counts after Phase 0-R1:** see the Counts line at the top (44 sources). L42–L44 are V-META at snippet level only and must be read before citing.

## Synthesis

**Closest works to the proposed models** (Phase 0 synthesis; extended for RA-DirSAGE in RELATED_METHODS_COMPARISON.md). Dir-SAGE (L17), edGNN (L16), R-GCN with inverse relations (L15)
and reverse message passing for AML (L08) cover separate in/out aggregation. ACM-GNN (L21) covers node-wise
adaptive mixing of an identity channel with neighbourhood channels. No searched paper was found that applies
a node-wise softmax gate over self/in/out direction channels and evaluates it on Elliptic. The search was
limited, so this is **insufficient evidence for a novelty claim**, not proof of absence.

**Closest works to the empirical study.**
- Maganti 2026 (L10): RF beats GNNs, edge shuffling, post-42 collapse.
- Weber 2019 (L01): AF versus LF, post-43 collapse.
- Šafář et al. 2026 (L09): leakage in common splits.

**Research gaps that remain plausibly open (to be confirmed by reading L09, L10, L21 in full):**
1. A *directed* topology-randomisation control (per-snapshot, in/out-degree-preserving) with LOCAL features, rather than undirected shuffling.
2. Direction ablation (in-only / out-only / undirected / both) on Elliptic with AP and temporal-block uncertainty.
3. A capacity-controlled test of node-wise direction gating (gated versus uniform versus parameter-matched).
4. Descriptive analysis of learned direction gates against degree, class, time and error type.
5. A test-locked, pre-registered protocol with block-bootstrap statistics instead of row-level bootstrap.

**Similarities to existing methods that must be stated in the paper:**
- The direction-aware reference model is Dir-SAGE.
- The gate is an ACM-style mixing applied to direction channels.
- The edge-shuffle idea is in Maganti 2026.
- AF versus LF is in Weber 2019.

## Open verification tasks (before Phase 2 / Phase 5)
- [ ] Read L09 in full (feature semantics, leakage types). Access blocked (HTTP 403); the user may need to supply the PDF.
- [ ] Read L10 fully, including degree handling of the shuffle and whether time was used as a feature.
- [ ] Read the ACM mixing equations in L21.
- [ ] Confirm the L20 and L24 bibliographic data; confirm the L28 DOI on IEEE Xplore.
- [ ] Confirm the Kaggle dataset licence field (page body did not render for the automated fetch).
