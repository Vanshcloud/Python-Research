# Protocol Fidelity Report: this reproduction vs. the original node2vec paper [4]

## Source

- **[4]:** A. Grover and J. Leskovec, "node2vec: Scalable Feature Learning for Networks," KDD 2016.
- **Verified copy:** arXiv:1607.00653, stored at `references/grover2016_node2vec_arXiv1607.00653.pdf`.
  - sha256 `931089441454e76f93f0d4da5ae92a9731df87c0d7c7da80b00dde05f2ac220c`
  - PDF creation date 2016-07-05; 10 pages. Text extracted to `references/grover2016_node2vec.txt`.
- Every value below was checked against this copy. Table 4 was also checked visually.
- **Source qualification (updated 2026-10-03):** KDD bibliographic metadata are verified; historical numerical
  values were checked against arXiv:1607.00653v1. Numerical equivalence to the published KDD full text has
  not been established and remains a human verification item. No table equivalence is assumed.
- "**NOT SPECIFIED IN ORIGINAL PAPER**" means the paper does not state it. It does not mean "unknown to us".

**Evidence rules.**
- Nothing in our pipeline was changed to reproduce [4]'s numbers.
- Our evidence comes from **validation-only** pilots (`pilot_spectral`, `pilot_line_budget`; 3 seeds, 50%
  labels). No test partition has been used.

## 1. Verified values from [4]

### Table 2: Macro-F1, node classification, 50% of nodes labeled (§4.3)

| Algorithm | BlogCatalog | PPI | Wikipedia |
|---|---|---|---|
| Spectral Clustering | 0.0405 | 0.0681 | 0.0395 |
| DeepWalk | 0.2110 | 0.1768 | 0.1274 |
| LINE | 0.0784 | 0.1447 | 0.1164 |
| node2vec | 0.2581 | 0.1791 | 0.1552 |
| node2vec settings (p, q) | 0.25, 0.25 | 4, 1 | 4, 0.5 |
| Gain of node2vec [%] | 22.3 | 1.3 | 21.8 |

The gain is "over the closest benchmark" (§4.3). The text also states gains of 229.2% over LINE on
BlogCatalog and 23.8% over LINE on PPI.

### Table 4: link-prediction AUC (§4.7)

Only the PPI column is shown. **The PPI graph here is a different dataset** (see §4 of this report).

| Operator | Spectral Clustering | DeepWalk | LINE | node2vec |
|---|---|---|---|---|
| (a) Average | 0.6588 | 0.6923 | 0.6330 | 0.7543 |
| (b) Hadamard | 0.4920 | 0.7441 | 0.7249 | 0.7719 |
| (c) Weighted-L1 | 0.6356 | 0.6026 | 0.7024 | 0.6292 |
| (d) Weighted-L2 | 0.6026 | 0.6118 | 0.7106 | 0.6236 |

| Heuristic | Common Neighbors | Jaccard | Adamic–Adar | Pref. Attachment |
|---|---|---|---|---|
| PPI (Table 4) | 0.7142 | 0.7018 | 0.7126 | 0.6670 |

The other columns of Table 4 are Facebook and arXiv ASTRO-PH, which are not used here. "The best p and q
parameter settings for each node2vec entry are omitted" (§4.7).

### Figures (values not tabulated in [4]; no numbers transcribed)

| Figure | Content |
|---|---|
| Fig. 4 | Micro- and Macro-F1 vs. fraction of labeled data, 0.1–0.9 |
| Fig. 5a | BlogCatalog sensitivity to log₂p and log₂q ∈ [−3, 3], log₂d ∈ [3, 9], r, l, k |
| Fig. 5b | BlogCatalog missing and additional edges, fractions 0–0.6 |
| Fig. 6 | Scalability, log₁₀ nodes from 2 to 6 |

## 2. Experimental conditions: [4] vs. this study

| Condition | [4] (verified; section) | This study | Same? |
|---|---|---|---|
| BlogCatalog | 10,312 nodes, 333,983 edges, 39 labels; source Zafarani & Liu, ASU repository [38] (§4.3) | Tang & Liu `.mat` via the DeepWalk repository, sha256-pinned; 10,312 / 333,983 / 39 | counts identical; file identity with [4] **not verifiable** |
| PPI (classification) | Homo sapiens subgraph induced by nodes with hallmark-gene-set labels [19]; BioGRID [5]; 3,890 nodes, "76,584 edges", 50 labels (§4.3) | `Homo_sapiens.mat` from the node2vec project page named in [4] §3.2.3 | same file most likely. **76,584 equals the non-zeros of the symmetric adjacency (894 of them self-loops); undirected edges = 37,845 without self-loops** |
| Self-loops | NOT SPECIFIED IN ORIGINAL PAPER | 894 removed | differs from [4]'s (unstated) handling |
| Isolated nodes | NOT SPECIFIED IN ORIGINAL PAPER | primary evaluation excludes the 30 isolated PPI proteins; all-nodes arm S3 | S3 is the closer condition |
| d, r, l, k | 128, 10, 80, 10 (§4.2) | same | same |
| Optimisation | SGD, "run for a single epoch" (§4.2) | 1 epoch | same |
| node2vec objective | negative sampling (§3.1, §4.6) | negative sampling, 5 negatives | same; the number of negatives is NOT SPECIFIED IN ORIGINAL PAPER |
| Sampling budget | "equal number of samples for each method"; node2vec K = r·l·\|V\| (§4.2) | walk methods: r·l·\|V\|; LINE: see §3.2 | walk methods same |
| (p, q) grid | {0.25, 0.50, 1, 2, 4} (§4.2) | same | same |
| (p, q) selection | "learned using 10-fold cross-validation on 10% labeled data" (§4.2); for the 10–90% curves "learning parameters p and q on 10% of the data as before" (§4.3) | validation split (25%) inside each training set, per fraction and seed | **different procedure** (ours never uses test labels; [4]'s relation of the 10% subset to the test split is NOT SPECIFIED IN ORIGINAL PAPER) |
| Repetitions | "10 random seed initializations" (§4.2); "split equally over 10 random instances" (§4.3) | 10 seeds (split + initialisation) | same count |
| Split method | random ("random instances") | multi-label iterative stratification | **different** |
| Classifier | "one-vs-rest logistic regression classifier with L2 regularization" (§4.3) | same, C = 1, liblinear | C and solver NOT SPECIFIED IN ORIGINAL PAPER |
| Multi-label decision rule | NOT SPECIFIED IN ORIGINAL PAPER | top-k (primary); 0.5 threshold (S4) | unknown |
| Feature scaling | NOT SPECIFIED IN ORIGINAL PAPER | none | unknown |
| Metrics | Macro-F1 (Table 2); Micro- and Macro-F1 (Fig. 4); "similar for Micro-F1 and accuracy" (§4.3) | Macro-F1 and Micro-F1 | same for Macro-F1 |
| Statistical claim | "results are statistically significant with a p-value of less than 0.01" (§4.2). The test, the comparisons and the correction are NOT SPECIFIED IN ORIGINAL PAPER. | pre-specified paired t-test + Wilcoxon signed-rank (three confirmatory cases exact; one with zeros uses the normal approximation; exploratory tied cases follow frozen SciPy values without a claim of exactness), Holm-corrected confirmatory family | [4]'s claim cannot be checked or replicated as stated |
| Implementation | reference code at snap.stanford.edu/node2vec; alias sampling (§3.2.3) | own exact rejection sampler + gensim 4.3.3 | **different** implementation (same transition distribution, unit-tested) |

## 3. Baseline configurations

| Baseline | [4] (verified) | Our arms | Like-for-like arm for [4] |
|---|---|---|---|
| DeepWalk | "uniform random walks … a special case of node2vec with p = 1 and q = 1" (§4.2). [4] **replaced DeepWalk's hierarchical softmax by negative sampling**: "keeping everything else the same, we switch to negative sampling in DeepWalk" (§4.2). | **M1** DeepWalk with hierarchical softmax (the original DeepWalk method); **M2** node2vec p = q = 1 with negative sampling | **M2**. [4]'s "DeepWalk" row is a uniform-walk + negative-sampling configuration, which is exactly M2. M1 is the DeepWalk of Perozzi et al., not of [4]. |
| LINE | first phase d/2 dims from 1-hop, second phase d/2 from 2-hop (§4.2); "equal number of samples" (K); "we let it run for k epochs" (§4.2). The mapping of K and k onto LINE's edge-sample updates is NOT SPECIFIED IN ORIGINAL PAPER. | **M4** LINE at 10⁸ samples per order (validation-locked, §3.2 below); **S7** LINE-Original at K·k/2 per order | **S7** (our literal reading of §4.2) |
| Spectral | "top d eigenvectors of the normalized Laplacian matrix … as the feature vector representations" (§4.2); citing Tang & Liu [29]. Which end of the spectrum and any feature scaling are NOT SPECIFIED IN ORIGINAL PAPER. | **M5** Spectral-Normalised (NJW row normalisation); **S1** Spectral-Original (same eigenvectors, no normalisation or scaling) | **S1**, chosen as the configuration closest to [4]'s protocol and results (§3.1 below). The normalised Laplacian in [4] refers to the matrix, not to feature normalisation, so the definitions are consistent. |

## 4. Headline comparisons: which are valid

| Comparison | [4] value (verified) | Our arm | Remaining differences | Direct numerical comparison |
|---|---|---|---|---|
| BlogCatalog DeepWalk, Macro-F1 @50% | 0.2110 (Table 2) | **M2** (M1 reported as the original-DeepWalk arm) | stratified splits; top-k rule; gensim version | **Approximately valid** (M2 only) |
| BlogCatalog node2vec | 0.2581 at (0.25, 0.25) | M3-sel | selection procedure; splits; implementation | **Approximately valid** |
| BlogCatalog LINE | 0.0784 | **S7** LINE-Original (M4 is a separately tuned baseline) | the budget mapping is our reading of §4.2 | **Approximately valid for S7 only**; M4 is **not** comparable |
| BlogCatalog Spectral | 0.0405 | **S1** Spectral-Original | spectrum end and scaling inferred, not stated | **Approximately valid for S1 only**; M5 is **not** comparable |
| PPI DeepWalk / node2vec / LINE / Spectral | 0.1768 / 0.1791 / 0.1447 / 0.0681 | M2 / M3-sel / S7 / S1 | as above; plus our primary excludes 30 isolated nodes (S3 includes them) | **Approximately valid** for those arms; the S3 variants are closest |
| node2vec gain over "DeepWalk" | 22.3% (BlogCatalog), 1.3% (PPI) | **M3-sel vs M2** (confirmatory comparison 2); M3-sel vs M1 is our additional comparison | as above | **Approximately valid** for M3-sel vs M2 |
| Link prediction, PPI | Table 4 | E4 on PPI | **[4]'s link-prediction PPI is a different graph: 19,706 nodes, 390,633 edges (§4.7)**, not the 3,890-node classification subgraph we use | **NOT VALID.** No numerical comparison with Table 4 is possible for any method; this dataset is not in the project. |
| Link prediction, BlogCatalog | not evaluated in [4] | E4 | — | not applicable (new result) |
| Perturbation (Fig. 5b) | BlogCatalog; missing edges "chosen randomly, subject to the constraint that the number of connected components in the network remains fixed"; noisy edges "between randomly selected pairs of nodes" (§4.5); fractions 0–0.6; values only in the figure | E3: same constraints (amended to match [4]); levels 0, 0.1, 0.3, 0.5; both datasets; all methods | [4] shows node2vec only; [4]'s node2vec parameters for this figure are NOT SPECIFIED IN ORIGINAL PAPER | qualitative only (no tabulated values in [4]) |
| Parameter sensitivity (Fig. 5a) | BlogCatalog, 50-50 split, "except for the parameter being tested, all other parameters assume default values. The default values for p and q are set to unity." d from 2³ to 2⁹ | E2: d ∈ {16…256}, p and q locked at the validation-selected reference, both datasets | defaults differ (ours: locked tuned p, q) | qualitative only |
| Scalability (Fig. 6) | Erdős–Rényi, 100 to 1,000,000 nodes, average degree 10, default parameters; "one million nodes in less than four hours" (§4.6). Hardware and thread count NOT SPECIFIED IN ORIGINAL PAPER. | E5: 10k–1M, average degree 10, p = q = 1, 8 threads, M4 hardware recorded | hardware unknown in [4] | **not comparable** as absolute times; only the scaling shape can be compared |

## 5. Investigating the Spectral and LINE gaps (validation-only evidence)

The probe runs showed our M5 and M4 far above [4] on BlogCatalog (≈ 0.27 and ≈ 0.25 vs 0.0405 and
0.0784). Candidate explanations were tested on **validation** Macro-F1 (3 seeds, 50% labels, eligible
nodes, top-k).

### 5.1 Spectral: feature scale matters for the smooth-end construction; spectrum end remains ambiguous

Validation Macro-F1, mean ± sd (`results/aggregated/pilot_spectral_validation_summary.csv`):

| Variant | Features | BlogCatalog | PPI |
|---|---|---|---|
| Smooth-end eigenvectors, NJW row-normalised (**M5, Spectral-Normalised**) | raw | 0.259 ± 0.010 | 0.190 ± 0.012 |
| same | standardised | 0.271 ± 0.018 | 0.186 ± 0.019 |
| Smooth-end eigenvectors, no normalisation (**S1, Spectral-Original**) | raw | **0.036 ± 0.002** | **0.078 ± 0.005** |
| same | standardised | 0.261 ± 0.005 | 0.195 ± 0.018 |
| Opposite end (largest Laplacian eigenvalues), normalised | raw | 0.129 ± 0.012 | 0.074 ± 0.014 |
| Opposite end, no normalisation | raw | 0.027 ± 0.000 | 0.024 ± 0.001 |
| [4], Table 2 | NOT SPECIFIED | 0.0405 | 0.0681 |

- **Finding (qualified 2026-10-03).** Unscaled smooth-end eigenvectors give low scores. In the final test
  results, Spectral-Original is slightly below [4] on BlogCatalog (0.039351 versus 0.0405), but above it on
  PPI (0.079261 versus 0.0681, a difference of about 0.0112). These are not equally close reproductions.
  Small raw feature scale makes fixed-C L2 regularisation consequential.
- **Scaling and spectrum end.** Row normalisation or standardisation substantially raises scores for the
  smooth-end construction (≈ 0.26 / 0.19 in the validation pilot). Opposite-end eigenvectors can remain weak
  with or without scaling. Thus scaling explains most of the gap for the smooth end, but does not uniquely
  explain the historical result; [4] does not specify the spectrum end or feature scaling.
- **Why S1 = Spectral-Original.** Among the tested readings of [4]'s underspecified description, it is
  closest to [4]'s protocol and results.
- **Paper wording.** Spectral-Original is used for fidelity comparisons. Spectral-Normalised is reported as
  an improved baseline and **never presented as the reproduction of [4]**.

### 5.2 LINE: the gap is NOT explained by the literal budget rule

Validation Macro-F1 by samples per order (`results/aggregated/pilot_line_budget_validation_summary.csv`):

| Samples per order | 10⁶ | 3·10⁶ | 10⁷ | 3·10⁷ | 10⁸ (M4, locked) | 3·10⁸ |
|---|---|---|---|---|---|---|
| BlogCatalog | 0.037 | 0.059 | 0.151 | 0.219 | 0.236 | 0.230 |
| PPI | 0.109 | 0.153 | 0.168 | 0.170 | 0.181 | 0.175 |
| [4], Table 2 | BlogCatalog 0.0784, PPI 0.1447 | | | | | |

- **The literal reading of §4.2 (S7).** LINE gets K = r·l·|V| samples run for k epochs, split over two
  orders. That is K·k/2 = 4.12·10⁷ per order (BlogCatalog) and 1.56·10⁷ (PPI). **Our pilot budgets
  bracketing these values score far above [4]:** about 0.22–0.24 on BlogCatalog and about 0.17 on PPI.
- **What would match [4].** Only budgets about 10× smaller (3·10⁶–10⁷ per order) come near [4]'s
  values, which would correspond to K updates without the k epochs.
- **Conclusion.** The documented budget rule does **not** explain [4]'s LINE numbers under our reading, and
  we have no evidence for an alternative reading. [4] attributes LINE's weakness to "its inability to reuse
  samples" (§4.3); that is [4]'s interpretation, which we did not test. The discrepancy is reported as
  **unexplained**.
- **M4's budget.** 10⁸ per order is a **reproduction implementation decision selected using
  validation-only convergence analysis**. It is not the original LINE configuration, which cannot be
  established from [4].
- S7 (LINE-Original) is run in E1 as the like-for-like arm.

## 6. What the final paper must state

1. Every number from [4] is quoted from the verified arXiv copy with its table or section, and labelled as
   [4]'s.
2. [4]'s "DeepWalk" used negative sampling. Its like-for-like counterpart here is M2 (node2vec p = q = 1).
   M1 is the original hierarchical-softmax DeepWalk.
3. Fidelity comparisons use M2, M3-sel, S7 (LINE-Original) and S1 (Spectral-Original). M4 and M5 are
   reported as separately configured or improved baselines, never as the reproduction of [4].
4. Scaling explains most of the Spectral gap for the smooth-end construction, but the historical spectrum
   end is unspecified and scaling is not a unique explanation. Spectral-Original is slightly below the
   historical BlogCatalog value and above the PPI value. The LINE gap is not explained by [4]'s documented
   budget rule under our reading and remains unexplained.
5. The PPI link-prediction graph of [4] (19,706 nodes) is not the graph used here. No link-prediction
   number is compared with [4]'s Table 4.
6. [4]'s PPI edge count (76,584) is the non-zero count of the adjacency. Its significance claim (p < 0.01)
   specifies no test.
7. Differences that remain: stratified vs random splits, the decision rule (not specified in [4]), the
   selection procedure, the implementation and library versions, self-loop removal, and isolated-node
   exclusion (S3 restores the latter).
