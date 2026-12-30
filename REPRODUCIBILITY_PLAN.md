# Reproducibility Plan: node2vec reproduction and extension

> **Superseded for execution by `EXPERIMENT_PROTOCOL_FROZEN.md`** (protocol freeze, 2026-09-30). This file keeps the rationale and decision log; where the two differ, the frozen protocol governs.

**Status:** second checkpoint before the full experiment matrix (2026-09-30).

- All methods and protocols are implemented and smoke-tested.
- **No experiment of the final matrix has been run.**
- This document specifies the study as it will be run. It supersedes the numbers in
  `../Python Lab Research/main.tex` and `../Revised Paper/main_revised.tex`, which have
  no traceable source and are treated only as hypotheses.
- Nothing here is tuned to reproduce those numbers.
- The 2-seed sanity, smoke and probe outputs exist only to validate the pipeline and
  estimate cost. **They are not results and must not be cited.**

**Legend for every choice.**

| Class | Meaning |
|---|---|
| **A** | Inherited from the original node2vec paper (Grover & Leskovec, KDD 2016, "[4]"), as read by us. Authors must confirm each against the paper text before citing it. |
| **A-ref** | Default of the node2vec reference implementation (github.com/aditya-grover/node2vec). |
| **B** | Decision made by this reproduction, with a reason. |
| **C** | The source is ambiguous or silent; the choice is defined explicitly here. |
| **U** | Decided by the user at a checkpoint (2026-09-30). |

---

## 1. Research questions

- **RQ1 (reproduction).** Under the protocol of [4], what Macro-/Micro-F1 do node2vec and the
  baselines reach on BlogCatalog and PPI, and how do they differ from the values reported in [4]?
- **RQ2 (walk bias).** How much of node2vec's performance comes from the biased walk?
  Compared: validation-selected node2vec, node2vec with p = q = 1 (same code, unbiased walk),
  and a faithful DeepWalk (different walker and objective).
- **RQ3 (sensitivity).** Sensitivity to p, q and the embedding dimension d.
- **RQ4 (robustness).** Degradation of **every compared method** under missing and spurious edges,
  on both datasets.
- **RQ5 (extension, not part of the reproduction).** A GCN compared with the unsupervised
  embeddings as the labeled fraction varies, under two explicitly defined feature conditions.
- **RQ6 (link prediction).** Methods and edge operators on held-out edges.
- **RQ7 (runtime).** Wall-clock scaling with graph size on this hardware.

## 2. Datasets

| | BlogCatalog | PPI |
|---|---|---|
| Source | `blogcatalog.mat` (Tang & Liu release) from the DeepWalk repository | `Homo_sapiens.mat` from snap.stanford.edu/node2vec |
| sha256 | `d4f4fb89…59da8f` | `8a32b88b…bf1183` (full hashes in `configs/datasets.yaml`) |
| Nodes | 10,312 | 3,890 |
| Undirected edges after preprocessing | 333,983 | **37,845** |
| Non-zeros in raw adjacency | 667,966 | 76,584 |
| Self-loops in raw file | 0 | 894 (removed, D-3) |
| Isolated nodes after preprocessing | 0 | **30** |
| Labels (multi-label) | 39 | 50 |
| Nodes with >1 label / unlabeled | 2,852 / 0 | 1,584 / 0 |
| Connected components | 1 | 35 (largest 3,852) |
| Mean / median / max degree | 64.8 / 21 / 3,992 | 19.5 / 8 / 593 |
| Nodes per label, min / max | 8 / 1,623 | 30 / 198 |

All values are computed from the loaded graphs by `scripts/prepare_data.py` and stored in
`results/aggregated/dataset_statistics.csv`, with degree and label distributions alongside.

- **F-1 (edge counts).** [4]'s "76,584 edges" for PPI is the number of **non-zeros of the
  symmetric adjacency** (each edge counted twice, plus 894 diagonal entries). BlogCatalog's
  reported 333,983 counts undirected edges. The two counts in [4] use different conventions.
- **Labels.** Labels come only from each file's `group` matrix. Neither file contains label names.

## 3. Methods

| Method | Definition | Status |
|---|---|---|
| **node2vec (selected)** | Second-order walk with exact rejection sampling + Skip-gram with negative sampling (gensim). (p, q) chosen on validation data only (§6). | implemented, tested |
| **node2vec p=q=1** (control) | Same code path with p = q = 1. **Not called DeepWalk.** | implemented |
| **DeepWalk** (faithful) | Separate first-order uniform walker + Skip-gram with **hierarchical softmax** (Perozzi et al. 2014) | implemented |
| **LINE** | Numba port of the reference C update: first + second order (d/2 each), each L2-normalised, concatenated | implemented, tested |
| **Spectral** | Top-d eigenvectors of D^-1/2 A D^-1/2 with Ng–Jordan–Weiss row normalisation, used as features. This is the "Spectral Clustering" baseline of [4] and Tang & Liu [11]. It is evaluated as an **embedding**; no clustering is scored. | implemented, tested |
| **GCN-identity** (extension) | 2-layer GCN with X = I: a **transductive, featureless** setting | implemented, tested |
| **GCN-degree** (extension) | 2-layer GCN with one-hot ⌊log₂ degree⌋ bins (the old manuscript's feature idea, made explicit) | implemented, tested |
| CN / Jaccard / Adamic–Adar / Pref. attachment | Link-prediction heuristics on the residual graph | implemented, tested vs. NetworkX |

GCN results are reported **separately per feature condition** and labelled as an
extension beyond [4].

## 4. Hyperparameters

| Parameter | Value | Class | Note |
|---|---|---|---|
| d / r / l / k | 128 / 10 / 80 / 10 | A | all walk-based methods (DeepWalk uses the same values for parity, as in [4]) |
| p, q grid | {0.25, 0.5, 1, 2, 4}² | A | |
| Skip-gram epochs | 1 | A-ref | reference `--iter` default. Resolves the old 1-vs-5 ambiguity; gensim's own default of 5 is not used. |
| negative samples (node2vec) | 5 | A-ref | |
| sub-sampling | 1e-3 | A-ref | also applied to DeepWalk (D-5) |
| learning rate | 0.025 → 1e-4 linear | A-ref | |
| DeepWalk objective | hierarchical softmax | U / B | D-5 |
| LINE samples | 10⁸ per order | C | D-12 |
| LINE negatives, ρ₀ | 5, 0.025 | A-ref (LINE reference code) | |
| Spectral | d = 128, NJW row normalisation, fixed ARPACK start vector | C | D-13 |
| GCN architecture | GCNConv(·,128) → ReLU → dropout 0.5 → GCNConv(128, L); BCE-with-logits; Adam, lr 0.01 | B | |
| GCN weight decay | {0, 5e-5, 5e-4}, **selected on validation** | U / B | D-15 |
| GCN epochs | early stopping on validation Macro-F1: no stop before epoch 100, patience 50, max 500; final model retrained on all training nodes for the selected number of epochs | B | D-15 |

## 5. Splits and node eligibility

- **Eligibility (U, D-3).** The primary evaluation uses only nodes with degree ≥ 1 after
  preprocessing.
  - PPI: 3,860 of 3,890 nodes; the 30 excluded proteins are isolated only because their
    self-loops were removed.
  - BlogCatalog: all 10,312 nodes.
  - Every raw row records `n_excluded` and `node_set`.
  - The same rule applies to **every** method, including GCN and Spectral, so all are scored
    on identical nodes.
  - A secondary sensitivity (`node_set = all`, PPI only) keeps the isolated nodes with zero
    embeddings. It is written to the same raw file under its own `node_set` value and never
    mixed into the primary tables.
- **Classification split (U, D-6).**
  - Multi-label **iterative stratification** (Sechidis, Tsoumakas & Vlahavas, ECML PKDD 2011;
    citation to be added to the bibliography).
  - One split per (dataset, node set, train fraction, seed), computed once and cached under a
    hash of the split code. Every method and perturbation loads the same file.
  - Tested: disjoint, complete, deterministic, label deviation < ⅓ of a random split, and every
    label with ≥ 2 nodes appears on both sides.
  - Perfect stratification is impossible for the rarest labels (BlogCatalog has a label with 8
    nodes). Raw rows record `labels_absent_train`, `labels_absent` (test) and
    `val_labels_absent`.
- **Validation split.** 25% of each training set, stratified the same way. It is used only for
  model selection (node2vec (p, q), GCN weight decay and epochs).
- **F-2 (PPI Macro-F1 at 90%).** At 90% training labels, each PPI label has a median of only 13
  test positives, so Macro-F1 is noisy. At n = 2 it was lower than at 50%; one label had no
  test positives. The metric is **not** changed. Stratification now minimises absent labels,
  and the present-labels diagnostic is reported alongside.

## 6. Hyperparameter selection: never on test labels

### node2vec, node classification (U, D-7)
- For every (dataset, node set, perturbation, train fraction, seed), each of the 25 grid members
  gets:
  - a **validation** Macro-F1 (logistic regression fitted on the inner 75%, scored on the
    validation 25%);
  - a **test** Macro-F1 (fitted on the full training set, scored once on the test set).
- `scripts/select_node2vec.py` picks the grid member with the highest validation Macro-F1 (ties:
  first in grid order) and emits its test rows as `node2vec_selected`.
- Because the embedding is unsupervised and all fitting is deterministic, this is identical to
  "select on validation, retrain on the full training set, evaluate once on test". Test scores
  of non-selected members appear only in the p–q sensitivity grid.
- A unit test permutes the test labels and checks that validation scores and selections are
  unchanged.

### GCN (U)
- Weight decay and the number of epochs are selected on validation nodes.
- The selected configuration is retrained on all training nodes and evaluated once.
- The same permutation test covers GCN.

### node2vec, link prediction (U, D-14)
- An inner split removes 20% of the residual edges (forest-preserving) as validation edges.
- Embeddings for each (p, q) are learned on that inner residual graph, and the (p, q) with the
  best validation AUC (Hadamard) is selected.
- The embedding is then re-learned on the full residual graph and evaluated once on the test
  edges.
- The test edges never enter selection.

### Everything else
DeepWalk, node2vec p=q=1, LINE and Spectral have no tuned hyperparameters. Their values are
fixed a priori (§4).

## 7. Evaluation protocols

### Node classification
- **Classifier:** one-vs-rest L2 logistic regression, C = 1, liblinear, max_iter 1000, on raw
  embeddings. A train-fitted z-score option exists but is not in the primary matrix.
- **Decision rule, primary:** top-k (k = the node's true label count), as in DeepWalk's
  protocol (C).
- **Decision rule, secondary:** 0.5 threshold, reported only.
  - F-3: this rule predicts almost nothing (F1 ≈ 0).
  - The sanity checker lists its flags separately.
- **Metrics:** Macro-F1 and Micro-F1 (zero_division 0), plus the present-labels diagnostic.
- **Setup:** fractions 10–90%, 10 seeds.

### Link prediction (D-14)
- 50% of edges are removed uniformly at random from outside a random spanning forest, so every
  component stays connected. PPI is disconnected, so this holds per component.
- Test positives are the removed edges. Test negatives are an equal number of uniform non-edges
  among eligible nodes.
- The classifier trains on all residual edges plus a **disjoint** set of equally many non-edges.
- Embeddings see only the residual graph.
- **Operators:** Average, Hadamard, Weighted-L1, Weighted-L2.
- **Classifier:** L2 logistic regression.
- **Metrics:** ROC-AUC (primary) and average precision, at full precision.
- Heuristics are scored directly on the residual graph.
- Tested: no test edge in the residual graph, negatives are non-edges, train and test pairs are
  disjoint, components are preserved, and the split is deterministic.
- *Correction (2026-10-01, final audit; `EXPERIMENT_PROTOCOL_FROZEN.md` §15, M1):* the inner (selection) split's
  negatives were originally sampled as non-edges of the residual graph, not of the full graph, so some held-out
  test edges became validation negatives. Inner negatives are now non-edges of the full graph and disjoint from
  the test negatives; only the validation-tuned node2vec arm was rerun (`E4_CORRECTION_SCOPE.md`).

### Robustness (U, D-16)
- **Missing:** a uniform fraction f ∈ {0.1, …, 0.5} of edges is removed, without a connectivity
  constraint.
- **Noisy:** f·|E| uniform non-edges are added.
- The same perturbed graph per (dataset, kind, level, seed) is used by every method: DeepWalk,
  node2vec p=q=1, node2vec (selected, see checkpoint item 1), LINE, Spectral, GCN-identity and
  GCN-degree. The same splits, seeds and protocol apply to all.
- Test nodes are the eligible nodes of the **clean** graph, so every level scores the same
  nodes. Nodes isolated by the perturbation keep zero embeddings (a genuine consequence of the
  missing edges), and their count is logged.
- **Setup:** both datasets, 50% training labels.
- Robustness is compared only between methods run under these identical conditions.

### Scalability (U, pending implementation)
- **Graphs:** Erdős–Rényi with average degree 10, n = 10², 10^2.5, …, 10⁶, for node2vec and
  DeepWalk.
- **Budget:** the same 8-thread budget for both methods.
- **Timed:** walk and Skip-gram phases separately, running alone on the machine.
- **Repetitions:** ≥ 3 per size (5 for n ≤ 10⁵), reported as median and IQR.
- **Recorded per run:** Mac model, CPU and core count, threads, memory, Python and library
  versions, n, |E|, the configuration, and raw times.
- **Memory:** walks are streamed to a corpus file. If 10⁶ causes swapping (process RSS and
  system swap are monitored), the largest practical size is reported with the reason.

## 8. Statistics
- Per configuration: mean, sample std (ddof = 1) and n.
- **Comparisons:** paired by seed. Wilcoxon signed-rank (two-sided, exact for small n) is
  primary; the paired t-test is reported alongside. H0: the paired differences are centred on 0.
- **Multiple comparisons:** Holm correction per results file.
- With n = 10, the smallest attainable Wilcoxon p is 0.00195.
- The word "significant" is used only for Holm-adjusted p < 0.05.

## 9. Decision log

- **D-1** One `uv` environment (`pyproject.toml` + `uv.lock`), Python 3.12. Setup: `uv sync`.
- **D-2** Raw files are pinned by sha256; a mismatch aborts preprocessing.
- **D-3 (U)** The 894 PPI self-loops are removed. They are diagonal entries of the adjacency
  with no defined node2vec transition (d(t,x) = 0 would coincide with x = v); treating them as
  non-informative for walks is a decision (B), noted as a limitation. The 30 resulting isolated
  proteins stay in the dataset statistics and are excluded from the primary evaluation for all
  methods (§5).
- **D-4** Exact node2vec sampling by rejection (the same distribution as alias tables, without
  O(Σ deg²) memory). Tests check d_tx = 0, 1, 2.
- **D-5 (U)** DeepWalk is a separate first-order walker with hierarchical softmax. node2vec p=q=1
  is a separate control. Sub-sampling is equal for both.
- **D-6 (U)** Iterative stratification replaces the earlier nested random split (§5).
- **D-7 (U)** Validation-only (p, q) selection per (dataset, fraction, seed) (§6).
- **D-8** One gensim worker per run (bit-reproducible: a full sanity rerun matched all 96 raw rows
  exactly). Parallelism is across runs, 8 processes.
- **D-9** gensim is pinned to 4.3.3. 4.4.0 printed "Exception ignored in
  word2vec_inner.our_dot_float" during negative sampling. Downstream quality was equal within
  noise (PPI Macro-F1 0.1828 ± 0.0033 vs 0.1846 ± 0.0036, 5 seeds), but the version without the
  internal error was chosen.
- **D-10** Primary decision rule: top-k.
- **D-11** Raw result files are never overwritten; previous versions go to
  `results/raw/archive/`. The run log is append-only.
- **D-12 (C)** LINE uses 10⁸ edge samples per order. That is roughly the number of positive
  (node, context) pairs in one node2vec run (n·r·l ≈ 8.25 M tokens × about 11 context positions
  on BlogCatalog), which equalises the training signal. It is single-threaded with the reference
  update, initialisation and learning-rate schedule.
- **D-13 (C)** Spectral uses NJW row normalisation. Raw eigenvector entries are O(n^-½), which a
  fixed-C logistic regression would regularise into near-constant predictions. The ARPACK start
  vector is fixed, so Spectral is deterministic and its seeds vary only the splits.
- **D-14 (C)** Link-prediction protocol details (§6, §7). [4] does not specify the edge
  classifier or its training pairs.
- **D-15 (B, from validation data only)** The GCN training schedule. On PPI, seed 0, 50% labels,
  **validation** curves showed:
  - the model sits at the label-prior level for the first ~50 epochs, so patience-20 early
    stopping from epoch 1 terminated training before any learning;
  - weight decay 5e-4 on the identity weights keeps it at the prior (val Macro-F1 ≈ 0.017),
    while wd = 0 reached ≈ 0.19 at epoch 200.

  Hence the min-epoch, patience, max-epoch settings and the weight-decay grid (§4). No test
  labels were used. The hidden size is fixed at 128 to bound cost (it barely affects runtime,
  but each grid value multiplies it).
- **D-16 (U)** Robustness on both datasets with all methods (§7).
- **D-17** GCN uses a custom symmetric sparse backward (Âᵀ = Â), about 1.7× faster than autograd.
  A test checks it against a dense reference gradient.

## 10. Sanity checks (automated)
- Identical metrics across seeds.
- Identical per-seed vectors under different configurations.
- Constant steps along train fraction or perturbation level.
- Symmetric p/q grids.
- Duplicated rows.
- Identical timings.

Flags on the primary decision rule are listed; flags on secondary rules are counted separately
and written to the file. Flags trigger investigation, never edits.

## 11. Traceability
- `logs/runs.jsonl` holds one record per job: timestamp, git commit (the folder is not yet a
  git repository), code fingerprint (sha256 of `src/` + `configs/`), dataset, full config and
  hash, seed, perturbation, timings, hardware, metrics and error.
- Raw rows carry the config hash and code fingerprint.
- Splits are cached by split-code hash.
- **After the full runs:**
  - `results/RESULTS_REGISTRY.csv`: result_id → experiment → dataset → method → configuration →
    metric → mean / std / n → raw file → aggregation script → table / figure → paper section;
  - `configs/original_paper_values.yaml`: [4]'s values with table references and
    `verified: false` until an author checks them against the PDF.
- Comparison rows hold original_value, reproduced mean and std, and absolute and relative
  differences. Values from [4] are never presented as our measurements.

## 12. Final experiment matrix and runtime estimate

**Measured per-run costs.** From `probe_cls` and `probe_lp` at the full per-run configuration
(1 seed, running 8 in parallel on the M4). Embedding times below; "LR" is the logistic-regression
fitting per train fraction.

| | BlogCatalog | PPI |
|---|---|---|
| node2vec / DeepWalk embedding | 105 / 97 s | 33 / 35 s |
| LINE embedding (2 × 10⁸ samples) | 353 s | 291 s |
| Spectral embedding | 8 s | 2 s |
| LR per fraction (inner + full fit) | 4 s | 2.2 s per node set |
| GCN-identity per split | ≈ 150 s at max 500 epochs; **≈ 300 s estimated at max 1000** | ≈ 25 s |
| GCN-degree per split | ≈ 106 s | ≈ 28 s |
| LP nested-selection candidate (inner embedding + Hadamard fit) | 95 s | 35 s |

**Total CPU** = Σ runs × per-run cost. **Wall-clock** = CPU / 8 workers. Every run is
single-threaded and CPU-bound.

| ID | Experiment | Matrix | Runs | Est. wall-clock |
|---|---|---|---|---|
| E1 | `classification_main` | 2 datasets × {DeepWalk, node2vec 25-grid (incl. p=q=1), LINE, Spectral, Spectral-unnormalised, GCN-identity, GCN-degree} × 10 seeds × 9 fractions; PPI also on the all-nodes set | 600 jobs (≈ 11,000 fraction-evaluations) | **≈ 3.8 h** (GCN ≈ 40% of it) |
| E2 | dimension | d ∈ {16, 32, 64, 256} (128 comes from E1) × {node2vec selected†, node2vec p=q=1, DeepWalk} × 2 datasets × 10 seeds, 50% labels | 240 | ≈ 0.45 h |
| E3 | robustness | 2 datasets × {missing, noisy} × {0.1, …, 0.5} × {DeepWalk, node2vec p=q=1, node2vec selected†, LINE, Spectral, GCN-identity, GCN-degree} × 10 seeds, 50% labels (level 0 is E1) | 1,400 | **≈ 5.4 h** (LINE ≈ 45%) |
| E4 | `link_prediction_main` | 2 datasets × {4 heuristics, Spectral, LINE, DeepWalk, node2vec p=q=1, node2vec nested-selected (25 candidates)} × 10 seeds × 4 operators | 120 jobs | ≈ 1.5 h |
| E5 | scalability (to implement) | ER graphs, avg. degree 10, n = 10²…10⁶ (half-decades) × {node2vec, DeepWalk}, 8 threads, run alone | ≈ 60 | ≈ 5 h with 3 reps at 10⁶ (≈ 2.2 h with 1 rep at 10⁶) |
| | **Total** | | | **≈ 13.5–16 h** |

† Pending checkpoint item 1.

**Order.** E1 → (E2, E3, E4) → E5 alone. E2 and E3 depend on E1's per-seed selections.

**Why the estimate grew from 6–9 h.**
- LINE is about 3× slower than guessed.
- Robustness now covers both datasets and all 7 methods.
- The GCN has two feature conditions, a validation grid, and a longer schedule.
- Link-prediction selection is fully nested.

**Optional reductions (not applied).**

| Option | Saving |
|---|---|
| Robustness levels {0.1, 0.3, 0.5} only | −2.2 h |
| Drop GCN-degree from robustness (it sits near the label prior) | −0.5 h |
| One repetition at 10⁶ nodes | −2.8 h |

**Why 10 seeds.** Seeds are independent replicates, each a different split plus a different
initialisation. Ten of them give more stable mean estimates, better estimates of run-to-run variance,
more power for the paired comparisons, and less dependence on a few random initialisations. (Fewer
seeds could still produce significant results, but with less power and less stable estimates.)
**Superseded:** the matrix above is replaced by EXPERIMENT_PROTOCOL_FROZEN.md, section 12.

## 12a. Checkpoint items needing a decision

1. **node2vec (p, q) in E2/E3: carry-over.** Re-selecting (p, q) at every dimension or perturbation
   level would multiply node2vec cost by 25 (about +12 h for E3). Proposed alternative, valid and
   leak-free: for seed s, use the (p, q) that E1 selected on **seed s's validation split at 50%
   labels on the clean graph**. E2 and E3 evaluate seed s at 50% with the **same split**, so the
   selection only ever saw seed s's training labels. Not implemented yet.
2. **Link-prediction edge-classifier scheme.** Not changed.
   - **Current (A):** the classifier trains on residual edges (which the embedding was trained on)
     plus disjoint non-edges, and tests on the removed edges. Leak-free, but train and test
     positives come from different distributions (seen vs. unseen by the embedding).
     Heuristics are unaffected.
   - **Alternative (B):** the removed edges and test negatives are split into two disjoint halves.
     The classifier trains on one half and is tested on the other; the embedding (on the
     residual graph) sees neither. Leak-free, same distribution for train and test, but half as
     many test pairs.
   - The single-seed probe showed Hadamard AUCs of 0.67–0.74 for the walk methods under A, below
     simple heuristics. That is why the question matters, but the choice should be made on
     principle, not on those numbers.
   - Both schemes use the same embeddings, so reporting A and B side by side costs only extra
     classifier fits.
3. **Spectral normalisation.** Proposed primary: NJW row-normalised; the un-normalised version is a
   sensitivity. The probe shows normalised Spectral far above [4]'s reported 0.04 on BlogCatalog.
4. **Scalability scope** (3 reps vs 1 rep at 10⁶) and the overall budget.
5. **LINE budget** of 10⁸ samples per order, fixed a priori (D-12): confirm.

## 13. Commands

```
uv sync                                          # environment
uv run pytest                                    # 38 focused tests
uv run python scripts/run_all.py --mode smoke    # ~2 min: every method, perturbation and link prediction on PPI (reduced sizes)
uv run python scripts/run_all.py --mode full     # disabled until the checkpoint is approved
```
