# Experiment Protocol (FROZEN — approved 2026-09-30)

| | |
|---|---|
| Frozen | 2026-09-30, before any run of E1–E5; amended A1–A6 the same day (pre-run; §15) |
| Code fingerprint at freeze | `3d64656efc7cac7f` (sha256 over `src/**/*.py`, `scripts/*.py`, `configs/**/*.yaml`; supersedes `441e01f7e086d50d`) |
| Dataset checksums | BlogCatalog `d4f4fb89…59da8f`, PPI `8a32b88b…bf1183` (full values in `configs/datasets.yaml`) |
| Status | **APPROVED** (user, 2026-09-30, conditional on amendments A1–A6, which are applied). Execution: E1 only, then a stop for review. |

**Rule.** Once approved, final test results must not be used to modify this protocol. Every later change
is recorded in §15 as **post-hoc**, with its date, reason and whether any test result had been seen.
Every raw row records the code fingerprint, so a run made under changed code is identifiable.

Companion documents:

- `METHOD_REGISTRY.md`: method IDs M1–M6, heuristics L1–L4, searches H1–H3, sensitivity arms S1–S6.
- `PROTOCOL_FIDELITY_REPORT.md`: comparability with [4].
- `REPRODUCIBILITY_PLAN.md`: rationale and decision log.

## 1. Datasets and preprocessing
- BlogCatalog (10,312 nodes, 333,983 edges, 39 labels) and PPI (3,890 nodes, 37,845 undirected edges,
  50 labels). Both are sha256-pinned.
- The adjacency is symmetrised and binarised. Self-loops are removed; PPI has 894.
- Statistics are computed from the loaded graphs (`results/aggregated/dataset_statistics.csv`).

## 2. Exclusions
- The **primary** evaluation uses eligible nodes (degree ≥ 1) for **all** methods.
- PPI: 30 isolated proteins are excluded. They remain in the dataset statistics, and the count is
  recorded in every row (`n_excluded`).
- Sensitivity S3 (PPI, all nodes, zero vectors) is reported separately.
- No label, node or edge is removed after results are seen.

## 3. Methods

### Primary

| ID | Method |
|---|---|
| M1 | DeepWalk (hierarchical softmax) |
| M2 | node2vec with p = q = 1 (control) |
| M3 | node2vec, tuned: M3-sel in E1, M3-lock in E2/E3, M3-lp in E4 |
| M4 | LINE |
| M5 | **Spectral-Normalised**: NJW row-normalised; an improved baseline, never presented as the reproduction of [4] |
| M6 | GCN with identity features (*extension beyond [4]*) |
| L1–L4 | Link-prediction heuristics |

### Sensitivity arms (never mixed with primary results)

| ID | Arm |
|---|---|
| S1 | **Spectral-Original**: un-normalised; the fidelity arm for [4] |
| S2 | GCN with degree-bin features (E1 only) |
| S3 | PPI all-nodes evaluation |
| S4 | 0.5-threshold decision rule |
| S5 | Strict held-edge link-prediction protocol |
| S6 | p–q test surface |
| S7 | **LINE-Original**: [4] §4.2 budget rule read literally; the fidelity arm for [4] |

**Fidelity comparisons with [4]** use M2 (the configuration of [4]'s "DeepWalk", which [4] switched to
negative sampling), M3-sel, S7 and S1. See PROTOCOL_FIDELITY_REPORT.md.

Definitions are in `METHOD_REGISTRY.md`.

## 4. Fixed hyperparameters
- **Walk methods:** d = 128, r = 10, l = 80, k = 10; Skip-gram 1 epoch; sub-sampling 1e-3; learning rate
  0.025 → 1e-4. node2vec uses negative sampling (5); DeepWalk uses hierarchical softmax.
- **LINE (M4):** d/2 + d/2, **10⁸ samples per order**. This is a reproduction implementation decision
  selected using validation-only convergence analysis (H3), not an original configuration. 5 negatives,
  ρ₀ = 0.025.
- **LINE-Original (S7):** K·k/2 samples per order, with K = r·l·|V| and k = 10: 41,248,000 for BlogCatalog
  and 15,560,000 for PPI.
- **Spectral:** d = 128, fixed ARPACK start vector.
- **GCN:** 2 layers, hidden 128, ReLU, dropout 0.5, BCE-with-logits, Adam with lr 0.01.
  Early stopping on validation Macro-F1: no stop before epoch 100, patience 50, max 1000 epochs.

## 5. Splits
- **Classification:** multi-label iterative stratification (Sechidis et al., 2011) over the eligible
  nodes, one split per (dataset, node set, train fraction, seed).
  - Validation = 25% of each training set, stratified the same way.
  - Splits are computed once and cached, keyed by a hash of the split code; every method loads the same
    file.
  - Per-label train, inner, validation and test positive counts for every split:
    `results/statistics/split_label_support.csv`.
  - Across the 270 distinct final classification splits, no label is absent from any train or test set;
    at most one label (8 nodes in BlogCatalog) is absent from small BlogCatalog validation sets.
    **Count corrected 2026-10-03 (§15):** the previous description said 540; repeated cache representations
    are not additional distinct splits.
- **Link prediction:** described in §9.
- **Seeds:** 0–9, recorded in `configs/seeds.yaml`. Seeds are independent replicates, each a different
  split plus a different initialisation. Ten seeds give more stable means and variance estimates and
  more power for the paired comparisons.

## 6. Metrics
- **Node classification:** Macro-F1 (**primary**) and Micro-F1, with the top-k decision rule.
  - Diagnostic: Macro-F1 over labels present in the test set, plus the count of absent labels.
  - S4 (0.5 threshold) is reported only.
- **Link prediction:** ROC-AUC (**primary**) and average precision.
- **Timing:** wall-clock seconds per phase, and peak RSS.
- **Labels without positives (frozen rule, applies to validation and test).** Macro-F1 is the unweighted
  mean over **all** L labels (`f1_score(average="macro", zero_division=0)`). A label with no positives in
  the scored partition contributes F1 = 0, whether or not it is predicted. So it adds the same constant to
  every method and every p/q candidate scored on that partition, and it never depends on test data.
  - The number of such labels is recorded per row (`labels_absent`, `val_labels_absent`).
  - The present-labels Macro-F1 is a reported diagnostic only; it is never used for selection or
    confirmatory tests.
  - Unit test: `test_label_without_positives_contributes_zero_whatever_is_predicted`.

## 7. Validation and hyperparameter selection (test labels never used)
- **H1, E1 (M3-sel).** For each (dataset, node set, train fraction, seed), the (p, q) ∈ {0.25, 0.5, 1,
  2, 4}² with the best validation Macro-F1 (ties go to grid order) is used, and its single test
  evaluation is reported. Saved to `results/aggregated/classification_main_node2vec_selected.csv` with
  dataset, seed, fraction, selected p and q, validation score, and test Macro- and Micro-F1.
- **Lock for E2/E3 (M3-lock).** For each dataset, the single (p, q) with the highest **mean validation**
  Macro-F1 over the 10 seeds at the reference setup (clean graph, d = 128, 50% labels, eligible, top-k,
  raw features); ties go to grid order. Computed by `scripts/lock_reference.py classification_main`
  after E1 and before E2/E3. Not re-selected per dimension or after corruption.
- **H2, GCN.** Weight decay ∈ {0, 5e-5, 5e-4} and the epoch count are selected on validation nodes,
  then the model is retrained on all training nodes and tested once.
  - Locked for E3: the modal selected weight decay (ties go to the smaller value) and the median
    selected epoch count, over the 10 seeds at the reference setup.
- **H3, LINE budget.** Done, validation only: 10⁸ per order (`pilot_line_budget_locked_budget.csv`).
- **Link prediction (M3-lp).** Per (dataset, seed, protocol), (p, q) is selected on validation edges from
  the inner split of the residual graph, with embeddings re-learned without those edges.
- A unit test verifies that permuting the test labels leaves every selection unchanged.

## 8. Perturbation levels (E3)
- **Missing edges:** a fraction ∈ {0, 0.1, 0.3, 0.5} of edges removed uniformly at random, **subject to the
  number of connected components remaining fixed**, as in [4] §4.5. Only edges outside a random spanning
  forest are eligible; unit-tested.
- **Noisy edges:** {0.1, 0.3, 0.5}·|E| uniform non-edges added.
- One perturbed graph per (dataset, kind, level, seed), shared by all methods.
- The test nodes are the clean graph's eligible nodes.
- Level-0 rows of M1, M2, M3-lock, M4 and M5 must reproduce E1 bit for bit (`scripts/check_clean_reuse.py`).

## 9. Link-prediction protocols (E4)
- **Standard (primary).**
  1. Hold out 50% of edges (outside a random spanning forest, so every component stays connected) before
     any embedding.
  2. Learn embeddings on the residual graph only.
  3. Train the edge classifier (L2 logistic regression) on residual edges plus an equal number of
     disjoint non-edges.
  4. Test once on the held-out edges plus an equal number of non-edges.
- **Strict held-edge (S5).** The held-out pool is split into disjoint classifier-train and
  classifier-test halves; the embedding sees neither. The test set is half of the standard one.
  Reported separately.
- **Operators:** Average, Hadamard, Weighted-L1, Weighted-L2. Selection uses Hadamard.
- **Safeguards, all unit-tested:**
  - held-out edges are absent from the embedding graph;
  - train and test positives are disjoint;
  - train and test negatives are disjoint;
  - negatives are non-edges;
  - components are preserved;
  - the inner validation split contains no test edge;
  - strict halves are disjoint and unseen by the embedding;
  - *(added post-hoc 2026-10-01, §15 M1)* validation (inner) negatives are non-edges of the FULL graph, so they
    contain no held-out test edge, and they are disjoint from the final test negatives. The original E4 run
    violated this; the list above did not test it.

## 10. Statistics (pre-specified; `configs/statistics.yaml`)
- Per configuration: mean, sample standard deviation and n.
- **Pairing.** Methods are paired by seed within the same dataset and evaluation context, so they share
  the split (and any perturbation). The unit of analysis is the per-seed difference (n = 10).
- **Primary test.** Two-sided paired t-test on the differences. Reported with the mean difference, its
  95% t-interval, Cohen's d_z and the number of positive differences. Exact p-values are reported.
- **Sensitivity test (original pre-specification).** "Exact Wilcoxon signed-rank." Shapiro–Wilk p on the
  differences is reported as a descriptive check only; it does not choose the test. If the two tests
  disagree, both are reported and the disagreement is stated.
  **Calculation qualification added 2026-10-03 (§15):** the frozen SciPy 1.13.1 implementation requests
  `method="exact"` for n ≤ 25. It is exact without zeros or tied absolute differences; zeros trigger the
  normal approximation. Three confirmatory comparisons are exact; PPI tuned minus p=q=1 has two zero
  differences and is approximate. Exploratory tied nonzero cases retain the frozen SciPy values, which
  must not be described as exact tied-sample calculations. No statistical procedure or value is changed.
- **Confirmatory family (the only basis for "statistically significant").** E1, Macro-F1, 50% labels,
  eligible nodes, top-k, clean graph: M3-sel vs M1 and M3-sel vs M2 on both datasets (4 tests), with a
  Holm correction at α = 0.05.
- **Everything else is exploratory.** It is reported with effect sizes and CIs, Holm-corrected within
  each results file, and labelled exploratory.
- Relative differences are reported as (a − b) / b alongside the absolute differences.

## 11. Timing protocol (E5)
- **Graphs:** Erdős–Rényi G(n, m) with average degree 10, graph seed 1000 + rep, and
  n ∈ {10k, 50k, 100k, 250k, 500k, 1M}.
- **Methods:** M3 (second-order walker with p = q = 1) and M1.
- **Same policy for both:** single-threaded numba walks, gensim with 8 worker threads (corpus-file
  mode), and one fresh process per run. The machine runs nothing else.
- **Repetitions:** 3 for n ≤ 250k (median and range reported). One run each at 500k and 1M, labelled
  **single-run endpoints**: no error bars and no variance or statistical claims.
- **Recorded:** Mac model, CPU, cores, threads, memory, Python and library versions, n, |E|, tokens,
  graph seed, configuration, raw wall-clock time per phase (graph, walk, corpus write, vocabulary,
  training), and peak RSS.
- **Memory and thermal guard.** The series stops at the first run that grows swap by more than 512 MB, or
  after which a thermal or performance warning is recorded (`pmset -g therm`, stored raw per run). It also
  stops on abnormal termination. The largest cleanly measured size is then reported.
- Hierarchical softmax (M1) and negative sampling (M3) have different per-token costs. This is a
  property of the methods and is reported as such.

## 12. Exact experiment matrix and runtime estimate

- **Embedding fit:** one full embedding training. It dominates cost.
- **Evaluation-only operation:** one one-vs-rest logistic-regression fit and prediction, which reuses an
  embedding.
- **Estimated runtime:** measured per-run costs (probes, 8 parallel single-threaded workers on the M4)
  multiplied by counts, divided by 8. The estimate is marked where a per-run cost is extrapolated.

| ID | Datasets | Methods / arms | Configurations | Fractions | Seeds | Perturbation | Embedding fits | Other model fits | Evaluation-only ops | Est. wall-clock |
|---|---|---|---|---|---|---|---|---|---|---|
| **E1** classification_main | BC, PPI | M1, H1 grid (25; includes M2, yields M3-sel and S6), M4, S7, M5, S1, M6, S2 | PPI node sets: eligible + all (S3) | 10–90% (9) | 10 | none | **600** (300 per dataset) | GCN: 2,160 trainings (720 BC, 1,440 PPI; 3 selection + 1 retrain per split) | 16,200 OvR fits (5,400 BC, 10,800 PPI) | **≈ 4.1 h** (GCN ≈ 40%; the BC GCN per-split cost at max 1000 epochs is extrapolated) |
| **E2** dimension | BC, PPI | M3-lock | d ∈ {16, 32, 64, **128**, 256} | 50% | 10 | none | **100** | — | 200 | **≈ 0.2 h** (d ≠ 128 extrapolated) |
| **E3** robustness | BC, PPI | M1, M2, M3-lock, M4, M5, M6-lock | 7 graph settings: missing {0, .1, .3, .5}, noisy {.1, .3, .5} | 50% | 10 | yes | **700** | GCN: 140 (locked, no selection) | 1,400 | **≈ 2.9 h** (LINE ≈ 45%) |
| **E4** link_prediction_main | BC, PPI | L1–L4, M5, M4, M1, M2, M3-lp; protocols standard + S5 | 4 operators | — | 10 | — | **≈ 610** (per dataset × seed: 4 + 25 inner + 1–2 final) | — | ≈ 1,800 edge-classifier fits; 160 heuristic scorings | **≈ 1.6 h** |
| **E5** scalability | ER graphs | M3, M1 | 6 sizes | — | 3 reps ≤ 250k, 1 rep at 500k and 1M | — | **28** timed runs | — | — | **≈ 4.2 h** (runs alone; ≥ 100k extrapolated from 10k/50k throughput) |
| **Total** | | | | | | | **≈ 2,040 embedding fits + 2,300 GCN trainings** | | | **≈ 13.0 h** |

**Order.**

1. E1.
2. `select_node2vec.py` and `lock_reference.py`.
3. E2, E3 and E4.
4. `check_clean_reuse.py robustness classification_main`.
5. E5, alone.
6. Aggregation, statistics, sanity checks, tables and figures.

**Disk.**

- Persistent: under 0.5 GB. That covers raw and aggregated results (about 50 MB), the run log (about
  20 MB) and the split cache (about 8 MB for classification plus about 0.3 GB for link-prediction
  splits).
- Transient: E5 corpus files up to about 6 GB at 1M nodes, deleted after each run.

**Execution after approval.** E1 **only**, then a stop for the E1 integrity review. E2–E4 run after
approval, and E5 last.

## 13. Identifiers and provenance
- Each invocation gets `experiment_run_id = <name>_<UTC time>_<random>`. Each job gets
  `run_id = <experiment_run_id>-<index>`.
- Every raw row carries: run_id, code fingerprint, config hash (the full configuration is in the run
  log), dataset sha256, split_id, seed, method, and timestamp. Hardware is in the run log.
- Raw files are never overwritten: earlier versions are moved to `results/raw/archive/`, and the run log
  is append-only.

## 14. What does not change after approval
Everything in §1–§13. In particular: the primary/sensitivity designations, the metrics, the selection
rules and locks, the perturbation levels, both link-prediction protocols, the LINE budget, the GCN
schedule, the statistics plan and the timing protocol.

## 15. Amendments and post-hoc changes log

**Pre-run amendments** (2026-09-30, before any E1–E5 run; no final test result existed or was viewed).
These were made after verifying [4] against its arXiv copy
(`references/grover2016_node2vec_arXiv1607.00653.pdf`, sha256 `93108944…f2ac220c`).

| ID | Amendment | Basis |
|---|---|---|
| A1 | Missing-edge perturbation keeps the number of connected components fixed | [4] §4.5 text; previously an unconstrained class-C choice |
| A2 | Added S7 LINE-Original | [4] §4.2 budget rule; fidelity arm, parallel to Spectral-Original |
| A3 | Spectral arms renamed: M5 = Spectral-Normalised (improved baseline), S1 = Spectral-Original (fidelity arm) | validation-only pilot + [4] §4.2 |
| A4 | Frozen rule for labels without positives (§6) | pre-run definition; unchanged implementation |
| A5 | E5 repetitions: 3 through 250k; single-run endpoints at 500k and 1M; thermal guard added | user decision |
| A6 | Recorded: [4]'s "DeepWalk" used negative sampling (fidelity arm = M2); [4]'s link-prediction PPI is a different 19,706-node graph, so no link-prediction comparison with [4] is valid | [4] §4.2, §4.7 |

The confirmatory family (§10) is unchanged.

**Post-hoc changes** (after E1 starts):

| Date (UTC) | Change | Effect on results | Test results seen before the change? |
|---|---|---|---|
| 2026-09-30 10:30 | Added `scripts/check_integrity.py` (analysis-only completeness and traceability check). The code fingerprint for later runs changes because of this file only. | none; E1 runs under `3d64656efc7cac7f` | no (E1 had produced no output yet) |
| 2026-09-30 14:05 | Analysis bug fix in `scripts/run_statistics.py` and `scripts/plot_classification.py`. GCN rows store `feature_scaling = "n/a"`, which pandas parses as NaN, so the filter silently dropped GCN from the exploratory tests and figures. The fix treats NaN as "n/a". | none on raw or aggregated results or on the confirmatory family (no GCN in it); GCN now enters the exploratory comparisons as the protocol specifies | E1 summary tables had been viewed; the fix is a parsing correction independent of any value |
| 2026-09-30 (after E1 approval) | **Efficiency/identity amendment, not a scientific protocol change (user-directed).** When a method's resolved configuration is identical to another's for a dataset (PPI in E3: `node2vec_locked` = validation-selected (1, 1) = `node2vec_p1_q1`), it is computed **once**. The canonical rows carry `also_reported_as`, and `results/aggregated/<exp>_aliases.csv` records the mapping. No duplicated rows. E1 unaffected. | E3 PPI: 70 duplicate jobs not run | E1 results seen; the rule depends only on configuration identity |
| 2026-09-30 (after E1 approval) | Analysis-only tools: `check_integrity.py` extended to perturbations and aliases; `check_integrity_lp.py` (link-prediction completeness + leakage re-verification from the cached splits); `check_clean_reuse.py` dimension filter; `gcn_convergence.py`, a derived, descriptive GCN convergence indicator. It stores the raw margin over a trivial label-frequency predictor, plus a flag at a **post-hoc descriptive tolerance of 0.01**; never used for selection. Raw files untouched (E1 raw sha256 `4b125990…36e62a` recorded in `logs/E1_raw_sha256.txt`). | none on results | E1 results seen |
| 2026-09-30 | E2–E4 run under code fingerprint `c735e319e490acca`, which differs from the frozen `3d64656efc7cac7f` only by the amendment and analysis tools above | — | — |
| 2026-09-30 14:32:43–16:20:39 UTC | **Operational incident (not a protocol change).** The machine entered clamshell (lid-closed) sleep on battery during E3; `caffeinate -i` does not prevent lid-close sleep. All processes were suspended and resumed on wake. | None on results: jobs are single-threaded and seeded, and clean-level E3 rows reproduce E1 bit-for-bit. E3 wall-clock is inflated by about 1 h 48 min, and per-job timers exclude the sleep. For E5, sleep events must be checked per run (`pmset -g log`). | — |
| 2026-09-30 ≈20:00 UTC (2026-10-01 IST), **before any E5 run** | E2–E4 integrity frozen, user-approved: E2 100/100 jobs, 200/200 rows; E3 770/770 jobs, 1540/1540 rows, PPI `node2vec_locked` aliased to canonical `node2vec_p1_q1`; E4 120/120 jobs, 960/960 test rows, 1000 selection rows, leakage re-verified; 0 failures. **[Annotation 2026-10-01, final audit: this re-verification did not test the validation negatives, which did contain held-out test edges; the statement "leakage re-verified" is therefore incomplete for the node2vec (p, q) selection stage. See M1 below.]** Hashes in `logs/E2_E4_integrity_frozen.txt` (read-only). | none | E2–E4 seen; nothing changed |
| same, **before any E5 run** | **E5 timing-boundary clarification** (§11 lists phases but names no headline quantity). Primary: `embedding_seconds` = walk + corpus write + vocabulary + training, i.e. from the generated CSR graph to trained vectors, identical for both methods. Excluded for both: graph generation (same code; reported separately as `graph_seconds`), interpreter start and imports, graph checksum, temp-file deletion and bookkeeping. Secondary: `wall_seconds` = the whole fresh child process. node2vec uses rejection sampling, so it has no alias-table preprocessing; all node2vec-specific work is inside `walk_seconds`. Numba walkers are compiled or loaded once before the series, outside every measurement. Summary: median and range (3 reps); n = 1 endpoints value only. `scripts/aggregate_scalability.py` was written and tested on smoke data before E5. | defines the reported quantity | no E5 result existed |
| same, **before any E5 run** | **E5 measurement quality control (instrumentation only; the timed child code is unchanged apart from a post-timer graph sha256).** `run_id`s; UTC start/end; per-run sleep check (`pmset -g log` Sleep/Wake/DarkWake inside [start−1 s, end+1 s], plus wall-clock minus `perf_counter` gap > 2 s, since mach_absolute_time stops in sleep). An overlapping attempt, or one not on AC power with the lid open throughout, is **invalid** and rerun (max 2), linked by `replaces_run_id`/`replaced_by_run_id`. 10 s sampler: max swap, memory-pressure level, OS thread count of the child, and AC power. The run is killed if swap grows > 512 MB (the §11 threshold) or pressure is critical; the run is then not clean and the series stops, as §11 requires. Runs are launched under `caffeinate -dims` (refuses otherwise). `run_scalability.py` now imports `_env` like every other script (BLAS/OpenMP/numba pools = 1; gensim workers = 8; walks single-threaded, no numba `parallel`). **Order:** sizes ascending; method order counterbalanced (node2vec first on even reps, DeepWalk first on odd reps; both endpoints are rep 0), with a uniform 30 s gap before every run. No run is ever invalidated for its timing value. A machine/environment snapshot is written per series to `environment/<experiment_run_id>_environment.json`. Instrumentation smoke-tested on 2k/5k-node graphs (`smoke_scalability`, not results). E5 code fingerprint `6fde0b3dea9c5b2b`. | none on the timed phases | no E5 result existed |
| 2026-09-30T20:18:59Z – 2026-10-01T00:03:49Z | **E5 executed and integrity-approved (user, 2026-10-01).** Raw sha256 `c7c5d8c4…2fde6b9` (`logs/E5_raw_sha256.txt`); experiment_run_id `scalability_2026-09-30T201900Z_8dea5a`; code fingerprint `6fde0b3dea9c5b2b`. Qualifications recorded exactly: (1) one timing attempt (`…-001`, DeepWalk, 10k, rep 0) was **invalidated because AC power disconnected before the measurement**; it was excluded for this documented external condition and **rerun once** under valid AC conditions (`…-002`, `replaces_run_id` linked). (2) **No measurement was removed because of its numerical timing value.** (3) All **28 planned valid measurements** were obtained (24 at 10k–250k, n = 3 per method and size; 4 single runs). (4) No valid run overlapped a sleep event. (5) No valid run experienced swap growth (for every valid run the maximum swap sampled during the run equals its starting value; swap only decreased over the series, 854 → 822 MB; memory-pressure level 1 throughout). (6) No valid run triggered a thermal or performance warning (`pmset -g therm` raw text stored per run). (7) **500k and 1M are single-run exploratory endpoints: no error bars, no variance claims and no significance claims are permitted for them.** (8) Starting swap was non-zero (854 MB) but remained stable. (9) The interactive development session remained resident during timing; this is disclosed (§11's "the machine runs nothing else" was met except for this session and OS processes). (10) DeepWalk (hierarchical softmax) and node2vec (negative sampling, 5 negatives) have intentionally different training mechanisms, and gensim's worker utilisation differs between them, so E5 timings are **implementation-level pipeline timings** of the two reproduction pipelines, not a pure algorithmic-complexity comparison. Raw E5 measurements are unaltered. | none on results | E5 seen; nothing changed |
| 2026-10-01 | **Manuscript reconstruction, analysis-only (no new experiment).** Added `scripts/build_registry.py` (writes `results/RESULTS_REGISTRY.csv`, `tables/generated/*.tex`, `tables/generated/numbers.tex` and `results/statistics/rare_label_support_summary.csv` from existing aggregate/statistics files) and `scripts/make_paper_figures.py` (final manuscript figures from aggregate files only), plus `tests/test_registry.py` (registry agrees with its source files). The E5 figure is re-plotted with distinct marker shapes and line styles per method so the near-coincident 500k/1M single-run markers are distinguishable; **no x- or y-value is moved** and no error bar is drawn for n = 1. `aggregate_scalability.py` and all raw/aggregate files are unchanged. Evidence frozen in `FINAL_EVIDENCE_MANIFEST.md`. | none on results | all results seen; nothing changed |
| 2026-10-01 | **Correction of an informal description (documentation only).** `REPRODUCIBILITY_PLAN.md` F-3 described the 0.5-threshold rule (S4) as "predicts almost nothing (F1 ≈ 0)", a probe-stage observation. The E1 data show this holds only for some arms (Spectral-Original, GCN degree-bins, PPI Spectral-Normalised/LINE: Macro-F1 ≤ 0.03) and not in general (e.g. BlogCatalog DeepWalk Macro-F1 0.154 under S4 vs 0.240 under top-k). The manuscript uses the measured S4 values; S4 remains diagnostic only and never drives conclusions. | none | yes |
| 2026-10-01 (discovered during the final independent audit, after all results had been seen) | **M1 — post-hoc correction of a link-prediction model-selection defect (real protocol defect, not a reanalysis choice).** The inner (selection) split was built by `link_split(residual_adj, …)`, so its negatives were non-edges of the **residual** graph. Held-out test edges are not in that graph, so on average 521.8 (BlogCatalog) and 46.5 (PPI) held-out test positives per seed (0.31 % / 0.25 % of the validation negatives) were labelled as **validation negatives**, and about 512 / 49 validation negatives coincided with final test negatives. This violates the separation of selection data from test data; the earlier statements "all positive and negative sets are disjoint" (manuscript) and "leakage re-verified" (entry above) were therefore false/incomplete for the selection stage. **Affected:** only `node2vec_selected` (the only E4 arm with validation-based selection), both datasets, both protocols, all 10 seeds, selection stage only. **Unaffected (by code inspection):** heuristics, Spectral-Normalised, LINE, DeepWalk, node2vec p = q = 1 (never read the inner split); E1–E3, E5. **Fix:** inner negatives = non-edges of the FULL graph, disjoint from the outer test negatives (`splits.link_split(neg_adj=…, exclude=…)`); outer splits, inner positives and strict test sets byte-identical (verified). New tests in `tests/test_protocol.py`; `check_integrity_lp.py` now verifies validation negatives from the split files each run actually used. **Rerun:** only `node2vec_selected`, config `link_prediction_tuned_corrected.yaml` (method config hash identical, `074b66ee56ff`), experiment_run_id `link_prediction_tuned_corrected_2026-10-01T061812Z_9a90cb`, fingerprint `e0f8d3277f1f3139`, same splits/seeds/grid/settings/analysis; integrity OK. Manuscript E4 evidence = `results/raw/link_prediction_final.csv` (original rows except `node2vec_selected`, numerically equal to the source but not byte-identical, + corrected rows). Originals archived in `results/ORIGINAL_BUG_AFFECTED_E4/` with checksums; details in `E4_CORRECTION_SCOPE.md`. | Standard protocol: selection changed for 0/10 seeds on both datasets → all standard values (Table V) bit-identical. Strict: 1/10 (BlogCatalog) and 3/10 (PPI) seeds changed; M3 mean AUC changed by ≤ 0.0043 / 0.0024. No ranking of methods or operators changed; **no manuscript conclusion changed.** | yes (all results seen; the correction was made because of the defect, independently of its effect) |
| 2026-10-01 (final audit) | **Wilcoxon wording (documentation only).** §10 and `configs/statistics.yaml` say "exact Wilcoxon". The code requests the exact test, but SciPy 1.13.1 switches to the normal approximation when some differences are exactly zero. This happened for the confirmatory PPI tuned − node2vec(p = q = 1) comparison (2 zero differences; p_W = 0.401). The value is unchanged; the manuscript now labels the column "Wilcoxon signed-rank p" and notes the approximation. The §10 rule "if the tests disagree, state it" is now applied in the manuscript to BlogCatalog tuned vs DeepWalk (t-test p = 0.045, Wilcoxon p = 0.064; not significant after Holm either way). | none on results | yes |
| 2026-10-01 (final audit) | **Manuscript/documentation corrections, analysis only (no experiment).** Spectral claim qualified with the opposite-spectrum pilot values (already in `pilot_spectral`); abstract wording on dimension, PPI (1, 1) (per-seed E1 selection chose (1, 1) for 2/10 seeds; the E2/E3 lock is a mean over seeds) and Spectral-Original vs -Normalised; unsupported self-loop effect claim removed; GCN epoch wording matched to the implementation (validation-selected epoch count, fixed-length retraining); p/q surface described as monotone in q but not in p; LINE pilot 3×10⁶ value reported; E3 clean value of the locked node2vec explained and the duplicated PPI legend entry removed; isolated-PPI-node cause stated (tested); E4 negative sampling described; E5 p = q = 1 / no alias-table limitation disclosed; four limitations added. `run_all.py --mode full` (a stale, non-functional promise) removed; the ordered procedure is in `REPRODUCE.md`. New registry IDs (`E1.*.sel.p1q1.f50`, `PS.*.specopp*`, `E4.corr.*`). | none on results | yes |
| 2026-10-03 (user-authorized bounded final-audit corrections) | **Publication wording, documentation and integrity exit status only.** Corrected the dataset-specific Spectral-Original comparison, dimension plateau wording and context-window inference; qualified Wilcoxon terminology for tied nonzero exploratory differences while retaining the frozen SciPy procedure and all statistical values. Corrected the current count to 270 distinct classification splits (previous documentation said 540); duplicate cache copies are not independent splits. Updated stale fidelity/manifest/registry/reproduction/report descriptions and the E5 status comment. Integrity scripts now exit nonzero when their existing checks find problems; CLI regression tests use corrected and archived contaminated E4 evidence. Derived publication hashes are refreshed after rebuilding. **E1–E5 and corrected E4 evidence remain frozen; no experiment is authorized or run.** | none on scientific values, tables, data figures or primary analyses | yes; corrections follow the accepted independent audit |
