# Final Evidence Manifest (frozen 2026-10-01, before manuscript reconstruction)

This snapshot fixes the complete experimental evidence for the final manuscript.
After this point **no raw experimental output may change**. The registry, tables, figures and text were derived
from the files below by analysis-only scripts. Under the accepted independent audit and the bounded correction
authorization of 2026-10-03, E1–E5 aggregates, statistics, registry values, tables and data figures also remain
frozen; only authorized wording, documentation, integrity exit status and publication build files are updated.

- **Verification:** `shasum -a 256 -c logs/FINAL_EVIDENCE_sha256.txt` (run from `research/`). The list covers raw,
  aggregate, statistics, table and figure files. It is read-only. Since the E4 correction (M1, 2026-10-01) its
  `logs/runs.jsonl` line reports FAILED by design: the log is append-only and the rerun appended 20 records; the
  frozen hash still matches the first 2,129 lines. Post-correction evidence is hashed in
  `logs/E4_CORRECTION_sha256.txt`.
- **Publication/documentation hashes:** `logs/FINAL_DERIVED_sha256.txt` describes the current publication
  artifacts and bounded correction files. It is refreshed after the final rebuild. This refresh does not
  replace or alter `FINAL_EVIDENCE_sha256.txt`, `E4_CORRECTION_sha256.txt`, the archive's `SHA256SUMS`, or any
  other frozen raw-evidence hash record. Tables, data figures and statistical files retain their hashes.
- **Raw-file hashes recorded at each integrity freeze still match:** E1 `logs/E1_raw_sha256.txt`, E2–E4
  `logs/E2_E4_integrity_frozen.txt`, E5 `logs/E5_raw_sha256.txt` (re-checked 2026-10-01).
- **Governing documents:** `EXPERIMENT_PROTOCOL_FROZEN.md` (protocol + §15 amendment/post-hoc log),
  `METHOD_REGISTRY.md` (IDs M1–M6, L1–L4, H1–H3, S1–S7), `PROTOCOL_FIDELITY_REPORT.md` (comparability with [4]).
- **Datasets (sha256 of the raw files, pinned in `configs/datasets.yaml`):**
  BlogCatalog `d4f4fb89ce1ccd4b7e2a183386c000773cc9362cc61f1be5b246a6d9c259da8f`,
  PPI `8a32b88b0576276f02d7aaa3fd282e8617a3e6db8d39abb6212a283363bf1183`. Every E1–E4 raw row carries the
  dataset sha256; all rows match these two values.
- **Original paper [4]:** arXiv:1607.00653, `references/grover2016_node2vec_arXiv1607.00653.pdf`
  (sha256 `931089441454e76f93f0d4da5ae92a9731df87c0d7c7da80b00dde05f2ac220c`).
- **Environment:** Python 3.12.14; numpy 1.26.4, scipy 1.13.1, pandas 3.0.6, scikit-learn 1.9.1, networkx 3.7,
  gensim 4.3.3, numba 0.67.0, torch 2.14.0, torch-geometric 2.8.0.post1, matplotlib 3.11.2 (`uv.lock`;
  `environment/*.json`). Hardware: MacBook Pro (Mac16,1), Apple M4, 10 cores (4P + 6E), 16 GB RAM, macOS 27.0.1, CPU only.
- **Code fingerprints** (sha256 over `src/**/*.py`, `scripts/*.py`, `configs/**/*.yaml`, first 16 hex):
  E1 `3d64656efc7cac7f` (frozen protocol); E2–E4 `c735e319e490acca` (differs from the frozen code only by
  analysis/identity tools logged in §15); E5 `6fde0b3dea9c5b2b` (adds E5 instrumentation, logged in §15).
  Corrected E4 ran under `e0f8d3277f1f3139` (M1, §15). The earlier reconstruction fingerprint
  `b2965d69eb633880` is historical, not the present code. The independent audit found the pre-correction-pass
  code fingerprint `021992172726ca03`. The current fingerprint after the authorized bounded corrections is
  `48135b125ea0f279`: the only source/script/config changes in this pass are the statistics docstring,
  integrity-check exit statuses, statistics configuration comments and E5 status comment. No experiment
  ran under this current fingerprint. Tests and Markdown documents are outside the fingerprint definition.

## E1 — Node classification (classification_main)

| Item | Value |
|---|---|
| experiment_run_id | `classification_main_2026-09-30T102547Z_83ca34` (640 jobs; 17,280 raw rows) |
| Code fingerprint | `3d64656efc7cac7f` |
| Configuration | `configs/experiments/classification_main.yaml`, `configs/classification.yaml`, `configs/methods/*.yaml`; d = 128, r = 10, l = 80, k = 10, 1 epoch; fractions 10–90 %; seeds 0–9; node sets eligible (primary) and all (S3); decision rules top-k (primary) and 0.5 threshold (S4) |
| Raw | `results/raw/classification_main.csv` |
| Aggregates | `results/aggregated/classification_main_summary.csv`, `…_node2vec_selected.csv`, `…_node2vec_selection_counts.csv`, `…_locked_reference.csv`, `…_gcn_convergence.csv` |
| Statistics | `results/statistics/classification_main_confirmatory.csv` (**confirmatory**, 4 tests, Holm), `…_paired_tests.csv` (exploratory, Holm per file), `…_sanity.txt`, `split_label_support.csv`, `split_quality.csv`, `rare_label_support_summary.csv` (derived 2026-10-01) |
| Tables | `tables/generated/tab_classification.tex`, `tab_original.tex`, `tab_confirmatory.tex` |
| Figures | `figures/generated/paper_classification.pdf`, `paper_pq_surface.pdf` (S6, descriptive) |
| Qualifications | Three BlogCatalog GCN-identity runs (fractions 10 %, 30 %, 50 %; seeds 9, 3, 6) ended at trivial-predictor level and are retained under the frozen protocol; GCN-degree (S2) is at trivial-predictor level for most BlogCatalog runs; PPI at 90 % labels leaves as few as 3 test positives for some labels |
| Protocol deviations | none in execution. Post-hoc, analysis only: GCN parsing fix in statistics/plots (§15, 2026-09-30 14:05); descriptive GCN convergence indicator with post-hoc tolerance 0.01 |
| Post-hoc analysis-only items | `gcn_convergence.py` indicator; `rare_label_support_summary.csv`; relative differences in `RESULTS_REGISTRY.csv` |

## E2 — Embedding-dimension sensitivity (dimension)

| Item | Value |
|---|---|
| experiment_run_id | `dimension_2026-09-30T140708Z_53e0f2` (100 jobs; 200 raw rows) |
| Code fingerprint | `c735e319e490acca` |
| Configuration | `configs/experiments/dimension.yaml`; M3-lock (BlogCatalog p = q = 0.25; PPI p = q = 1); d ∈ {16, 32, 64, 128, 256}; 50 % labels; 10 seeds |
| Raw / aggregates | `results/raw/dimension.csv`; `results/aggregated/dimension_summary.csv`, `dimension_aliases.csv` (empty) |
| Statistics | `results/statistics/dimension_paired_tests.csv` (no between-method pairs: one method), `dimension_sanity.txt` |
| Figure | `figures/generated/paper_dimension.pdf` |
| Qualifications | PPI lock equals p = q = 1, so the PPI curve is node2vec (p = q = 1). The d = 128 rows reproduce E1 for the same configuration |
| Deviations / post-hoc | none |

## E3 — Robustness to missing / noisy edges (robustness)

| Item | Value |
|---|---|
| experiment_run_id | `robustness_2026-09-30T142227Z_9aee43` (770 jobs; 1,540 raw rows) |
| Code fingerprint | `c735e319e490acca` |
| Configuration | `configs/experiments/robustness.yaml`; missing {0, 0.1, 0.3, 0.5} (component count fixed), noisy {0.1, 0.3, 0.5}·\|E\|; M1, M2, M3-lock, M4, M5, M6-lock; 50 % labels; 10 seeds |
| Raw / aggregates | `results/raw/robustness.csv`; `results/aggregated/robustness_summary.csv`, `robustness_aliases.csv`, `robustness_gcn_convergence.csv` |
| Statistics | `results/statistics/robustness_paired_tests.csv` (252 exploratory comparisons), `robustness_sanity.txt` |
| Figure | `figures/generated/paper_robustness.pdf` |
| Qualifications | PPI `node2vec_locked` = `node2vec_p1_q1` (identical resolved configuration; computed once, aliased). Level-0 rows reproduce E1 bit for bit (180/180). GCN uses the locked weight decay/epochs (no per-run selection); no E3 GCN run collapsed |
| Deviations | operational: lid-close sleep 14:32–16:20 UTC during E3 (no effect on results; §15) |
| Post-hoc | identity/alias amendment (§15) |

## E4 — Link prediction (link_prediction_main) — ORIGINAL RUN; `node2vec_selected` SUPERSEDED (see the corrected E4 section below)

| Item | Value |
|---|---|
| experiment_run_id | `link_prediction_main_2026-09-30T184351Z_22e831` (120 jobs; 960 test rows + 1,000 selection rows) |
| Code fingerprint | `c735e319e490acca` |
| Configuration | `configs/experiments/link_prediction_main.yaml`, `configs/link_prediction.yaml`; 50 % held-out edges (forest-preserving); standard protocol (**primary**) and strict held-edge protocol (S5); operators Average, Hadamard, Weighted-L1, Weighted-L2; M3-lp selected on validation edges with Hadamard; heuristics L1–L4; 10 seeds |
| Raw / aggregates | `results/raw/link_prediction_main.csv`; `results/aggregated/link_prediction_main_summary.csv` |
| Statistics | `results/statistics/link_prediction_main_paired_tests.csv` (exploratory), `…_sanity.txt` |
| Table | `tables/generated/tab_linkpred.tex` (standard protocol) |
| Qualifications | PPI here is the 3,890-node classification graph, not [4]'s 19,706-node link-prediction graph: **no comparison with [4] Table 4 is valid**. Leakage re-verified from cached splits |
| Deviations / post-hoc | none |

## E4 — CORRECTED evidence used by the manuscript (link_prediction_final; post-hoc correction M1, §15)

| Item | Value |
|---|---|
| Superseded | `node2vec_selected` rows of `link_prediction_main` (validation negatives sampled from the residual graph contained held-out test edges). Archived unchanged in `results/ORIGINAL_BUG_AFFECTED_E4/` (`SHA256SUMS`) |
| Corrected run | `link_prediction_tuned_corrected_2026-10-01T061812Z_9a90cb`, fingerprint `e0f8d3277f1f3139`, raw sha256 `49f4976764e633ba1bc511ca5fda50e45604c3f59721f09a62e3ef1ce03a271d`, splits `106b498b22f3`; integrity + leakage OK |
| Manuscript evidence | `results/raw/link_prediction_final.csv` (sha256 `acd9d7abe81ab62eeb595d78db8385b16a757fb6c11db6e44fa018293de807fc`): original rows except `node2vec_selected` (values numerically equal to the source; not byte-identical) + corrected rows; `results/aggregated/link_prediction_final_summary.csv`, `results/statistics/link_prediction_final_paired_tests.csv`, comparison files `link_prediction_correction_*.csv`, `link_prediction_original_contamination.csv` |
| Effect | standard protocol bit-identical (0/10 selections changed); strict 1/10 and 3/10 changed, operator mean AUC changes ≤ 0.0043 (BlogCatalog) / 0.0024 (PPI); no ranking or conclusion changed (`E4_CORRECTION_SCOPE.md`) |
| Note | `logs/runs.jsonl` is append-only; the frozen hash below covers its first 2,129 lines (`head -2129 logs/runs.jsonl \| shasum -a 256`) |

The E4 "Leakage re-verified" qualification above is **incorrect for the selection stage** (see M1).

## E5 — Timing / scalability (scalability)

| Item | Value |
|---|---|
| experiment_run_id | `scalability_2026-09-30T201900Z_8dea5a`, 2026-09-30T20:18:59Z – 2026-10-01T00:03:49Z |
| Code fingerprint | `6fde0b3dea9c5b2b` |
| Configuration | `configs/experiments/scalability.yaml` (config sha256 `a083e1a3…d485a03e`); Erdős–Rényi G(n, m), average degree 10, graph seed 1000 + rep; node2vec p = q = 1 (negative sampling) and DeepWalk (hierarchical softmax); single-threaded numba walks; gensim 8 workers (corpus-file mode); fresh process per run; counterbalanced order; 30 s gaps |
| Raw / aggregates | `results/raw/scalability.csv` (29 attempts: 28 valid + 1 invalid); `results/aggregated/scalability_summary.csv`, `scalability_graphs.csv` (both methods saw identical graphs, sha256-checked), `scalability_invalid.csv` |
| Environment | `environment/scalability_2026-09-30T201900Z_8dea5a_environment.json` |
| Table / figure | `tables/generated/tab_timing.tex`; `figures/generated/paper_scalability.pdf` (regenerated 2026-10-01 with distinct markers; values unchanged). The earlier `figures/generated/scalability.pdf` from `aggregate_scalability.py` is kept but not used in the manuscript |
| Qualifications | one attempt invalidated (AC power disconnected before the measurement) and rerun once; no run removed for its timing value; 28/28 planned valid; no sleep overlap, swap growth or thermal warning in any valid run; starting swap 854 MB, stable; interactive development session resident (disclosed); **500k and 1M are single-run exploratory endpoints (no error bars, variance or significance claims)**; timings compare the two implemented pipelines (different training objectives and worker behaviour), not algorithmic complexity |
| Deviations | none beyond the documented invalid attempt |

## Validation-only pilots (inputs to locked choices and cited diagnostics; not primary comparisons)

| Pilot | experiment_run_id | Output used |
|---|---|---|
| H3 LINE budget | `pilot_line_budget_2026-09-30T093007Z_78ac12` | 10⁸ samples per order (`pilot_line_budget_locked_budget.csv`) |
| Spectral variants | `pilot_spectral_2026-09-30T092913Z_7cd4dd` | M5/S1 definitions (`pilot_spectral_validation_summary.csv`) |

## Derived evidence layer (regenerable; analysis only)

| File | Generator |
|---|---|
| `results/RESULTS_REGISTRY.csv` | `scripts/build_registry.py` |
| `tables/generated/numbers.tex`, `tab_*.tex` | `scripts/build_registry.py` |
| `tables/generated/dataset_table.tex` | `scripts/generate_dataset_table.py` |
| `figures/generated/paper_*.pdf` | `scripts/make_paper_figures.py` |

## sha256 of the frozen files

```
4b12599035a91db201a919f618b43e829e4dfdfd66483d321fed9ace3936e62a  results/raw/classification_main.csv
beb2ba54cc3632cfba02014cb515a783d695d1ecc710ef2c2f75eccfe277feeb  results/raw/dimension.csv
ef02bd24fa4117ce530c7eac2013147604b282ec7a701d65fa182fe63fb7ff79  results/raw/robustness.csv
07e0c3de20926dbc3e7fee9b6cf7787f709b2fed0217db366fbb4297edb5583a  results/raw/link_prediction_main.csv
c7c5d8c43f727ec9dd44126dfe6fe631d76cb1c4f11ab85779e68dacc2fde6b9  results/raw/scalability.csv
e93861d0de8a5d6059b719317adf54fde27d7bf52bc668fc13a0f2dba83b07f1  results/raw/pilot_line_budget.csv
235ad23c8b07be1b8cce84facd22586890e9b8f87a62ae65a6991f51e50cce80  results/raw/pilot_spectral.csv
a8529bd91b5b008c5f2a384948041320d05bee1e631ad4495be56624fb0938fb  results/aggregated/classification_main_gcn_convergence.csv
6c81c5416b7a1b2a56c918fe50e6da84b89f88c5f5daa3238316e70163c59e67  results/aggregated/classification_main_locked_reference.csv
51e230763879625af8292264eb1f47ee153c1a4824da7159bd2ad2aac42387cd  results/aggregated/classification_main_node2vec_selected.csv
c4cafe243178f3081f7a7be387af42ddd7d668653c0ce5e8576337b03828ee0a  results/aggregated/classification_main_node2vec_selection_counts.csv
6b40fd37e8d830362e8ba1be40b6ac5dc3778a3005eed31127021e4151d772fa  results/aggregated/classification_main_summary.csv
93dbde832eb1a88c3362efd9971602872284ca7e4729917cf2b778e380f68c80  results/aggregated/dataset_statistics.csv
2f52fb34088efa5a51c4ac86e1481de84c7d2ffac260a6e2d7af97e50ccb4f2d  results/aggregated/dimension_aliases.csv
61375b3d5f1a00abf0a70a93c44c02893c755ccbbcfdc6ad1eac9bcef79b92a8  results/aggregated/dimension_summary.csv
1cb46cac80a276de45e4689a33af097a7e0fa94129e03207afe527b9cb3a9156  results/aggregated/link_prediction_main_summary.csv
338dc45961f089b755c7f514ab07d765c5faa80b6bf45d61955b126cfbeb9079  results/aggregated/pilot_line_budget_locked_budget.csv
e5852f89356cf2a36c03735788ec1f1dfa093602eaab2587fd2ec64f0bea1e17  results/aggregated/pilot_line_budget_validation_summary.csv
7bd90895d340d34e2067b0bf90ccd55c6d2dd471a9c5f677d7594ed771b9319a  results/aggregated/pilot_spectral_validation_summary.csv
5c842581c4fc72126fc0990e7cc6e045ff0e20e37ae9bf649807f7f3e77198ab  results/aggregated/robustness_aliases.csv
b1810caba335c7653b68908b9d6b1308570b5f47ef728ce51bd8e5c63fdcd7a0  results/aggregated/robustness_gcn_convergence.csv
d440a9842a266337275a83722d6b21a638d4b6e0771f441e98dadcf4fc808d61  results/aggregated/robustness_summary.csv
13624dc2497d4d77711f2df4931af0a4b98d828b74f69bc79aa1fe2120cee839  results/aggregated/scalability_graphs.csv
bd8eaad987fd0385172bed96fe963fcb3ec20dc4380aa2b15f834274baf154fd  results/aggregated/scalability_invalid.csv
e85e26ad4719b8a72fe24c79e5052fb07af65cdb12b58b22b3b74a7751a43d6b  results/aggregated/scalability_summary.csv
7b4aaaaeb3b53453b6cad5bd3b5b5022f119c47b833bf07d33ff834d339511cb  results/statistics/classification_main_confirmatory.csv
038eed6457f33ddd94ff0e3c3b9d8c9c9ce44ca69ee05fc4130ae0dd08af56d9  results/statistics/classification_main_paired_tests.csv
d1b954463c0ca0ad349e5d05a3b9078188cfbded5d4eebe307d812183a37387b  results/statistics/classification_main_sanity.txt
1773c9f542b2fec5e543b3b0653161f8c1630ed2e7b215aa0f0fc557d1b068f8  results/statistics/dimension_paired_tests.csv
3f3b32fd3205fae472da60c80b1ab9c978a9f70e3c5a1945293cc7e050df17ab  results/statistics/dimension_sanity.txt
042c5f805419a441608cad220768268c1c56a556a7ea4b0adf2dcfd59edc054a  results/statistics/link_prediction_main_paired_tests.csv
3f3b32fd3205fae472da60c80b1ab9c978a9f70e3c5a1945293cc7e050df17ab  results/statistics/link_prediction_main_sanity.txt
6d4ec7cdb326c1fc63274cb3f3aa857ca967f54c9459a6b4bb12b6c5c0d3c803  results/statistics/robustness_paired_tests.csv
3f3b32fd3205fae472da60c80b1ab9c978a9f70e3c5a1945293cc7e050df17ab  results/statistics/robustness_sanity.txt
84157c9562ace1aa2d14a03070a917b0c46c582434a741c1df709e4a25a2d4d5  results/statistics/split_label_support.csv
27993b7c047cf2be9074a382e5dee0dbc8e89fe34b068a718abfe0c184612505  results/statistics/split_quality.csv
089eba860a181880d93cf447f28cac0d568a5dad99949584885e5c3014feb535  environment/scalability_2026-09-30T201900Z_8dea5a_environment.json
5f27d9bbc157dd1dd3c94e776efe0d1c7a309c5fd7cd169d408853d317f5a343  logs/runs.jsonl
```

Derived artefacts (tables, figures, registry) are hashed separately in `logs/FINAL_DERIVED_sha256.txt` once the manuscript is final.
