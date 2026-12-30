# E4 correction scope (M1: link-prediction model-selection negatives)

Discovered 2026-10-01 during the final independent audit. Logged in `EXPERIMENT_PROTOCOL_FROZEN.md` §15 (entry M1).
This is a post-hoc technical correction of a protocol defect. It was made without regard to the direction of any
result, and the superseded results are preserved unchanged.

## The defect
`repro.experiments.common.link_splits` built the inner (selection) split with
`splits.link_split(outer["residual_adj"], ...)`, so the inner negatives were sampled as **non-edges of the residual
graph**. Held-out test edges are absent from the residual graph, so some of them were sampled and **labelled as
validation negatives**. The inner negatives were also not excluded from the final test negatives.

Census of the original split files (`results/aggregated/link_prediction_original_contamination.csv`), mean per seed,
counted over `inner_train_neg` ∪ `inner_test_neg` (the strict inner halves partition `inner_test_neg`):

| Dataset | validation negatives | held-out test positives among them | final test negatives among them |
|---|---|---|---|
| BlogCatalog | 166,991 | 521.8 (0.31 %) | 512.1 |
| PPI | 18,923 | 46.5 (0.25 %) | 49.0 |

## Affected / unaffected

| | |
|---|---|
| **Affected method** | `node2vec_selected` (M3-lp: (p, q) chosen by validation AUC, Hadamard operator) |
| **Affected stage** | (p, q) selection only. Final embeddings, classifiers and test sets never used the inner split |
| **Affected datasets** | BlogCatalog, PPI |
| **Affected protocols** | standard (selection uses `inner_train_neg` + `inner_test_neg`) and strict (selection uses `inner_strict_*_neg`, halves of `inner_test_neg`) |
| **Affected seeds** | all 10 (0–9); every seed's inner negatives contained held-out test edges |
| **Unaffected methods** | heuristics (CN, Jaccard, Adamic–Adar, PA), Spectral-Normalised, LINE, DeepWalk, node2vec p = q = 1 |
| **Reason unaffected** | code inspection of `repro/experiments/link_prediction.py`: only jobs with `select` in their config read any `inner_*` key; all other methods use only the outer split (`train_pos/neg`, `test_pos/neg`, `strict_*`), which was always sampled against the full graph and is byte-identical before and after the fix |
| **Other validation-selected configurations in E4** | none (`node2vec_selected` is the only method with `select`) |
| **E1–E3, E5** | not affected (classification splits and timing do not use `link_splits`) |

## Fix
`splits.link_split(..., neg_adj=None, exclude=frozenset())`: negatives are non-edges of `neg_adj` (default: the split
graph itself) outside `exclude`. `common.link_splits` passes the FULL graph as `neg_adj` and the outer test
negatives as `exclude` for the inner split. Outer splits, inner positives and the strict test sets are byte-identical
to the original cache (verified for all 20 split files); only `inner_train_neg`, `inner_test_neg`,
`inner_strict_train_neg` and `inner_strict_test_neg` changed. Tests: `tests/test_protocol.py::
test_validation_negatives_are_non_edges_of_the_full_graph` (fails on the pre-fix code; verified) and
`test_residual_negative_sampling_would_be_caught`; `scripts/check_integrity_lp.py` now loads the split file each run
actually used (via `split_id`) and checks validation negatives against the full graph, the test positives and the
test negatives.

## Rerun
| | Original (superseded) | Corrected |
|---|---|---|
| experiment_run_id | `link_prediction_main_2026-09-30T184351Z_22e831` | `link_prediction_tuned_corrected_2026-10-01T061812Z_9a90cb` |
| config | `configs/experiments/link_prediction_main.yaml` | `configs/experiments/link_prediction_tuned_corrected.yaml` (only `node2vec_selected`) |
| method config_hash | `074b66ee56ff` | `074b66ee56ff` (identical) |
| code fingerprint | `c735e319e490acca` | `e0f8d3277f1f3139` |
| split cache | `data/processed/splits/0008c1dcef64` | `data/processed/splits/106b498b22f3` |
| raw | `results/raw/link_prediction_main.csv` (sha256 `07e0c3de…db5583a`; also archived) | `results/raw/link_prediction_tuned_corrected.csv` (sha256 `49f49767…3a271d`) |
| integrity | `check_integrity_lp.py`: validation-negative checks FAIL for all 20 splits (by design; archived output) | `INTEGRITY + LEAKAGE: OK` (20/20 jobs, 160/160 test rows, 1000 selection rows) |

The only intended experimental change was the validation negative set. Same datasets, outer splits, test sets,
seeds, (p, q) grid, embedding configuration, operators, classifier, metrics and statistics.
Evidence that nothing else changed: for the 36 of 40 seed-protocol cells where the selected (p, q) did not change, all
4 × test AUCs are **bit-identical** to the original run.

Manuscript evidence: `results/raw/link_prediction_final.csv` (sha256 `acd9d7ab…de807fc`) = every original row except
`node2vec_selected`, with values numerically equal to the source rows (asserted by `scripts/merge_e4_correction.py`;
not byte-identical, because the CSV round trip can change float and empty-cell serialisation), plus every corrected
`node2vec_selected` row (new run_ids).

## Results: old vs corrected (Hadamard = selection operator; per seed)

| dataset     | protocol   |   seed | old (p,q)    | new (p,q)    |   old_validation_auc |   new_validation_auc |   old_test_roc_auc |   new_test_roc_auc | selection_changed   |
|:------------|:-----------|-------:|:-------------|:-------------|---------------------:|---------------------:|-------------------:|-------------------:|:--------------------|
| blogcatalog | standard   |      0 | (4, 0.25)    | (4, 0.25)    |               0.699  |               0.7002 |             0.7415 |             0.7415 | False               |
| blogcatalog | standard   |      1 | (1, 0.25)    | (1, 0.25)    |               0.7148 |               0.7158 |             0.7372 |             0.7372 | False               |
| blogcatalog | standard   |      2 | (4, 0.5)     | (4, 0.5)     |               0.7227 |               0.7238 |             0.737  |             0.737  | False               |
| blogcatalog | standard   |      3 | (4, 1)       | (4, 1)       |               0.7149 |               0.7158 |             0.7279 |             0.7279 | False               |
| blogcatalog | standard   |      4 | (4, 0.25)    | (4, 0.25)    |               0.7163 |               0.7175 |             0.7426 |             0.7426 | False               |
| blogcatalog | standard   |      5 | (2, 0.25)    | (2, 0.25)    |               0.7183 |               0.7196 |             0.7424 |             0.7424 | False               |
| blogcatalog | standard   |      6 | (2, 0.25)    | (2, 0.25)    |               0.7189 |               0.7198 |             0.7547 |             0.7547 | False               |
| blogcatalog | standard   |      7 | (1, 0.25)    | (1, 0.25)    |               0.7006 |               0.7015 |             0.7306 |             0.7306 | False               |
| blogcatalog | standard   |      8 | (1, 0.25)    | (1, 0.25)    |               0.7086 |               0.7092 |             0.7398 |             0.7398 | False               |
| blogcatalog | standard   |      9 | (2, 0.25)    | (2, 0.25)    |               0.7048 |               0.7056 |             0.7225 |             0.7225 | False               |
| blogcatalog | strict     |      0 | (0.25, 0.5)  | (0.5, 0.5)   |               0.7331 |               0.7356 |             0.7469 |             0.7674 | True                |
| blogcatalog | strict     |      1 | (1, 0.25)    | (1, 0.25)    |               0.7581 |               0.759  |             0.7653 |             0.7653 | False               |
| blogcatalog | strict     |      2 | (4, 0.5)     | (4, 0.5)     |               0.7578 |               0.7577 |             0.7661 |             0.7661 | False               |
| blogcatalog | strict     |      3 | (4, 1)       | (4, 1)       |               0.7498 |               0.7504 |             0.7586 |             0.7586 | False               |
| blogcatalog | strict     |      4 | (4, 0.25)    | (4, 0.25)    |               0.7557 |               0.7563 |             0.7696 |             0.7696 | False               |
| blogcatalog | strict     |      5 | (2, 0.25)    | (2, 0.25)    |               0.7522 |               0.7543 |             0.7694 |             0.7694 | False               |
| blogcatalog | strict     |      6 | (2, 0.25)    | (2, 0.25)    |               0.7562 |               0.7547 |             0.7822 |             0.7822 | False               |
| blogcatalog | strict     |      7 | (0.25, 0.25) | (0.25, 0.25) |               0.7407 |               0.7424 |             0.7645 |             0.7645 | False               |
| blogcatalog | strict     |      8 | (1, 0.25)    | (1, 0.25)    |               0.7492 |               0.7517 |             0.7682 |             0.7682 | False               |
| blogcatalog | strict     |      9 | (2, 0.5)     | (2, 0.5)     |               0.7412 |               0.7444 |             0.7712 |             0.7712 | False               |
| ppi         | standard   |      0 | (0.25, 4)    | (0.25, 4)    |               0.7127 |               0.7127 |             0.702  |             0.702  | False               |
| ppi         | standard   |      1 | (0.5, 4)     | (0.5, 4)     |               0.7067 |               0.7075 |             0.7015 |             0.7015 | False               |
| ppi         | standard   |      2 | (0.5, 4)     | (0.5, 4)     |               0.7083 |               0.7089 |             0.7317 |             0.7317 | False               |
| ppi         | standard   |      3 | (0.25, 2)    | (0.25, 2)    |               0.6965 |               0.697  |             0.7153 |             0.7153 | False               |
| ppi         | standard   |      4 | (0.25, 2)    | (0.25, 2)    |               0.7059 |               0.7064 |             0.7028 |             0.7028 | False               |
| ppi         | standard   |      5 | (0.25, 4)    | (0.25, 4)    |               0.7245 |               0.7264 |             0.7292 |             0.7292 | False               |
| ppi         | standard   |      6 | (0.25, 4)    | (0.25, 4)    |               0.7058 |               0.7064 |             0.7175 |             0.7175 | False               |
| ppi         | standard   |      7 | (0.25, 4)    | (0.25, 4)    |               0.7038 |               0.7044 |             0.7238 |             0.7238 | False               |
| ppi         | standard   |      8 | (0.25, 4)    | (0.25, 4)    |               0.7126 |               0.7136 |             0.7238 |             0.7238 | False               |
| ppi         | standard   |      9 | (0.25, 4)    | (0.25, 4)    |               0.713  |               0.7137 |             0.7311 |             0.7311 | False               |
| ppi         | strict     |      0 | (0.25, 4)    | (0.25, 4)    |               0.7432 |               0.7383 |             0.738  |             0.738  | False               |
| ppi         | strict     |      1 | (0.25, 4)    | (0.25, 4)    |               0.7273 |               0.7298 |             0.7446 |             0.7446 | False               |
| ppi         | strict     |      2 | (0.5, 4)     | (0.5, 4)     |               0.7239 |               0.7235 |             0.7542 |             0.7542 | False               |
| ppi         | strict     |      3 | (0.25, 4)    | (0.25, 4)    |               0.7258 |               0.733  |             0.746  |             0.746  | False               |
| ppi         | strict     |      4 | (0.5, 4)     | (0.25, 4)    |               0.73   |               0.7245 |             0.7349 |             0.7571 | True                |
| ppi         | strict     |      5 | (0.25, 4)    | (0.25, 4)    |               0.7367 |               0.744  |             0.7549 |             0.7549 | False               |
| ppi         | strict     |      6 | (0.5, 4)     | (0.25, 4)    |               0.7243 |               0.7279 |             0.7274 |             0.7352 | True                |
| ppi         | strict     |      7 | (0.25, 4)    | (0.25, 4)    |               0.7373 |               0.7369 |             0.7519 |             0.7519 | False               |
| ppi         | strict     |      8 | (0.25, 4)    | (0.25, 4)    |               0.7378 |               0.7341 |             0.7483 |             0.7483 | False               |
| ppi         | strict     |      9 | (0.25, 4)    | (0.5, 4)     |               0.727  |               0.7269 |             0.7564 |             0.7386 | True                |

## Results: old vs corrected mean test ROC-AUC (all operators)

| dataset     | protocol   | operator    |   seeds_selection_changed |   old_mean_roc_auc |   new_mean_roc_auc |   mean_change |   max_abs_seed_change |
|:------------|:-----------|:------------|--------------------------:|-------------------:|-------------------:|--------------:|----------------------:|
| blogcatalog | standard   | average     |                         0 |             0.8927 |             0.8927 |        0      |                0      |
| blogcatalog | standard   | hadamard    |                         0 |             0.7376 |             0.7376 |        0      |                0      |
| blogcatalog | standard   | weighted_l1 |                         0 |             0.7774 |             0.7774 |        0      |                0      |
| blogcatalog | standard   | weighted_l2 |                         0 |             0.7808 |             0.7808 |        0      |                0      |
| blogcatalog | strict     | average     |                         1 |             0.8925 |             0.8926 |        0.0001 |                0.0009 |
| blogcatalog | strict     | hadamard    |                         1 |             0.7662 |             0.7682 |        0.0021 |                0.0205 |
| blogcatalog | strict     | weighted_l1 |                         1 |             0.789  |             0.7932 |        0.0042 |                0.042  |
| blogcatalog | strict     | weighted_l2 |                         1 |             0.7947 |             0.7989 |        0.0043 |                0.0426 |
| ppi         | standard   | average     |                         0 |             0.799  |             0.799  |        0      |                0      |
| ppi         | standard   | hadamard    |                         0 |             0.7179 |             0.7179 |        0      |                0      |
| ppi         | standard   | weighted_l1 |                         0 |             0.7033 |             0.7033 |        0      |                0      |
| ppi         | standard   | weighted_l2 |                         0 |             0.7064 |             0.7064 |        0      |                0      |
| ppi         | strict     | average     |                         3 |             0.7987 |             0.798  |       -0.0007 |                0.0035 |
| ppi         | strict     | hadamard    |                         3 |             0.7457 |             0.7469 |        0.0012 |                0.0222 |
| ppi         | strict     | weighted_l1 |                         3 |             0.7073 |             0.705  |       -0.0022 |                0.0202 |
| ppi         | strict     | weighted_l2 |                         3 |             0.712  |             0.7096 |       -0.0024 |                0.0199 |

## Effect on conclusions
- **Standard protocol (primary):** selection changed for 0/10 seeds on both datasets, so every standard-protocol number,
  Table V and all paired tests are unchanged.
- **Strict protocol (S5):** selection changed for 1/10 BlogCatalog and 3/10 PPI seeds; M3's mean AUC moved by at most
  0.0043 (BlogCatalog, Weighted-L2) and 0.0024 (PPI, Weighted-L2).
- **Rankings:** the full ranking of method × operator cells is identical in all four dataset × protocol settings; no
  method's best operator changed; preferential attachment remains best everywhere; the max |strict − standard|
  (0.051 / 0.044) and the direction of the strict-minus-standard changes per operator are unchanged.
- **Manuscript conclusions:** none changed. The abstract and conclusion needed no change for E4. The methods text,
  §IV-D (new correction paragraph) and Limitations now describe the defect and the correction.

## Archive
`results/ORIGINAL_BUG_AFFECTED_E4/` (checksums in `SHA256SUMS`): original raw rows, aggregate, paired tests, sanity
flags, Table V and `numbers.tex`, the pre-correction registry, the 120 run-log records, the pre-correction manuscript
(tex + pdf) and governing documents, and the hardened integrity check output on the original splits. The original
`results/raw/link_prediction_main.csv`, its aggregate and statistics also remain in place, unmodified. No E4 figure
exists in the manuscript.
