# Full reproduction procedure (ordered)

`scripts/run_all.py` only runs quick smoke/sanity checks; it does **not** reproduce the paper. Run the steps below
in order, from the top folder of this repository. Every command is a real script in `scripts/`; nothing else is needed.
CPU-hour figures are from the original runs on an Apple M4 (10 cores).

## 0. Environment and tests
```
uv sync                                   # Python 3.12, versions locked in uv.lock
uv run pytest                             # unit + protocol tests (registry tests skip until step 9)
uv run python scripts/record_environment.py
```

## 1. Data
```
uv run python scripts/prepare_data.py     # downloads or verifies the two sha256-pinned .mat files; writes dataset statistics
uv run python scripts/split_quality.py    # builds every classification split; writes results/statistics/split_quality.csv
```
Splits are cached in `data/processed/splits/<hash>/`, where `<hash>` is computed from the split code
(see "Split caches" below).

## 2. Validation-only pilots (inputs to locked choices, not results)
```
uv run python scripts/run_experiment.py configs/experiments/pilot_line_budget.yaml
uv run python scripts/run_experiment.py configs/experiments/pilot_spectral.yaml
uv run python scripts/summarize_validation_pilot.py pilot_line_budget pilot_spectral
```
The LINE budget chosen by the pilot (10^8 samples per order) is already written into the E1–E4 configs.

## 3. E1: node classification (~26 CPU-h)
```
uv run python scripts/run_experiment.py configs/experiments/classification_main.yaml
uv run python scripts/select_node2vec.py classification_main      # per-seed validation (p, q) selection
uv run python scripts/check_integrity.py classification_main <fingerprint>
uv run python scripts/lock_reference.py classification_main      # E2/E3 locks from mean validation scores
```
`<fingerprint>` is the `code_fingerprint` column of the raw file just written (or
`uv run python -c "import sys; sys.path.insert(0, 'scripts'); import _env; from repro.utils.provenance import code_fingerprint; print(code_fingerprint())"`).

## 4. E2 and E3: dimension and robustness (~23 CPU-h)
```
uv run python scripts/run_experiment.py configs/experiments/dimension.yaml
uv run python scripts/run_experiment.py configs/experiments/robustness.yaml
uv run python scripts/check_integrity.py dimension <fingerprint>
uv run python scripts/check_integrity.py robustness <fingerprint>
uv run python scripts/check_clean_reuse.py robustness classification_main        # level-0 rows == E1, bit for bit
uv run python scripts/check_clean_reuse.py dimension classification_main 128
uv run python scripts/gcn_convergence.py classification_main robustness          # descriptive GCN indicator
```

## 5. E4: link prediction (~8.5 CPU-h, plus the tuned-arm rerun) and its post-hoc correction

There are two E4 result sets. Only the second one is used in the manuscript.

| | ARCHIVED ORIGINAL E4 (superseded) | FINAL CORRECTED E4 (manuscript) |
|---|---|---|
| sampler | pre-fix: inner (validation) negatives drawn from non-edges of the residual graph | current code: inner negatives are non-edges of the full graph, disjoint from the test negatives |
| split cache | `data/processed/splits/0008c1dcef64` | `data/processed/splits/106b498b22f3` (the directory the current code resolves to) |
| raw file | `results/raw/link_prediction_main.csv` (in place, frozen hash) and `results/ORIGINAL_BUG_AFFECTED_E4/raw/link_prediction_main.csv` (identical copy) | `results/raw/link_prediction_tuned_corrected.csv` (corrected `node2vec_selected`) merged into `results/raw/link_prediction_final.csv` |
| regenerable from current code? | no (the pre-fix sampler is gone) | yes, with the commands below |

**Reproducing the FINAL CORRECTED E4 from scratch** (recommended: in a fresh copy of the repository, so the archived
original in `results/raw/` is not touched):
```
uv run python scripts/run_experiment.py configs/experiments/link_prediction_main.yaml            # all six arms; current sampler, cache 106b498b22f3
uv run python scripts/run_experiment.py configs/experiments/link_prediction_tuned_corrected.yaml # correction run: node2vec_selected only, same cache
uv run python scripts/merge_e4_correction.py      # merge step -> results/raw/link_prediction_final.csv
uv run python scripts/check_integrity_lp.py link_prediction_tuned_corrected <fingerprint>
uv run python scripts/check_integrity_lp.py link_prediction_main <fingerprint>
```
The derived E4 files (`link_prediction_final_summary.csv`, `link_prediction_final_paired_tests.csv`, Table V and the
E4 registry rows) are then produced by steps 7 and 9, which take `link_prediction_final` as input.
With the current sampler, `link_prediction_main.yaml` already yields the corrected `node2vec_selected` rows, identical
to the correction run, and every other arm does not read the inner split, so `link_prediction_final.csv` reproduces the
manuscript values. Two expected differences from the shipped files: all `split_id`s point to `106b498b22f3` (the shipped
final file keeps `0008c1dcef64` for the unaffected arms, whose outer splits are byte-identical), and the comparison and
contamination files written by the merge compare corrected against corrected (no selection changes, no contamination).
The historical contaminated run is supplied evidence, not a target for regeneration: do not modify the current
sampler to recreate the bug. Preserve the supplied old and corrected inputs to reproduce the historical correction
comparison; use the fresh working copy to reproduce the current experimental protocol.

**Do not overwrite the archived original.** In this repository `results/raw/link_prediction_main.csv` *is* the
archived original run and the merge's "old" input. `run_experiment.py` never overwrites a raw file: rerunning
`link_prediction_main.yaml` here moves it to `results/raw/archive/link_prediction_main_<timestamp>.csv`, after which
`logs/FINAL_EVIDENCE_sha256.txt` no longer verifies. Restore it with
`cp results/ORIGINAL_BUG_AFFECTED_E4/raw/link_prediction_main.csv results/raw/`. Nothing in
`results/ORIGINAL_BUG_AFFECTED_E4/` is ever written by any script.

**Regenerating the shipped comparison files** (analysis only, no training): with the archived original in
`results/raw/link_prediction_main.csv`, the corrected run in `results/raw/link_prediction_tuned_corrected.csv` and both
split caches present, `uv run python scripts/merge_e4_correction.py` rewrites `link_prediction_final.csv`, the
old-versus-corrected comparison and the contamination census of the original splits. For that archived run,
`check_integrity_lp.py link_prediction_main` reports the validation-negative contamination by design.
See `E4_CORRECTION_SCOPE.md`.

## 6. E5: timing (macOS only; ~4 h wall-clock; run ALONE on the machine)
```
caffeinate -dims uv run python scripts/run_scalability.py configs/experiments/scalability.yaml
uv run python scripts/aggregate_scalability.py scalability
```
The E5 runner is **macOS-specific**. It calls `pmset` (power source, sleep/wake log, thermal state, assertions),
`ioreg` (lid/clamshell state) and requires being launched under `caffeinate -dims`; it refuses to start otherwise.
It will not run on Linux or Windows without porting these checks.

## 7. Aggregation, statistics, sanity flags
```
uv run python scripts/aggregate.py classification_main dimension robustness link_prediction_main link_prediction_final
uv run python scripts/run_statistics.py classification_main dimension robustness link_prediction_main link_prediction_final
uv run python scripts/sanity_checks.py classification_main dimension robustness link_prediction_main link_prediction_final
```
`run_statistics.py classification_main` writes the confirmatory family (`classification_main_confirmatory.csv`).

## 8. Dataset table and figures
```
uv run python scripts/generate_dataset_table.py
uv run python scripts/plot_dataset_statistics.py
uv run python scripts/make_paper_figures.py       # figures/generated/paper_*.pdf
```

## 9. Results registry and manuscript tables
```
uv run python scripts/build_registry.py           # results/RESULTS_REGISTRY.csv, tables/generated/*.tex, numbers.tex
uv run pytest                                     # now includes the registry-vs-source tests
```

## 10. Manuscript
The manuscript is not part of this repository. Every result in its text is a macro from `tables/generated/numbers.tex` (step 9) or, for the
analyses added during peer review, from `results/revision/REVISION_REGISTRY.csv`.

## 11. Evidence checks
```
shasum -a 256 -c SHA256SUMS                                      # every file of this repository; must pass completely
```
The lists written in the authors' working folder can be checked as well. These lines fail here, and only these:

| List | Lines that fail in this repository | Reason |
|---|---|---|
| `logs/FINAL_EVIDENCE_sha256.txt` | `logs/runs.jsonl`; one `environment/scalability_*_environment.json` | log is append-only and local paths were removed; the process list was left out |
| `logs/E4_CORRECTION_sha256.txt` | `logs/runs.jsonl` | as above |
| `logs/FINAL_DERIVED_sha256.txt` | `EXPERIMENT_PROTOCOL_FROZEN.md`, `FINAL_EVIDENCE_MANIFEST.md`, `REPRODUCE.md`; five manuscript files | the wording of these texts was adapted for this repository (no rule, setting or value changed); the manuscript is not included |
| `results/ORIGINAL_BUG_AFFECTED_E4/SHA256SUMS` | one file in `logs/`, five in `manuscript_pre_correction/` | local log and old manuscript drafts were left out |

`logs/runs.jsonl` is append-only: its frozen hash covers the first 2,129 lines (see `FINAL_EVIDENCE_MANIFEST.md`).
Integrity scripts return 0 only when all checks pass and return nonzero with detailed
diagnostics otherwise. The supplied historical `link_prediction_main` intentionally fails the current E4 checker;
`link_prediction_tuned_corrected` must pass. Use the recorded raw-file fingerprint, not the current code fingerprint,
when checking frozen runs.

## Split caches

| Directory under `data/processed/splits/` | Status |
|---|---|
| `0008c1dcef64` | **Canonical** for E1, E2, E3 and the original (superseded) E4. Its `lp_*` files contain the pre-fix inner negatives. |
| `106b498b22f3` | **Canonical** for the corrected E4 (`link_prediction_tuned_corrected`). Outer splits, inner positives and strict test sets are byte-identical to `0008c1dcef64`; only the four inner-negative arrays differ. |
| `a6c5f26c3936` | Earlier split-code version, used by the two validation pilots and archived smoke runs. Its 270 classification splits are byte-identical to `0008c1dcef64`; its 3 `lp_*` files (smoke only) differ. |
| `c63df5d25df3` | Earlier split-code version, used only by archived smoke runs (14 files, all identical to `0008c1dcef64`). |

The directory name is a hash of the split code, so any change to split logic creates a new directory instead of
reusing stale splits. Nothing here is deleted, because raw rows reference these files by `split_id`.
