# node2vec reproduction — reproducible pipeline

Manuscript: *A Controlled Reproduction of node2vec: Classification, Sensitivity, Robustness, Link Prediction, and Scalability*.

Evidence chain: raw datasets (sha256-pinned) → implementation → `results/raw/` (one row per run)
→ `results/aggregated/` → `results/statistics/` → `tables/generated/`, `figures/generated/` → manuscript.
Governing documents: `EXPERIMENT_PROTOCOL_FROZEN.md` (what will be run), `METHOD_REGISTRY.md` (method / search / sensitivity IDs), `PROTOCOL_FIDELITY_REPORT.md` (comparability with the original paper), `REPRODUCIBILITY_PLAN.md` (rationale and decision log).
**Full reproduction of the paper: follow `REPRODUCE.md` step by step** (`run_all.py` only runs smoke/sanity checks).
E4 post-hoc correction (link-prediction model-selection negatives): `E4_CORRECTION_SCOPE.md`; superseded outputs in `results/ORIGINAL_BUG_AFFECTED_E4/`.

```
uv sync                                          # environment (Python 3.12, locked in uv.lock)
uv run pytest                                    # focused tests (walks, LINE, Spectral, GCN, splits, leakage, heuristics, stats, registry)
uv run python scripts/run_all.py --mode smoke    # ~2.5 min: every method + perturbation + link prediction; numbers are not results
uv run python scripts/run_all.py --mode sanity   # ~3 min at the full per-run configuration, 2 seeds
```

| Path | Contents |
|---|---|
| `configs/` | datasets (URLs + sha256), seeds, method and protocol parameters, experiment definitions |
| `src/repro/` | data loading/statistics, walks + Skip-gram, classification protocol, statistics, provenance |
| `scripts/` | one script per pipeline step; `REPRODUCE.md` gives the order; `run_all.py` chains the smoke/sanity checks only |
| `data/raw/` | untouched downloads; `data/processed/` preprocessed caches (regenerable). Split caches: `data/processed/splits/<code hash>/`; which directory is canonical for which experiment is listed in `REPRODUCE.md` |
| `results/raw/` | per-run rows; previous versions are moved to `results/raw/archive/`, never overwritten |
| `logs/runs.jsonl` | append-only record per run: config, seed, code fingerprint, hardware, timings, metrics, errors |
| `environment/` | recorded Python/library versions and hardware |

## Revision analyses (added during peer review)

`REVISION_PROTOCOL.md` was written before these were run. Code: `revision/`; results: `results/revision/`; run records: `logs/revision/`.

```
uv run python revision/x1_degree_matched.py   # S8: degree-matched negatives
uv run python revision/x2_gcn_traces.py       # GCN validation traces on BlogCatalog
uv run python revision/x3_thresholds.py       # S9: thresholds chosen on validation data
uv run python revision/x4_proposals.py        # proposals per step of the rejection sampler
uv run python revision/figures_rev.py         # Figs. 3-7 of the paper
```

## What is not included

The two datasets are third-party files. `scripts/prepare_data.py` downloads them from the addresses in `configs/` and checks their sha256.
Console logs, process lists and local paths were removed, and the manuscript itself is not part of the repository.

## Checksums

`shasum -a 256 -c SHA256SUMS` checks every file of this repository and must pass completely.
The older lists in `logs/` were written in the authors' working folder. They are kept as a record, and some of their lines fail here for known reasons;
`REPRODUCE.md`, step 11, names each of them.

## Author and licence

Copyright (c) 2026 Vansh Tomar. Released under the MIT licence, see `LICENSE`. The two datasets are not part of this repository and keep their own terms.
