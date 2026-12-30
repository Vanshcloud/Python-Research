"""Integrity check of a finished classification experiment (analysis only; changes no result).
Usage: check_integrity.py <experiment_name> <expected_code_fingerprint>

Checks: one run-log record per job and no errors, for the latest experiment_run_id; every expected
(dataset, method, seed, fraction, node set, decision rule) row present exactly once; finite metrics;
frozen code fingerprint; pinned dataset sha256; split files present."""
import _env  # noqa: F401
import itertools
import json
import sys

import numpy as np
import pandas as pd

from repro.data.datasets import load
from repro.experiments import common
from repro.utils.config import CONFIGS, ROOT, expand_methods, load_yaml, seeds

name, fingerprint = sys.argv[1], sys.argv[2]
exp = load_yaml(CONFIGS / "experiments" / f"{name}.yaml")
cls = load_yaml(CONFIGS / "classification.yaml")
cls.update(exp.get("classification_overrides", {}))
ds_cfg = load_yaml(CONFIGS / "datasets.yaml")
raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
problems = []

recs = [r for r in map(json.loads, open(ROOT / "logs" / "runs.jsonl")) if r.get("experiment") == name]
run_id = max(r.get("experiment_run_id", "") for r in recs)
recs = [r for r in recs if r.get("experiment_run_id") == run_id]
errors = [r for r in recs if r.get("error")]

methods = expand_methods(exp["methods"])
fractions = exp.get("train_fractions", cls["train_fractions"])
perts = [(p["kind"], lvl) for p in exp.get("perturbations", []) for lvl in p["levels"]] or [("none", 0)]
alias_path = ROOT / "results" / "aggregated" / f"{name}_aliases.csv"
aliases = pd.read_csv(alias_path) if alias_path.exists() else pd.DataFrame(columns=["dataset", "alias_method"])
aliased = set(zip(aliases.dataset, aliases.alias_method))
expected = []
for d in exp["datasets"]:
    g = load(d)
    sets = [s for s in cls["node_sets"] if not (s == "all" and len(common.node_set(g, "eligible")) == g.adj.shape[0])]
    for m, s, f, ns, rule, (pk, lvl) in itertools.product(methods, seeds(exp), fractions, sets, cls["decision_rules"], perts):
        if (d, m["id"]) not in aliased:  # aliases are recorded once, under their canonical method
            expected.append((d, m["id"], s, f, ns, rule, pk, lvl))
    if (raw[raw.dataset == d].dataset_sha256 != ds_cfg[d]["sha256"]).any():
        problems.append(f"{d}: dataset sha256 mismatch in raw rows")
n_jobs = (len(exp["datasets"]) * len(methods) - len(aliased)) * len(seeds(exp)) * len(perts)
if len(recs) != n_jobs:
    problems.append(f"run-log records {len(recs)} != expected jobs {n_jobs}")
if errors:
    problems.append(f"{len(errors)} failed jobs")

keys = ["dataset", "method", "seed", "train_fraction", "node_set", "decision_rule", "perturbation", "level"]
counts = raw.groupby(keys).size()
exp_idx = pd.MultiIndex.from_tuples(expected, names=keys)
missing = exp_idx.difference(counts.index)
extra = counts.index.difference(exp_idx)
dups = counts[counts > 1]
for label, v in [("missing", missing), ("unexpected", extra), ("duplicated", dups)]:
    if len(v):
        problems.append(f"{len(v)} {label} rows, e.g. {list(v[:3]) if label != 'duplicated' else list(v.index[:3])}")
for c in ["macro_f1", "micro_f1", "val_macro_f1"]:
    bad = raw[c].isna() | ~np.isfinite(raw[c].astype(float))
    if c == "val_macro_f1":
        bad &= raw.base != "gcn"  # GCN rows: validation score of the selected config (None when locked)
    if bad.any():
        problems.append(f"{int(bad.sum())} rows with non-finite {c}")
if set(raw.code_fingerprint) != {fingerprint}:
    problems.append(f"code fingerprints in raw rows: {sorted(set(raw.code_fingerprint))} (expected {fingerprint})")
missing_splits = [s for s in raw.split_id.unique() if not (ROOT / "data" / "processed" / "splits" / f"{s}.npz").exists()]
if missing_splits:
    problems.append(f"{len(missing_splits)} split files missing")
if raw.run_id.isna().any():
    problems.append("rows without run_id")

wall = [r["total_seconds"] for r in recs]
print(f"experiment_run_id: {run_id}")
print(f"jobs: {len(recs)} logged / {n_jobs} expected; failed: {len(errors)}")
print(f"raw rows: {len(raw)} / expected {len(expected)}; unique run_ids: {raw.run_id.nunique()}; split files: {raw.split_id.nunique()}")
print(f"summed job time: {sum(wall) / 3600:.2f} CPU-h; longest job: {max(wall) / 60:.1f} min")
if len(aliased):
    ok = all(((raw.dataset == d) & (raw.method == c) & (raw.also_reported_as == a)).any()
             for d, a, c in zip(aliases.dataset, aliases.alias_method, aliases.canonical_method))
    print(f"aliases: {sorted(aliased)} -> canonical rows carry also_reported_as: {ok}")
    if not ok:
        problems.append("alias not recorded on canonical rows")
print("INTEGRITY: OK" if not problems else "INTEGRITY PROBLEMS:\n  - " + "\n  - ".join(problems))
sys.exit(1 if problems else 0)
