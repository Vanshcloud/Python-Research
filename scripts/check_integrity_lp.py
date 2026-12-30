"""Integrity + leakage check of a finished link-prediction experiment (analysis only).
Usage: check_integrity_lp.py <experiment_name> <expected_code_fingerprint>
Re-verifies, from the cached split files actually used (the `split_id` recorded in each raw row, NOT a split
regenerated with the current code): test edges absent from the embedding (residual) graph; train/test positives and
negatives disjoint; negatives are non-edges; the inner (selection) split contains no test edge; every validation
(inner) negative is a true non-edge of the FULL graph, never a held-out test positive and never a final test
negative; strict halves disjoint and unseen by the embedding. Also checks completeness, fingerprints and run log."""
import _env  # noqa: F401
import json
import sys

import numpy as np
import pandas as pd

from repro.baselines.heuristics import NAMES
from repro.data import splits
from repro.data.datasets import load
from repro.utils.config import CONFIGS, ROOT, load_yaml, seeds

name, fingerprint = sys.argv[1], sys.argv[2]
exp = load_yaml(CONFIGS / "experiments" / f"{name}.yaml")
lp_cfg = load_yaml(CONFIGS / "link_prediction.yaml")
ds_cfg = load_yaml(CONFIGS / "datasets.yaml")
raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
problems = []
recs = [r for r in map(json.loads, open(ROOT / "logs" / "runs.jsonl")) if r.get("experiment") == name]
run_id = max(r.get("experiment_run_id", "") for r in recs)
recs = [r for r in recs if r.get("experiment_run_id") == run_id]
n_jobs = len(exp["datasets"]) * len(exp["methods"]) * len(seeds(exp))
if len(recs) != n_jobs or any(r.get("error") for r in recs):
    problems.append(f"run log: {len(recs)} records / {n_jobs} expected, {sum(bool(r.get('error')) for r in recs)} errors")

key = lambda e: set(map(tuple, np.sort(np.asarray(e), axis=1).tolist()))
for d in exp["datasets"]:
    g = load(d)
    edges = key(splits._edges(g.adj))
    for s in seeds(exp):
        sids = raw[(raw.dataset == d) & (raw.seed == s)].split_id.unique()
        if len(sids) != 1:
            problems.append(f"{d} seed {s}: {len(sids)} split ids")
            continue
        sp_ = dict(np.load(ROOT / "data" / "processed" / "splits" / f"{sids[0]}.npz", allow_pickle=True))
        res, tp, tn, trn = key(sp_["train_pos"]), key(sp_["test_pos"]), key(sp_["test_neg"]), key(sp_["train_neg"])
        inner = key(sp_["inner_train_pos"]) | key(sp_["inner_test_pos"])
        itrn, iten = key(sp_["inner_train_neg"]), key(sp_["inner_test_neg"])
        val_neg = itrn | iten | key(sp_["inner_strict_train_neg"]) | key(sp_["inner_strict_test_neg"])
        checks = {
            "test edges in residual graph": bool(tp & res),
            "residual+test != all edges": tp | res != edges,
            "negatives are edges": bool((tn | trn) & edges),
            "train/test negatives overlap": bool(tn & trn),
            "inner split touches test edges": bool(inner & tp) or inner != res,
            "validation negatives contain full-graph edges": bool(val_neg & edges),
            "validation negatives contain held-out test positives": bool(val_neg & tp),
            "validation negatives overlap final test negatives": bool(val_neg & tn),
            "inner train/validation negatives overlap": bool(itrn & iten),
            "strict halves overlap": bool(key(sp_["strict_train_pos"]) & key(sp_["strict_test_pos"]))
                                     or bool(key(sp_["strict_train_neg"]) & key(sp_["strict_test_neg"])),
            "strict pool visible to embedding": bool((key(sp_["strict_train_pos"]) | key(sp_["strict_test_pos"])) & res),
            "components changed": splits.n_components(splits._from_edges(sp_["train_pos"], g.adj.shape[0]),
                                                      splits.eligible_nodes(g.adj)) != splits.n_components(g.adj, splits.eligible_nodes(g.adj)),
        }
        problems += [f"{d} seed {s}: {k}" for k, bad in checks.items() if bad]
    if (raw[raw.dataset == d].dataset_sha256 != ds_cfg[d]["sha256"]).any():
        problems.append(f"{d}: dataset sha256 mismatch")

test = raw[raw.stage == "test"]
emb_methods = [m["id"] for m in exp["methods"] if m["base"] != "heuristics"]
n_heur = len(NAMES) if any(m["base"] == "heuristics" for m in exp["methods"]) else 0
expected = len(exp["datasets"]) * len(seeds(exp)) * 2 * (len(emb_methods) * len(lp_cfg["operators"]) + n_heur)
if len(test) != expected:
    problems.append(f"test rows {len(test)} != expected {expected}")
if test.duplicated(["dataset", "method", "seed", "protocol", "operator"]).any():
    problems.append("duplicated test rows")
if test.roc_auc.isna().any() or not np.isfinite(test.roc_auc).all():
    problems.append("non-finite AUC")
if set(raw.code_fingerprint) != {fingerprint}:
    problems.append(f"fingerprints {sorted(set(raw.code_fingerprint))} != {fingerprint}")
print(f"experiment_run_id: {run_id}\njobs: {len(recs)} / {n_jobs}; test rows: {len(test)} / {expected}; "
      f"selection rows: {int((raw.stage == 'selection').sum())}; splits re-verified: {len(exp['datasets']) * len(seeds(exp))}")
print(f"summed job time: {sum(r['total_seconds'] for r in recs) / 3600:.2f} CPU-h")
print("INTEGRITY + LEAKAGE: OK" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems))
sys.exit(1 if problems else 0)
