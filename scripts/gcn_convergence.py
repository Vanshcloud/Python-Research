"""Derived, descriptive GCN convergence indicator (post-hoc diagnostic; never used for selection; raw files untouched).
Every GCN run gets its margin over a trivial label-frequency predictor (top-k over training-label frequencies)
on the SAME partition; `collapsed_*` = margin < TOLERANCE (a post-hoc, descriptive tolerance: the raw margins are
stored so any other threshold can be applied):
  - validation-based flag (E1: the selected configuration's validation Macro-F1 vs the prior on the validation nodes);
  - test-based flag (descriptive, all experiments, incl. locked E3 runs without a validation score).
Output: results/aggregated/<exp>_gcn_convergence.csv"""
import _env  # noqa: F401
import sys

import numpy as np
import pandas as pd

from repro.data.datasets import load
from repro.evaluation.classification import score_predictions
from repro.experiments import common
from repro.utils.config import CONFIGS, ROOT, load_yaml

cls = load_yaml(CONFIGS / "classification.yaml")
TOLERANCE = 0.01  # Macro-F1 points above the trivial predictor; descriptive only
for name in sys.argv[1:]:
    raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
    g_rows = raw[(raw.base == "gcn") & (raw.decision_rule == cls["primary_decision_rule"])].copy()
    prior_cache = {}
    out = []
    for _, r in g_rows.iterrows():
        k = (r.dataset, r.node_set, r.train_fraction, r.seed)
        if k not in prior_cache:
            g = load(r.dataset)
            y = g.labels.toarray()
            sp_ = common.classification_split(g, r.node_set, r.train_fraction, r.seed, cls["validation_fraction"])
            res = {}
            for part, fit in (("validation", "inner"), ("test", "train")):
                freq = y[sp_[fit]].mean(0)
                scores = np.tile(freq, (len(sp_[part]), 1))
                res[part] = score_predictions(scores, y[sp_[part]], cls, rules=[cls["primary_decision_rule"]])[0]["macro_f1"]
            prior_cache[k] = res
        pr = prior_cache[k]
        out.append({**{c: r[c] for c in ["experiment", "dataset", "method", "perturbation", "level", "node_set",
                                           "train_fraction", "seed", "run_id", "macro_f1", "val_macro_f1",
                                           "selected_weight_decay", "selected_epochs"] if c in r},
                    "prior_val_macro_f1": pr["validation"], "prior_test_macro_f1": pr["test"],
                    "margin_validation": r.val_macro_f1 - pr["validation"] if pd.notna(r.val_macro_f1) else np.nan,
                    "margin_test": r.macro_f1 - pr["test"],
                    "collapsed_validation": bool(pd.notna(r.val_macro_f1) and r.val_macro_f1 - pr["validation"] < TOLERANCE),
                    "collapsed_test": bool(r.macro_f1 - pr["test"] < TOLERANCE), "tolerance": TOLERANCE})
    df = pd.DataFrame(out)
    path = ROOT / "results" / "aggregated" / f"{name}_gcn_convergence.csv"
    df.to_csv(path, index=False)
    summ = df.groupby(["dataset", "method", "node_set"])[["collapsed_validation", "collapsed_test"]].sum()
    print(summ.to_string())
    ident = df[(df.method.str.startswith("gcn_identity")) & (df.collapsed_validation | df.collapsed_test)]
    print(ident[["dataset", "method", "node_set", "perturbation", "level", "train_fraction", "seed", "macro_f1",
                 "val_macro_f1", "prior_test_macro_f1", "margin_test", "selected_epochs"]].round(4).to_string(index=False))
    print(df.groupby(["dataset", "method"]).margin_test.describe()[["min", "50%", "max"]].round(4).to_string())
    print(path)
