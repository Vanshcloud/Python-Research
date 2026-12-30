"""Verify that a robustness experiment's clean (level 0) rows reproduce the corresponding E1 rows exactly.
Mapping: identical method ids; node2vec_locked[_d<d>] -> E1 grid member node2vec_p<p>_q<q> at the same d.
Usage: check_clean_reuse.py <robustness_exp> <e1_exp>"""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.utils.config import ROOT

rob, e1 = (pd.read_csv(ROOT / "results" / "raw" / f"{n}.csv") for n in sys.argv[1:3])
dim = float(sys.argv[3]) if len(sys.argv) > 3 else None  # e.g. 128 for the dimension sweep: only d=128 exists in E1
clean = rob[(rob.level == 0) & (rob.base != "gcn")].copy()  # the locked GCN configuration does not exist in E1
if dim is not None:
    clean = clean[clean.dim == dim]
locked = clean.method.str.startswith("node2vec_locked")
clean.loc[locked, "method"] = [f"node2vec_p{p:g}_q{q:g}" for p, q in zip(clean.loc[locked, "p"], clean.loc[locked, "q"])]
keys = ["dataset", "method", "seed", "train_fraction", "node_set", "decision_rule", "feature_scaling", "dim"]
m = clean.merge(e1[e1.perturbation == "none"], on=keys, suffixes=("", "_e1"))
bad = m[(m.macro_f1 != m.macro_f1_e1) | (m.micro_f1 != m.micro_f1_e1)]
print(f"{len(clean)} clean rows, {len(m)} matched in E1, {len(bad)} mismatches")
if len(m) < len(clean) or len(bad):
    sys.exit(f"clean-level reuse check FAILED: {len(clean) - len(m)} unmatched, {len(bad)} mismatched")
