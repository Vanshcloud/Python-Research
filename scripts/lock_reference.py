"""Derive locked dataset-level configurations from an E1-type experiment's VALIDATION scores.
Output: results/aggregated/<exp>_locked_reference.csv, read by experiments whose methods set `lock_from`."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.evaluation.locking import lock_gcn, lock_node2vec
from repro.utils.config import ROOT

name = sys.argv[1]
dim = int(sys.argv[2]) if len(sys.argv) > 2 else 128  # reference dimension (128; smoke tests use their reduced d)
if True:
    raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
    out = ROOT / "results" / "aggregated" / f"{name}_locked_reference.csv"
    locked = pd.concat([lock_node2vec(raw, dim), lock_gcn(raw)], ignore_index=True)
    locked.to_csv(out, index=False)
    print(locked.to_string(index=False))
    print(out)
