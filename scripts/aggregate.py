"""results/raw/<exp>.csv (+ derived node2vec_selected rows) -> results/aggregated/<exp>_summary.csv
with mean, sample std (ddof=1) and n over seeds for every configuration."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.evaluation.schema import keys_metrics, test_rows
from repro.utils.config import ROOT

AGG = ROOT / "results" / "aggregated"


def load_with_selected(name):
    raw = test_rows(pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv"))
    sel = AGG / f"{name}_node2vec_selected.csv"
    return pd.concat([raw, pd.read_csv(sel)], ignore_index=True) if sel.exists() else raw


if __name__ == "__main__":
    for name in sys.argv[1:]:
        raw = load_with_selected(name)
        keys, metrics = keys_metrics(raw)
        g = raw.groupby(keys, dropna=False)[metrics]
        out = g.agg(["mean", "std", "count"])
        out.columns = [f"{m}_{s}".replace("_count", "_n") for m, s in out.columns]
        path = AGG / f"{name}_summary.csv"
        out.reset_index().to_csv(path, index=False)
        print(path)
