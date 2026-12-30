"""Validation-only pilot -> results/aggregated/<exp>_validation_summary.csv (mean, sample std, n over seeds).
For pilot_line_budget, also applies the pre-declared locking rule and writes <exp>_locked_budget.csv."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.utils.config import ROOT

EPS = 0.005  # pre-declared in configs/experiments/pilot_line_budget.yaml
for name in sys.argv[1:]:
    raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
    assert "macro_f1" not in raw, "pilot must be validation-only"
    keys = [k for k in ["dataset", "method", "feature_scaling"] if k in raw]
    s = raw.groupby(keys)[["val_macro_f1", "val_micro_f1"]].agg(["mean", "std", "count"])
    s.columns = [f"{m}_{t}".replace("_count", "_n") for m, t in s.columns]
    s = s.reset_index()
    s.to_csv(ROOT / "results" / "aggregated" / f"{name}_validation_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    if name == "pilot_line_budget":
        c = s[s.method.str.match(r"line_\de\d$")].copy()
        c["budget"] = c.method.str[5:].astype(float)
        locked = []
        for d, g in c.groupby("dataset"):
            g = g.sort_values("budget")
            ok = [b for b, m in zip(g.budget, g.val_macro_f1_mean) if (g[g.budget > b].val_macro_f1_mean - m <= EPS).all()]
            locked.append({"dataset": d, "samples_per_order": int(min(ok)), "rule_epsilon": EPS})
        out = pd.DataFrame(locked)
        out.to_csv(ROOT / "results" / "aggregated" / f"{name}_locked_budget.csv", index=False)
        print(out.to_string(index=False))
