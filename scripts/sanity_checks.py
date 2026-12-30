"""Flag suspicious patterns in raw results. Flags are for investigation, never for editing results."""
import _env  # noqa: F401
import sys

import numpy as np
import pandas as pd

from repro.evaluation.schema import keys_metrics, test_rows
from repro.utils.config import ROOT

SKIP = {"val_macro_f1"}  # identical validation scores are legitimate (shared inner fit); checked via test metrics


def check(raw):
    flags = []
    keys, metrics = keys_metrics(raw)
    metrics = [m for m in metrics if m not in SKIP]
    groups = raw.groupby(keys, dropna=False)
    for m in metrics:
        for key, g in groups:
            if len(g) > 1 and g[m].nunique() == 1:
                flags.append(f"identical {m} across {len(g)} seeds: {key}")
        vecs = groups[m].apply(lambda s: tuple(np.round(s.to_numpy(), 12)))
        dup = vecs[vecs.duplicated(keep=False)]
        for _, idx in dup.groupby(dup).groups.items():
            flags.append(f"identical per-seed {m} vectors in different configurations: {list(idx)}")
    means = groups[metrics].mean().reset_index()
    for axis in ("train_fraction", "level"):
        if axis not in means or means[axis].nunique() < 4:
            continue
        other = [k for k in keys if k != axis]
        for key, g in means.groupby(other, dropna=False):
            g = g.sort_values(axis)
            for m in metrics:
                d = np.diff(g[m].to_numpy())
                if len(d) >= 3 and np.allclose(d, d[0], atol=1e-6):
                    flags.append(f"perfectly constant steps in {m} along {axis}: {key}")
    if {"p", "q", "group"} <= set(raw):
        grid = means[means.group == "node2vec_grid"] if "group" in means else means.iloc[:0]
        for key, g in grid.groupby([k for k in keys if k not in ("method", "p", "q")], dropna=False):
            t = g.pivot_table(index="p", columns="q", values=metrics[0])
            if t.shape[0] == t.shape[1] > 2 and np.allclose(t.to_numpy(), t.to_numpy().T, atol=1e-6):
                flags.append(f"symmetric p/q grid for {metrics[0]}: {key}")
    if "selected_epochs" in raw:
        cap = raw.get("max_epochs")
        hit = raw[raw.selected_epochs >= (cap if cap is not None else 10**9)]
        if len(hit):
            flags.append(f"{len(hit)} GCN rows selected the maximum number of epochs (validation still improving)")
    if raw.duplicated().any():
        flags.append(f"{int(raw.duplicated().sum())} duplicated raw rows")
    if "embed_seconds" in raw:
        t = raw.dropna(subset=["embed_seconds"]).drop_duplicates(["dataset", "method", "seed", "embed_seconds"])
        if t.duplicated(["embed_seconds"]).any():
            flags.append("identical embedding timings between different runs")
    return flags


PRIMARY_RULE = "top_k"
for name in sys.argv[1:]:
    raw = test_rows(pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv"))
    if "decision_rule" in raw:
        secondary = check(raw[raw.decision_rule != PRIMARY_RULE])
        flags = check(raw[raw.decision_rule == PRIMARY_RULE])
        if secondary:  # listed in the file; summarised on screen (the 0.5-threshold rule is known to be degenerate)
            flags.append(f"{len(secondary)} flag(s) on secondary decision rules (see plan F-3):\n    " + "\n    ".join(secondary))
    else:
        flags = check(raw)
    out = ROOT / "results" / "statistics" / f"{name}_sanity.txt"
    out.write_text("\n".join(flags) + "\n" if flags else "no flags\n")
    print(f"{name}: {len(flags)} flag(s)" + "".join(f"\n  - {f}" for f in flags[:40]) + ("\n  ..." if len(flags) > 40 else ""))
