"""Validation-based (p, q) selection for node classification. For every (dataset, perturbation, level,
node_set, train_fraction, feature_scaling, seed) the grid member with the highest VALIDATION Macro-F1
(primary decision rule) is selected; ties go to the first grid member. Its test rows are written as
method 'node2vec_selected'. Test scores never influence the choice.
Output: results/aggregated/<exp>_node2vec_selected.csv (one row per selected run and decision rule)."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.utils.config import CONFIGS, ROOT, load_yaml

cls = load_yaml(CONFIGS / "classification.yaml")
for name in sys.argv[1:]:
    raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
    grid = raw[raw.group == "node2vec_grid"] if "group" in raw else raw.iloc[:0]
    if grid.empty:
        print(f"{name}: no node2vec_grid rows")
        continue
    ctx = ["dataset", "perturbation", "level", "node_set", "train_fraction", "feature_scaling", "seed"]
    val = grid[grid.decision_rule == cls["primary_decision_rule"]].sort_values("grid_index")
    chosen = val.loc[val.groupby(ctx)["val_macro_f1"].idxmax(), ctx + ["method", "p", "q", "val_macro_f1"]]
    sel = grid.merge(chosen[ctx + ["method"]], on=ctx + ["method"])
    # selected (p, q) vary by seed: keep them as columns, not as aggregation keys
    sel = sel.assign(selected_from=sel.method, selected_p=sel.p, selected_q=sel.q, p=float("nan"), q=float("nan"),
                     grid_index=float("nan"), method="node2vec_selected", group="node2vec_selected")
    out = ROOT / "results" / "aggregated" / f"{name}_node2vec_selected.csv"
    sel.to_csv(out, index=False)
    counts = chosen.groupby(["dataset", "p", "q"]).size().rename("times_selected").reset_index()
    counts.to_csv(ROOT / "results" / "aggregated" / f"{name}_node2vec_selection_counts.csv", index=False)
    print(out, f"({len(chosen)} selections)")
