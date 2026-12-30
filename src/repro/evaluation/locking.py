"""Dataset-level locked reference configurations, derived from VALIDATION scores only.

node2vec: the (p, q) with the highest mean validation Macro-F1 over seeds at the reference setup
(clean graph, d = 128, 50% labels, eligible nodes, top-k, no feature scaling); ties -> first in grid order.
GCN: the most frequently selected weight decay over seeds at the same setup (ties -> smallest value) and
the median selected number of epochs (rounded)."""
import numpy as np
import pandas as pd

REFERENCE = {"perturbation": "none", "node_set": "eligible", "train_fraction": 0.5, "decision_rule": "top_k"}


def _reference_rows(raw):
    m = np.ones(len(raw), bool)
    for k, v in REFERENCE.items():
        m &= (raw[k] == v).to_numpy()
    return raw[m]


def lock_node2vec(raw, dim=128):
    ref = _reference_rows(raw)
    ref = ref[(ref.group == "node2vec_grid") & (ref.feature_scaling == "none") & (ref.dim == dim)]
    g = ref.groupby(["dataset", "grid_index", "p", "q"])["val_macro_f1"].agg(["mean", "std", "count"]).reset_index()
    best = g.sort_values(["dataset", "grid_index"]).loc[lambda d: d.groupby("dataset")["mean"].idxmax()]
    return best.rename(columns={"mean": "mean_val_macro_f1", "std": "std_val_macro_f1", "count": "n_seeds"}) \
        .assign(method="node2vec_locked").drop(columns="grid_index")


def lock_gcn(raw):
    ref = _reference_rows(raw)
    ref = ref[ref.base == "gcn"].drop_duplicates(["dataset", "method", "seed"])
    rows = []
    for (d, m), g in ref.groupby(["dataset", "method"]):
        counts = g.selected_weight_decay.value_counts()
        wd = float(min(counts[counts == counts.max()].index))
        rows.append({"dataset": d, "method": f"{m}_locked", "source_method": m, "weight_decay": wd,
                     "epochs": int(round(g.selected_epochs.median())), "n_seeds": len(g),
                     "weight_decay_counts": counts.to_dict()})
    return pd.DataFrame(rows)
