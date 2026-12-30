"""Build (or load) every classification split of the main matrix and report stratification quality:
sizes, labels absent from each partition, and the largest deviation of a label's train share from f."""
import _env  # noqa: F401
import numpy as np
import pandas as pd

from repro.data.datasets import load
from repro.experiments import common
from repro.utils.config import CONFIGS, ROOT, load_yaml

cls = load_yaml(CONFIGS / "classification.yaml")
seeds = load_yaml(CONFIGS / "seeds.yaml")["default"]
rows, support = [], []
for d in ["blogcatalog", "ppi"]:
    g = load(d)
    y = g.labels.toarray()
    for ns in cls["node_sets"]:
        if ns == "all" and len(common.node_set(g, "eligible")) == g.adj.shape[0]:
            continue
        for f in cls["train_fractions"]:
            for s in seeds:
                sp_ = common.classification_split(g, ns, f, s, cls["validation_fraction"])
                tot = y[np.r_[sp_["train"], sp_["test"]]].sum(0)
                share = y[sp_["train"]].sum(0) / np.maximum(tot, 1)
                for part in ("train", "inner", "validation", "test"):
                    for lab, cnt in enumerate(y[sp_[part]].sum(0)):
                        support.append((d, ns, f, s, part, lab, int(cnt)))
                rows.append({"dataset": d, "node_set": ns, "train_fraction": f, "seed": s,
                             "n_train": len(sp_["train"]), "n_test": len(sp_["test"]), "n_validation": len(sp_["validation"]),
                             "labels_absent_train": int((y[sp_["train"]].sum(0) == 0).sum()),
                             "labels_absent_test": int((y[sp_["test"]].sum(0) == 0).sum()),
                             "labels_absent_validation": int((y[sp_["validation"]].sum(0) == 0).sum()),
                             "labels_absent_inner": int((y[sp_["inner"]].sum(0) == 0).sum()),
                             "max_abs_share_deviation": float(np.abs(share - f).max()),
                             "mean_abs_share_deviation": float(np.abs(share - f).mean())})
df = pd.DataFrame(rows)
out = ROOT / "results" / "statistics" / "split_quality.csv"
df.to_csv(out, index=False)
sup = pd.DataFrame(support, columns=["dataset", "node_set", "train_fraction", "seed", "partition", "label", "positives"])
sup.to_csv(ROOT / "results" / "statistics" / "split_label_support.csv", index=False)
low = sup[sup.partition == "test"].groupby(["dataset", "node_set", "train_fraction"]).positives.agg(
    min_test_positives="min", median_test_positives="median", labels_below_5=lambda s: int((s < 5).sum()))
print(low.to_string())
agg = df.groupby(["dataset", "node_set", "train_fraction"]).agg(
    train=("n_train", "mean"), test=("n_test", "mean"), val=("n_validation", "mean"),
    absent_train=("labels_absent_train", "max"), absent_test=("labels_absent_test", "max"),
    absent_val=("labels_absent_validation", "max"), absent_inner=("labels_absent_inner", "max"),
    max_dev=("max_abs_share_deviation", "max"), mean_dev=("mean_abs_share_deviation", "mean"))
print(agg.round(3).to_string())
print(out)
