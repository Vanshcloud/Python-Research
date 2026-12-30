"""Download (or verify) raw datasets, preprocess, and write statistics computed from the loaded graphs."""
import _env  # noqa: F401
import numpy as np
import pandas as pd

from repro.data.datasets import load, statistics
from repro.utils.config import CONFIGS, ROOT, load_yaml

AGG = ROOT / "results" / "aggregated"
AGG.mkdir(parents=True, exist_ok=True)
rows = []
for name, cfg in load_yaml(CONFIGS / "datasets.yaml").items():
    if name == "preprocessing":
        continue
    g = load(name)
    s = statistics(g)
    s.update({f"original_paper_{k}": v for k, v in cfg["reported_in_original_paper"].items()})
    rows.append(s)
    deg = np.asarray(g.adj.sum(1)).ravel().astype(int)
    k, c = np.unique(deg, return_counts=True)
    pd.DataFrame({"degree": k, "count": c}).to_csv(AGG / f"degree_distribution_{name}.csv", index=False)
    per_label = np.asarray(g.labels.sum(0)).ravel().astype(int)
    pd.DataFrame({"label_index": range(len(per_label)), "nodes": per_label}).to_csv(AGG / f"label_distribution_{name}.csv", index=False)
    per_node = np.asarray(g.labels.sum(1)).ravel().astype(int)
    k, c = np.unique(per_node, return_counts=True)
    pd.DataFrame({"labels_per_node": k, "nodes": c}).to_csv(AGG / f"labels_per_node_{name}.csv", index=False)
df = pd.DataFrame(rows)
df.to_csv(AGG / "dataset_statistics.csv", index=False)
print(df.T.to_string())
