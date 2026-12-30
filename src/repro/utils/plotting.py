"""Shared figure style: consistent method names/colours, no in-figure titles (LaTeX numbers figures)."""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "serif"})
DATASETS = {"blogcatalog": "BlogCatalog", "ppi": "PPI"}
METRICS = {"macro_f1": "Macro-F1", "micro_f1": "Micro-F1"}
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
MARKERS = "osD^v<>"


def method_label(mid):
    m = re.fullmatch(r"node2vec_p([\d.]+)_q([\d.]+)", mid)
    if m:
        return f"node2vec ($p$={m[1]}, $q$={m[2]})"
    return {"deepwalk": "DeepWalk", "line": "LINE", "line_original": "LINE-Original ([4] budget)",
            "spectral": "Spectral-Normalised", "spectral_unnormalized": "Spectral-Original",
            "gcn_identity": "GCN (identity)", "gcn_degree": "GCN (degree bins)",
            "node2vec_selected": "node2vec (tuned)"}.get(mid, mid)
