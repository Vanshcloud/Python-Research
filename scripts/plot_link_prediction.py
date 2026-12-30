"""<exp>_summary.csv -> figures/generated/<exp>_auc.pdf: test ROC-AUC mean +/- 1 sample std per method and operator."""
import _env  # noqa: F401
import sys

import numpy as np
import pandas as pd

from repro.utils.config import ROOT
from repro.utils.plotting import DATASETS, PALETTE, method_label, plt

name = sys.argv[1]
protocol = sys.argv[2] if len(sys.argv) > 2 else "standard"  # primary; "strict" = sensitivity S5, plotted separately
df = pd.read_csv(ROOT / "results" / "aggregated" / f"{name}_summary.csv")
df = df[df.protocol == protocol] if "protocol" in df else df
datasets = [d for d in DATASETS if d in set(df.dataset)]
ops = ["n/a", "average", "hadamard", "weighted_l1", "weighted_l2"]
fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.2), squeeze=False, layout="constrained")
for j, d in enumerate(datasets):
    ax = axes[0, j]
    s = df[df.dataset == d]
    methods = list(dict.fromkeys(s.method))
    for k, op in enumerate([o for o in ops if o in set(s.operator)]):
        t = s[s.operator == op].set_index("method").reindex(methods)
        ax.errorbar(t.roc_auc_mean, np.arange(len(methods)) + 0.12 * (k - 2), xerr=t.roc_auc_std, fmt="o", ms=3,
                    capsize=2, color=PALETTE[k], label="heuristic score" if op == "n/a" else op.replace("_", "-").title())
    ax.set_yticks(range(len(methods)), [method_label(m).replace("_", " ") for m in methods])
    ax.set_xlabel(f"Test ROC-AUC ({DATASETS[d]})")
    ax.grid(alpha=0.3, lw=0.5, axis="x")
handles = {l: h for ax in axes.ravel() for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=5, frameon=False)
out = ROOT / "figures" / "generated" / f"{name}_auc_{protocol}.pdf"
fig.savefig(out)
print(out)
