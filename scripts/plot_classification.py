"""<exp>_summary.csv -> figures/generated/<exp>_f1_vs_fraction.pdf: mean +/- 1 sample std over seeds,
primary node set, no feature scaling, unperturbed graphs, primary decision rule. The node2vec grid is
represented by the validation-selected configuration and the p=q=1 control only."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.utils.config import CONFIGS, ROOT, load_yaml
from repro.utils.plotting import DATASETS, MARKERS, METRICS, PALETTE, method_label, plt

cls = load_yaml(CONFIGS / "classification.yaml")
name = sys.argv[1]
df = pd.read_csv(ROOT / "results" / "aggregated" / f"{name}_summary.csv")
df = df[(df.decision_rule == cls["primary_decision_rule"]) & (df.node_set == cls["primary_node_set"])
        & df.feature_scaling.fillna("n/a").isin(["none", "n/a"])  # pandas parses "n/a" (GCN) as NaN & (df.perturbation == "none")]
df = df[~(df.method.str.startswith("node2vec_p") & (df.method != "node2vec_p1_q1"))]
datasets = [d for d in DATASETS if d in set(df.dataset)]
methods = list(dict.fromkeys(df.method))
fig, axes = plt.subplots(2, len(datasets), figsize=(3.4 * len(datasets), 4.8), squeeze=False, layout="constrained")
for j, d in enumerate(datasets):
    for i, m in enumerate(METRICS):
        ax = axes[i, j]
        for k, meth in enumerate(methods):
            s = df[(df.dataset == d) & (df.method == meth)].sort_values("train_fraction")
            ax.errorbar(s.train_fraction * 100, s[f"{m}_mean"], yerr=s[f"{m}_std"], label=method_label(meth),
                        color=PALETTE[k % len(PALETTE)], marker=MARKERS[k % len(MARKERS)], ms=3, lw=1, capsize=2)
        ax.set_xlabel("Labeled nodes used for training (%)")
        ax.set_ylabel(f"{METRICS[m]} ({DATASETS[d]})")
        ax.grid(alpha=0.3, lw=0.5)
handles = {l: h for ax in axes.ravel() for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=min(4, len(handles)), frameon=False)
out = ROOT / "figures" / "generated" / f"{name}_f1_vs_fraction.pdf"
fig.savefig(out)
print(out, f"(error bars: +/-1 sample std over n={int(df.macro_f1_n.min())}-{int(df.macro_f1_n.max())} seeds)")
