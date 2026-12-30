"""Degree distributions and label frequencies computed from the loaded graphs."""
import _env  # noqa: F401
import pandas as pd

from repro.utils.config import ROOT
from repro.utils.plotting import DATASETS, PALETTE, plt

AGG = ROOT / "results" / "aggregated"
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
for k, (d, label) in enumerate(DATASETS.items()):
    deg = pd.read_csv(AGG / f"degree_distribution_{d}.csv")
    deg = deg[deg.degree > 0]
    axes[0].loglog(deg.degree, deg["count"] / deg["count"].sum(), ".", ms=3, color=PALETTE[k], label=label)
    lab = pd.read_csv(AGG / f"label_distribution_{d}.csv").sort_values("nodes", ascending=False)
    axes[1].plot(range(1, len(lab) + 1), lab.nodes, marker=".", ms=3, lw=1, color=PALETTE[k], label=label)
axes[0].set(xlabel="Degree $k$", ylabel="Fraction of nodes $P(k)$")
axes[1].set(xlabel="Label rank", ylabel="Nodes with label", yscale="log")
for ax in axes:
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, lw=0.5)
out = ROOT / "figures" / "generated" / "dataset_statistics.pdf"
fig.savefig(out)
print(out)
