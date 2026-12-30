"""E5 summary (pre-specified 2026-10-01, before any E5 timing): python scripts/aggregate_scalability.py scalability

Valid runs only. Sizes with 3 repetitions: median and range (min, max); no SD, CI or tests. Single-run sizes are
labelled SINGLE-RUN EXPLORATORY ENDPOINT (n = 1) with the value only and no range. Outputs:
results/aggregated/<name>_summary.csv, <name>_graphs.csv, <name>_invalid.csv and figures/generated/<name>.pdf."""
import _env  # noqa: F401
import sys

import pandas as pd

from repro.utils.config import ROOT
from repro.utils.plotting import PALETTE, method_label, plt

name = sys.argv[1]
raw = pd.read_csv(ROOT / "results" / "raw" / f"{name}.csv")
agg = ROOT / "results" / "aggregated"
raw[raw.status != "valid"].to_csv(agg / f"{name}_invalid.csv", index=False)
v = raw[raw.status == "valid"]

phases = ["embedding_seconds", "walk_seconds", "corpus_write_seconds", "vocab_seconds", "train_seconds",
          "graph_seconds", "wall_seconds", "peak_rss_bytes"]
rows = []
for (m, n), g in v.groupby(["method", "n"]):
    single = len(g) == 1
    r = {"method": m, "n": n, "runs": len(g), "edges": g.edges.iloc[0], "tokens": g.tokens.iloc[0],
         "label": "SINGLE-RUN EXPLORATORY ENDPOINT (n=1)" if single else f"repeated (n={len(g)})"}
    for c in phases:
        r[f"{c}_median"] = g[c].median()
        r[f"{c}_min"] = None if single else g[c].min()
        r[f"{c}_max"] = None if single else g[c].max()
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(agg / f"{name}_summary.csv", index=False)

graphs = v.groupby(["n", "graph_seed"]).agg(n_nodes=("n_nodes", "first"), edges=("edges", "first"),
                                             isolated_nodes=("isolated_nodes", "first"),
                                             graph_sha256=("graph_sha256", "first"),
                                             distinct_checksums=("graph_sha256", "nunique"),
                                             methods=("method", lambda s: ",".join(sorted(s)))).reset_index()
graphs.to_csv(agg / f"{name}_graphs.csv", index=False)
assert (graphs.distinct_checksums == 1).all(), "methods at the same (n, graph_seed) saw different graphs"

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), layout="constrained")
for k, (m, s) in enumerate(summary.groupby("method")):
    rep, one = s[s.runs > 1], s[s.runs == 1]
    for ax, c, scale in ((axes[0], "embedding_seconds", 1), (axes[1], "peak_rss_bytes", 1e9)):
        y = rep[f"{c}_median"] / scale
        ax.errorbar(rep.n, y, yerr=[y - rep[f"{c}_min"] / scale, rep[f"{c}_max"] / scale - y], fmt="o-", ms=3,
                    capsize=2, color=PALETTE[k], label=f"{method_label(m)}: median, range of 3 runs")
        ax.plot(one.n, one[f"{c}_median"] / scale, "D", ms=4, mfc="none", color=PALETTE[k],
                label=f"{method_label(m)}: single run (n=1, exploratory)")
axes[0].set_ylabel("Embedding time (s): walks + corpus + vocab + training")
axes[1].set_ylabel("Peak RSS (GB)")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Nodes (Erdős–Rényi, average degree 10)")
    ax.grid(alpha=0.3, lw=0.5)
handles = {l: h for h, l in zip(*axes[0].get_legend_handles_labels())}
fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=2, frameon=False)
out = ROOT / "figures" / "generated" / f"{name}.pdf"
fig.savefig(out)
print(summary.to_string(), graphs.to_string(), out, sep="\n\n")
