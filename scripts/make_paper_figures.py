"""Final manuscript figures from aggregate files only (analysis only; nothing is trained or re-timed).

    python scripts/make_paper_figures.py

figures/generated/paper_classification.pdf  E1  Macro-F1 vs labeled fraction, mean +/- 1 SD over 10 seeds
figures/generated/paper_pq_surface.pdf      E1  S6 p-q test surface at 50% labels (descriptive)
figures/generated/paper_dimension.pdf       E2  Macro-F1 vs d, mean +/- 1 SD over 10 seeds
figures/generated/paper_robustness.pdf      E3  Macro-F1 vs missing/noisy edge fraction, mean +/- 1 SD
figures/generated/paper_scalability.pdf     E5  embedding time and peak RSS; median + range (n = 3),
                                                single-run endpoints (n = 1) as open markers, no error bars
No figure carries a "Fig. N" label: LaTeX numbers them."""
import _env  # noqa: F401

import numpy as np
import pandas as pd

from repro.utils.config import ROOT
from repro.utils.plotting import DATASETS, plt

AGG, OUT = ROOT / "results" / "aggregated", ROOT / "figures" / "generated"
# one fixed style per method across every figure
STYLE = {
    "deepwalk": dict(color="#1f77b4", marker="o", ls="-", label="DeepWalk"),
    "node2vec_p1_q1": dict(color="#ff7f0e", marker="s", ls="--", label="node2vec ($p{=}q{=}1$)"),
    "node2vec_selected": dict(color="#d62728", marker="D", ls="-", label="node2vec (validation-tuned)"),
    "line": dict(color="#2ca02c", marker="^", ls="-", label="LINE"),
    "spectral": dict(color="#9467bd", marker="v", ls="-", label="Spectral-Normalised"),
    "gcn_identity": dict(color="#8c564b", marker="P", ls=":", label="GCN (identity)"),
}
STYLE["node2vec_locked"] = STYLE["node2vec_selected"]
STYLE["gcn_identity_locked"] = STYLE["gcn_identity"]


def errline(ax, x, s, m, col="macro_f1", **kw):
    st = {k: v for k, v in STYLE[m].items()}
    st.update(kw)
    ax.errorbar(x, s[f"{col}_mean"], yerr=s[f"{col}_std"], ms=3.5, lw=1, capsize=2, elinewidth=0.7, **st)


def legend_top(fig, axes, ncol):
    h = {l: hh for ax in np.ravel(axes) for hh, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="outside upper center", ncol=ncol, frameon=False)


# ------------------------------------------------------------------ E1: Macro-F1 vs labeled fraction
e1 = pd.read_csv(AGG / "classification_main_summary.csv")
e1 = e1[(e1.decision_rule == "top_k") & (e1.node_set == "eligible")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained")
for ax, d in zip(axes, DATASETS):
    for m in ["deepwalk", "node2vec_p1_q1", "node2vec_selected", "line", "spectral", "gcn_identity"]:
        s = e1[(e1.dataset == d) & (e1.method == m)].sort_values("train_fraction")
        errline(ax, s.train_fraction * 100, s, m)
    ax.set_xlabel(f"Labeled nodes used for training (%) — {DATASETS[d]}")
    ax.set_ylabel("Test Macro-F1")
    ax.set_xticks(range(10, 100, 10))
    ax.grid(alpha=0.3, lw=0.5)
legend_top(fig, axes, 3)
fig.savefig(OUT / "paper_classification.pdf")
plt.close(fig)

# ------------------------------------------------------------------ S6: p-q test surface at 50%
lock = pd.read_csv(AGG / "classification_main_locked_reference.csv").query("method == 'node2vec_locked'")
grid = [0.25, 0.5, 1.0, 2.0, 4.0]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
for ax, d in zip(axes, DATASETS):
    s = e1[(e1.dataset == d) & (e1.train_fraction == 0.5) & e1.method.str.match(r"node2vec_p[\d.]+_q")]
    z = s.pivot_table(index="p", columns="q", values="macro_f1_mean").reindex(index=grid, columns=grid)
    im = ax.imshow(z.values, cmap="viridis", origin="lower")
    for i in range(5):
        for j in range(5):
            val = z.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6,
                    color="white" if val < np.nanmean(z.values) else "black")
    lp, lq = lock[lock.dataset == d][["p", "q"]].iloc[0]
    ax.add_patch(plt.Rectangle((grid.index(lq) - 0.5, grid.index(lp) - 0.5), 1, 1, fill=False, ec="red", lw=1.6))
    ax.set_xticks(range(5), [f"{g:g}" for g in grid])
    ax.set_yticks(range(5), [f"{g:g}" for g in grid])
    ax.set_xlabel(f"$q$ — {DATASETS[d]}")
    ax.set_ylabel("$p$")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Test Macro-F1 (mean of 10)")
fig.savefig(OUT / "paper_pq_surface.pdf")
plt.close(fig)

# ------------------------------------------------------------------ E2: dimension
e2 = pd.read_csv(AGG / "dimension_summary.csv").query("decision_rule == 'top_k'")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), layout="constrained")
for ax, d in zip(axes, DATASETS):
    s = e2[e2.dataset == d].sort_values("dim")
    p, q = s.p.iloc[0], s.q.iloc[0]
    errline(ax, s.dim, s, "node2vec_locked",
            label=f"node2vec, locked $p$={p:g}, $q$={q:g}" + (" (= $p{=}q{=}1$)" if p == q == 1 else ""))
    ax.set_xscale("log", base=2)
    ax.set_xticks(s.dim, [str(int(x)) for x in s.dim])
    ax.minorticks_off()
    ax.set_xlabel(f"Embedding dimension $d$ — {DATASETS[d]}")
    ax.set_ylabel("Test Macro-F1")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(frameon=False, loc="lower right")
fig.savefig(OUT / "paper_dimension.pdf")
plt.close(fig)

# ------------------------------------------------------------------ E3: robustness
e3 = pd.read_csv(AGG / "robustness_summary.csv").query("decision_rule == 'top_k'")
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), layout="constrained", sharey="row")
for i, d in enumerate(DATASETS):
    for j, kind in enumerate(["missing", "noisy"]):
        ax = axes[i, j]
        for m in ["deepwalk", "node2vec_p1_q1", "node2vec_locked", "line", "spectral", "gcn_identity_locked"]:
            s = e3[(e3.dataset == d) & (e3.method == m)]
            if s.empty:
                continue
            s = pd.concat([s[(s.perturbation == "missing") & (s.level == 0)], s[s.perturbation == kind]])
            s = s.drop_duplicates("level").sort_values("level")
            # PPI: the locked tuned config is (1, 1), one set of runs drawn once under the p=q=1 legend entry
            # (a second, visually identical legend entry would suggest independent evidence; see the caption)
            errline(ax, s.level * 100, s, m)
        ax.set_xticks([0, 10, 30, 50])
        ax.set_xlabel(f"{'Edges removed' if kind == 'missing' else 'Random edges added'} (% of $|E|$) — {DATASETS[d]}")
        ax.set_ylabel("Test Macro-F1")
        ax.grid(alpha=0.3, lw=0.5)
legend_top(fig, axes, 3)
fig.savefig(OUT / "paper_robustness.pdf")
plt.close(fig)

# ------------------------------------------------------------------ E5: scalability
e5 = pd.read_csv(AGG / "scalability_summary.csv")
SC = {"node2vec": dict(color="#d62728", marker="D", ls="-", one="D", lbl="node2vec ($p{=}q{=}1$)"),
      "deepwalk": dict(color="#1f77b4", marker="o", ls="--", one="s", lbl="DeepWalk")}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
for m, st in SC.items():
    s = e5[e5.method == m].sort_values("n")
    rep, one = s[s.runs > 1], s[s.runs == 1]
    for ax, c, scale in ((axes[0], "embedding_seconds", 1), (axes[1], "peak_rss_bytes", 1e9)):
        y = rep[f"{c}_median"] / scale
        ax.errorbar(rep.n, y, yerr=[y - rep[f"{c}_min"] / scale, rep[f"{c}_max"] / scale - y],
                    color=st["color"], marker=st["marker"], ls=st["ls"], ms=3.5, lw=1, capsize=2,
                    label=f"{st['lbl']}: median, range (3 runs)")
        # n = 1 endpoints: values plotted at their true x and y, distinct open marker per method, no error bar;
        # a thin line joins them to the repeated series so each endpoint is attributable to its method.
        ax.plot([rep.n.iloc[-1], *one.n], [y.iloc[-1], *(one[f"{c}_median"] / scale)], color=st["color"],
                ls=":", lw=0.8)
        ax.plot(one.n, one[f"{c}_median"] / scale, ls="none", marker=st["one"], ms=7 if m == "deepwalk" else 5,
                mfc="none", mew=1.2, color=st["color"], label=f"{st['lbl']}: single run (n=1, exploratory)",
                zorder=3 if m == "node2vec" else 2)
ends = []  # print the n = 1 values, since the two methods' markers nearly coincide on log axes
for n in sorted(e5[e5.runs == 1].n.unique()):
    t = {m: e5[(e5.method == m) & (e5.n == n)].embedding_seconds_median.item() for m in SC}
    ends.append(f"{(str(n // 1000) + 'k') if n < 10**6 else '1M'}: node2vec {t['node2vec']:.1f} s, DeepWalk {t['deepwalk']:.1f} s")
axes[0].text(0.98, 0.03, "Single runs (n=1, exploratory)\n" + "\n".join(ends), transform=axes[0].transAxes,
             ha="right", va="bottom", fontsize=6, bbox=dict(fc="white", ec="0.7", lw=0.5))
axes[0].set_ylabel("Embedding time (s)\nwalks + corpus + vocabulary + training")
axes[1].set_ylabel("Peak RSS of the run (GB)")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Nodes (Erdős–Rényi, average degree 10)")
    ax.grid(alpha=0.3, lw=0.5, which="both")
legend_top(fig, axes[:1], 2)
fig.savefig(OUT / "paper_scalability.pdf")
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("paper_*.pdf")))
