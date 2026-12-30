"""R2.4a / R5.9b: Figs. 2-6 redrawn at the printed width (12.2 cm) from the same aggregate files as make_paper_figures.py.
Fails if any two text elements overlap, if text leaves the canvas, or if any text is smaller than 7 pt."""
import itertools
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "scripts")]
import _env  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from repro.utils.config import ROOT  # noqa: E402
from repro.utils.plotting import DATASETS, plt  # noqa: E402

AGG, OUT, WIDTH = ROOT / "results" / "aggregated", ROOT / "figures" / "revision", 12.2 / 2.54
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "savefig.bbox": None, "pdf.fonttype": 42, "axes.edgecolor": "0.4", "mathtext.fontset": "dejavuserif"})
# Okabe-Ito colours (no pair below the colour-vision-deficiency floor) plus a distinct marker and dash per method
STYLE = {"deepwalk": dict(color="#0072B2", marker="o", ls="-", label="DeepWalk"),
         "node2vec_p1_q1": dict(color="#E69F00", marker="s", ls=(0, (4, 1.5)), label="node2vec ($p{=}q{=}1$)"),
         "node2vec_selected": dict(color="#D55E00", marker="D", ls="-", label="node2vec (validation-tuned)"),
         "line": dict(color="#009E73", marker="^", ls=(0, (6, 1.5, 1, 1.5)), label="LINE"),
         "spectral": dict(color="#CC79A7", marker="v", ls="-", label="Spectral-Normalised"),
         "gcn_identity": dict(color="#56B4E9", marker="P", ls=(0, (1, 1.2)), label="GCN (identity)")}
STYLE |= {"node2vec_locked": STYLE["node2vec_selected"], "gcn_identity_locked": STYLE["gcn_identity"]}


def errline(ax, x, s, m, **kw):
    ax.errorbar(x, s.macro_f1_mean, yerr=s.macro_f1_std, ms=3.8, lw=1.2, capsize=1.8, elinewidth=0.7, **(STYLE[m] | kw))


def finish(fig, axes, name, ncol=0):
    for ax in np.ravel(axes):
        ax.set_axisbelow(True)
    if ncol:
        h = {l: hh for ax in np.ravel(axes) for hh, l in zip(*ax.get_legend_handles_labels())}
        h = dict(sorted(h.items(), key=lambda kv: "single run" in kv[0]))
        fig.legend(h.values(), h.keys(), loc="outside upper center", ncol=ncol, frameon=False, handlelength=2.1,
                   columnspacing=0.9, handletextpad=0.4)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ticks, drawn = set(), set()  # tick labels outside the axis limits exist as objects but are never drawn
    for ax in np.ravel(axes):
        for a in (ax.xaxis, ax.yaxis):
            ticks |= {id(t) for t in a.get_ticklabels(which="both")}
            drawn |= {id(l) for k in a._update_ticks() for l in (k.label1, k.label2)}
    texts = [t for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip() and (id(t) not in ticks or id(t) in drawn)]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    small = [t.get_text() for t in texts if t.get_fontsize() < 7]
    hits = [(a, b) for (a, i), (b, j) in itertools.combinations(boxes, 2)
            if min(i.x1, j.x1) - max(i.x0, j.x0) > 0.5 and min(i.y1, j.y1) - max(i.y0, j.y0) > 0.5]
    out = [t for t, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or b.y1 > fig.bbox.y1]
    # the legend is one long centred row, and PDF text is slightly wider than measured here: keep 8 px free
    out += [l.get_window_extent(r).x1 for l in fig.legends if l.get_window_extent(r).x1 > fig.bbox.x1 - 8]
    assert not (small or hits or out), (name, "small", small, "overlap", hits, "outside", out)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"{name}: {len(boxes)} text elements, no overlap, all inside the canvas, min {min(t.get_fontsize() for t in texts)} pt")


def panels(h, rows=1, **kw):
    fig, axes = plt.subplots(rows, 2, figsize=(WIDTH, h), layout="constrained", **kw)
    fig.get_layout_engine().set(wspace=0.05, hspace=0.05)
    return fig, axes


e1 = pd.read_csv(AGG / "classification_main_summary.csv")
e1 = e1[(e1.decision_rule == "top_k") & (e1.node_set == "eligible")]
fig, axes = panels(2.55)
for ax, d in zip(axes, DATASETS):
    for m in ["deepwalk", "node2vec_p1_q1", "node2vec_selected", "line", "spectral", "gcn_identity"]:
        s = e1[(e1.dataset == d) & (e1.method == m)].sort_values("train_fraction")
        errline(ax, s.train_fraction * 100, s, m)
    ax.set(title=DATASETS[d], xlabel="Labeled nodes (%)", xticks=range(10, 100, 20))
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("Test Macro-F1")
finish(fig, axes, "paper_classification", 3)

lock = pd.read_csv(AGG / "classification_main_locked_reference.csv").query("method == 'node2vec_locked'")
grid = [0.25, 0.5, 1.0, 2.0, 4.0]
fig, axes = panels(2.6)
for ax, d in zip(axes, DATASETS):
    s = e1[(e1.dataset == d) & (e1.train_fraction == 0.5) & e1.method.str.match(r"node2vec_p[\d.]+_q")]
    z = s.pivot_table(index="p", columns="q", values="macro_f1_mean").reindex(index=grid, columns=grid).values
    span = z.max() - z.min()
    im = ax.imshow(z, cmap="Blues", origin="lower", vmin=z.min() - 0.25 * span, vmax=z.max() + 0.1 * span)
    for i, j in np.ndindex(z.shape):
        ax.text(j, i, f"{z[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                color="white" if np.dot(im.cmap(im.norm(z[i, j]))[:3], (0.3, 0.59, 0.11)) < 0.55 else "black")
    lp, lq = lock[lock.dataset == d][["p", "q"]].iloc[0]
    ax.add_patch(plt.Rectangle((grid.index(lq) - 0.47, grid.index(lp) - 0.47), 0.94, 0.94, fill=False, ec="#D55E00", lw=2.2))
    ax.set(title=DATASETS[d], xlabel="$q$", xticks=range(5), yticks=range(5), xticklabels=[f"{g:g}" for g in grid],
           yticklabels=[f"{g:g}" for g in grid])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("$p$")
finish(fig, axes, "paper_pq_surface")

e2 = pd.read_csv(AGG / "dimension_summary.csv").query("decision_rule == 'top_k'")
fig, axes = panels(1.9)
for ax, d in zip(axes, DATASETS):
    s = e2[e2.dataset == d].sort_values("dim")
    errline(ax, s.dim, s, "node2vec_locked")
    ax.set_xscale("log", base=2)
    ax.set_xticks(s.dim, [str(int(x)) for x in s.dim])
    ax.minorticks_off()
    ax.set(title=f"{DATASETS[d]} (locked $p$={s.p.iloc[0]:g}, $q$={s.q.iloc[0]:g})", xlabel="Embedding dimension $d$")
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("Test Macro-F1")
finish(fig, axes, "paper_dimension")

e3 = pd.read_csv(AGG / "robustness_summary.csv").query("decision_rule == 'top_k'")
fig, axes = panels(4.0, rows=2, sharey="row")
for (i, d), (j, kind) in itertools.product(enumerate(DATASETS), enumerate(["missing", "noisy"])):
    ax = axes[i, j]
    for m in ["deepwalk", "node2vec_p1_q1", "node2vec_locked", "line", "spectral", "gcn_identity_locked"]:
        s = e3[(e3.dataset == d) & (e3.method == m)]
        if s.empty:  # PPI: the locked configuration is (1, 1); drawn once (see the caption)
            continue
        s = pd.concat([s[(s.perturbation == "missing") & (s.level == 0)], s[s.perturbation == kind]])
        s = s.drop_duplicates("level").sort_values("level")
        errline(ax, s.level * 100, s, m)
    ax.set(title=f"{DATASETS[d]}: {'edges removed' if kind == 'missing' else 'random edges added'}", xticks=[0, 10, 30, 50])
    ax.grid(alpha=0.3, lw=0.5)
    if i:
        ax.set_xlabel("Changed edges (% of $|E|$)")
    if not j:
        ax.set_ylabel("Test Macro-F1")
finish(fig, axes, "paper_robustness", 3)

e5 = pd.read_csv(AGG / "scalability_summary.csv")
fig, axes = panels(2.6)
for m, key, one_kw in (("deepwalk", "deepwalk", dict(marker="o", ms=7.5)), ("node2vec", "node2vec_selected", dict(marker="D", ms=4))):
    st = STYLE[key] | {"label": "DeepWalk" if m == "deepwalk" else "node2vec ($p{=}q{=}1$)"}
    s = e5[e5.method == m].sort_values("n")
    rep, one = s[s.runs > 1], s[s.runs == 1]
    for ax, c, scale in ((axes[0], "embedding_seconds", 1), (axes[1], "peak_rss_bytes", 1e9)):
        y = rep[f"{c}_median"] / scale
        ax.errorbar(rep.n, y, yerr=[y - rep[f"{c}_min"] / scale, rep[f"{c}_max"] / scale - y], ms=3.8, lw=1.2, capsize=1.8, **st)
        ax.plot([rep.n.iloc[-1], *one.n], [y.iloc[-1], *(one[f"{c}_median"] / scale)], color=st["color"], ls=":", lw=1)
        ax.plot(one.n, one[f"{c}_median"] / scale, ls="none", mfc="none", mew=1.2, color=st["color"], **one_kw,
                label=st["label"].split(" (")[0] + ", single run")
for ax, t in zip(axes, ("Embedding time (s)", "Peak resident memory (GB)")):
    ax.set(xscale="log", yscale="log", title=t, xlabel="Nodes")
    ax.grid(alpha=0.3, lw=0.5)
from matplotlib.ticker import NullFormatter  # noqa: E402
axes[1].set_yticks([0.3, 1, 3], ["0.3", "1", "3"])
axes[1].yaxis.set_minor_formatter(NullFormatter())
finish(fig, axes, "paper_scalability", 2)
