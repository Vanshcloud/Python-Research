"""Manuscript evidence layer (analysis only: reads existing aggregate/statistics files, trains nothing).

    python scripts/build_registry.py

Writes
  results/RESULTS_REGISTRY.csv                  every manuscript-level number, with its source files and status
  results/statistics/rare_label_support_summary.csv
  tables/generated/numbers.tex                  \\R{<result_id>} macros used for every number in the text
  tables/generated/tab_*.tex                    manuscript tables
Numbers from the original paper [4] are quoted from its verified arXiv copy (PROTOCOL_FIDELITY_REPORT.md §1)."""
import _env  # noqa: F401

import numpy as np
import pandas as pd

from repro.utils.config import ROOT

AGG, STATS, RAWD, TAB = (ROOT / "results" / "aggregated", ROOT / "results" / "statistics",
                         ROOT / "results" / "raw", ROOT / "tables" / "generated")
DS = {"blogcatalog": "bc", "ppi": "ppi"}
DSN = {"blogcatalog": "BlogCatalog", "ppi": "PPI"}
REF4 = "[4] Table 2 (arXiv:1607.00653, references/grover2016_node2vec_arXiv1607.00653.pdf)"
# [4] Table 2, Macro-F1 at 50% labels (verified; PROTOCOL_FIDELITY_REPORT.md §1)
ORIG = {("blogcatalog", "spectral"): 0.0405, ("blogcatalog", "deepwalk"): 0.2110, ("blogcatalog", "line"): 0.0784,
        ("blogcatalog", "node2vec"): 0.2581, ("ppi", "spectral"): 0.0681, ("ppi", "deepwalk"): 0.1768,
        ("ppi", "line"): 0.1447, ("ppi", "node2vec"): 0.1791}
ORIG_GAIN = {"blogcatalog": 22.3, "ppi": 1.3}  # "Gain of node2vec [%]" row of [4] Table 2
LABEL = {"deepwalk": "DeepWalk", "node2vec_p1_q1": "node2vec ($p{=}q{=}1$)",
         "node2vec_selected": "node2vec (validation-tuned)", "node2vec_locked": "node2vec (validation-tuned)",
         "line": "LINE", "line_original": "LINE-Original", "spectral": "Spectral-Normalised",
         "spectral_unnormalized": "Spectral-Original", "gcn_identity": "GCN (identity)",
         "gcn_identity_locked": "GCN (identity)", "gcn_degree": "GCN (degree bins)",
         "common_neighbors": "Common Neighbors", "jaccard": "Jaccard", "adamic_adar": "Adamic--Adar",
         "preferential_attachment": "Pref.\\ Attachment"}
SHORT = {"deepwalk": "deepwalk", "node2vec_p1_q1": "n2v11", "node2vec_selected": "n2vtuned",
         "node2vec_locked": "n2vtuned", "line": "line", "line_original": "lineorig", "spectral": "specnorm",
         "spectral_unnormalized": "specorig", "gcn_identity": "gcn", "gcn_identity_locked": "gcn",
         "gcn_degree": "gcndeg", "common_neighbors": "cn", "jaccard": "jc", "adamic_adar": "aa",
         "preferential_attachment": "pa", "spectral_laplacian_top_unnormalized": "specopp",
         "spectral_laplacian_top": "specoppnorm"}

rows = []


def fmt(x, kind):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if kind == "p":
        if x >= 0.001:
            return f"{x:.3f}"
        m, e = f"{x:.1e}".split("e")
        return f"${m}{{\\times}}10^{{{int(e)}}}$"
    if kind == "int":
        return f"{int(round(x)):,}".replace(",", "{,}")
    s = f"{x:.1f}" if kind == "pct" else f"{x:.{int(kind[1])}f}"  # f1 .. f4
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def add(rid, exp, dataset, method, config, metric, mean, std=None, n=None, ci=None, p=None, p_adj=None,
        effect=None, raw="", agg="", stats="", figure="", table="", section="", status="", kind="f3"):
    rows.append(dict(result_id=rid, experiment_id=exp, dataset=dataset, method=method, configuration=config,
                     metric=metric, mean=mean, std=std, n=n, confidence_interval_if_applicable=ci,
                     p_value_if_applicable=p, adjusted_p_value_if_applicable=p_adj,
                     effect_size_if_applicable=effect, raw_source=raw, aggregate_source=agg,
                     statistics_source=stats, figure=figure, table=table, paper_section=section,
                     status=status, display=fmt(mean, kind), display_std=fmt(std, kind)))


# ---------------------------------------------------------------- datasets
ds = pd.read_csv(AGG / "dataset_statistics.csv")
for _, r in ds.iterrows():
    for col in ["nodes", "edges", "labels", "isolated_nodes", "raw_self_loops", "raw_nonzeros_in_adjacency",
                "connected_components"]:
        add(f"D.{DS[r.dataset]}.{col}", "data", r.dataset, "", "symmetrised, binarised, self-loops removed", col,
            r[col], agg="results/aggregated/dataset_statistics.csv", table="tab:datasets",
            section="III-A", status="DESCRIPTIVE", kind="int")
    add(f"D.{DS[r.dataset]}.mean_degree", "data", r.dataset, "", "", "mean_degree", r.mean_degree,
        agg="results/aggregated/dataset_statistics.csv", table="tab:datasets", section="III-A",
        status="DESCRIPTIVE", kind="f1")

# ---------------------------------------------------------------- E1 classification
E1RAW, E1AGG = "results/raw/classification_main.csv", "results/aggregated/classification_main_summary.csv"
e1 = pd.read_csv(AGG / "classification_main_summary.csv")
PRIMARY = ["deepwalk", "node2vec_p1_q1", "node2vec_selected", "line", "spectral", "gcn_identity"]
ARMS = {"line_original": "S7", "spectral_unnormalized": "S1", "gcn_degree": "S2"}
for _, r in e1[(e1.decision_rule == "top_k") & (e1.method.isin(PRIMARY + list(ARMS)))].iterrows():
    f = int(round(r.train_fraction * 100))
    primary_ctx = r.node_set == "eligible"
    status = "PRIMARY" if (r.method in PRIMARY and primary_ctx) else "SENSITIVITY"
    cfg = f"{r.node_set} nodes, top-k, train fraction {r.train_fraction}" + ("" if primary_ctx else " (S3)")
    for metric in ["macro_f1", "micro_f1"]:
        if metric == "micro_f1" and f != 50:
            continue
        suffix = "" if primary_ctx else ".all"
        fig = "fig:classification" if (r.method in PRIMARY and primary_ctx and metric == "macro_f1") else ""
        add(f"E1.{DS[r.dataset]}.{SHORT[r.method]}.{metric.split('_')[0]}.f{f}{suffix}", "E1", r.dataset, r.method,
            cfg, metric, r[f"{metric}_mean"], r[f"{metric}_std"], r[f"{metric}_n"], raw=E1RAW, agg=E1AGG,
            figure=fig, table="tab:classification" if f == 50 and primary_ctx else
            ("tab:original" if f == 50 else ""), section="IV-A", status=status)
# S4 diagnostic decision rule at 50%
for _, r in e1[(e1.decision_rule == "threshold_0.5") & (e1.train_fraction == 0.5) & (e1.node_set == "eligible")
               & e1.method.isin(PRIMARY + list(ARMS))].iterrows():
    add(f"E1.{DS[r.dataset]}.{SHORT[r.method]}.macro.f50.thr", "E1", r.dataset, r.method,
        "eligible, 0.5-threshold rule (S4, diagnostic)", "macro_f1", r.macro_f1_mean, r.macro_f1_std,
        r.macro_f1_n, raw=E1RAW, agg=E1AGG, section="III-C", status="SENSITIVITY")
# S6 p-q test surface at 50% (descriptive)
for _, r in e1[(e1.decision_rule == "top_k") & (e1.train_fraction == 0.5) & (e1.node_set == "eligible")
               & e1.method.str.match(r"node2vec_p[\d.]+_q")].iterrows():
    add(f"E1.{DS[r.dataset]}.pq.p{r.p:g}.q{r.q:g}.macro.f50", "E1", r.dataset, r.method,
        "S6 p-q test surface (descriptive, never used for selection)", "macro_f1", r.macro_f1_mean,
        r.macro_f1_std, r.macro_f1_n, raw=E1RAW, agg=E1AGG, figure="fig:pq", section="IV-B",
        status="SENSITIVITY")
for d in DS:
    s = e1[(e1.dataset == d) & (e1.decision_rule == "top_k") & (e1.train_fraction == 0.5)
           & (e1.node_set == "eligible") & e1.method.str.match(r"node2vec_p[\d.]+_q")].macro_f1_mean
    add(f"E1.{DS[d]}.pq.range.f50", "E1", d, "node2vec grid", "max - min of the 25 S6 test means", "macro_f1",
        s.max() - s.min(), raw=E1RAW, agg=E1AGG, figure="fig:pq", section="IV-B", status="SENSITIVITY")

# validation-only selection: per-seed choices at 50% and the E2/E3 lock
sel = pd.read_csv(AGG / "classification_main_node2vec_selected.csv")
sel = sel[(sel.decision_rule == "top_k") & (sel.node_set == "eligible")]
for d in DS:
    s = sel[(sel.dataset == d) & (sel.train_fraction == 0.5)]
    add(f"E1.{DS[d]}.sel.distinct.f50", "E1", d, "node2vec_selected", "eligible, 50%", "distinct (p,q) over 10 seeds",
        s[["selected_p", "selected_q"]].drop_duplicates().shape[0], raw=E1RAW,
        agg="results/aggregated/classification_main_node2vec_selected.csv", section="IV-A",
        status="PRIMARY", kind="int")
    add(f"E1.{DS[d]}.sel.p1q1.f50", "E1", d, "node2vec_selected", "eligible, 50%", "seeds selecting (p,q)=(1,1)",
        int(((s.selected_p == 1) & (s.selected_q == 1)).sum()), raw=E1RAW,
        agg="results/aggregated/classification_main_node2vec_selected.csv", section="III-C",
        status="PRIMARY", kind="int")
lock = pd.read_csv(AGG / "classification_main_locked_reference.csv")
for _, r in lock[lock.method == "node2vec_locked"].iterrows():
    for k in ["p", "q"]:
        add(f"LOCK.{DS[r.dataset]}.{k}", "E1->E2/E3", r.dataset, "node2vec_locked",
            "highest mean validation Macro-F1 over 10 seeds at 50% labels", k, r[k],
            agg="results/aggregated/classification_main_locked_reference.csv", section="III-B",
            status="PRIMARY", kind="f2" if r[k] < 1 else "int")

for _, r in lock[lock.method == "gcn_identity_locked"].iterrows():
    for k, col, kind in [("wd", "weight_decay", "f1"), ("epochs", "epochs", "int")]:
        add(f"LOCK.{DS[r.dataset]}.gcn.{k}", "E1->E3", r.dataset, "gcn_identity_locked",
            "modal weight decay / median epochs over 10 seeds at 50% labels", col, r[col],
            agg="results/aggregated/classification_main_locked_reference.csv", section="III-B", status="PRIMARY",
            kind=kind)

# confirmatory family (pre-specified)
conf = pd.read_csv(STATS / "classification_main_confirmatory.csv")
for _, r in conf.iterrows():
    rid = f"C.{DS[r.dataset]}.{SHORT[r.method_b]}"
    add(rid, "E1", r.dataset, f"{r.method_a} - {r.method_b}", "50% labels, eligible, top-k, clean graph",
        "macro_f1 paired difference", r.mean_diff, r.sd_diff, r.n, ci=f"[{r.ci95_low:.4f}, {r.ci95_high:.4f}]",
        p=r.t_p, p_adj=r.t_p_holm, effect=r.cohens_dz, raw=E1RAW, agg=E1AGG,
        stats="results/statistics/classification_main_confirmatory.csv", table="tab:confirmatory",
        section="IV-A", status="CONFIRMATORY", kind="f4")
    rows[-1].update(ci_low=r.ci95_low, ci_high=r.ci95_high, wilcoxon_p=r.wilcoxon_p, n_positive=r.n_positive)

# exploratory E1 paired tests cited in the text (50% labels, Macro-F1)
ex = pd.read_csv(STATS / "classification_main_paired_tests.csv")
ex = ex[(ex.train_fraction == 0.5) & (ex.metric == "macro_f1")]
for _, r in ex.iterrows():
    rid = f"X1.{DS[r.dataset]}.{SHORT[r.method_a]}.vs.{SHORT[r.method_b]}"
    add(rid, "E1", r.dataset, f"{r.method_a} - {r.method_b}", "50% labels, eligible, top-k",
        "macro_f1 paired difference", r.mean_diff, r.sd_diff, r.n, ci=f"[{r.ci95_low:.4f}, {r.ci95_high:.4f}]",
        p=r.t_p, p_adj=r.t_p_holm, effect=r.cohens_dz, raw=E1RAW, agg=E1AGG,
        stats="results/statistics/classification_main_paired_tests.csv", section="IV-A", status="EXPLORATORY",
        kind="f4")
    rows[-1].update(ci_low=r.ci95_low, ci_high=r.ci95_high, wilcoxon_p=r.wilcoxon_p, n_positive=r.n_positive)

# relative difference tuned vs p=q=1 (to set beside [4]'s "gain" row; (a - b) / b, protocol section 10)
for d in DS:
    g = lambda m: e1[(e1.dataset == d) & (e1.method == m) & (e1.decision_rule == "top_k") & (e1.train_fraction == 0.5)
                     & (e1.node_set == "eligible")].macro_f1_mean.item()
    add(f"E1.{DS[d]}.gain_tuned_vs_n2v11.f50", "E1", d, "node2vec_selected vs node2vec_p1_q1",
        "(a - b) / b at 50%, eligible", "relative difference (%)",
        100 * (g("node2vec_selected") - g("node2vec_p1_q1")) / g("node2vec_p1_q1"), raw=E1RAW, agg=E1AGG,
        table="tab:original", section="IV-A", status="REPRODUCTION_COMPARISON", kind="pct")
    add(f"REF4.{DS[d]}.gain", "[4]", d, "node2vec vs [4] DeepWalk", "[4] Table 2 'Gain of node2vec [%]'",
        "relative difference (%)", ORIG_GAIN[d], raw=REF4, table="tab:original", section="IV-A",
        status="REPRODUCTION_COMPARISON", kind="pct")
for (d, m), v in ORIG.items():
    add(f"REF4.{DS[d]}.{m}", "[4]", d, m, "50% labels, as reported in [4]", "macro_f1", v, raw=REF4,
        table="tab:original", section="IV-A", status="REPRODUCTION_COMPARISON", kind="f4")

# GCN optimisation collapse (descriptive indicator, post-hoc tolerance 0.01; never used for selection)
gc = pd.read_csv(AGG / "classification_main_gcn_convergence.csv")
for d in DS:
    c = gc[(gc.dataset == d) & (gc.method == "gcn_identity") & (gc.node_set == "eligible") & gc.collapsed_test]
    add(f"GCN.{DS[d]}.collapsed", "E1", d, "gcn_identity", "eligible, all 9 fractions x 10 seeds",
        "runs at trivial-predictor level (test margin < 0.01)", len(c), raw=E1RAW,
        agg="results/aggregated/classification_main_gcn_convergence.csv", section="IV-A", status="EXPLORATORY",
        kind="int")
    for i, (_, r) in enumerate(c.sort_values(["train_fraction", "seed"]).iterrows()):
        add(f"GCN.{DS[d]}.collapsed.{i}", "E1", d, "gcn_identity",
            f"fraction {r.train_fraction}, seed {r.seed}, weight decay {r.selected_weight_decay:g}, "
            f"selected epochs {int(r.selected_epochs)}", "macro_f1", r.macro_f1, raw=E1RAW,
            agg="results/aggregated/classification_main_gcn_convergence.csv", section="IV-A", status="EXPLORATORY")
        rows[-1].update(fraction_pct=int(round(100 * r.train_fraction)), seed=int(r.seed),
                        epochs=int(r.selected_epochs), wd=r.selected_weight_decay)
g = gc[(gc.dataset == "blogcatalog") & (gc.method == "gcn_identity") & (gc.node_set == "eligible")]
add("GCN.bc.epochs_median_ok", "E1", "blogcatalog", "gcn_identity", "runs not at trivial level, all fractions",
    "median selected epochs", g[~g.collapsed_test].selected_epochs.median(),
    agg="results/aggregated/classification_main_gcn_convergence.csv", section="IV-A", status="EXPLORATORY", kind="int")
g50 = g[g.train_fraction == 0.5]
add("GCN.bc.sd50_without_collapsed", "E1", "blogcatalog", "gcn_identity", "50%, excluding the 1 collapsed run "
    "(descriptive only; the run is retained in all results)", "macro_f1 SD", g50[~g50.collapsed_test].macro_f1.std(),
    agg="results/aggregated/classification_main_gcn_convergence.csv", section="IV-A", status="EXPLORATORY")
rc = pd.read_csv(AGG / "robustness_gcn_convergence.csv")
add("GCN.E3.collapsed", "E3", "both", "gcn_identity_locked", "all E3 runs", "collapsed runs",
    int(rc.collapsed_test.sum()), agg="results/aggregated/robustness_gcn_convergence.csv", section="IV-C",
    status="EXPLORATORY", kind="int")

# rare-label support of the test partitions (eligible node set)
sup = pd.read_csv(STATS / "split_label_support.csv")
t = sup[(sup.partition == "test") & (sup.node_set == "eligible")]
per = t.groupby(["dataset", "train_fraction", "seed"]).positives.agg(
    min_test_positives="min", labels_under_5=lambda x: int((x < 5).sum()))
rare = per.groupby(level=[0, 1]).agg(min_test_positives=("min_test_positives", "min"),
                                     mean_labels_under_5=("labels_under_5", "mean")).reset_index()
std = e1[(e1.decision_rule == "top_k") & (e1.node_set == "eligible") & e1.method.isin(PRIMARY)]
rare = rare.merge(std.groupby(["dataset", "train_fraction"]).macro_f1_std.median()
                  .rename("median_macro_f1_sd_primary_methods").reset_index())
rare.to_csv(STATS / "rare_label_support_summary.csv", index=False)
for _, r in rare.iterrows():
    f = int(round(r.train_fraction * 100))
    for col, kind in [("min_test_positives", "int"), ("mean_labels_under_5", "f1"),
                      ("median_macro_f1_sd_primary_methods", "f3")]:
        add(f"RARE.{DS[r.dataset]}.f{f}.{col}", "E1", r.dataset, "", "eligible, test partition, 10 seeds", col,
            r[col], agg="results/statistics/split_label_support.csv",
            stats="results/statistics/rare_label_support_summary.csv", section="VI", status="DESCRIPTIVE", kind=kind)

# LINE budget pilot (validation-only, H3) and Spectral pilot (validation-only)
lp = pd.read_csv(AGG / "pilot_line_budget_validation_summary.csv")
for _, r in lp.iterrows():
    add(f"H3.{DS[r.dataset]}.{r.method}", "pilot_line_budget", r.dataset, "line", "validation only, 3 seeds, 50%",
        "val_macro_f1", r.val_macro_f1_mean, r.val_macro_f1_std, r.val_macro_f1_n,
        raw="results/raw/pilot_line_budget.csv", agg="results/aggregated/pilot_line_budget_validation_summary.csv",
        section="III-B", status="SENSITIVITY")
sp = pd.read_csv(AGG / "pilot_spectral_validation_summary.csv")
for _, r in sp.iterrows():  # specopp* = opposite (non-smooth) end of the spectrum, diagnostic only
    add(f"PS.{DS[r.dataset]}.{SHORT[r.method]}.{r.feature_scaling}", "pilot_spectral", r.dataset, r.method,
        f"validation only, 3 seeds, 50%, feature scaling {r.feature_scaling}", "val_macro_f1", r.val_macro_f1_mean,
        r.val_macro_f1_std, r.val_macro_f1_n, raw="results/raw/pilot_spectral.csv",
        agg="results/aggregated/pilot_spectral_validation_summary.csv", section="IV-A", status="SENSITIVITY")

# ---------------------------------------------------------------- E2 dimension
e2 = pd.read_csv(AGG / "dimension_summary.csv")
for _, r in e2[e2.decision_rule == "top_k"].iterrows():
    add(f"E2.{DS[r.dataset]}.d{int(r.dim)}", "E2", r.dataset, "node2vec_locked", f"p={r.p:g}, q={r.q:g}, d={int(r.dim)}, 50%",
        "macro_f1", r.macro_f1_mean, r.macro_f1_std, r.macro_f1_n, raw="results/raw/dimension.csv",
        agg="results/aggregated/dimension_summary.csv", figure="fig:dimension", section="IV-B", status="SENSITIVITY")

# ---------------------------------------------------------------- E3 robustness
e3 = pd.read_csv(AGG / "robustness_summary.csv")
e3 = e3[e3.decision_rule == "top_k"]
for _, r in e3.iterrows():
    lvl = int(round(100 * r.level))
    add(f"E3.{DS[r.dataset]}.{SHORT[r.method]}.{r.perturbation}{lvl}", "E3", r.dataset, r.method,
        f"{r.perturbation} edges {lvl}%, 50% labels" + (" (PPI: identical to node2vec_p1_q1, computed once)"
                                                         if r.dataset == "ppi" and r.method == "node2vec_p1_q1" else ""),
        "macro_f1", r.macro_f1_mean, r.macro_f1_std, r.macro_f1_n, raw="results/raw/robustness.csv",
        agg="results/aggregated/robustness_summary.csv", figure="fig:robustness", section="IV-C",
        status="SENSITIVITY")
for (d, m), g in e3.groupby(["dataset", "method"]):
    clean = g[(g.perturbation == "missing") & (g.level == 0)].macro_f1_mean.item()
    for kind_ in ["missing", "noisy"]:
        v = g[(g.perturbation == kind_) & (g.level == 0.5)].macro_f1_mean.item()
        add(f"E3.{DS[d]}.{SHORT[m]}.{kind_}50.rel", "E3", d, m, f"{kind_} 50% vs clean", "relative change (%)",
            100 * (v - clean) / clean, raw="results/raw/robustness.csv",
            agg="results/aggregated/robustness_summary.csv", figure="fig:robustness", section="IV-C",
            status="EXPLORATORY", kind="pct")
rt = pd.read_csv(STATS / "robustness_paired_tests.csv")
add("E3.tests.n", "E3", "both", "", "paired comparisons in robustness_paired_tests.csv", "count", len(rt),
    stats="results/statistics/robustness_paired_tests.csv", section="IV-C", status="EXPLORATORY", kind="int")
add("E3.tests.holm05", "E3", "both", "", "Holm-adjusted p < 0.05 within the file", "count",
    int((rt.t_p_holm < 0.05).sum()), stats="results/statistics/robustness_paired_tests.csv", section="IV-C",
    status="EXPLORATORY", kind="int")

# ---------------------------------------------------------------- E4 link prediction
e4 = pd.read_csv(AGG / "link_prediction_final_summary.csv")
e4["operator"] = e4.operator.fillna("n/a")  # heuristics have no operator
OPS = ["average", "hadamard", "weighted_l1", "weighted_l2"]
OPS_S = {"average": "avg", "hadamard": "had", "weighted_l1": "wl1", "weighted_l2": "wl2", "n/a": "score"}
for _, r in e4.iterrows():
    add(f"E4.{DS[r.dataset]}.{r.protocol}.{SHORT[r.method]}.{OPS_S[r.operator]}", "E4", r.dataset, r.method,
        f"{r.protocol} protocol, operator {r.operator}", "roc_auc", r.roc_auc_mean, r.roc_auc_std, r.roc_auc_n,
        raw="results/raw/link_prediction_final.csv", agg="results/aggregated/link_prediction_final_summary.csv",
        table="tab:linkpred" if r.protocol == "standard" else "", section="IV-D",
        status="PRIMARY" if r.protocol == "standard" else "SENSITIVITY")
emb = e4[e4.operator != "n/a"].pivot_table(index=["dataset", "method", "operator"], columns="protocol",
                                            values="roc_auc_mean")
for d in DS:
    x = emb.loc[d]
    diff = (x.strict - x.standard)
    add(f"E4.{DS[d]}.strict_minus_standard.maxabs", "E4", d, "embedding methods", "max |strict - standard| over "
        "method x operator", "roc_auc", diff.abs().max(), agg="results/aggregated/link_prediction_final_summary.csv",
        section="IV-D", status="SENSITIVITY")
    for proto in ["standard", "strict"]:
        s = e4[(e4.dataset == d) & (e4.protocol == proto)].sort_values("roc_auc_mean", ascending=False).iloc[0]
        add(f"E4.{DS[d]}.{proto}.best", "E4", d, s.method, f"{proto}: highest mean AUC over all methods/operators",
            "roc_auc", s.roc_auc_mean, agg="results/aggregated/link_prediction_final_summary.csv", section="IV-D",
            status="PRIMARY" if proto == "standard" else "SENSITIVITY")
        rows[-1]["best_method"] = s.method
add("E4.standard.maxsd", "E4", "both", "all", "largest seed SD over all standard-protocol cells", "roc_auc",
    e4[e4.protocol == "standard"].roc_auc_std.max(), agg="results/aggregated/link_prediction_final_summary.csv",
    table="tab:linkpred", section="IV-D", status="PRIMARY")
raw4 = pd.read_csv(RAWD / "link_prediction_final.csv")
t4 = raw4[(raw4.method == "node2vec_selected") & (raw4.stage == "test") & (raw4.operator == "hadamard")
          & (raw4.protocol == "standard")]
for d in DS:
    add(f"E4.{DS[d]}.sel.distinct", "E4", d, "node2vec_selected", "standard protocol, validation-edge (Hadamard) selection",
        "distinct (p,q) over 10 seeds", t4[t4.dataset == d][["p", "q"]].drop_duplicates().shape[0],
        raw="results/raw/link_prediction_final.csv", section="IV-D", status="PRIMARY", kind="int")

# E4 post-hoc correction (M1, protocol section 15): corrected vs superseded node2vec_selected
cc = pd.read_csv(AGG / "link_prediction_correction_comparison.csv")
cs = pd.read_csv(AGG / "link_prediction_correction_summary.csv")
ct = pd.read_csv(AGG / "link_prediction_original_contamination.csv")
CC = dict(agg="results/aggregated/link_prediction_correction_comparison.csv", section="IV-D", status="CORRECTION")
for d in DS:
    for proto in ["standard", "strict"]:
        x = cc[(cc.dataset == d) & (cc.protocol == proto) & (cc.operator == "hadamard")]
        add(f"E4.corr.{DS[d]}.{proto}.changed", "E4", d, "node2vec_selected", f"{proto}: seeds whose selected (p,q) "
            "changed after the correction", "count", int(x.selection_changed.sum()), n=len(x), kind="int", **CC)
        y = cs[(cs.dataset == d) & (cs.protocol == proto)]
        add(f"E4.corr.{DS[d]}.{proto}.maxabs", "E4", d, "node2vec_selected", f"{proto}: max |corrected - original| "
            "mean test AUC over the 4 operators", "roc_auc", y.mean_change.abs().max(), kind="f4",
            **dict(CC, agg="results/aggregated/link_prediction_correction_summary.csv"))
        for _, r in y.iterrows():
            add(f"E4.corr.{DS[d]}.{proto}.{OPS_S[r.operator]}.old", "E4", d, "node2vec_selected",
                f"{proto}, {r.operator}: ORIGINAL (superseded) mean test AUC", "roc_auc", r.old_mean_roc_auc,
                r.old_sd_roc_auc, r.seeds, raw="results/ORIGINAL_BUG_AFFECTED_E4/raw/link_prediction_main.csv",
                kind="f4", **dict(CC, agg="results/aggregated/link_prediction_correction_summary.csv",
                                  status="SUPERSEDED"))
    z = ct[(ct.dataset == d) & ct.set.isin(["inner_train_neg", "inner_test_neg"])]  # strict sets partition the latter
    for name, col in [("contam_testpos", "heldout_test_positives"), ("contam_testneg", "final_test_negatives")]:
        per_seed = z.groupby("split_id")[col].sum()
        add(f"E4.corr.{DS[d]}.{name}", "E4", d, "node2vec_selected", f"original splits: {col} inside the validation "
            "negative sets, mean over seeds", "count", per_seed.mean(), n=len(per_seed), kind="f1",  # 46.5, not int-rounded
            **dict(CC, agg="results/aggregated/link_prediction_original_contamination.csv"))
    vn = z.groupby("split_id")
    add(f"E4.corr.{DS[d]}.contam_pct", "E4", d, "node2vec_selected", "original splits: % of validation negatives "
        "that were held-out test positives, mean over seeds", "percent",
        (vn.heldout_test_positives.sum() / vn["size"].sum()).mean() * 100, kind="f2",
        **dict(CC, agg="results/aggregated/link_prediction_original_contamination.csv"))

# ---------------------------------------------------------------- E5 timing
e5 = pd.read_csv(AGG / "scalability_summary.csv")
for _, r in e5.iterrows():
    single = r.runs == 1
    rid = f"E5.{r.method}.n{int(r.n) // 1000}k"
    add(rid, "E5", f"ER n={int(r.n)}", r.method, f"average degree 10; {r.label}", "embedding_seconds (median)",
        r.embedding_seconds_median, n=r.runs, raw="results/raw/scalability.csv",
        agg="results/aggregated/scalability_summary.csv", figure="fig:scalability", table="tab:timing",
        section="IV-E", status="SINGLE_RUN_ENDPOINT" if single else "PRIMARY", kind="f1")
    rows[-1].update(range_min=r.embedding_seconds_min, range_max=r.embedding_seconds_max,
                    peak_rss_gb=r.peak_rss_bytes_median / 1e9)
    add(rid + ".rss", "E5", f"ER n={int(r.n)}", r.method, r.label, "peak RSS (GB, median)",
        r.peak_rss_bytes_median / 1e9, n=r.runs, raw="results/raw/scalability.csv",
        agg="results/aggregated/scalability_summary.csv", figure="fig:scalability", section="IV-E",
        status="SINGLE_RUN_ENDPOINT" if single else "PRIMARY", kind="f2")
for m in ["node2vec", "deepwalk"]:
    t = e5[e5.method == m].set_index("n").embedding_seconds_median
    add(f"E5.{m}.growth_10k_250k", "E5", "ER", m, "median time at 250k / median time at 10k (25x nodes; repeated sizes)",
        "time ratio", t[250000] / t[10000], agg="results/aggregated/scalability_summary.csv", section="IV-E",
        status="PRIMARY", kind="f1")
e5raw = pd.read_csv(RAWD / "scalability.csv")
add("E5.valid", "E5", "", "", "valid timed runs", "count", int((e5raw.status == "valid").sum()),
    raw="results/raw/scalability.csv", section="IV-E", status="PRIMARY", kind="int")
v5 = e5raw[e5raw.status == "valid"]
add("E5.swap_start_gb", "E5", "", "", "swap in use before the first valid run", "GB", v5.swap_before_mb.iloc[0] / 1000,
    raw="results/raw/scalability.csv", section="IV-E", status="DESCRIPTIVE", kind="f2")
add("E5.swap_growth_max_mb", "E5", "", "", "max over valid runs of (max swap during run - swap before run)", "MB",
    (v5.max_swap_during_mb - v5.swap_before_mb).max(), raw="results/raw/scalability.csv", section="IV-E",
    status="DESCRIPTIVE", kind="int")
add("E5.invalid", "E5", "", "", "invalidated attempts (AC power disconnected; rerun once)", "count",
    int((e5raw.status != "valid").sum()), raw="results/raw/scalability.csv",
    agg="results/aggregated/scalability_invalid.csv", section="IV-E", status="PRIMARY", kind="int")

reg = pd.DataFrame(rows)
assert reg.result_id.is_unique, reg.result_id[reg.result_id.duplicated()].tolist()
reg.to_csv(ROOT / "results" / "RESULTS_REGISTRY.csv", index=False)
R = reg.set_index("result_id")


def v(rid, field="display"):
    return R.loc[rid, field]


def pm(rid):
    return f"{v(rid)}\\,$\\pm$\\,{v(rid, 'display_std')}"


# ---------------------------------------------------------------- numbers.tex
mac = ["% Generated by scripts/build_registry.py from results/RESULTS_REGISTRY.csv. Do not edit.",
       r"\newcommand{\R}[1]{\ifcsname r@#1\endcsname\csname r@#1\endcsname\else\errmessage{Unknown result #1}\fi}"]


def define(key, text):
    mac.append(rf"\expandafter\def\csname r@{key}\endcsname{{{text}}}")


for rid, r in R.iterrows():
    define(rid, r.display)
    if r.display_std:
        define(rid + ":sd", r.display_std)
    if pd.notna(r.get("p_value_if_applicable")):
        define(rid + ":p", fmt(r.p_value_if_applicable, "p"))
        define(rid + ":padj", fmt(r.adjusted_p_value_if_applicable, "p"))
        define(rid + ":dz", fmt(r.effect_size_if_applicable, "f2"))
        define(rid + ":lo", fmt(r.ci_low, "f4"))
        define(rid + ":hi", fmt(r.ci_high, "f4"))
        define(rid + ":wp", fmt(r.wilcoxon_p, "p"))
        define(rid + ":pos", fmt(r.n_positive, "int"))
    if pd.notna(r.get("range_min")):
        define(rid + ":min", fmt(r.range_min, "f1"))
        define(rid + ":max", fmt(r.range_max, "f1"))
    if pd.notna(r.get("fraction_pct")):
        define(rid + ":frac", fmt(r.fraction_pct, "int"))
        define(rid + ":seed", fmt(r.seed, "int"))
        define(rid + ":epochs", fmt(r.epochs, "int"))
    if isinstance(r.get("best_method"), str):
        define(rid + ":method", LABEL[r.best_method])
(TAB / "numbers.tex").write_text("\n".join(mac) + "\n")

HDR = "% Generated by scripts/build_registry.py from results/RESULTS_REGISTRY.csv. Do not edit.\n"


def write(name, lines):
    (TAB / name).write_text(HDR + "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: main classification at 50%
L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{BlogCatalog} & \multicolumn{2}{c}{PPI} \\",
     r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
     r"Method & ID & Macro-F1 & Micro-F1 & Macro-F1 & Micro-F1 \\", r"\midrule",
     r"\multicolumn{6}{@{}l}{\emph{Primary methods}} \\"]
IDS = {"deepwalk": "M1", "node2vec_p1_q1": "M2", "node2vec_selected": "M3", "line": "M4", "spectral": "M5",
       "gcn_identity": "M6$^\\ast$", "line_original": "S7", "spectral_unnormalized": "S1", "gcn_degree": "S2$^\\ast$"}
for m in PRIMARY + ["--", "line_original", "spectral_unnormalized", "gcn_degree"]:
    if m == "--":
        L += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Sensitivity arms (reported separately)}} \\"]
        continue
    s = SHORT[m]
    L.append(f"{LABEL[m]} & {IDS[m]} & {pm(f'E1.bc.{s}.macro.f50')} & {pm(f'E1.bc.{s}.micro.f50')} & "
             f"{pm(f'E1.ppi.{s}.macro.f50')} & {pm(f'E1.ppi.{s}.micro.f50')} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_classification.tex", L)

# ---------------------------------------------------------------- Table: original [4] vs ours
L = [r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{BlogCatalog} & \multicolumn{3}{c}{PPI} \\",
     r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
     r"Row in \cite{grover2016node2vec} & Our arm & \cite{grover2016node2vec} & Ours & \cite{grover2016node2vec} & Ours & Ours (S3) \\",
     r"\midrule"]  # cite key, not a literal number: the paper's bibliography numbers [4] differently
for o, m, note in [("deepwalk", "node2vec_p1_q1", "a"), ("node2vec", "node2vec_selected", "a"),
                   ("line", "line_original", "b"), ("spectral", "spectral_unnormalized", "c")]:
    s = SHORT[m]
    name = {"deepwalk": "DeepWalk", "node2vec": "node2vec", "line": "LINE", "spectral": "Spectral"}[o]
    L.append(f"{name} & {LABEL[m]}$^{note}$ & {v(f'REF4.bc.{o}')} & {pm(f'E1.bc.{s}.macro.f50')} & "
             f"{v(f'REF4.ppi.{o}')} & {pm(f'E1.ppi.{s}.macro.f50')} & {pm(f'E1.ppi.{s}.macro.f50.all')} \\\\")
L += [r"\midrule",
      f"node2vec gain (\\%) & M3 vs M2 & {v('REF4.bc.gain')} & {v('E1.bc.gain_tuned_vs_n2v11.f50')} & "
      f"{v('REF4.ppi.gain')} & {v('E1.ppi.gain_tuned_vs_n2v11.f50')} & -- \\\\",
      r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Not like-for-like with \cite{grover2016node2vec} (shown for context only)}} \\"]
for m in ["deepwalk", "line", "spectral"]:
    s = SHORT[m]
    L.append(f"-- & {LABEL[m]} & -- & {pm(f'E1.bc.{s}.macro.f50')} & -- & {pm(f'E1.ppi.{s}.macro.f50')} & "
             f"{pm(f'E1.ppi.{s}.macro.f50.all')} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_original.tex", L.copy())

# ---------------------------------------------------------------- Table: confirmatory family
L = [r"\begin{tabular}{@{}llrcrrrrc@{}}", r"\toprule",
     r"Dataset & Comparison & $\bar\Delta$ & 95\% CI & $d_z$ & $p$ & $p_{\mathrm{Holm}}$ & $p_{\mathrm{W}}$ & $n_{+}$ \\",
     r"\midrule"]
for d in ["bc", "ppi"]:
    for b, bl in [("deepwalk", "DeepWalk"), ("n2v11", "node2vec ($p{=}q{=}1$)")]:
        k = f"C.{d}.{b}"
        L.append(f"{DSN['blogcatalog' if d == 'bc' else 'ppi']} & tuned $-$ {bl} & {v(k)} & "
                 f"[{fmt(R.loc[k, 'ci_low'], 'f4')}, {fmt(R.loc[k, 'ci_high'], 'f4')}] & "
                 f"{fmt(R.loc[k, 'effect_size_if_applicable'], 'f2')} & {fmt(R.loc[k, 'p_value_if_applicable'], 'p')} & "
                 f"{fmt(R.loc[k, 'adjusted_p_value_if_applicable'], 'p')} & {fmt(R.loc[k, 'wilcoxon_p'], 'p')} & "
                 f"{fmt(R.loc[k, 'n_positive'], 'int')}/10 \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_confirmatory.tex", L)

# ---------------------------------------------------------------- Table: link prediction (standard protocol)
L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
     r" & \multicolumn{4}{c}{BlogCatalog} & \multicolumn{4}{c}{PPI} \\",
     r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
     r"Method & Avg. & Had. & W-L1 & W-L2 & Avg. & Had. & W-L1 & W-L2 \\", r"\midrule",
     r"\multicolumn{9}{@{}l}{\emph{Heuristics (score on the residual graph; no operator)}} \\"]
for m in ["common_neighbors", "jaccard", "adamic_adar", "preferential_attachment"]:
    s = SHORT[m]
    L.append(f"{LABEL[m]} & \\multicolumn{{4}}{{c}}{{{v(f'E4.bc.standard.{s}.score')}}} & "
             f"\\multicolumn{{4}}{{c}}{{{v(f'E4.ppi.standard.{s}.score')}}} \\\\")
L += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Embeddings + logistic regression on edge features}} \\"]
for m in ["deepwalk", "node2vec_p1_q1", "node2vec_selected", "line", "spectral"]:
    s = SHORT[m]
    cells = []
    for d in ["bc", "ppi"]:
        vals = {o: R.loc[f"E4.{d}.standard.{s}.{OPS_S[o]}", "mean"] for o in OPS}
        best = max(vals, key=vals.get)
        cells += [f"\\textbf{{{v(f'E4.{d}.standard.{s}.{OPS_S[o]}')}}}" if o == best
                  else v(f"E4.{d}.standard.{s}.{OPS_S[o]}") for o in OPS]
    L.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_linkpred.tex", L)

# ---------------------------------------------------------------- Table: timing
L = [r"\begin{tabular}{@{}rrll@{}}", r"\toprule",
     r"$|V|$ & $|E|$ & node2vec (s) & DeepWalk (s) \\", r"\midrule"]
for n in sorted(e5.n.unique()):
    k = int(n) // 1000
    cells = []
    for m in ["node2vec", "deepwalk"]:
        rid = f"E5.{m}.n{k}k"
        cells.append(f"{v(rid)}$^\\dagger$" if R.loc[rid, "n"] == 1 else
                     f"{v(rid)} [{fmt(R.loc[rid, 'range_min'], 'f1')}, {fmt(R.loc[rid, 'range_max'], 'f1')}]")
    L.append(f"{fmt(n, 'int')} & {fmt(e5[e5.n == n].edges.iloc[0], 'int')} & {cells[0]} & {cells[1]} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_timing.tex", L)

print(f"{len(reg)} registry rows -> results/RESULTS_REGISTRY.csv;", reg.status.value_counts().to_dict())
