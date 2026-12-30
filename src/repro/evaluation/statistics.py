"""Aggregation and paired comparisons over seeds.

Pairing: two methods are paired when they share dataset, evaluation context and seed; the seed fixes the split
(and perturbation), so differences are within-split. Seeds are independent replicates (different split + init).
Pre-specified analysis (EXPERIMENT_PROTOCOL_FROZEN.md, section Statistics):
  primary   : paired t-test on the per-seed differences, with the mean difference, its 95% t-interval and
              Cohen's d_z (mean difference / sd of differences);
  sensitivity: Wilcoxon signed-rank using the frozen SciPy 1.13.1 procedure: method="exact" requested for
              n <= 25, otherwise method="auto". Without zeros or tied absolute differences the small-sample
              calculation is exact; zeros make SciPy use the normal approximation (with a warning).
              For tied nonzero absolute differences, requesting "exact" is not an exact tied-sample test.
              Three confirmatory comparisons are exact; PPI tuned minus p=q=1 has two zeros and is approximate.
              Exploratory tied cases retain their frozen values. Shapiro-Wilk p on the differences is
              reported as a descriptive check.
"""
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["macro_f1", "micro_f1"]


def aggregate(raw, keys, metrics=(*METRICS, "macro_f1_present_labels")):
    g = raw.groupby(keys, dropna=False)[[m for m in metrics if m in raw]]
    out = g.agg(["mean", "std", "count"])
    out.columns = [f"{m}_{s}".replace("_count", "_n") for m, s in out.columns]
    return out.reset_index()


def paired_summary(d):
    """Effect size and tests for a vector of paired differences."""
    n = len(d)
    out = {"n": n, "mean_diff": d.mean() if n else np.nan}
    if n >= 2 and np.any(d != 0):
        sd = d.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        t = stats.ttest_1samp(d, 0.0)
        w = stats.wilcoxon(d, alternative="two-sided", method="exact" if n <= 25 else "auto")
        out.update(sd_diff=sd, ci95_low=out["mean_diff"] - half, ci95_high=out["mean_diff"] + half,
                   cohens_dz=out["mean_diff"] / sd if sd > 0 else np.nan, t_stat=t.statistic, t_p=t.pvalue,
                   wilcoxon_stat=w.statistic, wilcoxon_p=w.pvalue,
                   shapiro_p=stats.shapiro(d).pvalue if n >= 3 else np.nan, n_positive=int((d > 0).sum()))
    return out


def paired_tests(raw, a, b, keys, metric):
    """Method a vs b, paired by seed within each group of `keys`. H0: mean paired difference = 0 (two-sided)."""
    rows = []
    for key, grp in raw.groupby(keys):
        pa = grp[grp.method == a].set_index("seed")[metric]
        pb = grp[grp.method == b].set_index("seed")[metric]
        common = pa.index.intersection(pb.index)
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row.update(method_a=a, method_b=b, metric=metric,
                   **paired_summary((pa[common] - pb[common]).to_numpy(dtype=float)))
        rows.append(row)
    return pd.DataFrame(rows)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj
