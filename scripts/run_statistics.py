"""Paired comparisons per the pre-specified analysis in configs/statistics.yaml.
Writes <exp>_paired_tests.csv (exploratory, Holm per file on the primary test's p-values) and, for the
confirmatory experiment, <exp>_confirmatory.csv (Holm over the confirmatory family only)."""
import _env  # noqa: F401
import sys

import pandas as pd

from aggregate import load_with_selected
from repro.evaluation.schema import kind
from repro.evaluation.statistics import holm, paired_tests
from repro.utils.config import CONFIGS, ROOT, load_yaml

cls = load_yaml(CONFIGS / "classification.yaml")
st = load_yaml(CONFIGS / "statistics.yaml")
REFERENCES = ["deepwalk", "node2vec_p1_q1"]
STATS = ROOT / "results" / "statistics"


def with_holm(res):
    ok = res.t_p.notna() if "t_p" in res else pd.Series(False, index=res.index)
    if ok.any():
        res.loc[ok, "t_p_holm"] = holm(res.loc[ok, "t_p"])
    return res


for name in sys.argv[1:]:
    raw = load_with_selected(name)
    if kind(raw) == "classification":
        raw = raw[(raw.node_set == cls["primary_node_set"]) & (raw.feature_scaling.fillna("n/a").isin(["none", "n/a"]))  # pandas parses "n/a" (GCN) as NaN
                  & (raw.decision_rule == cls["primary_decision_rule"])]
        ctx, metrics = ["dataset", "perturbation", "level", "train_fraction"], ["macro_f1", "micro_f1"]
        methods = [m for m in raw.method.unique() if not (m.startswith("node2vec_p") and m != "node2vec_p1_q1")]
    else:
        raw = raw[raw.protocol == "standard"] if "protocol" in raw else raw
        ctx, metrics, methods = ["dataset", "operator"], ["roc_auc"], list(raw.method.unique())
    parts = [paired_tests(raw, a, b, ctx, m) for b in REFERENCES if b in methods
             for a in methods if a != b for m in metrics]
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["n"])
    res = with_holm(res[res.n > 0].assign(family="exploratory"))
    res.to_csv(STATS / f"{name}_paired_tests.csv", index=False)
    print(STATS / f"{name}_paired_tests.csv", f"({len(res)} exploratory comparisons)")
    c = st["confirmatory"]
    if name == c["experiment"]:
        sub = raw[(raw.train_fraction == c["context"]["train_fraction"]) & (raw.perturbation == c["context"]["perturbation"])]
        conf = pd.concat([paired_tests(sub[sub.dataset == d], a, b, ["dataset"], c["metric"])
                          for d in c["datasets"] for a, b in c["comparisons"]], ignore_index=True)
        conf = with_holm(conf.assign(family="confirmatory"))
        conf.to_csv(STATS / f"{name}_confirmatory.csv", index=False)
        print(STATS / f"{name}_confirmatory.csv", f"({len(conf)} confirmatory tests)")
