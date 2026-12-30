"""Column roles of raw result files, shared by aggregation, selection, statistics and sanity checks."""
CLS_KEYS = ["experiment", "dataset", "method", "group", "base", "p", "q", "dim", "features", "perturbation", "level",
            "node_set", "train_fraction", "feature_scaling", "decision_rule"]
CLS_METRICS = ["macro_f1", "micro_f1", "macro_f1_present_labels", "val_macro_f1"]
LP_KEYS = ["experiment", "dataset", "method", "base", "protocol", "operator"]
LP_METRICS = ["roc_auc", "average_precision"]


def kind(raw):
    return "link_prediction" if "operator" in raw else "classification"


def keys_metrics(raw):
    k, m = (LP_KEYS, LP_METRICS) if kind(raw) == "link_prediction" else (CLS_KEYS, CLS_METRICS)
    return [c for c in k if c in raw], [c for c in m if c in raw]


def test_rows(raw):
    return raw[raw.stage == "test"] if "stage" in raw else raw
