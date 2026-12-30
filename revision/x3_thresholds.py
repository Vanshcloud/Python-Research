"""X3: label-count rule vs thresholds chosen on validation data (E1, 50% labels, eligible nodes)."""
from common_rev import DATASETS, OUT, ROOT, np, pd, run_pool, split_from_id  # noqa: I001
import torch
from sklearn.metrics import f1_score

from repro.baselines import gcn
from repro.data.datasets import load
from repro.embeddings.registry import embed
from repro.evaluation.classification import _fit_predict, score_predictions, top_k_predictions
from repro.utils.config import CONFIGS, deep_update, expand_methods, load_yaml, method_config

CLS = load_yaml(CONFIGS / "classification.yaml")
METHODS = ["line", "gcn_identity", "deepwalk", "node2vec_p1_q1", "node2vec_selected", "spectral"]
_c = ["dataset", "method", "seed", "decision_rule", "macro_f1", "micro_f1", "split_id", "selected_weight_decay", "selected_epochs"]
_q = "node_set == 'eligible' and train_fraction == 0.5"
PUB = pd.read_csv(ROOT / "results" / "raw" / "classification_main.csv", low_memory=False).query(_q)
SEL = pd.read_csv(ROOT / "results" / "aggregated" / "classification_main_node2vec_selected.csv").query(_q)
PUB = pd.concat([PUB[_c], SEL[_c + ["selected_p", "selected_q"]]], ignore_index=True)
SPECS = {m["id"]: m for m in expand_methods(load_yaml(CONFIGS / "experiments" / "classification_main.yaml")["methods"])}


def f1_curve(s, y, t):
    """F1 of `score >= t` for one label at every threshold in t."""
    pos, all_ = np.sort(s[y == 1]), np.sort(s)
    tp = len(pos) - np.searchsorted(pos, t, "left")
    return 2 * tp / np.maximum(len(all_) - np.searchsorted(all_, t, "left") + len(pos), 1)


def choose(s, y):
    """Global and per-label thresholds with the best validation F1 (ties: the highest threshold)."""
    t = np.unique(s)[::-1]
    glob = t[np.argmax(np.mean([f1_curve(s[:, l], y[:, l], t) for l in range(y.shape[1])], axis=0))]
    per = np.full(y.shape[1], glob)
    for l in np.flatnonzero(y.sum(0) > 0):
        tl = np.unique(s[:, l])[::-1]
        per[l] = tl[np.argmax(f1_curve(s[:, l], y[:, l], tl))]
    return glob, per


def job(a):
    dataset, seed, method = a
    g, r = load(dataset), PUB[(PUB.dataset == dataset) & (PUB.seed == seed) & (PUB.method == method)]
    r = r[r.decision_rule == "top_k"].iloc[0]
    sp_, y = split_from_id(r.split_id), g.labels.toarray()
    val, test = sp_["validation"], sp_["test"]
    if method == "gcn_identity":
        torch.set_num_threads(1)
        cfg = method_config(SPECS[method])
        a_hat, sc = gcn.normalized_adjacency(g.adj), {}
        for fit, pred in (("inner", val), ("train", test)):
            model, *_ = gcn._fit(a_hat, None, y, sp_[fit], y.shape[1], cfg["grid"]["hidden"][0], r.selected_weight_decay,
                                 cfg, seed, int(r.selected_epochs))
            model.eval()
            with torch.no_grad():
                sc[fit] = torch.sigmoid(model(a_hat, None)[pred]).numpy()
        s_val, s_test = sc["inner"], sc["train"]
    else:
        spec = SPECS["node2vec_p1_q1" if method == "node2vec_selected" else method]
        cfg = deep_update(method_config(spec), (spec.get("dataset_overrides") or {}).get(dataset, {}))
        if method == "node2vec_selected":
            cfg = deep_update(cfg, {"walk": {"p": float(r.selected_p), "q": float(r.selected_q)}})
        emb, _ = embed(g.adj, cfg, seed)
        s_val, _ = _fit_predict(emb, y, sp_["inner"], val, CLS, "none")
        s_test, _ = _fit_predict(emb, y, sp_["train"], test, CLS, "none")
    glob, per = choose(s_val, y[val])
    rules = {"label_count": top_k_predictions(s_test, y[test]), "fixed_0.5": s_test >= 0.5, "global_val": s_test >= glob,
             "per_label_val": s_test >= per}
    val_f1 = {"global_val": f1_score(y[val], s_val >= glob, average="macro", zero_division=0),
              "per_label_val": f1_score(y[val], s_val >= per, average="macro", zero_division=0)}
    return [{"dataset": dataset, "seed": seed, "method": method, "rule": k, "val_macro_f1": val_f1.get(k),
             "macro_f1": f1_score(y[test], p, average="macro", zero_division=0),
             "micro_f1": f1_score(y[test], p, average="micro", zero_division=0),
             "labels_per_node_predicted": p.sum() / len(test), "labels_per_node_true": y[test].sum() / len(test),
             "nodes_without_prediction": float((p.sum(1) == 0).mean()), "global_threshold": glob} for k, p in rules.items()]


if __name__ == "__main__":
    rng = np.random.default_rng(0)  # self-check of the vectorised threshold search against sklearn
    s, y = rng.random((60, 3)).round(2), (rng.random((60, 3)) < 0.2).astype(int)
    for l in range(3):
        for t in np.unique(s[:, l]):
            assert np.isclose(f1_curve(s[:, l], y[:, l], np.array([t]))[0], f1_score(y[:, l], s[:, l] >= t))
    df = run_pool("x3", job, [(d, sd, m) for d in DATASETS for m in METHODS for sd in range(10)])
    pub = PUB[PUB.method.isin(METHODS)].assign(rule=PUB.decision_rule.map({"top_k": "label_count", "threshold_0.5": "fixed_0.5"}))
    chk = df.merge(pub, on=["dataset", "seed", "method", "rule"], suffixes=("", "_published"))
    print(f"recomputed vs published: {len(chk)} values, max |difference| = {(chk.macro_f1 - chk.macro_f1_published).abs().max():.3g}")
    df.groupby(["dataset", "method", "rule"])[["macro_f1", "micro_f1", "val_macro_f1", "labels_per_node_predicted",
        "labels_per_node_true", "nodes_without_prediction", "global_threshold"]].agg(["mean", "std"]).to_csv(OUT / "x3_summary.csv")
    print(df.pivot_table(index=["dataset", "method"], columns="rule", values="macro_f1").round(4).to_string())
