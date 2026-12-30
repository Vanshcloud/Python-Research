"""X1: link prediction with degree-matched negatives (arms U, T, B; see REVISION_PROTOCOL.md)."""
from common_rev import DATASETS, OUT, ROOT, heavy_slot, np, pd, run_pool, split_from_id  # noqa: I001
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from repro.baselines import heuristics
from repro.data.datasets import load
from repro.data.splits import _edges, _from_edges, eligible_nodes
from repro.embeddings.registry import embed
from repro.evaluation.link_prediction import _xy
from repro.utils.config import CONFIGS, deep_update, load_yaml, method_config

LP = load_yaml(CONFIGS / "link_prediction.yaml")
EXP = load_yaml(CONFIGS / "experiments" / "link_prediction_main.yaml")
TOL, WIDEN, TRIES = 1.1, 1.5, 200


def matched_negatives(positives, degree, nodes, forbidden, n, rng):
    """One non-edge per positive whose endpoints have (nearly) the same degrees. Adds the new keys to `forbidden`."""
    order = nodes[np.argsort(degree[nodes], kind="stable")]
    sorted_deg = degree[order]
    out, tol = np.empty_like(positives), np.empty(len(positives))
    for i in rng.permutation(len(positives)):
        du, dv = degree[positives[i, 0]], degree[positives[i, 1]]
        t, found = TOL, False
        while not found:
            lo = np.searchsorted(sorted_deg, [du / t, dv / t], "left")
            hi = np.searchsorted(sorted_deg, [du * t, dv * t], "right")
            us = order[rng.integers(lo[0], hi[0], TRIES)].tolist()
            vs = order[rng.integers(lo[1], hi[1], TRIES)].tolist()
            for u, v in zip(us, vs):
                key = u * n + v if u < v else v * n + u
                if u != v and key not in forbidden:
                    forbidden.add(key)
                    out[i], tol[i], found = (u, v), t, True
                    break
            else:
                t *= WIDEN
    return out, tol


def negatives(dataset, seed):
    """Matched test and training negatives of one split; cached so every method sees the same pairs."""
    path = ROOT / "data" / "revision" / f"x1_neg_{dataset}_s{seed}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    g, n = load(dataset), load(dataset).adj.shape[0]
    s = split_from_id(f"106b498b22f3/lp_{dataset}_s{seed}_t0.5_v0.2")
    deg = np.diff(_from_edges(s["train_pos"], n).indptr)
    e = _edges(g.adj)
    forbidden = set((e[:, 0] * n + e[:, 1]).tolist())
    rng = np.random.default_rng([seed, 20261230])
    test, tol_te = matched_negatives(s["test_pos"], deg, eligible_nodes(g.adj), forbidden, n, rng)
    train, tol_tr = matched_negatives(s["train_pos"], deg, eligible_nodes(g.adj), forbidden, n, rng)
    out = {"test_neg": test, "train_neg": train, "tol_test": tol_te, "tol_train": tol_tr}
    np.savez_compressed(path, **out)
    return out


def config(dataset, method, seed):
    spec = next(m for m in EXP["methods"] if m["id"] == method)
    cfg = deep_update(method_config(spec), (spec.get("dataset_overrides") or {}).get(dataset, {}))
    if method == "node2vec_selected":  # the (p, q) already selected in the published standard protocol
        r = PUB[(PUB.dataset == dataset) & (PUB.method == method) & (PUB.seed == seed)].iloc[0]
        cfg = deep_update(cfg, {"walk": {"p": float(r.p), "q": float(r.q)}})
    return cfg


PUB = pd.read_csv(ROOT / "results" / "raw" / "link_prediction_final.csv", keep_default_na=False,
                  na_values=[""]).query("protocol == 'standard' and stage == 'test'")


def job(a):
    dataset, seed, method = a
    g = load(dataset)
    s, m = split_from_id(f"106b498b22f3/lp_{dataset}_s{seed}_t0.5_v0.2"), negatives(dataset, seed)
    residual = _from_edges(s["train_pos"], g.adj.shape[0])
    base, rows = {"dataset": dataset, "seed": seed}, []
    if method == "heuristics":
        for arm, neg in (("U", s["test_neg"]), ("T", m["test_neg"])):
            sc = heuristics.scores(residual, np.vstack([s["test_pos"], neg]))
            y = np.r_[np.ones(len(s["test_pos"])), np.zeros(len(neg))]
            rows += [{**base, "method": h, "operator": "n/a", "arm": arm, "roc_auc": roc_auc_score(y, sc[:, i])}
                     for i, h in enumerate(heuristics.NAMES)]
        return rows
    cfg = config(dataset, method, seed)
    emb, _ = embed(residual, cfg, seed)
    pq = {k: (cfg.get("walk") or {}).get(k) for k in "pq"}
    c = {k: LP["classifier"][k] for k in ("C", "penalty", "solver", "max_iter")}
    for op in LP["operators"]:
        # one feature matrix in memory at a time: eight workers holding four each exhausted 16 GB
        for train_neg, arms in ((s["train_neg"], {"U": s["test_neg"], "T": m["test_neg"]}), (m["train_neg"], {"B": m["test_neg"]})):
            with heavy_slot():
                clf = LogisticRegression(**c).fit(*_xy(emb, s["train_pos"], train_neg, op))
                for arm, test_neg in arms.items():
                    x, y = _xy(emb, s["test_pos"], test_neg, op)
                    rows.append({**base, **pq, "method": method, "operator": op, "arm": arm,
                                 "roc_auc": roc_auc_score(y, clf.decision_function(x))})
                    del x, y
    return rows


def check_negatives(a):
    """Leakage and match-quality checks on the cached pairs."""
    dataset, seed = a
    g, m = load(dataset), negatives(dataset, seed)
    n = g.adj.shape[0]
    s = split_from_id(f"106b498b22f3/lp_{dataset}_s{seed}_t0.5_v0.2")
    key = lambda p: (np.minimum(p[:, 0], p[:, 1]) * n + np.maximum(p[:, 0], p[:, 1]))  # noqa: E731
    edges, te, tr = key(_edges(g.adj)), key(m["test_neg"]), key(m["train_neg"])
    assert not np.isin(te, edges).any() and not np.isin(tr, edges).any(), "negative is an edge"
    assert len(np.unique(np.r_[te, tr])) == len(te) + len(tr), "duplicate or overlapping negatives"
    assert (m["test_neg"][:, 0] != m["test_neg"][:, 1]).all() and len(te) == len(s["test_pos"]) and len(tr) == len(s["train_pos"])
    deg = np.diff(_from_edges(s["train_pos"], n).indptr)
    dp, dn, du = (deg[s["test_pos"]], deg[m["test_neg"]], deg[s["test_neg"]])
    lr = np.abs(np.log(dn / dp))
    return [{"dataset": dataset, "seed": seed, "n_test": len(te), "n_train": len(tr),
             "test_within_tol": float((m["tol_test"] == TOL).mean()), "train_within_tol": float((m["tol_train"] == TOL).mean()),
             "max_tol_test": m["tol_test"].max(), "max_tol_train": m["tol_train"].max(),
             "median_degree_ratio_error": float(np.exp(np.median(lr)) - 1),
             "mean_degree_pos": dp.mean(), "mean_degree_matched": dn.mean(), "mean_degree_uniform": du.mean(),
             "median_degree_pos": np.median(dp), "median_degree_matched": np.median(dn), "median_degree_uniform": np.median(du)}]


if __name__ == "__main__":
    pairs = [(d, s) for d in DATASETS for s in range(10)]
    q = run_pool("x1_match_quality", check_negatives, pairs)
    print(q.groupby("dataset").mean(numeric_only=True).T.to_string())
    methods = ["line", "deepwalk", "node2vec_p1_q1", "node2vec_selected", "spectral", "heuristics"]
    df = run_pool("x1", job, [(d, s, m) for d in DATASETS for m in methods for s in range(10)])
    pub = PUB.assign(operator=PUB.operator.fillna("n/a"))[["dataset", "seed", "method", "operator", "roc_auc"]]
    chk = df[df.arm == "U"].merge(pub, on=["dataset", "seed", "method", "operator"], suffixes=("", "_published"))
    d = (chk.roc_auc - chk.roc_auc_published).abs()
    print(f"arm U vs published: {len(chk)} values of {len(pub)}, max |difference| = {d.max():.3g}")
    df.groupby(["dataset", "method", "operator", "arm"]).roc_auc.agg(["mean", "std", "count"]).reset_index().to_csv(
        OUT / "x1_summary.csv", index=False)
