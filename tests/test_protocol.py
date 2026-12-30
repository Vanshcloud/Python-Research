"""Protocol-level safeguards: locked references use validation scores only; link-prediction splits."""
import numpy as np
import pandas as pd

from repro.data import splits
from repro.data.datasets import Graph
from repro.evaluation.locking import lock_gcn, lock_node2vec
from repro.experiments import common


def _grid_rows():
    rows = []
    for seed in range(3):
        for i, (p, q) in enumerate([(1, 1), (4, 1), (0.25, 4)]):
            rows.append({"dataset": "x", "group": "node2vec_grid", "grid_index": i, "p": p, "q": q, "seed": seed,
                         "perturbation": "none", "node_set": "eligible", "train_fraction": 0.5, "decision_rule": "top_k",
                         "feature_scaling": "none", "dim": 128, "base": "node2vec",
                         "val_macro_f1": [0.20, 0.25, 0.10][i], "macro_f1": [0.9, 0.0, 0.0][i]})
    return pd.DataFrame(rows)


def test_lock_uses_validation_not_test():
    lk = lock_node2vec(_grid_rows()).iloc[0]
    assert (lk.p, lk.q, lk.n_seeds) == (4, 1, 3)  # best validation, although (1,1) has the best test score


def test_gcn_lock_mode_and_median():
    raw = pd.DataFrame({"dataset": "x", "method": "gcn_identity", "base": "gcn", "seed": range(4),
                        "perturbation": "none", "node_set": "eligible", "train_fraction": 0.5, "decision_rule": "top_k",
                        "selected_weight_decay": [0.0, 5e-5, 0.0, 5e-5], "selected_epochs": [100, 200, 300, 500]})
    lk = lock_gcn(raw).iloc[0]
    assert lk.weight_decay == 0.0 and lk.epochs == 250  # tie -> smallest; median epochs


def test_link_prediction_splits_keep_test_edges_out_of_everything(random_graph, tmp_path, monkeypatch):
    adj, _ = random_graph
    monkeypatch.setattr(common, "SPLITS_DIR", tmp_path)
    g = Graph("toy", adj, None, {})
    s = common.link_splits(g, 0, {"test_edge_fraction": 0.5, "validation_edge_fraction": 0.2})
    key = lambda e: set(map(tuple, np.sort(e, axis=1).tolist()))
    test = key(s["test_pos"])
    residual = key(s["train_pos"])
    inner_all = key(s["inner_train_pos"]) | key(s["inner_test_pos"])
    assert inner_all == residual and not inner_all & test  # selection only ever sees residual edges
    edges = key(splits._edges(adj))
    for pre in ("", "inner_"):
        for kind in ("pos", "neg"):
            a, b = key(s[f"{pre}strict_train_{kind}"]), key(s[f"{pre}strict_test_{kind}"])
            assert not a & b and a | b == key(s[f"{pre}test_{kind}"])
    assert not (key(s["strict_train_pos"]) | key(s["strict_test_pos"])) & residual  # strict: unseen by embedding
    assert not (key(s["test_neg"]) | key(s["train_neg"])) & edges


def test_validation_negatives_are_non_edges_of_the_full_graph(random_graph, tmp_path, monkeypatch):
    """Regression (M1): inner (selection) negatives were once sampled from non-edges of the RESIDUAL graph,
    so held-out test positives could be labelled as validation negatives."""
    adj, _ = random_graph
    monkeypatch.setattr(common, "SPLITS_DIR", tmp_path)
    g = Graph("toy", adj, None, {})
    key = lambda e: set(map(tuple, np.sort(e, axis=1).tolist()))
    edges = key(splits._edges(adj))
    for seed in range(5):
        s = common.link_splits(g, seed, {"test_edge_fraction": 0.5, "validation_edge_fraction": 0.2})
        val_neg = {k: key(s[k]) for k in ("inner_train_neg", "inner_test_neg", "inner_strict_train_neg",
                                          "inner_strict_test_neg")}
        for k, v in val_neg.items():
            assert not v & edges, f"{k} contains a full-graph edge"
            assert not v & key(s["test_pos"]), f"{k} contains a held-out test positive"
            assert not v & key(s["test_neg"]), f"{k} overlaps the final test negatives"
        assert not val_neg["inner_train_neg"] & val_neg["inner_test_neg"]


def test_residual_negative_sampling_would_be_caught(random_graph):
    """The pre-fix sampler (negatives = non-edges of the residual graph) does produce test edges as negatives,
    so the check above is not vacuous on this graph."""
    adj, _ = random_graph
    key = lambda e: set(map(tuple, np.sort(e, axis=1).tolist()))
    nodes = splits.eligible_nodes(adj)
    outer = splits.link_split(adj, nodes, 0.5, 0)
    buggy = splits.link_split(outer["residual_adj"], nodes, 0.5, 1)
    assert (key(buggy["test_neg"]) | key(buggy["train_neg"])) & key(outer["test_pos"])


def test_erdos_renyi_has_requested_edges_and_degree():
    from repro.experiments.scalability import erdos_renyi
    a = erdos_renyi(2000, 10, 0)
    assert a.nnz // 2 == 10_000 and (a != a.T).nnz == 0 and a.diagonal().sum() == 0
    assert abs(a.sum(1).mean() - 10) < 1e-9


def test_identical_configurations_are_detected_as_aliases():
    from repro.experiments.classification import signature
    from repro.utils.config import deep_update, method_config
    control = method_config({"id": "node2vec_p1_q1", "base": "node2vec"})
    tuned = deep_update(method_config({"id": "node2vec_locked", "base": "node2vec"}),
                        {"walk": {"p": 1.0, "q": 1.0}, "locked_from": "e1"})
    other = deep_update(tuned, {"walk": {"p": 0.25}})
    assert signature(control) == signature(tuned) and signature(control) != signature(other)
