import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from repro.baselines import gcn, heuristics
from repro.data import splits
from repro.embeddings import line, spectral
from repro.evaluation import link_prediction as lp
from repro.evaluation.classification import evaluate as lr_evaluate
from repro.utils.config import CONFIGS, load_yaml, method_config


def _within_minus_across(emb):
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    s = e @ e.T
    same = np.equal.outer(np.arange(16) < 8, np.arange(16) < 8)
    np.fill_diagonal(same, False)
    return s[same].mean() - s[~np.equal.outer(np.arange(16) < 8, np.arange(16) < 8)].mean()


def test_line_negative_distribution():
    deg = np.array([1, 4, 9, 16], float)
    draws = line.sample_negatives(np.cumsum(deg ** 0.75), 200_000, 0)
    assert np.allclose(np.bincount(draws, minlength=4) / 2e5, deg ** 0.75 / (deg ** 0.75).sum(), atol=0.005)


@pytest.mark.parametrize("order", [1, 2])
def test_line_positive_update_increases_edge_probability(order):
    src, dst = np.array([0]), np.array([1])
    rng = np.random.default_rng(0)
    emb = ((rng.random((2, 8)) - 0.5) / 8).astype(np.float32)
    ctx = emb if order == 1 else ((rng.random((2, 8)) - 0.5) / 8).astype(np.float32)
    before = float(emb[0] @ ctx[1])
    line._train(src, dst, np.array([1.0, 2.0]), emb, ctx, 1, 0, 0.5, 0)
    assert float(emb[0] @ ctx[1]) > before


@pytest.mark.parametrize("order", [1, 2])
def test_line_separates_two_cliques(two_cliques, order):
    emb = line.train_order(two_cliques, 8, order, 200_000, 5, 0.025, 0)
    assert _within_minus_across(emb) > 0.3


def test_spectral_matches_dense_eigendecomposition(two_cliques):
    cfg = {"dim": 3, "row_normalize": False, "eigsh_v0_seed": 0}
    emb = spectral.embed(two_cliques, cfg)
    a = two_cliques.toarray().astype(float)
    d = np.diag(a.sum(1) ** -0.5)
    vals, vecs = np.linalg.eigh(d @ a @ d)
    ref = vecs[:, ::-1][:, :3]
    assert np.allclose(np.abs(np.sum(emb * ref, axis=0)), 1, atol=1e-4)  # same eigenvectors up to sign
    second = emb[:, 1]
    assert (np.sign(second[:8]) == np.sign(second[0])).all() and (np.sign(second[8:]) == -np.sign(second[0])).all()


def test_gcn_matches_pyg_gcnconv(random_graph):
    from torch_geometric.nn import GCNConv
    adj, _ = random_graph
    x = gcn.degree_bin_features(adj)
    model = gcn.GCN(adj.shape[0], x.shape[1], 16, 5, 0.0).eval()
    conv1, conv2 = GCNConv(x.shape[1], 16), GCNConv(16, 5)
    with torch.no_grad():
        conv1.lin.weight.copy_(model.w1.T)
        conv2.lin.weight.copy_(model.w2.T)
        conv1.bias.copy_(model.b1)
        conv2.bias.copy_(model.b2)
    coo = adj.tocoo()
    ei = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    ref = conv2(torch.relu(conv1(x, ei)), ei)
    ours = model(gcn.normalized_adjacency(adj), x)
    assert torch.allclose(ours, ref, atol=1e-5)
    ident = gcn.GCN(adj.shape[0], None, 16, 5, 0.0).eval()  # identity features: Â I W1 == Â W1
    a_hat = gcn.normalized_adjacency(adj)
    assert torch.allclose(ident(a_hat, None), a_hat @ (torch.relu(a_hat @ torch.eye(adj.shape[0]) @ ident.w1 + ident.b1) @ ident.w2) + ident.b2, atol=1e-5)


def test_symmetric_spmm_gradient_matches_dense(random_graph):
    adj, _ = random_graph
    a_hat = gcn.normalized_adjacency(adj)
    x = torch.randn(300, 4, dtype=torch.float32, requires_grad=True)
    gcn.propagate(a_hat, x).pow(2).sum().backward()
    g1 = x.grad.clone()
    x.grad = None
    (a_hat.to_dense() @ x).pow(2).sum().backward()
    assert torch.allclose(g1, x.grad, atol=1e-5)


def _toy_task(random_graph):
    adj, rng = random_graph
    y = np.zeros((300, 4), np.int8)
    y[np.arange(300), rng.integers(0, 4, 300)] = 1
    s = splits.classification_split(y, np.arange(300), 0.5, 0.25, seed=0)
    return adj, sp.csr_matrix(y), s


def test_model_selection_never_sees_test_labels(random_graph):
    adj, lab, s = _toy_task(random_graph)
    cls = load_yaml(CONFIGS / "classification.yaml")
    shuffled = lab.toarray().copy()
    shuffled[s["test"]] = np.random.default_rng(1).permutation(shuffled[s["test"]])
    cfg = dict(method_config({"id": "g", "base": "gcn"}), max_epochs=15, min_epochs=5, patience=3)
    a, b = gcn.evaluate(adj, lab, s, cfg, cls, 0)[0], gcn.evaluate(adj, sp.csr_matrix(shuffled), s, cfg, cls, 0)[0]
    assert (a["val_macro_f1"], a["selected_hidden"], a["selected_weight_decay"], a["selected_epochs"]) == \
           (b["val_macro_f1"], b["selected_hidden"], b["selected_weight_decay"], b["selected_epochs"])
    emb = np.random.default_rng(2).normal(size=(300, 8)).astype(np.float32)
    assert lr_evaluate(emb, lab, s, cls)[0]["val_macro_f1"] == lr_evaluate(emb, sp.csr_matrix(shuffled), s, cls)[0]["val_macro_f1"]


def test_gcn_is_deterministic(random_graph):
    adj, lab, s = _toy_task(random_graph)
    cls = load_yaml(CONFIGS / "classification.yaml")
    cfg = dict(method_config({"id": "g", "base": "gcn", "overrides": {"features": "degree_bins"}}), max_epochs=10, min_epochs=5)
    assert gcn.evaluate(adj, lab, s, cfg, cls, 0) == gcn.evaluate(adj, lab, s, cfg, cls, 0)


def test_heuristics_match_networkx(random_graph):
    adj, rng = random_graph
    G = nx.from_scipy_sparse_array(adj)
    pairs = rng.integers(0, 300, (200, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    ours = heuristics.scores(adj, pairs)
    cn = [len(list(nx.common_neighbors(G, u, v))) for u, v in pairs]
    jc = [s for _, _, s in nx.jaccard_coefficient(G, pairs.tolist())]
    aa = [s for _, _, s in nx.adamic_adar_index(G, pairs.tolist())]
    pa = [s for _, _, s in nx.preferential_attachment(G, pairs.tolist())]
    assert np.allclose(ours, np.column_stack([cn, jc, aa, pa]))


def test_link_prediction_operators_and_auc():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(40, 4))
    a, b = emb[[1, 2]], emb[[3, 4]]
    pairs = np.array([[1, 3], [2, 4]])
    assert np.allclose(lp.edge_features(emb, pairs, "hadamard"), a * b)
    assert np.allclose(lp.edge_features(emb, pairs, "weighted_l2"), (a - b) ** 2)
    emb = np.vstack([np.ones((20, 4)), -np.ones((20, 4))])  # edges only inside each half
    pos = rng.integers(0, 20, (100, 2)) + np.array([[0, 0]] * 50 + [[20, 20]] * 50)
    neg = np.column_stack([rng.integers(0, 20, 100), rng.integers(20, 40, 100)])
    r = lp.evaluate(emb, pos, neg, pos, neg, ["hadamard"], {"C": 1.0, "penalty": "l2", "solver": "liblinear", "max_iter": 100})[0]
    assert r["roc_auc"] > 0.99
