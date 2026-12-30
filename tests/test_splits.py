import numpy as np
import pytest

from repro.data import splits


def labels(n=2000, L=20, seed=0):
    rng = np.random.default_rng(seed)
    p = np.geomspace(0.3, 0.004, L)  # frequent to rare labels (rarest ~8 nodes, like BlogCatalog)
    return (rng.random((n, L)) < p).astype(np.int8)


@pytest.mark.parametrize("f", [0.1, 0.5, 0.9])
def test_classification_split_partitions_and_is_deterministic(f):
    Y = labels()
    nodes = np.arange(1, 2000)  # node 0 "ineligible"
    s = splits.classification_split(Y, nodes, f, 0.25, seed=3)
    assert not set(s["train"]) & set(s["test"]) and set(s["train"]) | set(s["test"]) == set(nodes)
    assert set(s["inner"]) | set(s["validation"]) == set(s["train"]) and not set(s["inner"]) & set(s["validation"])
    assert 0 not in np.concatenate(list(s.values()))
    assert abs(len(s["train"]) - f * len(nodes)) <= 0.01 * len(nodes)
    s2 = splits.classification_split(Y, nodes, f, 0.25, seed=3)
    assert all(np.array_equal(s[k], s2[k]) for k in s)


def test_stratification_balances_labels_better_than_random():
    Y = labels()
    nodes = np.arange(2000)
    strat = splits.classification_split(Y, nodes, 0.5, 0.25, seed=1)["train"]
    rand = np.random.default_rng(1).permutation(2000)[:1000]
    dev = lambda tr: np.abs(Y[tr].sum(0) / Y.sum(0) - 0.5).mean()
    assert dev(strat) < dev(rand) / 3
    both = (Y[strat].sum(0) > 0) & (Y[np.setdiff1d(nodes, strat)].sum(0) > 0)
    assert both[Y.sum(0) >= 2].all()  # every label with >= 2 nodes appears on both sides


def test_link_split_has_no_leakage_and_keeps_components(random_graph):
    adj, _ = random_graph
    nodes = splits.eligible_nodes(adj)
    s = splits.link_split(adj, nodes, 0.5, seed=0)
    key = lambda e: set(map(tuple, np.sort(e, axis=1).tolist()))
    all_edges, res = key(splits._edges(adj)), key(splits._edges(s["residual_adj"]))
    tp, tn, trn = key(s["test_pos"]), key(s["test_neg"]), key(s["train_neg"])
    assert tp | res == all_edges and not tp & res and len(tp) == round(0.5 * len(all_edges))
    assert not (tn | trn) & all_edges and not tn & trn and len(tn) == len(tp) and len(trn) == len(res)
    assert splits.n_components(s["residual_adj"], nodes) == splits.n_components(adj, nodes)
    assert set(np.unique(np.vstack([s["test_neg"], s["train_neg"]]))) <= set(nodes)
    s2 = splits.link_split(adj, nodes, 0.5, seed=0)
    assert all(np.array_equal(s[k].toarray() if k == "residual_adj" else s[k],
                              s2[k].toarray() if k == "residual_adj" else s2[k]) for k in s)


def test_perturbations(random_graph):
    adj, _ = random_graph
    m = adj.nnz // 2
    miss = splits.perturb(adj, "missing", 0.3, 0)
    noisy = splits.perturb(adj, "noisy", 0.3, 0)
    assert miss.nnz // 2 == m - round(0.3 * m) and (miss.multiply(adj) != miss).nnz == 0  # subset of edges
    nodes = np.arange(adj.shape[0])
    assert splits.n_components(miss, nodes) == splits.n_components(adj, nodes)  # [4] Sec. 4.5 constraint
    assert noisy.nnz // 2 == m + round(0.3 * m) and (noisy.multiply(adj) != adj).nnz == 0  # superset of edges
    for a in (miss, noisy):
        assert (a != a.T).nnz == 0 and a.diagonal().sum() == 0
    assert splits.perturb(adj, "missing", 0.0, 0) is adj
