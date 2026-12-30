"""node2vec transition probabilities: exact reference vs. the definition, and the sampler vs. the reference."""
import numpy as np
import pytest
import scipy.sparse as sp

from repro.data.datasets import preprocess
from repro.embeddings.walks import generate_walks, sample_next_many, transition_probs

# t=0, v=1, x1=2 (neighbour of t and v), x2=3 and x3=4 (neighbours of v only), plus 3-4.
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (3, 4)]
T, V, X1, X2, X3 = 0, 1, 2, 3, 4


def graph(edges=EDGES, n=5):
    r, c = zip(*edges)
    a = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return preprocess(a)[0]


@pytest.mark.parametrize("p,q", [(1, 1), (0.25, 4), (4, 0.25), (2, 0.5)])
def test_exact_probs_match_definition(p, q):
    probs = transition_probs(graph(), T, V, p, q)
    w = {T: 1 / p, X1: 1.0, X2: 1 / q, X3: 1 / q}  # d_tx = 0, 1, 2, 2
    z = sum(w.values())
    assert probs == pytest.approx({k: x / z for k, x in w.items()})


def test_p_q_one_is_uniform():
    probs = transition_probs(graph(), T, V, 1, 1)
    assert list(probs.values()) == pytest.approx([0.25] * 4)


@pytest.mark.parametrize("p,q", [(1, 1), (0.25, 4), (4, 0.25), (0.5, 2)])
def test_sampler_matches_exact_distribution(p, q):
    a = graph()
    n = 200_000
    draws = sample_next_many(a.indptr.astype(np.int64), a.indices.astype(np.int32), T, V, float(p), float(q), n, 7)
    exact = transition_probs(a, T, V, p, q)
    for x, pr in exact.items():
        se = np.sqrt(pr * (1 - pr) / n)
        assert abs((draws == x).mean() - pr) < 5 * se, (x, (draws == x).mean(), pr)
    assert set(np.unique(draws)) <= set(exact)


@pytest.mark.parametrize("wtype", ["node2vec", "uniform"])
def test_walks_follow_edges_and_are_seeded(wtype):
    a = graph()
    cfg = {"type": wtype, "p": 0.5, "q": 2.0, "num_walks": 3, "walk_length": 12}
    w1, w2 = generate_walks(a, cfg, 3), generate_walks(a, cfg, 3)
    assert np.array_equal(w1, w2)
    assert not np.array_equal(w1, generate_walks(a, cfg, 4))
    assert w1.shape == (3 * 5, 12)
    assert sorted(np.bincount(w1[:, 0])) == [3] * 5  # every node starts num_walks walks
    dense = a.toarray()
    for row in w1:
        assert all(dense[u, v] for u, v in zip(row[:-1], row[1:]))


def test_isolated_node_walk_stops():
    a = graph([(0, 1)], n=3)
    for wtype in ("node2vec", "uniform"):
        w = generate_walks(a, {"type": wtype, "p": 1, "q": 1, "num_walks": 1, "walk_length": 5}, 0)
        assert list(w[w[:, 0] == 2][0]) == [2, -1, -1, -1, -1]
