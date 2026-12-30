import numpy as np
import pytest
import scipy.sparse as sp

from repro.data.datasets import preprocess


def make_graph(edges, n):
    r, c = zip(*edges)
    return preprocess(sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)))[0]


@pytest.fixture
def two_cliques():
    """Two 8-cliques joined by one bridge edge (0-8)."""
    edges = [(i, j) for base in (0, 8) for i in range(base, base + 8) for j in range(i + 1, base + 8)] + [(0, 8)]
    return make_graph(edges, 16)


@pytest.fixture
def random_graph():
    rng = np.random.default_rng(0)
    a = sp.random(300, 300, density=0.03, random_state=np.random.RandomState(0), data_rvs=np.ones)
    return preprocess(a)[0], rng
