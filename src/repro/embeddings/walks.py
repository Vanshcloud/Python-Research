"""Random-walk generators on a CSR graph with sorted neighbour lists.

node2vec: second-order walk of Grover & Leskovec (2016). After t -> v, the unnormalised
weight of moving to neighbour x of v is alpha_pq(t, x) * w_vx with
    alpha = 1/p if d(t,x) = 0,   1 if d(t,x) = 1,   1/q if d(t,x) = 2.
Graphs here are unweighted (w_vx = 1). Sampling uses exact rejection sampling: draw x
uniformly from N(v) and accept with probability alpha(t,x) / max(1/p, 1, 1/q). The accepted
x has probability proportional to alpha(t,x), i.e. exactly the node2vec distribution,
without the O(sum deg^2) memory of precomputed alias tables.

DeepWalk: first-order uniform walk, implemented as a separate function (not node2vec with p=q=1).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _is_neighbor(indptr, indices, a, b):
    lo, hi = indptr[a], indptr[a + 1]
    i = lo + np.searchsorted(indices[lo:hi], b)
    return i < hi and indices[i] == b


@njit(cache=True)
def _alpha(indptr, indices, t, x, p, q):
    if x == t:
        return 1.0 / p
    if _is_neighbor(indptr, indices, t, x):
        return 1.0
    return 1.0 / q


@njit(cache=True)
def _next_node2vec(indptr, indices, t, v, p, q, amax):
    lo, deg = indptr[v], indptr[v + 1] - indptr[v]
    while True:
        x = indices[lo + np.random.randint(deg)]
        if np.random.random() * amax < _alpha(indptr, indices, t, x, p, q):
            return x


@njit(cache=True)
def _node2vec_walks(indptr, indices, starts, walk_length, p, q, seed):
    np.random.seed(seed)
    amax = max(1.0 / p, 1.0, 1.0 / q)
    out = np.full((starts.shape[0], walk_length), -1, np.int32)
    for w in range(starts.shape[0]):
        cur = starts[w]
        out[w, 0] = cur
        deg = indptr[cur + 1] - indptr[cur]
        if deg == 0 or walk_length < 2:
            continue
        prev, cur = cur, indices[indptr[cur] + np.random.randint(deg)]  # first step: uniform
        out[w, 1] = cur
        for step in range(2, walk_length):
            nxt = _next_node2vec(indptr, indices, prev, cur, p, q, amax)
            out[w, step] = nxt
            prev, cur = cur, nxt
    return out


@njit(cache=True)
def _uniform_walks(indptr, indices, starts, walk_length, seed):
    np.random.seed(seed)
    out = np.full((starts.shape[0], walk_length), -1, np.int32)
    for w in range(starts.shape[0]):
        cur = starts[w]
        out[w, 0] = cur
        for step in range(1, walk_length):
            deg = indptr[cur + 1] - indptr[cur]
            if deg == 0:
                break
            cur = indices[indptr[cur] + np.random.randint(deg)]
            out[w, step] = cur
    return out


@njit(cache=True)
def sample_next_many(indptr, indices, t, v, p, q, n, seed):
    """Draw n successors of the step t -> v (used by tests to check the sampler empirically)."""
    np.random.seed(seed)
    amax = max(1.0 / p, 1.0, 1.0 / q)
    out = np.empty(n, np.int32)
    for i in range(n):
        out[i] = _next_node2vec(indptr, indices, t, v, p, q, amax)
    return out


def transition_probs(adj, t, v, p, q):
    """Exact node2vec transition distribution from v given previous node t (reference for tests)."""
    nbrs = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
    t_nbrs = set(adj.indices[adj.indptr[t]:adj.indptr[t + 1]])
    w = np.array([1 / p if x == t else (1.0 if x in t_nbrs else 1 / q) for x in nbrs])
    return dict(zip(nbrs.tolist(), (w / w.sum()).tolist()))


def start_nodes(n, num_walks, rng):
    """num_walks rounds, each a fresh permutation of all nodes (as in the reference implementation)."""
    return np.concatenate([rng.permutation(n) for _ in range(num_walks)]).astype(np.int32)


def generate_walks(adj, walk_cfg, seed):
    rng = np.random.default_rng(seed)
    starts = start_nodes(adj.shape[0], walk_cfg["num_walks"], rng)
    indptr, indices = adj.indptr.astype(np.int64), adj.indices.astype(np.int32)
    if walk_cfg["type"] == "node2vec":
        return _node2vec_walks(indptr, indices, starts, walk_cfg["walk_length"],
                               float(walk_cfg["p"]), float(walk_cfg["q"]), seed)
    if walk_cfg["type"] == "uniform":
        return _uniform_walks(indptr, indices, starts, walk_cfg["walk_length"], seed)
    raise ValueError(walk_cfg["type"])
