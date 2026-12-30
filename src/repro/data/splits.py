"""Node splits (multi-label iterative stratification), link-prediction edge splits, and graph perturbations.
All functions are deterministic given their seed; experiment runners compute splits once and share them."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree


def eligible_nodes(adj):
    """Nodes that can receive a walk-based embedding: degree >= 1."""
    return np.flatnonzero(np.diff(adj.indptr) > 0)


def _argmax_random(values, rng):
    cand = np.flatnonzero(values == values.max())
    return cand[0] if len(cand) == 1 else rng.choice(cand)


def iterative_stratification(Y, fractions, rng):
    """Sechidis, Tsoumakas & Vlahavas (2011). Returns the subset index (0..k-1) of every row of Y.
    Labels are processed rarest first; each example goes to the subset that most needs its label."""
    Y = np.asarray(Y, bool)
    n, L = Y.shape
    r = np.asarray(fractions, float)
    need_total = r * n
    need_label = np.outer(Y.sum(0), r)
    fold = np.full(n, -1)
    remaining = Y.copy()
    counts = remaining.sum(0)
    while counts.any():
        active = np.flatnonzero(counts > 0)
        rarest = active[counts[active] == counts[active].min()]
        l = rarest[0] if len(rarest) == 1 else rng.choice(rarest)
        for e in rng.permutation(np.flatnonzero(remaining[:, l])):
            cand = np.flatnonzero(need_label[l] == need_label[l].max())
            if len(cand) > 1:
                cand = cand[need_total[cand] == need_total[cand].max()]
            j = cand[0] if len(cand) == 1 else rng.choice(cand)
            labs = np.flatnonzero(Y[e])
            fold[e] = j
            need_label[labs, j] -= 1
            need_total[j] -= 1
            remaining[e, labs] = False
            counts[labs] -= 1
    for e in rng.permutation(np.flatnonzero(fold < 0)):  # unlabeled rows
        j = _argmax_random(need_total, rng)
        fold[e] = j
        need_total[j] -= 1
    return fold


def classification_split(Y, nodes, train_fraction, validation_fraction, seed):
    """Stratified train/test over `nodes`, then a stratified train -> (inner, validation) split."""
    rng = np.random.default_rng([seed, round(train_fraction * 1000)])
    fold = iterative_stratification(Y[nodes], [train_fraction, 1 - train_fraction], rng)
    train, test = nodes[fold == 0], nodes[fold == 1]
    inner_fold = iterative_stratification(Y[train], [1 - validation_fraction, validation_fraction], rng)
    return {"train": train, "test": test, "inner": train[inner_fold == 0], "validation": train[inner_fold == 1]}


def _edges(adj):
    u, v = sp.triu(adj, k=1).nonzero()
    return np.column_stack([u, v]).astype(np.int64)


def _from_edges(edges, n):
    a = sp.coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.int8).tocsr()
    a.sort_indices()
    return a


def _sample_non_edges(adj, nodes, k, rng, exclude=frozenset()):
    """k distinct unordered node pairs among `nodes` that are not edges of adj and not in `exclude`."""
    n = adj.shape[0]
    key = lambda u, v: np.minimum(u, v) * n + np.maximum(u, v)
    existing = set(key(*_edges(adj).T).tolist()) | set(exclude)
    out = set()
    while len(out) < k:
        u, v = rng.choice(nodes, size=(2, 2 * (k - len(out)) + 10))
        for kk in key(u[u != v], v[u != v]).tolist():
            if kk not in existing and kk not in out:
                out.add(kk)
                if len(out) == k:
                    break
    keys = np.array(sorted(out), dtype=np.int64)
    return np.column_stack([keys // n, keys % n]), set(out)


def _removable_edges(adj, edges, rng):
    """Indices of edges outside a random spanning forest (random edge weights -> minimum spanning forest).
    Removing any subset of them leaves the number of connected components unchanged."""
    n = adj.shape[0]
    w = sp.coo_matrix((rng.random(len(edges)) + 1e-9, (edges[:, 0], edges[:, 1])), shape=(n, n))
    mst = minimum_spanning_tree(w.tocsr())
    forest = _edges(((mst + mst.T) > 0).astype(np.int8))
    fkeys = set((forest[:, 0] * n + forest[:, 1]).tolist())
    return np.array([i for i, (u, v) in enumerate(edges) if u * n + v not in fkeys], dtype=np.int64)


def link_split(adj, nodes, test_fraction, seed, neg_adj=None, exclude=frozenset()):
    """Remove round(test_fraction * |E|) edges uniformly at random among edges outside a random spanning
    forest, so every connected component of the graph stays connected in the residual graph.
    Negatives are non-edges of `neg_adj` (default `adj`) not in `exclude`: one set for the test pairs, a disjoint
    set for classifier training. An inner split of a residual graph must pass the FULL graph as `neg_adj`,
    otherwise held-out positives can be sampled as negatives."""
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    neg_adj = adj if neg_adj is None else neg_adj
    edges = _edges(adj)
    removable = _removable_edges(adj, edges, rng)
    k = round(test_fraction * len(edges))
    if k > len(removable):
        raise ValueError(f"cannot remove {k} edges while keeping components connected ({len(removable)} removable)")
    test_idx = rng.choice(removable, size=k, replace=False)
    mask = np.ones(len(edges), bool)
    mask[test_idx] = False
    residual = edges[mask]
    test_neg, used = _sample_non_edges(neg_adj, nodes, k, rng, exclude=exclude)
    train_neg, _ = _sample_non_edges(neg_adj, nodes, len(residual), rng, exclude=used | set(exclude))
    return {"residual_adj": _from_edges(residual, n), "train_pos": residual, "train_neg": train_neg,
            "test_pos": edges[test_idx], "test_neg": test_neg}


def remove_edges(adj, fraction, rng):
    """Remove round(fraction * |E|) edges uniformly at random subject to the number of connected components
    remaining fixed ([4], Sec. 4.5): only edges outside a random spanning forest are eligible for removal."""
    edges = _edges(adj)
    removable = _removable_edges(adj, edges, rng)
    k = round(fraction * len(edges))
    if k > len(removable):
        raise ValueError(f"cannot remove {k} edges while keeping components fixed ({len(removable)} removable)")
    mask = np.ones(len(edges), bool)
    mask[rng.choice(removable, size=k, replace=False)] = False
    return _from_edges(edges[mask], adj.shape[0])


def add_edges(adj, fraction, rng):
    """Add round(fraction * |E|) edges between uniformly random non-adjacent node pairs."""
    edges = _edges(adj)
    new, _ = _sample_non_edges(adj, np.arange(adj.shape[0]), round(fraction * len(edges)), rng)
    return _from_edges(np.vstack([edges, new]), adj.shape[0])


def perturb(adj, kind, fraction, seed):
    if fraction == 0:
        return adj
    rng = np.random.default_rng([seed, round(fraction * 1000), {"missing": 1, "noisy": 2}[kind]])
    return remove_edges(adj, fraction, rng) if kind == "missing" else add_edges(adj, fraction, rng)


def n_components(adj, nodes):
    return connected_components(adj[nodes][:, nodes], directed=False)[0]
