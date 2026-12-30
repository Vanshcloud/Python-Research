"""LINE (Tang et al., WWW 2015): a single-threaded numba port of the reference C implementation's update.

Per sample: draw a directed edge (u, v) uniformly (unweighted graph; every undirected edge counts in
both directions), then K negatives from P_n(x) ∝ out-degree(x)^0.75. With rho the learning rate
(linearly decayed from rho0 to rho0 * 1e-4) and sigma the logistic function clipped at |x| = 6:
    g = (label - sigma(e_u . c_t)) * rho;  err += g c_t;  c_t += g e_u;   finally  e_u += err
First order uses c = e (vertex vectors on both sides); second order uses separate context vectors.
Each order's d/2-dimensional embedding is L2-normalised per node, then the two are concatenated.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _sigmoid(x):
    if x > 6.0:
        return 1.0
    if x < -6.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True)
def _negative(cdf):
    return np.searchsorted(cdf, np.random.random() * cdf[-1], side="right")


@njit(cache=True)
def sample_negatives(cdf, n, seed):
    np.random.seed(seed)
    out = np.empty(n, np.int64)
    for i in range(n):
        out[i] = _negative(cdf)
    return out


@njit(cache=True)
def _train(src, dst, cdf, emb, ctx, total, negative, rho0, seed):
    np.random.seed(seed)
    dim = emb.shape[1]
    m = src.shape[0]
    err = np.empty(dim, np.float32)
    for it in range(total):
        rho = rho0 * (1.0 - it / total)
        if rho < rho0 * 1e-4:
            rho = rho0 * 1e-4
        e = np.random.randint(m)
        u = src[e]
        err[:] = 0.0
        for k in range(negative + 1):
            if k == 0:
                t, label = dst[e], 1.0
            else:
                t, label = _negative(cdf), 0.0
            x = 0.0
            for c in range(dim):
                x += emb[u, c] * ctx[t, c]
            g = (label - _sigmoid(x)) * rho
            for c in range(dim):
                err[c] += g * ctx[t, c]
            for c in range(dim):
                ctx[t, c] += g * emb[u, c]
        for c in range(dim):
            emb[u, c] += err[c]


def _directed_edges(adj):
    coo = adj.tocoo()
    return coo.row.astype(np.int64), coo.col.astype(np.int64)


def train_order(adj, dim, order, samples, negative, rho0, seed):
    src, dst = _directed_edges(adj)
    n = adj.shape[0]
    cdf = np.cumsum(np.diff(adj.indptr).astype(np.float64) ** 0.75)
    rng = np.random.default_rng([seed, order])
    emb = ((rng.random((n, dim)) - 0.5) / dim).astype(np.float32)  # reference initialisation
    ctx = emb if order == 1 else np.zeros((n, dim), np.float32)
    _train(src, dst, cdf, emb, ctx, int(samples), int(negative), float(rho0), int(seed) * 2 + order)
    return emb


def _l2_rows(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def embed(adj, cfg, seed):
    half = cfg["dim"] // 2
    norm = _l2_rows if cfg.get("normalize", True) else (lambda x: x)  # False: diagnostic only
    parts = [norm(train_order(adj, half, order, cfg["samples_per_order"], cfg["negative"], cfg["rho0"], seed))
             for order in (1, 2)]
    emb = np.hstack(parts)
    emb[np.diff(adj.indptr) == 0] = 0.0  # never sampled; keep untrained vectors out of any evaluation
    return emb
