"""Spectral baseline of [4] / Tang & Liu (2011): top-d eigenvectors of the normalised adjacency
D^-1/2 A D^-1/2 (equivalently the d smallest eigenvectors of the normalised Laplacian), with the
Ng-Jordan-Weiss row normalisation. Used as node features; no clustering step is evaluated."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def embed(adj, cfg, seed=None):
    deg = np.diff(adj.indptr).astype(float)
    inv_sqrt = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)
    d = sp.diags(inv_sqrt)
    m = (d @ adj.astype(float) @ d).tocsr()
    v0 = np.random.default_rng(cfg["eigsh_v0_seed"]).random(adj.shape[0])
    # which="LA": largest of D^-1/2 A D^-1/2 = smallest of the normalised Laplacian (the smooth end).
    # which="SA" (diagnostic only): the opposite end, i.e. the "top" eigenvectors of the Laplacian itself.
    _, vecs = eigsh(m, k=cfg["dim"], which=cfg.get("which", "LA"), v0=v0)
    vecs = vecs[:, ::-1].astype(np.float32)
    if cfg["row_normalize"]:
        norm = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = np.divide(vecs, norm, out=np.zeros_like(vecs), where=norm > 0)
    vecs[deg == 0] = 0.0
    return vecs
