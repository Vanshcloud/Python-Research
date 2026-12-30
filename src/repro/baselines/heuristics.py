"""Neighbourhood link-prediction scores on the residual graph (sorted CSR neighbour lists)."""
import numpy as np
from numba import njit

NAMES = ["common_neighbors", "jaccard", "adamic_adar", "preferential_attachment"]


@njit(cache=True)
def _scores(indptr, indices, pairs):
    out = np.zeros((pairs.shape[0], 4))
    for i in range(pairs.shape[0]):
        u, v = pairs[i, 0], pairs[i, 1]
        a, b = indptr[u], indptr[v]
        ea, eb = indptr[u + 1], indptr[v + 1]
        cn, aa = 0, 0.0
        while a < ea and b < eb:
            if indices[a] == indices[b]:
                w = indices[a]
                cn += 1
                aa += 1.0 / np.log(indptr[w + 1] - indptr[w])
                a += 1
                b += 1
            elif indices[a] < indices[b]:
                a += 1
            else:
                b += 1
        du, dv = ea - indptr[u], eb - indptr[v]
        union = du + dv - cn
        out[i, 0] = cn
        out[i, 1] = cn / union if union > 0 else 0.0
        out[i, 2] = aa
        out[i, 3] = du * dv
    return out


def scores(adj, pairs):
    """Columns in NAMES order for each (u, v) row of pairs."""
    return _scores(adj.indptr.astype(np.int64), adj.indices.astype(np.int64), np.asarray(pairs, np.int64))
