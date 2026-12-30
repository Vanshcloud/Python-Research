"""Dataset acquisition, validation, preprocessing and statistics."""
import hashlib
import urllib.request
from dataclasses import dataclass

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..utils.config import CONFIGS, ROOT, load_yaml

RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"


@dataclass
class Graph:
    name: str
    adj: sp.csr_matrix      # symmetric, binary, sorted indices, int8
    labels: sp.csr_matrix   # n x L multi-hot, int8
    meta: dict


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name):
    cfg = load_yaml(CONFIGS / "datasets.yaml")[name]
    path = RAW / cfg["file"]
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cfg["url"], path)
    digest = sha256(path)
    if digest != cfg["sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != recorded {cfg['sha256']}; refusing to use a different file")
    return path


def preprocess(adj, remove_self_loops=True):
    """Symmetrise, binarise and (optionally) drop self-loops. Returns (adj, n_self_loops_in_raw)."""
    adj = sp.csr_matrix(adj)
    adj = ((adj + adj.T) > 0).astype(np.int8)
    n_loops = int((adj.diagonal() != 0).sum())
    if remove_self_loops:
        adj.setdiag(0)
        adj.eliminate_zeros()
    adj.sort_indices()
    return sp.csr_matrix(adj), n_loops


def load(name):
    """Load the processed graph, building it from the verified raw file on first use."""
    cache = PROCESSED / f"{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        adj = sp.csr_matrix((z["adj_data"], z["adj_indices"], z["adj_indptr"]), shape=tuple(z["adj_shape"]))
        labels = sp.csr_matrix((z["lab_data"], z["lab_indices"], z["lab_indptr"]), shape=tuple(z["lab_shape"]))
        return Graph(name, adj, labels, z["meta"].item())
    path = download(name)
    prep = load_yaml(CONFIGS / "datasets.yaml")["preprocessing"]
    mat = sio.loadmat(path)
    raw_adj = sp.csr_matrix(mat["network"])
    adj, n_loops = preprocess(raw_adj, prep["remove_self_loops"])
    labels = (sp.csr_matrix(mat["group"]) > 0).astype(np.int8)
    labels.sort_indices()
    meta = {"raw_file": path.name, "raw_sha256": sha256(path), "raw_nnz": int(raw_adj.nnz),
            "raw_self_loops": n_loops, "self_loops_removed": bool(prep["remove_self_loops"])}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(cache, adj_data=adj.data, adj_indices=adj.indices, adj_indptr=adj.indptr, adj_shape=adj.shape,
             lab_data=labels.data, lab_indices=labels.indices, lab_indptr=labels.indptr, lab_shape=labels.shape,
             meta=np.array(meta, dtype=object))
    return Graph(name, sp.csr_matrix(adj), labels, meta)


def statistics(g):
    """Statistics computed from the loaded (processed) graph."""
    adj, lab = g.adj, g.labels
    n = adj.shape[0]
    deg = np.asarray(adj.sum(1)).ravel()
    per_node = np.asarray(lab.sum(1)).ravel()
    per_label = np.asarray(lab.sum(0)).ravel()
    n_cc, cc = connected_components(adj, directed=False)
    return {
        "dataset": g.name,
        "directed": False,
        "nodes": n,
        "edges": int(adj.nnz // 2),
        "raw_nonzeros_in_adjacency": g.meta["raw_nnz"],
        "raw_self_loops": g.meta["raw_self_loops"],
        "self_loops_removed": g.meta["self_loops_removed"],
        "density": adj.nnz / (n * (n - 1)),
        "mean_degree": float(deg.mean()),
        "median_degree": float(np.median(deg)),
        "max_degree": int(deg.max()),
        "isolated_nodes": int((deg == 0).sum()),
        "connected_components": int(n_cc),
        "largest_component_nodes": int(np.bincount(cc).max()),
        "labels": lab.shape[1],
        "multi_label_nodes": int((per_node > 1).sum()),
        "unlabeled_nodes": int((per_node == 0).sum()),
        "mean_labels_per_node": float(per_node.mean()),
        "max_labels_per_node": int(per_node.max()),
        "min_nodes_per_label": int(per_label.min()),
        "max_nodes_per_label": int(per_label.max()),
        "raw_sha256": g.meta["raw_sha256"],
    }
