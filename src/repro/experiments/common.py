"""Split caching shared by experiments: computed once in the main process, loaded by every job,
so all methods see identical splits. The cache directory is keyed by the split code's hash."""
import hashlib
import inspect

import numpy as np

from ..data import splits
from ..utils.config import ROOT



def cached(name, compute):
    path = SPLITS_DIR / f"{name}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: (z[k].item() if z[k].dtype == object else z[k]) for k in z.files}
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = compute()
    np.savez_compressed(path, **{k: (np.array(v, dtype=object) if not isinstance(v, np.ndarray) else v) for k, v in out.items()})
    return out


def node_set(g, name):
    return splits.eligible_nodes(g.adj) if name == "eligible" else np.arange(g.adj.shape[0])


def classification_split(g, set_name, fraction, seed, validation_fraction):
    key = f"cls_{g.name}_{set_name}_f{fraction:g}_s{seed}_v{validation_fraction:g}"
    return cached(key, lambda: splits.classification_split(g.labels.toarray(), node_set(g, set_name), fraction,
                                                          validation_fraction, seed))


def cls_split_id(dataset, set_name, fraction, seed, validation_fraction):
    return f"{SPLITS_DIR.name}/cls_{dataset}_{set_name}_f{fraction:g}_s{seed}_v{validation_fraction:g}"


def lp_split_id(dataset, seed, lp_cfg):
    return f"{SPLITS_DIR.name}/lp_{dataset}_s{seed}_t{lp_cfg['test_edge_fraction']:g}_v{lp_cfg['validation_edge_fraction']:g}"


def link_splits(g, seed, lp_cfg):
    """Outer split (test edges) and, inside its residual graph, the inner split used only for selection."""
    def compute():
        nodes = splits.eligible_nodes(g.adj)
        outer = splits.link_split(g.adj, nodes, lp_cfg["test_edge_fraction"], seed)
        # inner negatives: true non-edges of the FULL graph (never a held-out test edge), disjoint from the
        # outer test negatives (post-hoc correction, EXPERIMENT_PROTOCOL_FROZEN.md section 15)
        n = g.adj.shape[0]
        tn = outer["test_neg"]
        outer_test_neg = set((np.minimum(tn[:, 0], tn[:, 1]) * n + np.maximum(tn[:, 0], tn[:, 1])).tolist())
        inner = splits.link_split(outer["residual_adj"], nodes, lp_cfg["validation_edge_fraction"], seed + 10_000,
                                  neg_adj=g.adj, exclude=outer_test_neg)
        out = {k: v for k, v in outer.items() if k != "residual_adj"}
        out.update({f"inner_{k}": v for k, v in inner.items() if k != "residual_adj"})
        # strict held-edge protocol: the held-out pool (removed edges + their negatives) is split into disjoint
        # classifier-train / classifier-test halves; the embedding (residual graph) sees neither half
        rng = np.random.default_rng([seed, 777])
        for pre in ("", "inner_"):
            for kind in ("pos", "neg"):
                pool = out[f"{pre}test_{kind}"]
                perm = rng.permutation(len(pool))
                half = len(pool) // 2
                out[f"{pre}strict_train_{kind}"] = pool[perm[:half]]
                out[f"{pre}strict_test_{kind}"] = pool[perm[half:]]
        return out
    return cached(f"lp_{g.name}_s{seed}_t{lp_cfg['test_edge_fraction']:g}_v{lp_cfg['validation_edge_fraction']:g}", compute)


# Cache directory keyed by the source of everything that produces cached splits (the splits module and the
# builders above), so any change to split logic yields a fresh cache instead of silently reusing stale splits.
SPLITS_DIR = ROOT / "data" / "processed" / "splits" / hashlib.sha256(
    (inspect.getsource(splits) + inspect.getsource(classification_split) + inspect.getsource(link_splits)).encode()
).hexdigest()[:12]
