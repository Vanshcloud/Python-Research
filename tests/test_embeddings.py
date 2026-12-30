import numpy as np
import scipy.sparse as sp

from repro.data.datasets import preprocess
from repro.embeddings.skipgram import embed
from repro.utils.config import method_config


def test_embedding_is_bit_reproducible_and_isolated_nodes_are_zero():
    a = sp.lil_matrix(sp.random(60, 60, density=0.1, random_state=1, data_rvs=np.ones))
    a[59, :] = 0
    a[:, 59] = 0  # node 59 isolated
    adj = preprocess(sp.csr_matrix(a))[0]
    for base in ("node2vec", "deepwalk"):
        cfg = method_config({"id": "t", "base": base,
                             "overrides": {"walk": {"num_walks": 2, "walk_length": 10}, "skipgram": {"dim": 8}}})
        e1, info = embed(adj, cfg, 3)
        e2, _ = embed(adj, cfg, 3)
        assert {"walk_seconds", "skipgram_seconds"} <= set(info) and info["isolated_nodes_zeroed"] == 1
        assert np.array_equal(e1, e2) and not e1[59].any()
        assert not np.array_equal(e1, embed(adj, cfg, 4)[0])
