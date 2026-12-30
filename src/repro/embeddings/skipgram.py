"""Skip-gram training on walks with gensim (single worker => bit-reproducible for a given seed)."""
import time

import numpy as np
from gensim.models import Word2Vec

from .walks import generate_walks


def train_skipgram(walks, n_nodes, cfg, seed):
    vocab = [str(i) for i in range(n_nodes)]
    sentences = [[vocab[x] for x in row[row >= 0]] for row in walks]
    model = Word2Vec(
        sentences, vector_size=cfg["dim"], window=cfg["window"], min_count=0, sg=1,
        hs=cfg["hs"], negative=cfg["negative"], sample=cfg["sample"], epochs=cfg["epochs"],
        alpha=cfg["alpha"], min_alpha=cfg["min_alpha"], workers=1, seed=seed,
    )
    return np.stack([model.wv[key] for key in vocab]).astype(np.float32)


def embed(adj, method_cfg, seed):
    t0 = time.perf_counter()
    walks = generate_walks(adj, method_cfg["walk"], seed)
    t1 = time.perf_counter()
    emb = train_skipgram(walks, adj.shape[0], method_cfg["skipgram"], seed)
    timing = {"walk_seconds": t1 - t0, "skipgram_seconds": time.perf_counter() - t1}
    # Isolated nodes only ever form single-token walks, so their vectors are untrained
    # random initialisations; set them to zero instead. Returns the count for the run log.
    isolated = np.diff(adj.indptr) == 0
    emb[isolated] = 0.0
    return emb, {"isolated_nodes_zeroed": int(isolated.sum()), **timing}
