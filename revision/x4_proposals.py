"""X4: proposals per accepted step of the rejection sampler, for every (p, q) in the grid (a count, not a timing)."""
from common_rev import OUT, ROOT, np, pd, run_pool  # noqa: I001
from numba import njit

from repro.data.datasets import load
from repro.embeddings.walks import _alpha, generate_walks, start_nodes
from repro.experiments.scalability import erdos_renyi

GRID = [0.25, 0.5, 1.0, 2.0, 4.0]


@njit
def counted_walks(indptr, indices, starts, length, p, q, seed):
    """walks._node2vec_walks with a proposal counter: same random stream, hence the same walks."""
    np.random.seed(seed)
    amax = max(1.0 / p, 1.0, 1.0 / q)
    out = np.full((starts.shape[0], length), -1, np.int32)
    steps = proposals = 0
    for w in range(starts.shape[0]):
        cur = starts[w]
        out[w, 0] = cur
        deg = indptr[cur + 1] - indptr[cur]
        if deg == 0 or length < 2:
            continue
        prev, cur = cur, indices[indptr[cur] + np.random.randint(deg)]
        out[w, 1] = cur
        for step in range(2, length):
            lo, deg = indptr[cur], indptr[cur + 1] - indptr[cur]
            while True:
                proposals += 1
                x = indices[lo + np.random.randint(deg)]
                if np.random.random() * amax < _alpha(indptr, indices, prev, x, p, q):
                    break
            steps += 1
            out[w, step] = x
            prev, cur = cur, x
    return out, steps, proposals


def job(a):
    name, p, q = a
    adj = erdos_renyi(100_000, 10, 1000) if name == "er_100k" else load(name).adj
    cfg = {"type": "node2vec", "num_walks": 10, "walk_length": 80, "p": p, "q": q}
    starts = start_nodes(adj.shape[0], 10, np.random.default_rng(0))
    out, steps, proposals = counted_walks(adj.indptr.astype(np.int64), adj.indices.astype(np.int32), starts, 80, p, q, 0)
    same = bool(np.array_equal(out, generate_walks(adj, cfg, 0)))
    assert same, "counter changed the walks"
    return [{"graph": name, "p": p, "q": q, "steps": steps, "proposals": proposals, "proposals_per_step": proposals / steps,
             "walks_identical_to_published_code": same}]


if __name__ == "__main__":
    df = run_pool("x4", job, [(g, p, q) for g in ["er_100k", "blogcatalog", "ppi"] for p in GRID for q in GRID], workers=6)
    for g, d in df.groupby("graph"):
        print(g, "\n", d.pivot(index="p", columns="q", values="proposals_per_step").round(2).to_string())
    e5 = pd.read_csv(ROOT / "results" / "raw" / "scalability.csv").query("status == 'valid'")
    e5 = e5.assign(walk_share=e5.walk_seconds / e5.embedding_seconds)
    s = e5.groupby(["method", "n"])[["walk_seconds", "corpus_write_seconds", "vocab_seconds", "train_seconds", "embedding_seconds",
                                      "walk_share"]].median()
    s.to_csv(OUT / "x4_e5_phase_shares.csv")
    print(s.round(3).to_string())
