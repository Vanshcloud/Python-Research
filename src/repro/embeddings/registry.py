"""Uniform entry point for unsupervised embedding methods: embed(adj, cfg, seed) -> (emb, info)."""
import time

from . import line, skipgram, spectral

EMBEDDERS = {"node2vec", "deepwalk", "line", "spectral"}


def embed(adj, cfg, seed):
    t0 = time.perf_counter()
    if cfg["base"] in ("node2vec", "deepwalk"):
        emb, info = skipgram.embed(adj, cfg, seed)
    elif cfg["base"] == "line":
        emb, info = line.embed(adj, cfg, seed), {}
    elif cfg["base"] == "spectral":
        emb, info = spectral.embed(adj, cfg, seed), {}
    else:
        raise ValueError(cfg["base"])
    info["embed_seconds"] = time.perf_counter() - t0
    return emb, info
