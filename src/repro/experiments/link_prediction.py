"""Link-prediction experiments. Job = (dataset, method, seed). Embeddings are learned on the residual graph only.

Two protocols share every embedding (rows carry `protocol`):
  standard (PRIMARY): classifier trained on residual (observed) edges + disjoint non-edges, tested on held-out edges.
  strict (SENSITIVITY): the held-out pool is split in halves; classifier trained on one half, tested on the other,
                        so neither classifier set was visible to the embedding. Test set = half of the standard one.
node2vec (p, q) is selected per protocol on the inner split (validation edges carved out of the residual graph,
embeddings re-learned without them), then evaluated once on the test edges."""
import numpy as np

from ..baselines import heuristics
from ..data.datasets import load
from ..data.splits import _from_edges
from ..embeddings.registry import embed
from ..evaluation import link_prediction as lp
from ..utils.config import CONFIGS, deep_update, load_yaml, method_config, seeds
from . import common
from .runner import record

PROTOCOLS = {  # protocol -> (classifier-train pos, neg, test pos, neg) keys; prefix "inner_" for selection
    "standard": ("train_pos", "train_neg", "test_pos", "test_neg"),
    "strict": ("strict_train_pos", "strict_train_neg", "strict_test_pos", "strict_test_neg"),
}


def prepare_jobs(exp, fingerprint):
    lp_cfg = load_yaml(CONFIGS / "link_prediction.yaml")
    jobs = []
    for d in exp["datasets"]:
        g = load(d)
        for s in seeds(exp):
            common.link_splits(g, s, lp_cfg)
        for spec in exp["methods"]:
            cfg = method_config(spec) if spec["base"] != "heuristics" else {"id": "heuristics", "base": "heuristics"}
            cfg = deep_update(cfg, (spec.get("dataset_overrides") or {}).get(d, {}))  # e.g. locked LINE budget
            if "select" in spec:
                cfg["select"] = spec["select"]
            for s in seeds(exp):
                jobs.append({"exp": exp["name"], "dataset": d, "cfg": cfg, "seed": s, "lp_cfg": lp_cfg,
                             "record": record(exp["name"], d, cfg, s, fingerprint,
                                              split_id=common.lp_split_id(d, s, lp_cfg))})
    return sorted(jobs, key=lambda j: (j["dataset"] != "blogcatalog", "select" not in j["cfg"]))


def _eval(emb, sp_, keys, ops, clf, pre=""):
    tp, tn, ep, en = (sp_[pre + k] for k in keys)
    return lp.evaluate(emb, tp, tn, ep, en, ops, clf)


def job(a, rec):
    g = load(a["dataset"])
    cfg, lp_cfg, seed = a["cfg"], a["lp_cfg"], a["seed"]
    sp_ = common.link_splits(g, seed, lp_cfg)
    n = g.adj.shape[0]
    residual = _from_edges(sp_["train_pos"], n)
    base = {"experiment": a["exp"], "dataset": a["dataset"], "method": cfg["id"], "base": cfg["base"], "seed": seed,
            "run_id": rec["run_id"], "split_id": rec["split_id"], "dataset_sha256": g.meta["raw_sha256"],
            "config_hash": rec["config_hash"], "code_fingerprint": rec["code_fingerprint"], "timestamp": rec["timestamp"]}
    rows = []
    if cfg["base"] == "heuristics":
        for proto, (_, _, kp, kn) in PROTOCOLS.items():
            pairs = np.vstack([sp_[kp], sp_[kn]])
            s = heuristics.scores(residual, pairs)
            for i, name in enumerate(heuristics.NAMES):
                auc, ap = lp.score_rows(s[:, i], len(sp_[kp]))
                rows.append({**base, "method": name, "protocol": proto, "stage": "test", "operator": "n/a",
                             "n_test_pos": len(sp_[kp]), "roc_auc": auc, "average_precision": ap})
        return rows
    walk = cfg.get("walk") or {}
    fixed = (walk["p"], walk["q"]) if "p" in walk else None  # node2vec with fixed (p, q); None for other methods
    chosen = {proto: fixed for proto in PROTOCOLS}
    if "select" in cfg:  # nested (p, q) selection on validation edges only, separately per protocol
        inner_residual = _from_edges(sp_["inner_train_pos"], n)
        best = {proto: None for proto in PROTOCOLS}
        for p in cfg["select"]["p"]:
            for q in cfg["select"]["q"]:
                emb, _ = embed(inner_residual, deep_update(cfg, {"walk": {"p": p, "q": q}}), seed)
                for proto, keys in PROTOCOLS.items():
                    r = _eval(emb, sp_, keys, [lp_cfg["selection_operator"]], lp_cfg["classifier"], pre="inner_")[0]
                    rows.append({**base, "protocol": proto, "stage": "selection", "p": p, "q": q, **r})
                    if best[proto] is None or r[lp_cfg["selection_metric"]] > best[proto][0]:
                        best[proto] = (r[lp_cfg["selection_metric"]], p, q)
        chosen = {proto: (b[1], b[2]) for proto, b in best.items()}
        rec.update(selected={proto: {"p": b[1], "q": b[2], "validation_auc": b[0]} for proto, b in best.items()})
    embeddings = {}
    for proto, keys in PROTOCOLS.items():
        pq = chosen[proto]
        if pq not in embeddings:
            c = deep_update(cfg, {"walk": {"p": pq[0], "q": pq[1]}}) if pq else cfg
            embeddings[pq] = embed(residual, c, seed)
        emb, info = embeddings[pq]
        for r in _eval(emb, sp_, keys, lp_cfg["operators"], lp_cfg["classifier"]):
            rows.append({**base, "protocol": proto, "stage": "test", "p": pq[0] if pq else None,
                         "q": pq[1] if pq else None, "n_test_pos": len(sp_[keys[2]]),
                         "selection_score": best[proto][0] if "select" in cfg else None,
                         "embed_seconds": info["embed_seconds"], **r})
    rec["embed_seconds"] = sum(i["embed_seconds"] for _, i in embeddings.values())
    return rows
