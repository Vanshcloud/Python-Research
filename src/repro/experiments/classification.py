"""Node-classification experiments. Job = (dataset, method, seed[, perturbation, level]).
Unsupervised methods embed once and are evaluated on every shared split; GCN trains per split."""
import numpy as np

from ..baselines import gcn
from ..data import splits
from ..data.datasets import load
from ..embeddings.registry import EMBEDDERS, embed
from ..evaluation.classification import evaluate
import pandas as pd

from ..utils.config import CONFIGS, ROOT, config_hash, deep_update, expand_methods, load_yaml, method_config, seeds
from . import common
from .runner import record


def _node_sets(g, cls_cfg):
    """Evaluated node sets; 'all' is skipped when it equals 'eligible' (no isolated nodes)."""
    sets = cls_cfg["node_sets"]
    if len(common.node_set(g, "eligible")) == g.adj.shape[0]:
        sets = [s for s in sets if s != "all"]
    return sets


def resolve_lock(cfg, spec, dataset):
    """Apply a locked reference configuration (validation-derived, see evaluation/locking.py)."""
    if "lock_from" not in spec:
        return cfg
    path = ROOT / "results" / "aggregated" / f"{spec['lock_from']}_locked_reference.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/lock_reference.py {spec['lock_from']} first")
    lk = pd.read_csv(path)
    if cfg["base"] == "node2vec":
        row = lk[(lk.dataset == dataset) & (lk.method == "node2vec_locked")].iloc[0]
        return deep_update(cfg, {"walk": {"p": float(row.p), "q": float(row.q)}, "locked_from": spec["lock_from"]})
    row = lk[(lk.dataset == dataset) & (lk.source_method == spec["lock_source"])].iloc[0]
    return deep_update(cfg, {"fixed": {"weight_decay": float(row.weight_decay), "epochs": int(row.epochs)},
                             "locked_from": spec["lock_from"]})


IDENTITY_META = {"id", "group", "grid_index", "locked_from"}  # labels only; not part of what is computed


def signature(cfg):
    """What a job computes: the configuration without its labels."""
    return config_hash({k: v for k, v in cfg.items() if k not in IDENTITY_META})


def prepare_jobs(exp, fingerprint):
    cls_cfg = load_yaml(CONFIGS / "classification.yaml")
    cls_cfg.update(exp.get("classification_overrides", {}))
    fractions = exp.get("train_fractions", cls_cfg["train_fractions"])
    perturbations = [(p["kind"], lvl) for p in exp.get("perturbations", []) for lvl in p["levels"]] or [(None, 0)]
    jobs, aliases = [], []
    for d in exp["datasets"]:
        g = load(d)
        for s in seeds(exp):  # splits are defined on the clean graph and shared by every method and perturbation
            for ns in _node_sets(g, cls_cfg):
                for f in fractions:
                    common.classification_split(g, ns, f, s, cls_cfg["validation_fraction"])
        canonical = {}  # signature -> method id already scheduled for this dataset
        for spec in expand_methods(exp["methods"]):
            cfg = resolve_lock(method_config(spec), spec, d)
            cfg = deep_update(cfg, (spec.get("dataset_overrides") or {}).get(d, {}))  # e.g. locked LINE budget
            sig = signature(cfg)
            if sig in canonical:  # identical computation under another label: run once, record the alias
                aliases.append({"experiment": exp["name"], "dataset": d, "alias_method": cfg["id"],
                                "canonical_method": canonical[sig], "config_signature": sig,
                                "reason": "identical resolved configuration (e.g. validation-selected p=q=1 equals the control)"})
                continue
            canonical[sig] = cfg["id"]
            for s in seeds(exp):
                for kind, lvl in perturbations:
                    jobs.append({"exp": exp["name"], "dataset": d, "cfg": cfg, "seed": s, "cls_cfg": cls_cfg,
                                 "fractions": fractions, "perturbation": kind, "level": lvl,
                                 "record": record(exp["name"], d, cfg, s, fingerprint, perturbation=kind, level=lvl)})
    alias_path = ROOT / "results" / "aggregated" / f"{exp['name']}_aliases.csv"
    pd.DataFrame(aliases, columns=["experiment", "dataset", "alias_method", "canonical_method", "config_signature",
                                   "reason"]).to_csv(alias_path, index=False)
    also = {(a["dataset"], a["canonical_method"]): a["alias_method"] for a in aliases}
    for j in jobs:
        j["also_reported_as"] = also.get((j["dataset"], j["cfg"]["id"]))
        j["record"]["also_reported_as"] = j["also_reported_as"]
    # longest first for load balance: BlogCatalog, then embedding methods
    return sorted(jobs, key=lambda j: (j["dataset"] != "blogcatalog", j["cfg"]["base"] == "gcn"))


def job(a, rec):
    g = load(a["dataset"])
    cfg, cls_cfg, seed = a["cfg"], a["cls_cfg"], a["seed"]
    adj = splits.perturb(g.adj, a["perturbation"], a["level"], seed) if a["perturbation"] else g.adj
    rec.update(edges=int(adj.nnz // 2), isolated_after_perturbation=int((np.diff(adj.indptr) == 0).sum()))
    emb = None
    if cfg["base"] in EMBEDDERS:
        emb, info = embed(adj, cfg, seed)
        rec.update(info)
    base = {"experiment": a["exp"], "dataset": a["dataset"], "method": cfg["id"], "group": cfg["group"],
            "base": cfg["base"], "grid_index": cfg.get("grid_index"),
            "p": (cfg.get("walk") or {}).get("p"), "q": (cfg.get("walk") or {}).get("q"),
            "dim": (cfg.get("skipgram") or cfg).get("dim"), "features": cfg.get("features"),
            "perturbation": a["perturbation"] or "none", "level": a["level"], "seed": seed,
            "config_hash": rec["config_hash"], "code_fingerprint": rec["code_fingerprint"], "timestamp": rec["timestamp"],
            "embed_seconds": rec.get("embed_seconds"), "run_id": rec["run_id"], "dataset_sha256": g.meta["raw_sha256"],
            "locked_from": cfg.get("locked_from"), "also_reported_as": a.get("also_reported_as")}
    rows = []
    for ns in _node_sets(g, cls_cfg):
        n_excluded = g.adj.shape[0] - len(common.node_set(g, ns))
        for f in a["fractions"]:
            split = common.classification_split(g, ns, f, seed, cls_cfg["validation_fraction"])
            sizes = {"node_set": ns, "n_excluded": n_excluded, "train_fraction": f, "n_train": len(split["train"]),
                     "split_id": common.cls_split_id(a["dataset"], ns, f, seed, cls_cfg["validation_fraction"]),
                     "n_inner": len(split["inner"]), "n_validation": len(split["validation"]), "n_test": len(split["test"]),
                     "labels_absent_train": int((g.labels[split["train"]].sum(0) == 0).sum())}
            if cls_cfg.get("validation_only"):
                if emb is None:
                    raise ValueError("validation_only is implemented for embedding methods")
                results = [dict(r, feature_scaling=sc) for sc in cls_cfg["feature_scalings"]
                           for r in evaluate(emb, g.labels, split, cls_cfg, sc, validation_only=True)]
            elif emb is None:
                results = [dict(r, feature_scaling="n/a") for r in gcn.evaluate(adj, g.labels, split, cfg, cls_cfg, seed)]
            else:
                results = [dict(r, feature_scaling=sc) for sc in cls_cfg["feature_scalings"]
                           for r in evaluate(emb, g.labels, split, cls_cfg, sc)]
            rows += [{**base, **sizes, **r} for r in results]
    return rows
