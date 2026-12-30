"""Config loading: YAML files under configs/, with nested per-method overrides."""
import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def deep_update(base, overrides):
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def method_config(spec):
    """Resolve an experiment's method entry {id, base, overrides} to a full config."""
    base = load_yaml(CONFIGS / "methods" / f"{spec['base']}.yaml")
    cfg = deep_update(base, spec.get("overrides"))
    cfg.update(id=spec["id"], base=spec["base"], group=spec.get("group", spec["id"]), grid_index=spec.get("grid_index"))
    return cfg


def expand_methods(specs):
    """Expand {id, base, grid: {p: [...], q: [...]}} into one spec per (p, q), grouped under the grid id."""
    out = []
    for spec in specs:
        if "dims" in spec:  # dimension sweep: one spec per d, same group
            for d in spec["dims"]:
                ov = deep_update(spec.get("overrides") or {}, {"skipgram": {"dim": d}})
                out.append({**{k: v for k, v in spec.items() if k != "dims"}, "id": f"{spec['id']}_d{d}",
                            "overrides": ov, "group": spec["id"]})
            continue
        if "grid" not in spec:
            out.append({**spec, "group": spec["id"]})
            continue
        grid = spec["grid"]
        for i, (p, q) in enumerate((p, q) for p in grid["p"] for q in grid["q"]):
            ov = deep_update(spec.get("overrides") or {}, {"walk": {"p": p, "q": q}})
            out.append({"id": f"{spec['base']}_p{p:g}_q{q:g}", "base": spec["base"], "overrides": ov,
                        "group": spec["id"], "grid_index": i})
    return out


def seeds(experiment):
    all_seeds = load_yaml(CONFIGS / "seeds.yaml")["default"]
    return all_seeds[: experiment.get("seeds_n", len(all_seeds))]


def config_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]
