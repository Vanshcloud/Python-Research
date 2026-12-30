"""Quick pipeline checks only: data -> small experiments -> aggregation -> statistics -> sanity -> plots.

    uv run python scripts/run_all.py --mode smoke   # ~2.5 min, reduced walks; numbers are not results
    uv run python scripts/run_all.py --mode sanity  # ~3 min, full per-run configuration, 2 seeds

This script does NOT reproduce the paper. The full, ordered reproduction (E1-E5, locks, the E4 correction,
integrity checks, registry, tables, figures, manuscript) is documented step by step in REPRODUCE.md.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def load_yaml(p):
    return yaml.safe_load(open(p))

HERE = Path(__file__).parent
MODES = {
    "smoke": ["smoke", "smoke_perturbation", "smoke_lp"],
    "sanity": ["sanity"],
}


def step(script, *args):
    print(f"\n==> {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)


ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=MODES, default="smoke")
ap.add_argument("--workers", type=int)
a = ap.parse_args()
exps = MODES[a.mode]
step("record_environment.py")
step("prepare_data.py")
LOCKED = {"smoke": ("smoke", "32", "smoke_locked")}  # mode -> (lock source, reference d, locked experiment)
for e in exps:
    step("run_experiment.py", str(HERE.parent / "configs" / "experiments" / f"{e}.yaml"),
         *(["--workers", str(a.workers)] if a.workers else []))
if a.mode in LOCKED:
    src, dim, locked = LOCKED[a.mode]
    step("lock_reference.py", src, dim)
    step("run_experiment.py", str(HERE.parent / "configs" / "experiments" / f"{locked}.yaml"))
    exps = exps + [locked]
step("select_node2vec.py", *exps)
step("aggregate.py", *exps)
step("run_statistics.py", *exps)
step("sanity_checks.py", *exps)
step("generate_dataset_table.py")
step("plot_dataset_statistics.py")
for e in exps:
    kind = load_yaml(HERE.parent / "configs" / "experiments" / f"{e}.yaml")["kind"]
    if kind == "link_prediction":
        step("plot_link_prediction.py", e, "standard")
        step("plot_link_prediction.py", e, "strict")
    elif "perturbations" not in load_yaml(HERE.parent / "configs" / "experiments" / f"{e}.yaml"):
        step("plot_classification.py", e)
