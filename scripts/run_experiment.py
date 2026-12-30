"""Run one experiment config: python scripts/run_experiment.py configs/experiments/<name>.yaml [--workers N]"""
import _env  # noqa: F401
import argparse

from repro.experiments import runner

if __name__ == "__main__":  # required: worker processes are spawned (macOS default)
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    print(runner.run(a.config, a.workers))
