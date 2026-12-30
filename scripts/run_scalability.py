"""E5 timing: caffeinate -dims python scripts/run_scalability.py configs/experiments/<scalability config>.yaml  (run ALONE on the machine)"""
import _env  # noqa: F401  (pins BLAS/OpenMP/numba pools to 1 thread, inherited by every run's child process)
import sys

from repro.experiments import scalability

if __name__ == "__main__":
    scalability.run(sys.argv[1])
