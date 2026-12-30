"""Run provenance: environment, hardware, code fingerprint, and an append-only run log."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from .config import ROOT

LIBS = ["numpy", "scipy", "pandas", "scikit-learn", "networkx", "gensim", "numba",
        "matplotlib", "torch", "torch-geometric", "pyyaml"]


def _sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def hardware():
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": int(_sysctl("hw.memsize") or 0) or None,
        "gpu_used": False,
    }


def environment():
    return {"python": sys.version.split()[0], "libraries": {lib: version(lib) for lib in LIBS}}


def git_commit():
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or None
    except OSError:
        return None


def code_fingerprint():
    """sha256 over all source, script and config files, so each result is tied to exact code even without git."""
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("configs/**/*.yaml")]):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_run(record, path=ROOT / "logs" / "runs.jsonl"):
    path.parent.mkdir(exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
