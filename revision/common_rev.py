"""Shared helpers for the reviewer-requested analyses (REVISION_PROTOCOL.md). Frozen code is imported, never edited."""
import contextlib
import fcntl
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "scripts")]
import _env  # noqa: E402,F401  (one BLAS/numba thread per process)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from repro.utils import provenance  # noqa: E402
from repro.utils.config import ROOT  # noqa: E402

assert ROOT == HERE.parent, f"wrong code tree: {ROOT}"
OUT = ROOT / "results" / "revision"
DATASETS = ["blogcatalog", "ppi"]


def split_from_id(split_id):
    """Load a published split file by the split_id stored in the raw results."""
    z = np.load(ROOT / "data" / "processed" / "splits" / f"{split_id}.npz", allow_pickle=True)
    return {k: (z[k].item() if z[k].dtype == object else z[k]) for k in z.files}


@contextlib.contextmanager
def heavy_slot(n=3):
    """At most n processes at once in a memory-heavy phase (six simultaneous fits exhausted 16 GB). Released on exit or crash."""
    while True:
        for i in range(n):
            f = open(ROOT / "logs" / "revision" / f".slot{i}", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                f.close()
            return
        time.sleep(0.5)


def _guard(name, fn, a):
    t = time.perf_counter()
    part = OUT / "parts" / name / ("_".join(map(str, a)) + ".json")  # finished jobs survive an interruption
    try:
        if not part.exists():
            rows = fn(a)
            part.parent.mkdir(parents=True, exist_ok=True)
            part.with_suffix(".tmp").write_text(json.dumps(rows, default=lambda o: o.item()))
            part.with_suffix(".tmp").rename(part)
        return json.loads(part.read_text()), None, time.perf_counter() - t
    except Exception:
        return [], traceback.format_exc(), time.perf_counter() - t


def run_pool(name, fn, jobs, workers=int(os.environ.get("REV_WORKERS", 6))):
    rows, errors, t0 = [], [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        fut = {pool.submit(_guard, name, fn, j): j for j in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            r, err, sec = f.result()
            rows += r
            if err:
                errors.append(err)
            print(f"[{name} {i}/{len(jobs)}] {fut[f]} {sec:.0f}s {'ERROR' if err else ''}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}_raw.csv", index=False)
    meta = {"analysis": name, "finished": provenance.now(), "wall_seconds": round(time.time() - t0), "jobs": len(jobs),
            "errors": errors, "frozen_code_fingerprint": provenance.code_fingerprint(),
            "environment": provenance.environment(), "hardware": provenance.hardware(), "pid": os.getpid()}
    (ROOT / "logs" / "revision" / f"{name}_run.json").write_text(json.dumps(meta, indent=1))
    if errors:
        print(errors[0])
        sys.exit(f"{len(errors)} job(s) failed")
    print("done", name, meta["wall_seconds"], "s")
    return df
