"""Generic experiment runner: process pool, one provenance record per job, raw rows never overwritten."""
import os
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from ..utils import provenance
from ..utils.config import ROOT, load_yaml


def record(exp_name, dataset, cfg, seed, fingerprint, **extra):
    from ..utils.config import config_hash
    return {"timestamp": provenance.now(), "experiment": exp_name, "dataset": dataset, "method": cfg["id"],
            "seed": seed, "config": cfg, "config_hash": config_hash(cfg), "code_fingerprint": fingerprint,
            "git_commit": provenance.git_commit(), "hardware": provenance.hardware(), "error": None, **extra}


def guarded(job_fn, args):
    """Run a job; exceptions are captured into the record instead of killing the pool."""
    t0 = time.perf_counter()
    rows, rec = [], args["record"]
    try:
        rows = job_fn(args, rec)
    except Exception:
        rec["error"] = traceback.format_exc()
    rec["total_seconds"] = time.perf_counter() - t0
    provenance.log_run(rec)
    return rows, rec


def write_raw(name, rows):
    out = ROOT / "results" / "raw" / f"{name}.csv"
    if out.exists():  # never overwrite raw outputs: archive the previous run first
        archive = out.parent / "archive"
        archive.mkdir(exist_ok=True)
        out.rename(archive / f"{out.stem}_{provenance.now().replace(':', '')}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def run(exp_path, workers=None):
    from . import classification, link_prediction
    exp = load_yaml(exp_path)
    module = {"classification": classification, "link_prediction": link_prediction}[exp["kind"]]
    jobs = module.prepare_jobs(exp, provenance.code_fingerprint())
    exp_run_id = f"{exp['name']}_{provenance.now().replace(':', '').replace('+0000', 'Z')}_{uuid.uuid4().hex[:6]}"
    for i, j in enumerate(jobs):  # unique, traceable run IDs
        j["record"].update(experiment_run_id=exp_run_id, run_id=f"{exp_run_id}-{i:05d}")
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    rows, errors = [], 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(guarded, module.job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            job_rows, rec = fut.result()
            rows += job_rows
            errors += bool(rec["error"])
            tag = "ERROR" if rec["error"] else f"{rec['total_seconds']:7.1f}s"
            print(f"[{exp['name']} {i}/{len(jobs)}] {rec['dataset']:12s} {rec['method']:24s} seed={rec['seed']} "
                  f"{rec.get('perturbation') or ''}{rec.get('level') if rec.get('perturbation') else ''} {tag}", flush=True)
    out = write_raw(exp["name"], rows)
    if errors:
        raise RuntimeError(f"{errors} job(s) failed; see logs/runs.jsonl ({out} holds the successful rows)")
    return out
