"""Wall-clock scalability (E5). Each run executes in a fresh subprocess so peak RSS is per run.

Thread policy (identical for both methods): walk generation = the numba walkers (single-threaded);
Skip-gram = gensim corpus_file mode with the same number of worker threads. Walks are streamed to a
temporary corpus file (deleted after the run); walk, corpus-write, vocabulary and training phases are timed
separately. Bit-reproducibility is not required here (multi-threaded Skip-gram)."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data.datasets import preprocess
from ..utils import provenance
from ..utils.config import CONFIGS, ROOT, load_yaml, method_config
from .runner import write_raw


def erdos_renyi(n, avg_degree, seed):
    """G(n, m) with m = round(avg_degree * n / 2) distinct uniform node pairs."""
    rng = np.random.default_rng(seed)
    m = round(avg_degree * n / 2)
    keys = np.empty(0, np.int64)
    while len(keys) < m:
        u, v = rng.integers(0, n, (2, 2 * (m - len(keys)) + 1000))
        k = np.minimum(u, v)[u != v] * n + np.maximum(u, v)[u != v]
        keys = np.unique(np.concatenate([keys, k]))
    keys = rng.permutation(keys)[:m]
    a = sp.coo_matrix((np.ones(m, np.int8), (keys // n, keys % n)), shape=(n, n))
    return preprocess(a)[0]


def graph_checksum(adj):
    """sha256 of the canonical (sorted) CSR structure, dtype-normalised."""
    import hashlib
    h = hashlib.sha256(np.int64(adj.shape[0]).tobytes())
    h.update(adj.indptr.astype(np.int64).tobytes())
    h.update(adj.indices.astype(np.int32).tobytes())
    return h.hexdigest()


def one_run(args):
    """Executed inside the child process; prints one JSON line."""
    from gensim.models import Word2Vec

    from ..embeddings.walks import generate_walks
    t = {}
    t0 = time.perf_counter()
    adj = erdos_renyi(args["n"], args["avg_degree"], args["graph_seed"])
    t["graph_seconds"] = time.perf_counter() - t0
    cfg = args["cfg"]
    t0 = time.perf_counter()
    walks = generate_walks(adj, cfg["walk"], args["walk_seed"])
    t["walk_seconds"] = time.perf_counter() - t0
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=args["tmp_dir"], delete=False) as f:
        path = f.name
    t0 = time.perf_counter()
    walks = walks[walks[:, 1] >= 0]  # isolated nodes (possible in G(n, m)) only yield single-token walks: dropped
    for i in range(0, len(walks), 500_000):
        pd.DataFrame(walks[i:i + 500_000]).to_csv(path, sep=" ", header=False, index=False, mode="a")
    t["corpus_write_seconds"] = time.perf_counter() - t0
    sg = cfg["skipgram"]
    model = Word2Vec(vector_size=sg["dim"], window=sg["window"], min_count=0, sg=1, hs=sg["hs"], negative=sg["negative"],
                     sample=sg["sample"], alpha=sg["alpha"], min_alpha=sg["min_alpha"], workers=args["threads"], seed=args["walk_seed"])
    t0 = time.perf_counter()
    model.build_vocab(corpus_file=path)
    t["vocab_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.train(corpus_file=path, total_words=model.corpus_total_words, epochs=sg["epochs"])
    t["train_seconds"] = time.perf_counter() - t0
    t["corpus_bytes"] = Path(path).stat().st_size
    Path(path).unlink()
    # after all phase timers (part of the process wall only): proves both methods saw the identical graph
    t["graph_sha256"] = graph_checksum(adj)
    t["n_nodes"] = int(adj.shape[0])
    t["edges"] = int(adj.nnz // 2)
    t["isolated_nodes"] = int((np.diff(adj.indptr) == 0).sum())
    t["tokens"] = int((walks >= 0).sum())
    import resource
    t["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    print(json.dumps(t))


def thermal_state():
    """(warning, raw text) from `pmset -g therm`. Apple Silicon reports only recorded warnings; Intel Macs report
    CPU_Speed_Limit (100 = unthrottled). warning = a thermal/performance warning is recorded or the limit < 100."""
    out = _cmd("pmset", "-g", "therm")
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    recorded = [l for l in out.splitlines() if "warning level" in l.lower() and "no " not in l.lower()]
    return bool(recorded) or (m is not None and int(m.group(1)) < 100), out.strip()


def _cmd(*argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", _cmd("sysctl", "-n", "vm.swapusage"))
    return float(m.group(1)) if m else None


def pressure_level():
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical."""
    v = _cmd("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
    return int(v) if v.isdigit() else None


def on_ac_power():
    return "'AC Power'" in _cmd("pmset", "-g", "batt")


def lid_open():
    return '"AppleClamshellState" = No' in _cmd("ioreg", "-r", "-k", "AppleClamshellState", "-d", "1")


def sleep_prevented():
    """caffeinate holds both PreventSystemSleep and PreventUserIdleSystemSleep on behalf of THIS process
    (E5 is launched as `caffeinate -dims python scripts/run_scalability.py ...`)."""
    lines, me, kinds = _cmd("pmset", "-g", "assertions").splitlines(), f"(pid {os.getpid()})", set()
    for a, b in zip(lines, lines[1:]):
        if "caffeinate" in a and "on behalf of" in b and me in b:
            kinds |= {k for k in ("PreventSystemSleep", "PreventUserIdleSystemSleep") if f" {k} " in a}
    return len(kinds) == 2


def os_threads(pid):
    return max(0, len(_cmd("ps", "-M", "-p", str(pid)).splitlines()) - 1)


_PMLOG = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}) (Sleep|Wake|DarkWake)\s+\t")


def sleep_events(start, end):
    """System Sleep/Wake/DarkWake events from `pmset -g log` inside [start - 1 s, end + 1 s] (aware datetimes)."""
    lo, hi = start - timedelta(seconds=1), end + timedelta(seconds=1)
    out = []
    for line in _cmd("pmset", "-g", "log").splitlines():
        m = _PMLOG.match(line)
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S %z")
            if lo <= ts <= hi:
                out.append(f"{ts.isoformat()} {m.group(2)}")
    return out


def _utc():
    return datetime.now(timezone.utc)


def wait_for_conditions(log):
    """Before each run (outside any timed window): AC power and open lid, else pause and poll."""
    while not (on_ac_power() and lid_open()):
        log(f"PAUSED before run: ac_power={on_ac_power()} lid_open={lid_open()}; re-checking in 30 s")
        time.sleep(30)


def timed_run(args, exp):
    """One fresh-process run with a 10 s sampler (swap, memory pressure, power, OS threads). The sampler kills the
    child if swap grows by more than max_swap_growth_mb or pressure turns critical (the run is then not clean)."""
    code = "import json,sys,resource; from repro.experiments.scalability import one_run; one_run(json.loads(sys.argv[1]))"
    swap0 = swap_used_mb()
    s = {"max_swap_mb": swap0, "max_pressure": pressure_level(), "max_threads": 0, "power_lost": False, "abort": None}
    stop = threading.Event()
    start, w0, t0 = _utc(), time.time(), time.perf_counter()
    p = subprocess.Popen([sys.executable, "-c", code, json.dumps(args)], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)

    def sample():
        while not stop.wait(10):
            sw, lv = swap_used_mb(), pressure_level()
            s["max_swap_mb"] = max(s["max_swap_mb"] or 0, sw or 0)
            s["max_pressure"] = max(s["max_pressure"] or 0, lv or 0)
            s["max_threads"] = max(s["max_threads"], os_threads(p.pid))
            s["power_lost"] |= not on_ac_power()
            if swap0 is not None and sw is not None and sw - swap0 > exp["max_swap_growth_mb"]:
                s["abort"] = f"swap grew {sw - swap0:.0f} MB during run"
            elif lv == 4:
                s["abort"] = "critical memory pressure"
            if s["abort"]:
                p.kill()
                return

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    out, err = p.communicate()
    wall, wall_clock = time.perf_counter() - t0, time.time() - w0
    end = _utc()
    stop.set()
    th.join()
    return p.returncode, out, err, start, end, wall, wall_clock, s


def method_order(methods, rep, order):
    """counterbalanced: reverse the method order on odd repetitions (fixed before any E5 timing)."""
    return methods[::-1] if order == "counterbalanced" and rep % 2 else methods


def warm_numba_cache():
    """Compile/load the cached numba walkers once, outside every measurement, so no run pays JIT compilation."""
    from ..embeddings.walks import generate_walks
    adj = erdos_renyi(100, 4, 0)
    for w in ({"type": "node2vec", "p": 1.0, "q": 1.0, "num_walks": 1, "walk_length": 5},
              {"type": "uniform", "num_walks": 1, "walk_length": 5}):
        generate_walks(adj, w, 0)


def machine_snapshot(exp_path, exp, exp_run_id, fingerprint, thread_env, tmp_dir):
    """Written once at series start (under caffeinate), next to the run log."""
    import hashlib
    keep = ("Model Name", "Model Identifier", "Chip", "Total Number of Cores", "Memory")
    prof = dict(l.strip().split(": ", 1) for l in _cmd("system_profiler", "SPHardwareDataType").splitlines()
                if l.strip().split(":")[0] in keep)
    sysctl = {k: _cmd("sysctl", "-n", k).strip() for k in ("machdep.cpu.brand_string", "hw.perflevel0.physicalcpu",
                                                          "hw.perflevel1.physicalcpu", "hw.logicalcpu", "hw.memsize")}
    snap = {"recorded_utc": provenance.now(), "experiment_run_id": exp_run_id, "code_fingerprint": fingerprint,
            "config_path": str(exp_path), "config_sha256": hashlib.sha256(Path(exp_path).read_bytes()).hexdigest(),
            "config": exp, "hardware_profile": prof, "sysctl": sysctl, "macos": _cmd("sw_vers").strip(),
            **provenance.environment(), "hardware": provenance.hardware(), "thread_env": thread_env,
            "gensim_workers": exp["threads"], "walk_threads": 1, "power": _cmd("pmset", "-g", "batt").strip(),
            "power_settings": _cmd("pmset", "-g", "custom").strip(), "ac_power": on_ac_power(), "lid_open": lid_open(),
            "sleep_prevention_active": sleep_prevented(),
            "caffeinate_assertions": [l.strip() for l in _cmd("pmset", "-g", "assertions").splitlines() if "caffeinate" in l],
            "thermal": thermal_state()[1], "swap": _cmd("sysctl", "-n", "vm.swapusage").strip(),
            "memory_pressure_level": pressure_level(), "load_avg": os.getloadavg(),
            "free_disk_gb": shutil.disk_usage(tmp_dir).free / 1e9, "tmp_dir": tmp_dir,
            "top_processes_by_cpu": _cmd("ps", "-Ao", "pid,pcpu,rss,comm", "-r").splitlines()[:16]}
    out = ROOT / "environment" / f"{exp_run_id}_environment.json"
    out.write_text(json.dumps(snap, indent=2, default=str))
    return out


def run(exp_path):
    exp = load_yaml(exp_path)
    fingerprint = provenance.code_fingerprint()
    exp_run_id = f"{exp['name']}_{provenance.now().replace(':', '').replace('+0000', 'Z')}_{uuid.uuid4().hex[:6]}"
    rows, stop_reason, idx = [], None, 0
    tmp_dir = exp.get("tmp_dir") or tempfile.gettempdir()
    partial = ROOT / "results" / "raw" / f"{exp['name']}_partial.csv"
    thread_env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                  "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")}

    def log(msg):
        print(f"[{_utc().isoformat(timespec='seconds')}] {msg}", flush=True)

    if exp.get("require_sleep_prevention") and not sleep_prevented():
        raise SystemExit("no caffeinate sleep-prevention assertion held: launch under `caffeinate -dims`")
    warm_numba_cache()
    log(f"environment snapshot: {machine_snapshot(exp_path, exp, exp_run_id, fingerprint, thread_env, tmp_dir)}")
    log(f"{exp_run_id} fingerprint={fingerprint} order={exp.get('order', 'fixed')} thread_env={thread_env}")
    for n in exp["sizes"]:
        reps = exp["repetitions"].get(n, exp["repetitions"]["default"])
        for rep in range(reps):
            for spec in method_order(exp["methods"], rep, exp.get("order")):
                cfg = method_config(spec)
                args = {"n": n, "avg_degree": exp["avg_degree"], "graph_seed": 1000 + rep, "walk_seed": rep,
                        "threads": exp["threads"], "cfg": cfg, "tmp_dir": tmp_dir}
                replaces = None
                for attempt in range(1 + exp.get("max_invalid_reruns", 2)):
                    if exp.get("enforce_power", True):
                        wait_for_conditions(log)
                    time.sleep(exp.get("pause_seconds", 0))  # uniform settle gap before every run
                    run_id = f"{exp_run_id}-{idx:03d}"
                    idx += 1
                    pre = {"swap_before_mb": swap_used_mb(), "load_avg_before": os.getloadavg()[0],
                           "free_disk_gb_before": shutil.disk_usage(tmp_dir).free / 1e9,
                           "ac_power_before": on_ac_power(), "lid_open_before": lid_open(),
                           "sleep_prevention_active": sleep_prevented(), "thermal_before": thermal_state()[1]}
                    code, out, err, start, end, wall, wall_clock, smp = timed_run(args, exp)
                    swap_after, (throttled, therm_after) = swap_used_mb(), thermal_state()
                    events = sleep_events(start, end)
                    clock_gap = wall_clock - wall  # perf_counter (mach_absolute_time) does not advance in sleep
                    post_ac, post_lid = on_ac_power(), lid_open()
                    swapped = pre["swap_before_mb"] is not None and swap_after - pre["swap_before_mb"] > exp["max_swap_growth_mb"]
                    if events or clock_gap > 2:
                        status, reason = "invalid", f"system sleep overlaps run: events={events} clock_gap={clock_gap:.1f}s"
                    elif exp.get("enforce_power", True) and (smp["power_lost"] or not (
                            pre["ac_power_before"] and post_ac and pre["lid_open_before"] and post_lid)):
                        status, reason = "invalid", "left AC power or lid closed during run"
                    elif smp["abort"]:
                        status, reason = "aborted", smp["abort"]
                    elif code:
                        status, reason = "failed", f"exit code {code}"
                    elif swapped:
                        status, reason = "not_clean", f"swap grew {swap_after - pre['swap_before_mb']:.0f} MB"
                    elif throttled:
                        status, reason = "not_clean", "thermal/performance warning recorded"
                    else:
                        status, reason = "valid", None
                    rec = {"timestamp": provenance.now(), "experiment_run_id": exp_run_id, "run_id": run_id,
                           "experiment": exp["name"], "method": cfg["id"], "n": n, "rep": rep, "attempt": attempt,
                           "graph_seed": args["graph_seed"], "method_seed": args["walk_seed"], "avg_degree": exp["avg_degree"],
                           "threads": exp["threads"], "gensim_workers": exp["threads"], "walk_threads": 1,
                           "thread_env": json.dumps(thread_env), "max_os_threads_observed": smp["max_threads"],
                           "config": cfg, "start_utc": start.isoformat(timespec="milliseconds"),
                           "end_utc": end.isoformat(timespec="milliseconds"), "wall_seconds": wall,
                           "wallclock_seconds": wall_clock, "clock_gap_seconds": clock_gap, "sleep_events": "; ".join(events),
                           "sleep_event_overlap": bool(events or clock_gap > 2), **pre, "swap_after_mb": swap_after,
                           "max_swap_during_mb": smp["max_swap_mb"], "max_pressure_level": smp["max_pressure"],
                           "ac_power_after": post_ac, "lid_open_after": post_lid, "thermal_after": therm_after,
                           "thermal_warning": throttled, "status": status, "invalid_reason": reason,
                           "replaces_run_id": replaces, "hardware": provenance.hardware(),
                           "environment": provenance.environment(), "code_fingerprint": fingerprint,
                           "error": err[-2000:] if code else None}
                    if code == 0:
                        rec.update(json.loads(out.strip().splitlines()[-1]))
                        rec["embedding_seconds"] = sum(rec[k] for k in ("walk_seconds", "corpus_write_seconds",
                                                                        "vocab_seconds", "train_seconds"))
                    provenance.log_run(rec)
                    rows.append({k: v for k, v in rec.items() if k not in ("config", "hardware", "environment")})
                    log(f"{run_id} n={n:>8} rep={rep} {cfg['id']:9s} wall={wall:8.1f}s {status}"
                        f"{' (' + reason + ')' if reason else ''} swap {pre['swap_before_mb']}->{swap_after} MB")
                    pd.DataFrame(rows).to_csv(partial, index=False)  # crash safety; runs.jsonl is the full log
                    if status != "invalid":
                        break
                    replaces = run_id  # rerun only for an external sleep/power event, never for the timing value
                else:
                    status, reason = "failed", f"{1 + exp.get('max_invalid_reruns', 2)} consecutive invalid attempts"
                if status != "valid":
                    stop_reason = f"stopped at n={n} rep={rep} {cfg['id']}: {status} ({reason})"
                    break
            if stop_reason:
                break
        if stop_reason:
            break
    for r in rows:  # link each invalid attempt to its replacement
        r["replaced_by_run_id"] = next((q["run_id"] for q in rows if q["replaces_run_id"] == r["run_id"]), None)
    out = write_raw(exp["name"], rows)
    partial.unlink(missing_ok=True)
    log(f"{out} {stop_reason or 'completed all sizes'}")
    return out
