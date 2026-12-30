"""CLI regression checks against supplied frozen evidence; no experiment or evidence write."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fingerprint(name, raw_dir=None):
    path = (raw_dir or ROOT / "results" / "raw") / f"{name}.csv"
    if not path.exists():
        pytest.skip("requires the supplied frozen evidence")
    with path.open(newline="") as handle:
        return next(csv.DictReader(handle))["code_fingerprint"]


def _check(script, name, fingerprint, tmp_path, evidence_root=None):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(tmp_path / "numba"),
               MPLCONFIGDIR=str(tmp_path / "mpl"))
    script_path = ROOT / "scripts" / script
    command = [sys.executable, "-B", str(script_path), name, fingerprint]
    if evidence_root is not None:
        # Redirect only the evidence root in the child; execute the actual checker and current checks.
        # CONFIGS still points to the real research configs. Temporary symlinks expose the preserved
        # archive in the checker's normal results/logs layout without editing either evidence set.
        launcher = ("import runpy, sys; from pathlib import Path; from repro.utils import config; "
                    "config.ROOT = Path(sys.argv[1]); script = sys.argv[2]; "
                    "sys.path.insert(0, str(Path(script).parent)); sys.argv = sys.argv[2:]; "
                    "runpy.run_path(script, run_name='__main__')")
        command = [sys.executable, "-B", "-c", launcher, str(evidence_root), str(script_path), name, fingerprint]
    return subprocess.run(command,
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)


@pytest.mark.parametrize("name,expected", [("link_prediction_tuned_corrected", 0),
                                          ("link_prediction_main", 1)])
def test_link_integrity_exit_status_on_corrected_and_archived_evidence(name, expected, tmp_path):
    evidence_root = None
    if expected:
        archive = ROOT / "results" / "ORIGINAL_BUG_AFFECTED_E4"
        archived_log = archive / "logs" / "runs_link_prediction_main.jsonl"
        if not (archive / "raw" / f"{name}.csv").exists() or not archived_log.exists():
            pytest.skip("requires the preserved historical E4 archive")
        fingerprint = _fingerprint(name, archive / "raw")
        evidence_root = tmp_path / "historical_evidence"
        (evidence_root / "results").mkdir(parents=True)
        (evidence_root / "logs").mkdir()
        (evidence_root / "results" / "raw").symlink_to(archive / "raw", target_is_directory=True)
        (evidence_root / "logs" / "runs.jsonl").symlink_to(archived_log)
        (evidence_root / "data").symlink_to(ROOT / "data", target_is_directory=True)
    else:
        fingerprint = _fingerprint(name)
    result = _check("check_integrity_lp.py", name, fingerprint, tmp_path, evidence_root)
    assert result.returncode == expected, result.stdout + result.stderr
    assert "splits re-verified: 20" in result.stdout
    if expected:
        assert "PROBLEMS:" in result.stdout
        assert "validation negatives contain full-graph edges" in result.stdout
        assert "validation negatives contain held-out test positives" in result.stdout
        assert "validation negatives overlap final test negatives" in result.stdout
    else:
        assert "INTEGRITY + LEAKAGE: OK" in result.stdout


@pytest.mark.parametrize("wrong_fingerprint", [False, True])
def test_classification_integrity_exit_status(wrong_fingerprint, tmp_path):
    fingerprint = _fingerprint("classification_main")
    result = _check("check_integrity.py", "classification_main",
                    "deliberately_invalid_fingerprint" if wrong_fingerprint else fingerprint, tmp_path)
    assert result.returncode == int(wrong_fingerprint), result.stdout + result.stderr
    if wrong_fingerprint:
        assert "INTEGRITY PROBLEMS:" in result.stdout and "code fingerprints" in result.stdout
    else:
        assert "INTEGRITY: OK" in result.stdout
