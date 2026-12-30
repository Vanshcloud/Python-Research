"""Write environment/environment_snapshot.json (Python, library versions, hardware, OS)."""
import _env  # noqa: F401
import json

from repro.utils import provenance
from repro.utils.config import ROOT

snap = {"recorded": provenance.now(), **provenance.environment(), "hardware": provenance.hardware(),
        "git_commit": provenance.git_commit(), "code_fingerprint": provenance.code_fingerprint()}
out = ROOT / "environment" / "environment_snapshot.json"
out.write_text(json.dumps(snap, indent=2))
print(out)
