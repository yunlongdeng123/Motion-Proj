"""Bind three fixed policies before any external scoring."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

files = ["prepare.py","dynamics.py","simulate.py","idm.py","adaptive.py"]
models = ["kinematic","idm","adaptive"]
external = ["womd637","womdee5"]
base = Path(sys.argv[1])
root = base/"s17"
out = base/"frozen.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


code = {f:sha(f) for f in files}
if out.exists():
    assert json.loads(out.read_text())["model_sha"]==code
    print("frozen policy hash verified",flush=True)
else:
    assert not any((root/name/m/f).exists() for name in external for m in models
                   for f in ("score.json","metrics.pb","validation.json"))
    dev = {}
    for model in models:
        folder = root/"local065"/model
        r = json.loads((folder/"score.json").read_text())
        sample = json.loads((folder/"sample.json").read_text())
        assert all(v==code[k] for k,v in sample["code_sha"].items())
        dev[model] = r["buckets"]
    selected = min(models, key=lambda m: (dev[m]["simulated_collision_rate"],
                    dev[m]["simulated_offroad_rate"],dev[m]["min_ade"], -dev[m]["realism_meta_metric"]))
    receipt = dict(time_utc=datetime.now(timezone.utc).isoformat(), model_sha=code,
                   development="local065", seed=17, policies=models,
                   external_evaluation=external, dev_scores=dev,selected=selected,
                   selection="Lower collision rate, off-road rate and minADE in that order, then higher Realism.",
                   external_scoring_artifacts_absent=True)
    out.write_text(json.dumps(receipt,indent=2)+"\n")
    print("freeze", selected,sha(out),flush=True)
