"""Shared read-only validation of the 10 Hz, box-centre trajectory contract."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def write(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp." + str(os.getpid()))
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def require(ok, message):
    if not ok:
        raise ValueError(message)


FIELDS = ("x", "y", "z", "length", "width", "height", "yaw")


def validate(c):
    n = len(c["states"])
    require(isinstance(c["case_id"], str) and c["case_id"], "case id missing")
    require(n >= 3 and abs(c["dt_s"] - .1) < 1e-8, "need uniform 10 Hz states")
    route = np.asarray(c["route_xy"], float)
    require(route.ndim == 2 and route.shape[1] == 2 and np.isfinite(route).all(), "route")
    require(len(route) > 1 and np.linalg.norm(np.diff(route, axis=0), axis=1).sum() > 1e-6,
            "zero-length route")
    clock = np.array([s["t_s"] for s in c["states"]], dtype=float)
    require(np.max(np.abs(np.diff(clock) - c["dt_s"])) < 1e-6, "time discontinuity")
    for i, state in enumerate(c["states"]):
        require(state["ego"]["id"] == "ego", "ego id")
        require(isinstance(state["agents"], list), "agents must be a list")
        ids = set()
        for a in [state["ego"], *state["agents"]]:
            key = str(a["id"])
            require(key and key not in ids and a["id"] is not None, f"invalid ID at {i}")
            ids.add(key)
            v = np.asarray([a[k] for k in FIELDS], float)
            require(np.isfinite(v).all() and min(v[3:6]) > 0, f"bad box at step {i}")
        require(np.isfinite(state["ego"]["v"]), "ego speed")
        require(all(np.isfinite(state["ref_ego"][k]) for k in ["x", "y"]), "reference")
    return c


def cases(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.json"))
    require(files, f"No JSON cases in {path}")
    labels = set()
    for p in files:
        data = validate(read(p))
        require(data["case_id"] not in labels, "duplicate case id")
        labels.add(data["case_id"])
        yield p, data
