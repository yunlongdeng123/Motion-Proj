"""CPU-only model process, guarded against reading scoring references or other runs."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from dynamics import N, T
from maneuver import Maneuver


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", choices=["inertia","access"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--edges", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--intervene", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out.resolve()
    input_file = args.input.resolve()
    assert Path.cwd() in folder.parents
    assert input_file.parent == Path("../wosac/inputs").resolve()
    edge_file = args.edges.resolve()
    assert edge_file.name == input_file.stem+".edges.json" and Path.cwd() in edge_file.parents
    checkpoint = folder / "half.npz"
    allowed = {input_file}
    if args.model == "access":
        allowed.add(edge_file)
    if args.resume:
        allowed.add(checkpoint)
    files = ["../wosac/dynamics.py", "../wosac/idm.py", "../wosac/adaptive.py", "sample.py", "maneuver.py"]
    code = {f: sha(Path(f).read_bytes()) for f in files}
    # File I/O boundary is installed before constructing the simulator or reading scene data.
    reads = set()

    def guard(event, args):
        if event == "open" and not isinstance(args[0], int):
            path = Path(args[0]).resolve()
            if args[1] and ("w" in args[1] or "x" in args[1]):
                if path.parent != folder:
                    raise PermissionError(str(path))
            elif path in allowed:
                reads.add(path.name)
            elif not (str(path).startswith(("/root/autodl-tmp/envs/", "/usr/", "/dev/")) or
                      path.suffix in (".py", ".pyc", ".so")):
                raise PermissionError(str(path))

    sys.addaudithook(guard)
    start = time.monotonic()
    hist = input_file.read_bytes()
    token = int(sha(hist)[:8], 16)
    edges = edge_file.read_bytes() if args.model == "access" else b"[]"
    instance = Maneuver(json.loads(hist), args.seed, token, args.model, json.loads(edges))
    config = dict(seed=args.seed, input_sha=sha(hist), model=args.model, intervention=args.intervene,
                  token=token, edges_sha=sha(edges), gates=instance.gates, code_sha=code, noise_sha=sha(instance.r.tobytes()))
    key = json.dumps(config, sort_keys=True)
    a = np.zeros((N, len(instance.ids), T, 4), np.float64)
    if args.resume:
        with np.load(checkpoint, allow_pickle=False) as f:
            assert str(f["key"]) == key
            x = f["state"].copy()
            a[:,:,:40] = f["prefix"]
        begin = 40
    else:
        x, begin = instance.init(), 0
    for t in range(begin, T):
        x = instance.advance(x,t,args.intervene)
        assert np.isfinite(x).all()
        a[:,:,t] = x[:,:,:4]
        if t == 39:
            np.savez(checkpoint, state=x, prefix=a[:,:,:40], key=key)
    digests = [sha(b.tobytes()) for b in a.astype("float32")]
    assert len(set(digests)) == N
    receipt = dict(**config, resume=args.resume, from_step=begin, reads=sorted(reads),
                   shape=list(a.shape), trajectory_sha=sha(a.tobytes()), unique_float32=len(set(digests)),
                   step41_sha=sha(a[:,:,40].tobytes()), elapsed_s=time.monotonic()-start)
    prefix = "resume" if args.resume else "sample"
    np.savez(folder / (prefix+".npz"), states=a, ids=instance.ids)
    (folder / (prefix+".json")).write_text(json.dumps(receipt,indent=2)+"\n")
    print(prefix, args.model, args.seed, args.input.stem, a.shape, receipt["trajectory_sha"][:12],
          round(receipt["elapsed_s"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
