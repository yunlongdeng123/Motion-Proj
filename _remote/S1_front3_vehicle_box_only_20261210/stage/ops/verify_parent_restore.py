"""Check the 10K source and the extension's saved pre-update probe entirely on the remote CPU."""
import argparse
import os
from pathlib import Path

from run_front3 import ROOT, equal_saved_state, read, sha, write


def check(role, attempt):
    extension = read(ROOT / "extension20/state.json")
    base = Path(extension["parent"]).resolve(strict=True)
    run = (ROOT / "runs" / attempt / role).resolve(strict=True)
    assert run.parent.parent == ROOT / "runs" and run.parent.name.startswith("twenty_")
    entry = read(run / "continuation_entry.json")
    assert role in ("smoke", "formal_10k_to_20k") and entry["start_step"] == 10000
    assert entry["mode"] == ("smoke" if role == "smoke" else "formal")
    assert base == Path(entry["resume"]).resolve(strict=True)
    probe = run / "restore_probe_complete.pt"
    files = {}
    for name, path in (("parent", base), ("restored", probe)):
        meta = read(path.with_suffix(".pt.json"))
        assert meta["step"] == 10000 and meta["method"] == "SH"
        assert meta["bytes"] == path.stat().st_size and sha(path) == meta["sha256"]
        files[name] = meta["sha256"]
    assert files["parent"] == extension["parent_sha256"] == entry["ten_k_sha256"]
    counts = equal_saved_state(base, probe)
    import torch
    assert not torch.cuda.is_initialized()
    proof = {"status": "PASS_EXACT_10000_STATE_BEFORE_FIRST_UPDATE", "role": role, "attempt": attempt,
             "checkpoint_sha256": files, "identical_saved_fields": counts, "optimizer_updates_added": 0}
    write(ROOT / "checks" / f"extension_{attempt}_{role}_parent_restore.json", proof)
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("smoke", "formal_10k_to_20k"), required=True)
    p.add_argument("--attempt", default="twenty_r1")
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    check(args.role, args.attempt)
