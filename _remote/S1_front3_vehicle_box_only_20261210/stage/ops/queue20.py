"""Queue and recover an exact 10K to 20K continuation without modifying the active 10K job."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from collections import Counter

from extend20_entry import ARCHIVE_SHA, EXTENSION, NATIVE, NATIVE_SHA, ORIGINAL, PREFIX_CONTRACT, compiler, load_bound
from run_front3 import ROOT, checkpoint, read, rows, sha, write

ENTRY = ROOT / "ops/extend20_entry.py"
NATIVE_QUEUE_SHA = "7911cf297fdd8ac030d811305515e95c65bc6a75609697669ad9fae3fe969ba1"
native = load_bound("validated_continuation_queue", ORIGINAL / "ops/run_continuation.py", NATIVE_QUEUE_SHA)
FILES = ("ops/extend20_entry.py", "ops/queue20.py", "review/compare_extension.py", "ops/run_front3.py",
         "review/export_holdout.py", "review/screen_geometry.py", "review/render_milestone.py", "review/paired_report.py")


def contract():
    assert sha(ROOT / "checks/front3_contract.json") == PREFIX_CONTRACT
    assert read(EXTENSION / "power_policy.json")["policy"] == "KEEP_ON"
    frozen = read(ROOT / "checks/front3_contract.json")["source_sha256"]
    actual = {name: sha(ROOT / name) for name in FILES}
    assert all(actual[n] == frozen[n] for n in actual.keys() & frozen.keys())
    assert frozen["code/train.py"] == sha(NATIVE) == NATIVE_SHA
    comp = compiler()
    comp.compile_main(NATIVE)
    comp.compile_main(NATIVE, 10100)
    return {"prefix_contract_sha256": PREFIX_CONTRACT, "target": 20000, "formal_added_updates": 10000,
            "start": "verified complete_010000.pt of this capture-frame vehicle box run, including Adam, sampler and RNG",
            "base_lr_horizon": 30000, "smoke": "separate exact-parent 605 iteration seconds, restore 10100 and replay 11 steps, full rendering",
            "comparison": "filtered 20000 against the same filtered 10000 on all 117 held-out images",
            "entry_change": "native formal maximum 10000 to 20000; engineering-only extra save at 10100",
            "original_entry_sha256": ARCHIVE_SHA, "original_queue_sha256": NATIVE_QUEUE_SHA, "files": actual}


def bind_parent(state):
    assert state["contract_sha256"] == PREFIX_CONTRACT and state["formal_optimizer_updates"] == 10000
    stages = state["stages"]
    init = read(Path(stages["formal_0_to_2k"]["run"]) / "capture_box_initialization.json")
    assert init["rows_after"] == 443079 and init["roads_retained"] == 15927
    run = Path(stages["formal_5k_to_10k"]["run"]).resolve(strict=True)
    assert run.is_relative_to(ROOT / "runs")
    p = checkpoint(run, 10000)
    assert str(p) == stages["formal_5k_to_10k"]["checkpoint"]
    parent = Path(state["paired_reports"]["10000"]).resolve(strict=True).parent
    assert parent.is_relative_to(run) and parent.name == "paired"
    review = read(parent / "trial/manifest.json")
    digest = read(p.with_suffix(".pt.json"))["sha256"]
    assert review["binding"]["step"] == 10000 and review["binding"]["source_checkpoint_sha256"] == digest
    assert read(parent / "paired_scores.json")["training_checkpoint"]["trial"] == digest and len(review["rows"]) == 117
    obj = {"path": str(p), "sha256": digest, "contract_sha256": PREFIX_CONTRACT,
           "filtered_10k_report": str(parent), "step": 10000}
    path = EXTENSION / ("parent_" + digest + ".json")
    if path.exists():
        assert read(path) == obj
    else:
        write(path, obj)
    return path, obj


def recover_point(previous, ten_sha):
    while previous:
        run = previous / "formal_10k_to_20k"
        ref = run / "continuation_entry.json"
        if ref.is_file() and read(ref)["ten_k_sha256"] == ten_sha:
            candidates = []
            for fn in [*run.glob("complete_*.pt.json"), *(run / "rolling").glob("step_*.pt.json")]:
                item = read(fn)
                p = fn.with_suffix("")
                if 10000 < item["step"] < 20000 and p.is_file() and p.stat().st_size == item["bytes"]:
                    candidates.append((item["step"], p, item["sha256"]))
            for step, p, digest in sorted(candidates, reverse=True):
                if sha(p) == digest:
                    return p, digest
        ancestor = read(previous / "state.json").get("resumed_attempt")
        previous = Path(ancestor) if ancestor else None
    return None


def finished_history(run, parent):
    end = 20000
    portions = []
    visited = set()
    while end > 10000:
        assert run not in visited and run.is_relative_to(ROOT / "runs")
        visited.add(run)
        entry = read(run / "continuation_entry.json")
        assert entry["ten_k_sha256"] == parent["sha256"] and entry["mode"] in ("formal", "formal-recovery")
        start = entry["start_step"]
        assert 10000 <= start < end
        part = [r for r in rows(run / "steps.jsonl") if start < r["step"] <= end]
        assert [r["step"] for r in part] == list(range(start + 1, end + 1))
        portions.append(part)
        p = Path(entry["resume"])
        if start == 10000:
            assert str(p) == parent["path"] and entry["resume_sha256"] == parent["sha256"]
        run = p.parent.parent if p.parent.name == "rolling" else p.parent
        end = start
    return [r for part in reversed(portions) for r in part]


class Continuation(native.Queue):
    def __init__(self, name, binding, parent, previous):
        self.binding = binding
        self.parent = parent
        self.previous = ROOT / "runs" / previous if previous else None
        super().__init__(name, previous)
        self.state.update(power_policy="KEEP_ON", power_actions=0, contract_sha256=PREFIX_CONTRACT,
                          extension_contract_sha256=sha(EXTENSION / "contract.json"))
        self.state.setdefault("paired_reports", {})

    def publish(self, phase, **kwargs):
        self.state.update(status=phase, updated_unix=time.time(), **kwargs)
        write(self.run / "state.json", self.state)
        write(EXTENSION / "state.json", self.state)

    def train(self, role, mode, until, options=()):
        return super().train(role, mode, until, [*options, "--binding", self.binding])

    def review(self, role, run, step):
        delivery = super().review(role, run, step)
        paired = delivery.parent / "paired"
        paired.mkdir(exist_ok=True)
        if not (paired / "index.html").is_file():
            self.execute(role + "_geometry", [ROOT / "review/screen_geometry.py", "--source-root", ROOT, "--run", run,
                         "--step", step, "--phase", "formal", "--output", paired / "geometry_trial.json"], run)
            self.execute(role + "_frames", [ROOT / "review/export_holdout.py", "--source", ROOT, "--run", run,
                         "--step", step, "--phase", "formal", "--output", paired / "trial"], run)
            self.execute(role + "_compare", [ROOT / "review/compare_extension.py", "--parent", self.parent["filtered_10k_report"],
                         "--output", paired, "--ten-k-sha", self.parent["sha256"], "--step", step], run, wait_slot=False)
        scores = read(paired / "paired_scores.json")
        assert scores["reference_step"] == 10000 and scores["step"] == step and len(scores["rows"]) == 117
        assert scores["training_checkpoint"]["control"] == self.parent["sha256"]
        if step == 20000:
            self.state["paired_reports"]["20000"] = str(paired / "index.html")
            self.publish("paired_20000_ready")
        return delivery

    def formal(self):
        saved = recover_point(self.previous, self.parent["sha256"]) if self.previous else None
        mode = "formal-recovery" if saved else "formal"
        opts = ["--resume", saved[0], "--resume-sha256", saved[1]] if saved else []
        run, proof = self.train("formal_10k_to_20k", mode, 20000, opts)
        history = finished_history(run, self.parent)
        assert proof["step"] == 20000 and len(history) == 10000
        assert all(r["raw"] % 5 != 4 and math.isfinite(r["loss"]) for r in history)
        counts = Counter(r["camera_name"] for r in history)
        assert set(counts) == native.CAMERAS
        self.review("formal_20k_review", run, 20000)
        self.publish("remote_20k_training_and_review_complete", worker_pid=None, active_run=None,
                     formal_optimizer_updates=20000, added_formal_optimizer_updates=len(history),
                     formal_camera_counts=counts, peak_reserved_mib=max(r["memory_reserved_mib"] for r in history))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt")
    p.add_argument("--recover-completed")
    p.add_argument("--seal", action="store_true")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    cfg = contract()
    path = EXTENSION / "contract.json"
    if args.seal and not path.exists():
        write(path, cfg)
    assert read(path) == cfg
    if args.seal or args.check_only:
        print("PASS_EXTENSION_PRECHECK", sha(path))
        return
    for key in (args.attempt, args.recover_completed):
        if key and not re.fullmatch(r"twenty_[a-zA-Z0-9_]+", key):
            p.error("Use a new twenty_ attempt name")
    if not args.attempt:
        p.error("--attempt is required")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", TMPDIR=str(ROOT / "tmp"))
    with (EXTENSION / "controller.lock").open("a") as lease, (ROOT / "run.lock").open("a") as native_lock:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / "runs" / args.attempt).exists():
            raise FileExistsError(args.attempt)
        state = {"status": "waiting_for_filtered_10k", "launcher_pid": os.getpid(), "worker_pid": None,
                 "attempt": str(ROOT / "runs" / args.attempt), "active_run": None,
                 "gpu": native.smi("--query-gpu=name,uuid,memory.total", "--format=csv,noheader"),
                 "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "power_policy": "KEEP_ON",
                 "power_actions": 0, "target_step": 20000, "contract_sha256": PREFIX_CONTRACT,
                 "extension_contract_sha256": sha(path), "updated_unix": time.time(), "paired_reports": {}}
        write(EXTENSION / "state.json", state)
        job = None
        try:
            while True:
                prefix = read(ROOT / "state.json")
                assert prefix["contract_sha256"] == PREFIX_CONTRACT
                if prefix["status"] == "remote_train_and_review_complete":
                    try:
                        fcntl.flock(native_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        break
                time.sleep(20)
            assert native.shutil.disk_usage(ROOT).free >= 12 * 2**30
            binding, parent = bind_parent(read(ROOT / "state.json"))
            native.ROOT = native.BASE = ROOT
            native.ENTRY = ENTRY
            native.PARENT, native.PARENT_SHA = Path(parent["path"]), parent["sha256"]
            job = Continuation(args.attempt, binding, parent, args.recover_completed)
            job.publish("starting_20k_from_filtered_10k")
            job.smoke()
            job.formal()
        except Exception as err:
            if job is None:
                write(EXTENSION / "state.json", dict(state, status="requires_recovery", error=repr(err), updated_unix=time.time()))
            else:
                job.publish("requires_recovery", worker_pid=None, error=repr(err))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
