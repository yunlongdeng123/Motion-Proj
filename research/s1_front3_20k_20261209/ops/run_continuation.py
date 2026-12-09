"""Queue, verify, and run the exact scene-065 S1 continuation."""

import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "S1_front3_10k_20261209"
PARENT = BASE / "runs/r1/formal_5k_to_10k/complete_010000.pt"
PARENT_SHA = "4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b"
ENTRY = ROOT / "train/continue_front3.py"
CAMERAS = {"CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=12).strip()


def checkpoint(run, step):
    path = run / f"complete_{step:06d}.pt"
    receipt = read(path.with_suffix(".pt.json"))
    assert receipt["step"] == step and receipt["bytes"] == path.stat().st_size, receipt
    assert receipt["sha256"] == sha(path), path
    return path, receipt


class Queue:
    def __init__(self, name, previous=None):
        self.run = ROOT / "runs" / name
        self.run.mkdir()
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.gpu = smi("--query-gpu=name,uuid,memory.total", "--format=csv,noheader")
        self.state = {
            "status": "queued",
            "launcher_pid": os.getpid(),
            "attempt": str(self.run),
            "boot_id": self.boot,
            "gpu": self.gpu,
            "parent": str(PARENT),
            "parent_sha256": PARENT_SHA,
            "entry_sha256": sha(ENTRY),
            "training_start_step": 10000,
            "target_step": 20000,
            "target_added_formal_updates": 10000,
            "power_actions": 0,
            "stages": {},
        }
        if previous:
            earlier = read(ROOT / "runs" / previous / "state.json")
            assert earlier["parent_sha256"] == PARENT_SHA, earlier
            assert earlier["entry_sha256"] == self.state["entry_sha256"], earlier
            self.state["stages"] = earlier["stages"]
            if "smoke_receipt" in earlier:
                self.state["smoke_receipt"] = earlier["smoke_receipt"]
            self.state["resumed_attempt"] = earlier["attempt"]

    def publish(self, phase, **kwargs):
        self.state.update(status=phase, updated_unix=time.time(), **kwargs)
        write(self.run / "state.json", self.state)
        write(ROOT / "state.json", self.state)

    def wait_slot(self, role):
        while True:
            assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == self.boot
            assert smi("--query-gpu=name,uuid,memory.total", "--format=csv,noheader") == self.gpu
            used = smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
            free = int(smi("--query-gpu=memory.free", "--format=csv,noheader,nounits").splitlines()[0])
            anonymous = int(dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())["anon"])
            limit = int(Path("/sys/fs/cgroup/memory.max").read_text().strip())
            self.publish("waiting_for_gpu_slot", next_stage=role, gpu_free_mib=free, gpu_processes=used,
                         anonymous_bytes=anonymous, worker_pid=None, active_run=None)
            if not used and free >= 20 * 1024 and limit - anonymous >= 24 * 2**30:
                return
            time.sleep(15)

    def execute(self, role, command, directory, wait_slot=True):
        if wait_slot:
            self.wait_slot(role)
        log = ROOT / "logs" / f"{self.run.name}_{role}.log"
        with log.open("xb") as stream:
            child = subprocess.Popen([sys.executable, "-u", *map(str, command)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            self.publish(role, worker_pid=child.pid, active_run=str(directory), active_log=str(log))
            result = child.wait()
        if result:
            raise RuntimeError(f"{role} exited with {result}; see {log}")
        self.state["worker_pid"] = None

    def train(self, role, mode, until, options=()):
        if role in self.state["stages"]:
            run = Path(self.state["stages"][role]["run"])
            proof = read(run / "finished.json")
            checkpoint(run, proof["step"])
            return run, proof
        run = self.run / role
        self.execute(role, [ENTRY, "--mode", mode, "--output", run, "--until", until, *options], run)
        proof = read(run / "finished.json")
        assert proof["step"] >= until and proof["counters"]["optimizer_updates"] == proof["step"], proof
        weights, receipt = checkpoint(run, proof["step"])
        self.state["stages"][role] = {
            "run": str(run), "step": proof["step"], "checkpoint": str(weights),
            "checkpoint_sha256": receipt["sha256"], "iteration_wall_seconds": proof["training_iteration_wall_seconds"],
        }
        self.publish(role + "_complete")
        return run, proof

    def review(self, role, run, step):
        if role in self.state["stages"]:
            return Path(self.state["stages"][role]["delivery"])
        self.execute(role, [BASE / "review/render_milestone.py", "--run", run,
                            "--step", step, "--phase", "formal"], run)
        folder = run / "review" / f"step_{step:06d}"
        metrics = read(folder / "metrics.json")
        assert metrics["step"] == step and metrics["heldout"]["count"] == 117 and len(metrics["probes"]) == 18, metrics
        pngs = sorted(folder.glob("*.png"))
        assert len(pngs) == 18, folder
        delivery = folder / "delivery.json"
        write(delivery, {
            "step": step,
            "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha(p)}
                      for p in [*pngs, folder / "metrics.json"]],
        })
        self.state["stages"][role] = {"step": step, "delivery": str(delivery),
                                      "checkpoint_sha256": metrics["checkpoint_sha256"]}
        self.publish(role + "_complete")
        return delivery

    def smoke(self):
        if "smoke_receipt" in self.state:
            saved = read(Path(self.state["smoke_receipt"]))
            assert saved["status"] == "PASS_EXACT_PARENT_SMOKE_AND_COLD_REPLAY", saved
            return
        smoke, proof = self.train("smoke", "smoke", 10111, ["--anchor", 10100, "--min-seconds", 605])
        assert proof["training_iteration_wall_seconds"] >= 600
        anchor, receipt = checkpoint(smoke, 10100)
        replay, _ = self.train("smoke_replay", "replay", 10111, ["--resume", anchor, "--resume-sha256", receipt["sha256"]])
        sys.path.insert(0, str(BASE / "ops"))
        from run_front3 import equal_saved_state

        self.publish("smoke_compare_full_state")
        exact = equal_saved_state(anchor, replay / "restore_probe_complete.pt")
        records = json_lines(smoke / "steps.jsonl")
        sampled = collections.Counter(x["camera_name"] for x in records)
        assert set(sampled) == CAMERAS
        assert all(x["raw"] % 5 != 4 and math.isfinite(x["loss"]) and x["shadow_active"] for x in records)
        expected = {x["step"]: x for x in records if 10100 < x["step"] <= 10111}
        residuals = []
        for x in json_lines(replay / "steps.jsonl"):
            reference = expected[x["step"]]
            for key in ("raw", "camera_name", "pose_timestamp", "time_shift"):
                assert x[key] == reference[key], (x["step"], key)
            residuals.append(abs(x["loss"] - reference["loss"]))
        assert len(residuals) == 11 and max(residuals) <= 0.002, residuals
        delivery = self.review("smoke_review", smoke, proof["step"])
        record = {
            "status": "PASS_EXACT_PARENT_SMOKE_AND_COLD_REPLAY",
            "parent_sha256": PARENT_SHA,
            "shadow_calendar": "formal",
            "step_10100_restored_tensor_array_and_leaf_counts": exact,
            "replay_10101_to_10111_max_loss_abs": max(residuals),
            "sampled_views_by_camera": sampled,
            "smoke_and_replay_updates": len(records) + len(residuals),
            "training_iteration_wall_seconds": proof["training_iteration_wall_seconds"],
            "training_cuda_event_seconds": proof["training_cuda_event_seconds"],
            "peak_reserved_mib": max(x["memory_reserved_mib"] for x in records),
            "evaluation": str(delivery),
            "formal_added_optimizer_updates": 0,
        }
        path = self.run / "smoke_passed.json"
        write(path, record)
        self.publish("smoke_passed", smoke_receipt=str(path))

    def formal(self):
        run, proof = self.train("formal_10k_to_20k", "formal", 20000)
        history = json_lines(run / "steps.jsonl")
        assert [x["step"] for x in history] == list(range(10001, 20001))
        assert all(x["raw"] % 5 != 4 and math.isfinite(x["loss"]) for x in history)
        assert proof["step"] == 20000
        self.review("formal_20k_review", run, 20000)
        self.publish("remote_20k_training_and_review_complete", worker_pid=None, active_run=None,
                     added_formal_optimizer_updates=len(history),
                     formal_camera_counts=collections.Counter(x["camera_name"] for x in history),
                     peak_reserved_mib=max(x["memory_reserved_mib"] for x in history))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--recover-completed")
    args = parser.parse_args()
    for name in (args.attempt, args.recover_completed):
        if name and not name.replace("_", "").isalnum():
            parser.error("Use only alphanumeric attempt names and underscores.")
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      TMPDIR=str(ROOT / "tmp"), PYTHONDONTWRITEBYTECODE="1")
    with (ROOT / "run.lock").open("a") as lock, (BASE / "run.lock").open("a") as parent_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = Queue(args.attempt, args.recover_completed)
        job.publish("queued")
        try:
            assert shutil.disk_usage(ROOT).free >= 16 * 2**30
            _, receipt = checkpoint(PARENT.parent, 10000)
            assert receipt["sha256"] == PARENT_SHA
            job.smoke()
            job.formal()
        except Exception as error:
            job.publish("requires_recovery", error=repr(error), worker_pid=None)
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
