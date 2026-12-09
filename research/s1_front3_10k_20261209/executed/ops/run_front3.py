"""Run and verify the isolated scene-065 three-camera S1 training."""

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
TRAIN = ROOT / "code/train.py"
REVIEW = ROOT / "review/render_milestone.py"
CAMERAS = {"CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest_stream(stream)


def digest_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def checkpoint(run, step):
    path = run / f"complete_{step:06d}.pt"
    receipt = read(path.with_suffix(".pt.json"))
    assert receipt["step"] == step and receipt["bytes"] == path.stat().st_size, receipt
    assert receipt["sha256"] == sha(path), path
    return path


def equal_saved_state(before, after):
    sys.path[:0] = [str(ROOT / part) for part in ("code", "base_code", "engine")]
    import numpy as np
    import torch
    from checkpoint import load

    counts = collections.Counter()

    def compare(a, b, key):
        if torch.is_tensor(a):
            assert torch.equal(a, b), key
            counts["tensors"] += 1
        elif isinstance(a, np.ndarray):
            assert np.array_equal(a, b), key
            counts["arrays"] += 1
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), key
            for name in a:
                compare(a[name], b[name], f"{key}.{name}")
        elif isinstance(a, (tuple, list)):
            assert type(a) is type(b) and len(a) == len(b), key
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{key}[{index}]")
        else:
            assert a == b, key
            counts["leaves"] += 1

    compare(load(before), load(after), "checkpoint")
    return dict(counts)


class Job:
    def __init__(self, attempt):
        self.attempt = ROOT / "runs" / attempt
        self.attempt.mkdir()
        self.state = {
            "pid": os.getpid(),
            "attempt": str(self.attempt),
            "target_step": 10000,
            "review_steps": [5000, 10000],
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "stages": {},
            "power_actions": 0,
        }

    def publish(self, status, **extra):
        self.state.update(status=status, updated_unix=time.time(), **extra)
        write(self.attempt / "state.json", self.state)
        write(ROOT / "state.json", self.state)

    def execute(self, name, command, run):
        log = ROOT / "logs" / f"{self.attempt.name}_{name}.log"
        with log.open("xb") as stream:
            process = subprocess.Popen(
                [sys.executable, *map(str, command)],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            self.publish(name, worker_pid=process.pid, active_run=str(run), active_log=str(log))
            result = process.wait()
        self.state["worker_pid"] = None
        if result:
            raise RuntimeError(f"{name} exited with {result}. Log: {log}")

    def train(self, name, method, phase, step, variant, resume=None, shared=False, seconds=0):
        completed = self.state["stages"].get(name)
        if completed:
            run = Path(completed["run"])
            proof = read(run / "finished.json")
            assert checkpoint(run, proof["step"]) == Path(completed["checkpoint"])
            return run, proof
        run = self.attempt / name
        arguments = [
            TRAIN, "--method", method, "--phase", phase, "--until", step, "--output", run,
            "--shadow-geometry", "R", "--shadow-objective", variant, "--checkpoint-only",
        ]
        if resume:
            arguments += ["--resume", resume]
        if shared:
            arguments += ["--shared"]
        if seconds:
            arguments += ["--min-seconds", seconds]
        self.execute(name, arguments, run)
        proof = read(run / "finished.json")
        assert proof["step"] == step or (seconds and proof["step"] >= step), proof
        assert proof["counters"]["optimizer_updates"] == proof["step"], proof
        assert proof["counters"]["smoke"] == (phase in {"smoke", "replay"}), proof
        self.state["stages"][name] = {
            "run": str(run),
            "completed_step": proof["step"],
            "checkpoint": str(checkpoint(run, proof["step"])),
            "wall_seconds": proof["wall_seconds"],
        }
        self.publish(name + "_complete")
        return run, proof

    def review(self, name, run, step, engineering=False):
        completed = self.state["stages"].get(name)
        if completed:
            delivery = Path(completed["delivery"])
            assert read(delivery)["step"] == step
            return delivery.parent
        args = [REVIEW, "--run", run, "--step", step]
        if engineering:
            args += ["--phase", engineering, "--only-probes"]
        self.execute(name, args, run)
        folder = run / "review" / f"step_{step:06d}"
        pngs = sorted(folder.glob("*.png"))
        assert len(pngs) == 18 and (folder / "metrics.json").is_file(), folder
        files = pngs + [folder / "metrics.json"]
        write(folder / "delivery.json", {
            "step": step,
            "files": [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha(path)} for path in files],
        })
        self.state["stages"][name] = {"step": step, "delivery": str(folder / "delivery.json")}
        self.publish(name + "_complete")
        return folder

    def smoke(self):
        if self.state.get("smoke_receipt"):
            assert read(Path(self.state["smoke_receipt"]))["status"] == "PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW"
            return
        run, proof = self.train("smoke", "SH", "smoke", 611, "domain", seconds=600)
        history = rows(run / "steps.jsonl")
        sampled = collections.Counter(row["camera_name"] for row in history)
        assert set(sampled) == CAMERAS and all(row["raw"] % 5 != 4 for row in history), sampled
        assert all(math.isfinite(row["loss"]) for row in history)
        assert proof["training_iteration_wall_seconds"] >= 600, proof
        anchor = checkpoint(run, 600)
        replay, _ = self.train("smoke_replay", "SH", "replay", 611, "domain", resume=anchor)
        self.publish("smoke_check_restore")
        exact = equal_saved_state(anchor, replay / "restore_probe_complete.pt")
        expected = {row["step"]: row for row in history if 600 < row["step"] <= 611}
        differences = {}
        for row in rows(replay / "steps.jsonl"):
            other = expected[row["step"]]
            assert (row["camera_name"], row["raw"]) == (other["camera_name"], other["raw"])
            differences[row["step"]] = abs(row["loss"] - other["loss"])
        assert len(differences) == 11 and max(differences.values()) <= 0.002, differences
        evaluation = self.review("smoke_review", run, proof["step"], "smoke")
        record = {
            "status": "PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW",
            "checkpoint_step": 600,
            "replay_through_step": 611,
            "exact_restored_fields": exact,
            "replay_loss_absolute_differences": differences,
            "training_camera_counts": sampled,
            "engineering_optimizer_updates": proof["step"] + 11,
            "training_cuda_event_seconds": proof["training_cuda_event_seconds"],
            "training_iteration_wall_seconds": proof["training_iteration_wall_seconds"],
            "peak_allocated_mib": max(row["memory_peak_mib"] for row in history),
            "peak_reserved_mib": max(row["memory_reserved_mib"] for row in history),
            "review": str(evaluation),
            "formal_optimizer_updates": 0,
        }
        write(self.attempt / "smoke_passed.json", record)
        self.publish("smoke_passed", smoke_receipt=str(self.attempt / "smoke_passed.json"))

    def formal(self):
        assert read(Path(self.state["smoke_receipt"]))["status"] == "PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW"
        warmup, _ = self.train("formal_0_to_2k", "R", "warmup", 2000, "legacy")
        early, _ = self.train("formal_2k_to_5k", "SH", "formal", 5000, "domain", checkpoint(warmup, 2000), shared=True)
        self.review("formal_5k_review", early, 5000)
        final, _ = self.train("formal_5k_to_10k", "SH", "formal", 10000, "domain", checkpoint(early, 5000))
        self.review("formal_10k_review", final, 10000)
        formal = [row for run in (warmup, early, final) for row in rows(run / "steps.jsonl")]
        assert [row["step"] for row in formal] == list(range(1, 10001))
        assert all(math.isfinite(row["loss"]) and row["raw"] % 5 != 4 for row in formal)
        counts = collections.Counter(row["camera_name"] for row in formal)
        assert set(counts) == CAMERAS
        self.publish(
            "remote_train_and_review_complete",
            worker_pid=None,
            active_run=None,
            formal_optimizer_updates=len(formal),
            formal_camera_counts=counts,
            peak_allocated_mib=max(row["memory_peak_mib"] for row in formal),
            peak_reserved_mib=max(row["memory_reserved_mib"] for row in formal),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--recover-completed", help="Reuse verified completed stages from an earlier attempt")
    args = parser.parse_args()
    if not args.attempt.replace("_", "").isalnum():
        parser.error("Use an alphanumeric attempt name.")
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TMPDIR=str(ROOT / "tmp"))
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(ROOT).free < 12 * (1 << 30):
            raise RuntimeError("Less than 12 GiB for local checkpoints and evaluation.")
        contract_path = ROOT / "checks/front3_contract.json"
        contract = read(contract_path)
        for name, digest in contract["source_sha256"].items():
            if sha(ROOT / name) != digest:
                raise ValueError(f"Sealed training input changed: {name}")
        assert sha(Path(contract["configuration_changes"]["front3_views"])) == contract["configuration_changes"]["front3_views_sha256"]
        job = Job(args.attempt)
        job.state["contract_sha256"] = sha(contract_path)
        if args.recover_completed:
            assert args.recover_completed.replace("_", "").isalnum()
            previous = read(ROOT / "runs" / args.recover_completed / "state.json")
            assert previous["contract_sha256"] == job.state["contract_sha256"]
            job.state["stages"] = previous["stages"]
            job.state["resumes_attempt"] = previous["attempt"]
            if previous.get("smoke_receipt"):
                job.state["smoke_receipt"] = previous["smoke_receipt"]
        try:
            job.smoke()
            job.formal()
        except Exception as exc:
            job.publish("requires_recovery", error=repr(exc), worker_pid=None)
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
