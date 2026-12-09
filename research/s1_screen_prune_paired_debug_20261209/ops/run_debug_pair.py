"""Run and evaluate the short, source-bound screen-prune comparison."""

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
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "S1_front3_10k_20261209"
OLD = ROOT.parent / "S1_front3_20k_20261209"
CONTROL = OLD / "runs/r2_after_reconnect/smoke"
PARENT = BASE / "runs/r1/formal_5k_to_10k/complete_010000.pt"
PARENT_SHA = "4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b"
PATCH_PATH = Path("engine/scene/gaussian_model.py")
ORIGINAL_SHA = "2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6"
PATCHED_SHA = "c62e064fb738ba7a78949833c852638a791a7d67758eb0658c4ec0a223460a54"
SAMPLE_KEYS = ("step", "raw", "camera_name", "observation_id", "pose_timestamp", "time_shift")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint(run, step):
    target = run / f"complete_{step:06d}.pt"
    receipt = read(target.with_suffix(".pt.json"))
    assert receipt["step"] == step and target.stat().st_size == receipt["bytes"] and sha(target) == receipt["sha256"]
    return target, receipt["sha256"]


def history(run, stop):
    with (run / "steps.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    assert [x["step"] for x in rows] == list(range(10001, stop + 1))
    assert all(math.isfinite(x["loss"]) and x["shadow_active"] and x["raw"] % 5 != 4 for x in rows)
    return rows


class Pair:
    def __init__(self, label):
        self.attempt = ROOT / "runs" / label
        self.attempt.mkdir()
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.gpu = self.smi("--query-gpu=uuid,name,memory.total")
        self.state = {"attempt": str(self.attempt), "controller_pid": os.getpid(), "worker_pid": None,
                      "boot_id": self.boot, "gpu": self.gpu, "formal_20k_updates": 0, "power_actions": 0}

    def publish(self, status, **more):
        self.state.update(status=status, updated_unix=time.time(), **more)
        write(self.attempt / "state.json", self.state)
        write(ROOT / "state.json", self.state)

    def smi(self, query):
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=12,
        ).strip()

    def wait_slot(self, stage):
        while True:
            assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == self.boot
            assert self.smi("--query-gpu=uuid,name,memory.total") == self.gpu
            free = int(self.smi("--query-gpu=memory.free").splitlines()[0])
            memory = Path("/sys/fs/cgroup")
            anon = int(dict(line.split() for line in (memory / "memory.stat").read_text().splitlines())["anon"])
            limit = int((memory / "memory.max").read_text().strip())
            if free >= 19 * 1024 and limit - anon >= 20 * 2**30:
                return
            self.publish("waiting_for_gpu_slot", next_stage=stage, gpu_free_mib=free,
                         gpu_processes=self.smi("--query-compute-apps=pid,used_memory"), anonymous_bytes=anon)
            time.sleep(12)

    def execute(self, stage, command, active_run):
        self.wait_slot(stage)
        log = ROOT / "logs" / f"{self.attempt.name}_{stage}.log"
        with log.open("xb") as stream:
            child = subprocess.Popen([sys.executable, "-B", "-u", *map(str, command)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            self.publish(stage, worker_pid=child.pid, active_run=str(active_run), active_log=str(log))
            code = child.wait()
        self.state["worker_pid"] = None
        if code:
            raise RuntimeError(f"{stage} exited with status {code}. See {log}")

    def pair(self, reuse=None):
        self.publish("verify_control")
        stop = read(CONTROL / "finished.json")["step"]
        entry = read(CONTROL / "continuation_entry.json")
        assert entry["mode"] == "smoke" and entry["start_step"] == 10000 and entry["resume_sha256"] == PARENT_SHA
        assert entry["native_phase"] == "formal" and entry["anchor_step"] == 10100
        assert read(CONTROL / "finished.json")["training_iteration_wall_seconds"] >= 600
        assert 10100 < stop < 11000 and sha(PARENT) == PARENT_SHA
        parent_size = PARENT.stat().st_size
        assert parent_size == read(PARENT.with_suffix(".pt.json"))["bytes"]
        source = ROOT / "source"
        assert sha(BASE / PATCH_PATH) == ORIGINAL_SHA and sha(source / PATCH_PATH) == PATCHED_SHA
        prepared = read(source / "debug_source_receipt.json")
        assert prepared["status"] == "ISOLATED_SCREEN_DEBUG_SOURCE_VERIFIED"
        assert prepared["parent_sha256"] == PARENT_SHA and prepared["patched_engine_sha256"] == PATCHED_SHA
        _, anchor_sha = checkpoint(CONTROL, 10100)
        control_weights, control_sha = checkpoint(CONTROL, stop)
        control = history(CONTROL, stop)
        self.publish("pair_frozen", paired_endpoint_step=stop, paired_updates_each=len(control),
                     parent_checkpoint_sha256=PARENT_SHA, original_10100_sha256=anchor_sha)

        if reuse:
            patched_run = reuse.resolve(strict=True)
            assert patched_run.is_relative_to(ROOT / "runs")
        else:
            patched_run = self.attempt / "patched"
            self.execute("patched_training", [
                ROOT / "ops/train_debug.py", "train", "--runtime", source,
                "--output", patched_run, "--until", stop,
            ], patched_run)
        assert read(patched_run / "finished.json")["step"] == stop
        paired = history(patched_run, stop)
        assert [[x[k] for k in SAMPLE_KEYS] for x in control] == [[x[k] for k in SAMPLE_KEYS] for x in paired]
        patched_weights, patched_sha = checkpoint(patched_run, stop)
        _, patched_anchor_sha = checkpoint(patched_run, 10100)
        self.publish("paired_training_complete", matched_samples=len(paired))
        runs = {}
        for arm, run, weights, digest, runtime in (
            ("control", CONTROL, control_weights, control_sha, BASE),
            ("patched", patched_run, patched_weights, patched_sha, source),
        ):
            save = self.attempt / "review" / arm
            diag = self.attempt / "diagnosis" / arm
            self.execute(f"evaluate_{arm}", [
                ROOT / "review/evaluate_pair_arm.py", "--source-root", runtime,
                "--checkpoint", weights, "--step", stop, "--review", save, "--diagnosis", diag,
            ], run)
            rendered = read(save / "metrics.json")
            attribution = read(diag / "manifest.json")
            assert rendered["checkpoint_sha256"] == attribution["checkpoint_sha256"] == digest
            assert rendered["heldout"]["count"] == 117 and len(rendered["probes"]) == 18
            runs[arm] = {"checkpoint_sha256": digest, "run": str(run), "review": str(save), "diagnosis": str(diag)}

        result = {
            "status": "PAIR_SCREEN_PRUNE_DEBUG_COMPLETE",
            "shared_parent_step": 10000,
            "shared_parent_sha256": PARENT_SHA,
            "paired_endpoint_step": stop,
            "paired_updates_each": len(paired),
            "endpoint_rule": "natural endpoint of preexisting unmodified minimum-time engineering smoke, before any image interpretation",
            "source_patch": {"path": PATCH_PATH.as_posix(), "original_sha256": ORIGINAL_SHA, "patched_sha256": PATCHED_SHA},
            "matched_sampler_fields": list(SAMPLE_KEYS),
            "matched_sampler_rows": len(paired),
            "anchor_10100": {"control_sha256": anchor_sha, "patched_sha256": patched_anchor_sha},
            "holdout_fitting_excluded": True,
            "runs": runs,
            "formal_20k_updates": 0,
            "power_actions": 0,
        }
        receipt = self.attempt / "pair_receipt.json"
        write(receipt, result)
        return self.package(receipt, runs)

    def package(self, receipt, runs):
        paths = {"pair_receipt.json": receipt}
        for arm, info in runs.items():
            review = Path(info["review"])
            digest_map = {x["image"]: x["sha256"] for x in read(review / "metrics.json")["probes"]}
            paths[f"{arm}/metrics.json"] = review / "metrics.json"
            for name, digest in digest_map.items():
                target = review / name
                assert target.resolve().is_relative_to(review) and sha(target) == digest
                paths[f"{arm}/{name}"] = target
            diag = Path(info["diagnosis"])
            examined = read(diag / "manifest.json")
            chosen = {"039_CAM_FRONT_LEFT/components.png", "039_CAM_FRONT_LEFT/suppression.png"}
            for row in examined["files"]:
                name = row["path"]
                if name.endswith("/evidence.json") or name in chosen:
                    target = diag / name
                    assert target.resolve().is_relative_to(diag) and sha(target) == row["sha256"]
                    paths[f"diagnosis/{arm}/{name}"] = target
            for name in ("restore.json", "manifest.json"):
                paths[f"diagnosis/{arm}/{name}"] = diag / name
        manifest = []
        archive_path = ROOT / "release" / f"{self.attempt.name}_selected.zip"
        with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in sorted(paths.items()):
                assert path.suffix in {".json", ".png"} and 0 < path.stat().st_size <= 4 * (1 << 20)
                archive.write(path, name)
                manifest.append({"path": name, "bytes": path.stat().st_size, "sha256": sha(path)})
            archive.writestr("selected_manifest.json", json.dumps(manifest, indent=2) + "\n")
        return {
            "archive": str(archive_path), "sha256": sha(archive_path),
            "bytes": archive_path.stat().st_size, "checked_files": len(manifest), "receipt": str(receipt),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--reuse-patched", type=Path)
    options = parser.parse_args()
    if not options.attempt.replace("_", "").isalnum():
        parser.error("Use an alphanumeric attempt name and underscores.")
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      TMPDIR=str(ROOT / "tmp"), PYTHONDONTWRITEBYTECODE="1")
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert shutil.disk_usage(ROOT).free >= 12 * 2**30
        pair = Pair(options.attempt)
        try:
            result = pair.pair(options.reuse_patched)
            pair.publish("pair_complete", delivery=result, worker_pid=None, active_run=None)
        except Exception as exc:
            pair.publish("requires_recovery", worker_pid=None, error=repr(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
