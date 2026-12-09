"""Run HUGSIM-screened initialization through the native S1 stage sequence."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import traceback

from run_front3 import ROOT, Job, read, sha


CONTROL = ROOT.parent / "S1_front3_10k_20261209"
GEOMETRY = ROOT / "review/screen_geometry.py"
CAPTURE_FOCUS = ROOT / "review/capture_focus.py"
PREVIOUS_REVIEW = ROOT.parent / "S1_front3_capture_screen_20261210/runs/r1/formal_2k_to_5k/review/step_005000"


class ScreenedJob(Job):
    def train(self, name, method, phase, step, variant, resume=None, shared=False, seconds=0):
        run, proof = super().train(name, method, phase, step, variant, resume, shared, seconds)
        path = run / "initial_static_screen.json"
        native_path = run / "vetted_static_bootstrap.json"
        if resume:
            assert not path.exists() and not native_path.exists(), f"An exact resume cannot re-screen model state: {path}"
        else:
            receipt = read(path)
            native = read(native_path)
            counts = receipt["static_rows"]
            roads = receipt["observed_road_seed_rows"]
            assert receipt["step"] == receipt["optimizer_updates"] == 0
            assert counts["before"] == counts["after"] + counts["removed"]
            assert counts["removed"] == counts["size_only"] + counts["opacity_only"] + counts["size_and_opacity"]
            assert counts["before"] == self.bootstrap["static_rows"] and counts["after"] > 0
            assert roads["before"] == roads["after"] == roads["removed"] == 0
            assert native["status"] == "HUGSIM_STATIC_NATIVE_INITIALIZATION_VERIFIED" and native["step"] == 0
            assert native["source_ply_sha256"] == self.bootstrap["installed_static_ply_sha256"]
            assert native["static_rows_before_optional_screen"] == self.bootstrap["static_rows"]
            assert native["installed_rgb8_sha256"] == self.bootstrap["installed_rgb8_sha256"]
            assert all(receipt["thresholds"][key] == value for key, value in self.rule.items())
            screens = self.state.setdefault("initial_screens", {})
            screens[name] = {"path": str(path), "sha256": sha(path), "counts": counts,
                             "vetted_native": {"path": str(native_path), "sha256": sha(native_path)}}
            if name == "formal_0_to_2k":
                assert screens["smoke"]["sha256"] == sha(path), "Smoke and formal initialization differ"
                assert screens["smoke"]["vetted_native"]["sha256"] == sha(native_path)
            self.publish(name + "_verified_initial_screen")
        return run, proof

    def review(self, name, run, step, engineering=False):
        folder = super().review(name, run, step, engineering)
        if engineering:
            return folder
        control_state = read(CONTROL / "state.json")
        assert control_state["status"] == "remote_train_and_review_complete"
        assert control_state["contract_sha256"] == self.control_contract_sha256
        control_name = "formal_2k_to_5k" if step == 5000 else "formal_5k_to_10k"
        control_run = Path(control_state["stages"][control_name]["run"])
        geometry = {}
        for method, source_root, arm_run in (("screened", ROOT, run), ("control", CONTROL, control_run)):
            path = folder / f"geometry_{method}.json"
            if not path.exists() and step == 5000 and method == "control":
                archive = PREVIOUS_REVIEW / path.name
                control_metric = control_run / "review/step_005000/metrics.json"
                if archive.exists() and read(archive)["review_metrics_sha256"] == sha(control_metric):
                    shutil.copyfile(archive, path)
            if not path.exists():
                self.execute(f"{name}_geometry_{method}",
                             [GEOMETRY, "--run", arm_run, "--step", step, "--source-root", source_root, "--output", path], run)
            geometry[method] = {"path": str(path), "sha256": sha(path)}
        self.state.setdefault("screen_diagnostics", {})[str(step)] = geometry
        focus = {}
        for method, source_root, arm_run in (("screened", ROOT, run), ("control", CONTROL, control_run)):
            directory = folder / f"capture_focus_{method}"
            if not directory.exists() and step == 5000 and method == "control":
                archived = PREVIOUS_REVIEW / directory.name
                if (archived / "manifest.json").exists():
                    shutil.copytree(archived, directory)
            path = directory / "manifest.json"
            self.execute(f"{name}_capture_focus_{method}",
                         [CAPTURE_FOCUS, "--run", arm_run, "--step", step, "--source-root", source_root,
                          "--output", directory], run)
            focus[method] = {"path": str(path), "sha256": sha(path)}
        self.state.setdefault("capture_diagnostics", {})[str(step)] = focus
        self.publish(name + "_geometry_complete")
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--recover-completed")
    args = parser.parse_args()
    for label in (args.attempt, args.recover_completed):
        if label is not None and not label.replace("_", "").isalnum():
            parser.error("Use alphanumeric attempt names with optional underscores.")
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
        changes = contract["configuration_changes"]
        assert sha(Path(changes["front3_views"])) == changes["front3_views_sha256"]
        assert sha(ROOT / "inputs/points3d.ply") == contract["initialized_static_ply_sha256"]
        assert sha(Path(changes["initial_screen_witness_source_path"]) / "points3d.ply") == contract["witness_source_static_ply_sha256"]
        job = ScreenedJob(args.attempt)
        job.rule = contract["initial_static_screen"]
        job.bootstrap = contract["hugsim_static_bootstrap"]
        job.control_contract_sha256 = contract["reference_contract_sha256"]
        job.state["contract_sha256"] = sha(contract_path)
        if args.recover_completed:
            previous = read(ROOT / "runs" / args.recover_completed / "state.json")
            assert previous["contract_sha256"] == job.state["contract_sha256"]
            for name in ("stages", "smoke_receipt", "initial_screens", "screen_diagnostics", "capture_diagnostics"):
                if name in previous:
                    job.state[name] = previous[name]
            job.state["resumes_attempt"] = previous["attempt"]
            job.state["resumed_contract_sha256"] = previous["contract_sha256"]
        try:
            job.smoke()
            job.formal()
        except Exception as error:
            job.publish("requires_recovery", error=repr(error), worker_pid=None)
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
