"""Publish the experiment's small code and report files, without touching the working index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

STAGE = Path(__file__).resolve().parents[1]
NAME = STAGE.parent.name
WORK = STAGE.parents[2]
REPORT = WORK / "deliverables/research" / NAME
DB = Path("D:/worldsim_artifacts/S1_front3_hugsim_screen_20261210/git_publication/checkout")
BASE = "9823691e0653c43efbb8e5ea39931b45c8c07ac5"
BRANCH = "refs/heads/research/s1-front3-vehicle-box-only-20261210"
DOCS = ("index.html", "capture_boxes.json", "native_selection.json", "cpu_prune.json", "depth_support.json",
        "front3_contract.json", "cpu_entrypoints.json", "gpu_launch.json", "browser_preflight.json",
        "extension_contract.json", "extension20_cpu.json", "power_policy.json", "formal_start.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("launch", "queued20", "5k", "10k", "20k"), required=True)
    args = parser.parse_args()
    stage = args.stage
    files = {}
    for path in sorted(STAGE.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".sh"):
            files[path.relative_to(WORK).as_posix()] = path.read_bytes()
    def add(path):
        files[path.relative_to(WORK).as_posix()] = path.read_bytes()
    for name in DOCS:
        add(REPORT / name)
    if stage != "launch":
        add(REPORT / "smoke_passed.json")
    endings = {"launch": (), "queued20": (), "5k": (5000,), "10k": (5000, 10000), "20k": (5000, 10000, 20000)}
    for step in endings[stage]:
        folder = REPORT / f"step_{step:06d}"
        for name in ("index.html", "paired_scores.json", "browser_validation.json", "geometry_control.json", "geometry_trial.json", "delivery_analysis.json"):
            add(folder / name)
    color_audit = REPORT / "step_020000/full_frame_magenta.json"
    if stage == "20k" and color_audit.is_file():
        add(color_audit)
    # Git stores a timestamped snapshot. The local working page continues to update.
    for name in ("progress.js", "remote_state.json", "extension_state.json"):
        add(REPORT / name)
    if stage in ("10k", "20k"):
        assert json.loads(files[(REPORT / "remote_state.json").relative_to(WORK).as_posix()])["formal_optimizer_updates"] == 10000
    if stage == "20k":
        assert json.loads((REPORT / "extension_state.json").read_bytes())["formal_optimizer_updates"] == 20000
        add(REPORT / "extension_smoke.json")
        for report in sorted(REPORT.glob("extension_twenty_*_parent_restore.json")):
            record = json.loads(report.read_bytes())
            assert record["status"] == "PASS_EXACT_10000_STATE_BEFORE_FIRST_UPDATE"
            add(report)
    assert all(0 < len(v) <= 4194304 for v in files.values())
    with tempfile.TemporaryDirectory(prefix="isolated-index-", dir=Path("D:/worldsim_artifacts") / NAME) as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index"), "GIT_NO_LAZY_FETCH": "1"}
        def git(*args, data=None):
            p = subprocess.run(["git", "-C", str(DB), *args], input=data, capture_output=True, env=env, timeout=150)
            if p.returncode:
                raise RuntimeError("Git failed: " + p.stderr.decode(errors="replace")[-1800:])
            return p.stdout
        head = git("ls-remote", "--heads", "origin", BRANCH).split()
        previous = head[0].decode() if head else BASE
        if previous != BASE:
            git("merge-base", "--is-ancestor", BASE, previous)
            git("cat-file", "-e", previous + ":" + (REPORT / "gpu_launch.json").relative_to(WORK).as_posix())
        git("read-tree", previous)
        items = []
        for name, body in files.items():
            blob = git("hash-object", "-w", "--stdin", data=body).decode().strip()
            mode = "100755" if name.endswith("/start_gpu.sh") else "100644"
            items.append(f"{mode} {blob}\t{name}\n")
        git("update-index", "--index-info", data="".join(items).encode("utf8"))
        tree = git("write-tree", "--missing-ok").decode().strip()
        if tree == git("rev-parse", previous + "^{tree}").decode().strip():
            commit = previous
        else:
            commit = git("commit-tree", tree, "-p", previous, "-m", "S1 capture-frame vehicle box ablation " + stage).decode().strip()
        changed = git("diff-tree", "--no-renames", "--no-commit-id", "--name-only", "-r", "-z", previous, commit).decode().split("\0")
        assert set(changed) - {""} <= files.keys()
        for name, body in files.items():
            assert git("cat-file", "blob", f"{commit}:{name}") == body, name
        git("push", "origin", commit + ":" + BRANCH)
        assert git("ls-remote", "--heads", "origin", BRANCH).split()[0].decode() == commit
    result = {"status": "PUSHED_AND_VERIFIED", "stage": stage, "branch": BRANCH.removeprefix("refs/heads/"),
              "commit": commit, "parent_at_publication": previous, "verified_blobs": len(files),
              "manifest_sha256": hashlib.sha256("\n".join(k + ":" + hashlib.sha256(files[k]).hexdigest() for k in sorted(files)).encode()).hexdigest(),
              "media": "D:/worldsim_artifacts/" + NAME + "; per-file image hashes are verified separately for milestone delivery."}
    (REPORT / ("git_" + stage + ".json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
