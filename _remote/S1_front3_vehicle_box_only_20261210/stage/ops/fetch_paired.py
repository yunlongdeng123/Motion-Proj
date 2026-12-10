"""Mirror verified 5K, 10K and 20K images to D: and update the local report."""
import argparse
from datetime import datetime
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from datetime import timedelta, timezone

from PIL import Image

STAGE = Path(__file__).resolve().parents[1]
NAME = STAGE.parent.name
REPORT = STAGE.parents[2] / "deliverables/research" / NAME
MEDIA = Path("D:/worldsim_artifacts") / NAME
ROOT = PurePosixPath("/root/autodl-tmp/_wsjob") / NAME
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "wm-vgpu-1011"]
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
VIEWS = {(r, c) for r in range(4, 199, 5) for c in CAMERAS}
STATES = {
    "smoke_r_2000": "GPU 短程验证 · 训练至 2K",
    "smoke_r_replay": "GPU 短程验证 · 冷恢复与重放",
    "smoke_native_shared_transition": "GPU 短程验证 · 训练阶段切换",
    "smoke_native_review": "GPU 短程验证 · 原机位渲染",
    "smoke_passed": "GPU 短程验证通过",
    "formal_0_to_2k": "正式训练 · 0 至 2K", "formal_2k_to_5k": "正式训练 · 2K 至 5K",
    "formal_5k_to_10k": "正式训练 · 5K 至 10K",
    "waiting_for_filtered_10k": "等待本次车辆框版 10K 检查点",
    "starting_20k_from_filtered_10k": "接续本次 10K 完整状态",
    "formal_10k_to_20k": "正式续训 · 10K 至 20K",
    "remote_20k_training_and_review_complete": "20K 训练与逐帧渲染完成",
    "remote_train_and_review_complete": "正式训练与逐帧渲染完成",
    "requires_recovery": "本次运行中断",
}


def digest(data):
    return sha256(data).hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + "." + str(os.getpid()) + ".tmp")
    temp.write_bytes(payload)
    temp.replace(path)


def emit(path, value):
    write(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8"))


def bounded_path(path):
    p = PurePosixPath(path)
    if not p.is_relative_to(ROOT) or ".." in p.parts or not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(p)):
        raise ValueError("Unexpected remote path")
    return str(p)


def read_remote(path, optional=False):
    name = bounded_path(path)
    suffix = PurePosixPath(path).suffix
    if suffix not in (".json", ".html"):
        raise ValueError("Expected JSON or HTML")
    result = subprocess.run([*SSH, f"test -f {name} || exit 44; test $(stat -c %s {name}) -lt 4194304 && cat -- {name}"],
                            capture_output=True, timeout=50)
    if result.returncode == 44 and optional:
        return None
    result.check_returncode()
    return result.stdout


def local_html_check(folder, data):
    from playwright.sync_api import sync_playwright
    chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page()
        page.on("pageerror", lambda err: errors.append(str(err)))
        for width in (1440, 780, 375):
            page.set_viewport_size({"width": width, "height": 900})
            page.goto((folder / "index.html").as_uri())
            assert page.locator("#groups tr").count() == 4
            assert page.locator("#raw option").count() == 39
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            for x in data["rows"]:
                page.select_option("#raw", str(x["raw"]))
                page.select_option("#cam", x["camera"])
                page.evaluate("""async () => {await Promise.all(['actual','control','trial'].map(id=>document.getElementById(id).decode()))}""")
                src = page.evaluate("""() => Object.fromEntries(['actual','control','trial'].map(id=>{let el=document.getElementById(id);return [id,[el.getAttribute('src'),el.naturalWidth,el.naturalHeight]]}))""")
                assert all(src[k] == [x[k], 480, 320] for k in src)
                assert page.locator("#scores").inner_text().find("dB") > 0
                if x["control_region"] is not None:
                    assert "MAE" in page.locator("#region").inner_text()
        browser.close()
    assert not errors, errors
    return {"widths": [1440, 780, 375], "views_per_width": len(data["rows"]), "rgb_per_view": 3}


def get_pictures(remote, dest, expected):
    missing = [n for n, sha in expected.items() if not (dest / n).is_file() or digest((dest / n).read_bytes()) != sha]
    if missing:
        # Each requested member is an explicit canonical PNG name and is verified before writing.
        names = "\n".join(missing) + "\n"
        cmd = f"cd {bounded_path(remote)} && tar -cf - --no-recursion --verbatim-files-from -T -"
        with subprocess.Popen([*SSH, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            proc.stdin.write(names.encode("ascii"))
            proc.stdin.close()
            seen = set()
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                    for item in tar:
                        if item.name not in expected or item.name in seen or not item.isfile() or not 0 < item.size < 1048576:
                            raise ValueError("Unexpected archive member")
                        blob = tar.extractfile(item).read()
                        assert digest(blob) == expected[item.name] and len(blob) == item.size
                        with Image.open(io.BytesIO(blob)) as img:
                            assert img.format == "PNG" and img.mode == "RGB" and img.size == (480, 320)
                            img.load()
                        write(dest / item.name, blob)
                        seen.add(item.name)
                proc.stdout.read()
                if proc.wait(timeout=60) != 0 or seen != set(missing):
                    raise RuntimeError("Incomplete PNG stream: " + proc.stderr.read().decode(errors="replace")[:200])
            finally:
                if proc.poll() is None:
                    proc.kill()
    return len(expected)


def link_directory(target, path):
    target.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                        "New-Item -ItemType Junction -Path $env:S1_REPORT_LINK -Target $env:S1_MEDIA_DIR | Out-Null"],
                       env={**os.environ, "S1_REPORT_LINK": str(path), "S1_MEDIA_DIR": str(target)}, check=True)
    assert path.resolve() == target.resolve()


def deliver(step, remote_file):
    remote = PurePosixPath(bounded_path(remote_file)).parent
    assert remote.name == "paired" and remote.parent.name == f"step_{step:06d}"
    name = f"step_{step:06d}"
    folder = REPORT / name
    folder.mkdir(parents=True, exist_ok=True)
    proof = folder / "browser_validation.json"
    if proof.is_file():
        receipt = json.loads(proof.read_bytes())
        if receipt["remote_report"] == str(remote_file):
            assert (folder / "index.html").is_file() and digest((folder / "paired_scores.json").read_bytes()) == receipt["scores_sha256"]
            return
    raw = read_remote(remote / "paired_scores.json")
    scores = json.loads(raw)
    assert scores["step"] == step and len(scores["rows"]) == len(VIEWS)
    assert set((r["raw"], r["camera"]) for r in scores["rows"]) == VIEWS
    if step == 20000:
        ten = json.loads((REPORT / "step_010000/paired_scores.json").read_bytes())
        assert scores["reference_step"] == 10000 and scores["training_checkpoint"]["control"] == ten["training_checkpoint"]["trial"]
    files = {}
    manifests = {}
    for arm in ("control", "trial"):
        manifest = json.loads(read_remote(remote / arm / "manifest.json"))
        assert manifest["binding"]["source_checkpoint_sha256"] == scores["training_checkpoint"][arm]
        expected_step = scores.get("reference_step", step) if arm == "control" else step
        assert manifest["binding"]["step"] == expected_step and manifest["optimizer_updates_added"] == 0
        indexed = {(r["raw"], r["camera"]): r for r in manifest["rows"]}
        assert set(indexed) == VIEWS and len(manifest["rows"]) == len(VIEWS)
        manifests[arm] = indexed
        # Stage identical GT once. Both native manifests are checked below.
        for key, r in indexed.items():
            uid = f"{key[0]:03d}_{key[1]}"
            assert r["image"] == uid + ".png" and r["actual"] == uid + "_gt.png"
            files[arm + "/" + r["image"]] = r["sha256"]
            if arm == "trial":
                files[arm + "/" + r["actual"]] = r["actual_sha256"]
    for r in scores["rows"]:
        k = r["raw"], r["camera"]
        a, b = manifests["control"][k], manifests["trial"][k]
        assert a["actual_sha256"] == b["actual_sha256"] and a["valid_pixels"] == b["valid_pixels"]
        assert r["control_db"] == a["valid_psnr_db"] and r["trial_db"] == b["valid_psnr_db"]
        assert r["actual"] == "trial/" + b["actual"] and r["control"] == "control/" + a["image"] and r["trial"] == "trial/" + b["image"]
    assert len(files) == 351
    dest = MEDIA / name
    if step == 20000:
        for n, digest_value in files.items():
            if not (n.startswith("control/") or n.endswith("_gt.png")):
                continue
            source = MEDIA / "step_010000/trial" / Path(n).name
            target = dest / n
            if source.is_file() and not target.exists() and digest(source.read_bytes()) == digest_value:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(source)
    get_pictures(remote, dest, files)
    for arm in ("control", "trial"):
        link_directory(dest / arm, folder / arm)
        write(folder / f"geometry_{arm}.json", read_remote(remote / f"geometry_{arm}.json"))
    write(folder / "paired_scores.json", raw)
    write(folder / "index.html", read_remote(remote / "index.html"))
    sys.path.insert(0, str(STAGE / "review"))
    from verify_images import inspect
    emit(folder / "delivery_analysis.json", inspect(folder, scores, manifests))
    replay_errors = {arm: max(r["replay_psnr_abs_delta_db"] for r in ms.values()) for arm, ms in manifests.items()}
    validation = local_html_check(folder, scores)
    emit(proof, {"step": step, "remote_report": str(remote_file), "scores_sha256": digest(raw), "verified_pngs": len(files),
                 "manifest_sha256": digest(json.dumps(files, sort_keys=True).encode()), "max_replay_delta_db": replay_errors, **validation})


def stage_label(stage):
    if stage in STATES:
        return STATES[stage]
    if stage.startswith("extension_smoke"):
        return "从 10K 冷恢复 · 续训短程验证"
    if stage.startswith("formal_20k") or "20000" in stage:
        return "20K 原机位渲染与逐帧评估"
    if stage.startswith(("smoke_", "replay_")):
        return "GPU 短程验证 · 恢复与渲染检查"
    if "5000" in stage or "5k_review" in stage or "paired_5000" in stage:
        return "5K 原机位渲染与逐帧评估"
    if "10000" in stage or "10k_review" in stage:
        return "10K 原机位渲染与逐帧评估"
    return "训练阶段交接"


def once():
    state_raw = read_remote(ROOT / "state.json")
    state = json.loads(state_raw)
    assert state["contract_sha256"] == digest((REPORT / "front3_contract.json").read_bytes())
    write(REPORT / "remote_state.json", state_raw)
    extra_raw = read_remote(ROOT / "extension20/state.json")
    extra = json.loads(extra_raw)
    assert extra["target_step"] == 20000 and extra["power_policy"] == "KEEP_ON"
    assert extra["contract_sha256"] == state["contract_sha256"]
    write(REPORT / "extension_state.json", extra_raw)
    prefix_complete = state["status"] == "remote_train_and_review_complete"
    active = extra if prefix_complete else state
    current = {}
    run = active.get("active_run")
    # The control renderer reads the archived baseline run; its last training step is not current progress.
    if run and PurePosixPath(run).is_relative_to(ROOT / "runs"):
        blob = read_remote(PurePosixPath(run) / "status.json", optional=True)
        if blob:
            current = json.loads(blob)
    if state.get("smoke_receipt") and not (REPORT / "smoke_passed.json").exists():
        write(REPORT / "smoke_passed.json", read_remote(state["smoke_receipt"]))
    if extra.get("smoke_receipt") and not (REPORT / "extension_smoke.json").exists():
        write(REPORT / "extension_smoke.json", read_remote(extra["smoke_receipt"]))
    for step in (5000, 10000, 20000):
        origin = extra if step == 20000 else state
        remote = origin.get("paired_reports", {}).get(str(step))
        if remote:
            deliver(step, remote)
    saved = [s for s in (5000, 10000, 20000) if (REPORT / f"step_{s:06d}/browser_validation.json").is_file()]
    status = active["status"]
    if active is extra and status.startswith("smoke"):
        status = "extension_" + status
    try:
        tz = ZoneInfo("Asia/Singapore")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=8))
    now = datetime.now(tz).strftime("%m-%d %H:%M")
    step = current.get("step")
    detail = f"最近核验 {now}（UTC+8）。"
    if step:
        detail += f" 当前阶段已落盘到第 {step:,} 步。"
    if status == "remote_20k_training_and_review_complete":
        detail = f"累计完成 {extra['formal_optimizer_updates']:,} 次正式更新，5K、10K、20K 各核验 117 张留出整帧。GPU 保持开机。"
    elif status == "requires_recovery":
        detail += " 中断原因已记录，正在等待恢复。"
    progress = {"phase": stage_label(status), "detail": detail, "delivered": saved,
                "refresh": status != "remote_20k_training_and_review_complete"}
    write(REPORT / "progress.js", ("window.s1Progress = " + json.dumps(progress, ensure_ascii=False) + ";\n").encode())
    if 20000 in saved and status == "remote_20k_training_and_review_complete":
        publication = "20k"
    elif 10000 in saved and prefix_complete:
        publication = "10k"
    elif saved == [5000]:
        publication = "5k"
    else:
        publication = None
    if publication and not (REPORT / ("git_" + publication + ".json")).exists():
        subprocess.run([sys.executable, "-B", str(STAGE / "ops/publish_evidence.py"), "--stage", publication],
                       check=True, timeout=240)
    return status, step, saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        try:
            status, step, saved = once()
            if (status, step, saved) != previous:
                print(status, step, saved, flush=True)
                previous = status, step, saved
            if not args.watch or (status == "remote_20k_training_and_review_complete" and len(saved) == 3):
                break
        except Exception as error:
            if not args.watch:
                raise
            print(type(error).__name__, str(error), flush=True)
        time.sleep(40)
