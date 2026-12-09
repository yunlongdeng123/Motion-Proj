"""Mirror only verified PNGs and metadata for the short screen-prune comparison."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parent
WORKSPACE = SCRIPTS.parents[3]
REPORT = WORKSPACE / "deliverables/research/S1_front3_screen_debug_20261209"
LOCAL = Path("D:/worldsim_artifacts/S1_front3_screen_debug_20261209")
REMOTE = PurePosixPath("/root/autodl-tmp/_wsjob/S1_front3_screen_debug_20261209")
HOST = "wm-vgpu-1011"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]
COPY = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
PHASES = {
    "verify_control": "核验未修复的对照",
    "pair_frozen": "两组端点已固定在 10,350 步",
    "waiting_for_gpu_slot": "等待 GPU 显存",
    "patched_training": "修复版配对训练",
    "paired_training_complete": "两组采样序列一致",
    "evaluate_control": "渲染原实现",
    "evaluate_patched": "渲染修复版",
    "pair_complete": "配对验证完成",
    "requires_recovery": "配对验证需要恢复",
}


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def ssh_bytes(path):
    assert path.is_relative_to(REMOTE) and all(c.isalnum() or c in "/._-" for c in str(path)), path
    return subprocess.check_output([*SSH, f"cat -- {path}"], stderr=subprocess.PIPE, timeout=30)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def retrieve(delivery):
    remote = PurePosixPath(delivery["archive"])
    assert remote.parent == REMOTE / "release" and remote.suffix == ".zip"
    assert 0 < delivery["bytes"] <= 32 * (1 << 20)
    LOCAL.mkdir(parents=True, exist_ok=True)
    archive = LOCAL / remote.name
    if not archive.is_file() or sha(archive.read_bytes()) != delivery["sha256"]:
        partial = archive.with_suffix(".partial")
        subprocess.run([*COPY, f"{HOST}:{remote}", str(partial)], check=True, timeout=120)
        assert partial.stat().st_size == delivery["bytes"] and sha(partial.read_bytes()) == delivery["sha256"]
        partial.replace(archive)
    with ZipFile(archive) as zipped:
        manifest_raw = zipped.read("selected_manifest.json")
        manifest = json.loads(manifest_raw)
        names = {entry["path"] for entry in manifest}
        assert len(manifest) == len(names) == delivery["checked_files"]
        assert names | {"selected_manifest.json"} == set(zipped.namelist())
        for entry in manifest:
            relative = PurePosixPath(entry["path"])
            assert not relative.is_absolute() and ".." not in relative.parts and chr(92) not in str(relative)
            target = LOCAL.joinpath(*relative.parts)
            assert target.resolve().is_relative_to(LOCAL.resolve()) and target.suffix in {".json", ".png"}
            payload = zipped.read(entry["path"])
            assert len(payload) == entry["bytes"] and sha(payload) == entry["sha256"], target
            target.parent.mkdir(parents=True, exist_ok=True)
            write(target, payload)
        write(LOCAL / "selected_manifest.json", manifest_raw)


def collect():
    state_bytes = ssh_bytes(REMOTE / "state.json")
    state = json.loads(state_bytes)
    REPORT.mkdir(parents=True, exist_ok=True)
    write(REPORT / "debug_state.json", state_bytes)
    status = state["status"]
    step = None
    if status == "patched_training":
        try:
            worker = PurePosixPath(state["active_run"])
            step = json.loads(ssh_bytes(worker / "status.json"))["step"]
        except (ValueError, subprocess.SubprocessError):
            pass
    if status == "pair_complete":
        retrieve(state["delivery"])
        write(REPORT / "screen_radius_cpu.json", ssh_bytes(REMOTE / "checks/screen_radius_cpu.json"))
        write(REPORT / "debug_source_receipt.json", ssh_bytes(REMOTE / "source/debug_source_receipt.json"))
        subprocess.run([sys.executable, "-B", str(SCRIPTS / "build_pair.py"),
                        "--control", str(LOCAL / "control"), "--patched", str(LOCAL / "patched"),
                        "--pair-receipt", str(LOCAL / "pair_receipt.json"), "--report", str(REPORT),
                        "--control-diagnosis", str(LOCAL / "diagnosis/control"),
                        "--patched-diagnosis", str(LOCAL / "diagnosis/patched")], check=True, timeout=60)
        subprocess.run([sys.executable, "-B", str(SCRIPTS / "verify_pair.py"), "--report", str(REPORT)],
                       check=True, timeout=120)
    refresh = "" if status in {"pair_complete", "requires_recovery"} else '<meta http-equiv="refresh" content="30">'
    detail = f'<p>修复版最近记录步数 <b>{step:,} / 10,350</b></p>' if step else ""
    link = '<p><a href="index.html">打开同机位配对结果</a></p>' if status == "pair_complete" else ""
    write(REPORT / "progress.html", f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>S1 屏幕裁剪调试</title>
<style>:root{{color-scheme:dark}}body{{background:#0b141e;color:#e6eff8;font:16px/1.6 system-ui;margin:0}}
main{{max-width:900px;margin:auto;padding:24px 20px}} a,b{{color:#86e0ca}}
.flow{{display:flex;gap:9px;flex-wrap:wrap;align-items:center}}.flow span{{border:1px solid #334d63;border-radius:8px;padding:7px 10px;background:#162637}}
</style><main><h1>S1 屏幕裁剪调试</h1><div class="flow" aria-label="配对流程"><span>同一 10K 完整状态</span><b>→</b>
<span>原实现与修复版各 350 步</span><b>→</b><span>同机位 RGB、近层贡献与留出指标</span></div>
<h2>{escape(PHASES.get(status,status))}</h2>{detail}{link}<p>原样 20K 正式段已暂缓。</p>
<p><a href="debug_state.json">队列状态</a></p></main></html>""".encode("utf-8"))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            status = collect()
        except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
            if not args.watch:
                raise
            print(str(exc), flush=True)
        else:
            print(status, flush=True)
            if not args.watch or status in {"pair_complete", "requires_recovery"}:
                return
        time.sleep(30)


if __name__ == "__main__":
    main()
