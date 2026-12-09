"""Fetch an explicit list of full-frame PNGs and small verified S1 receipts."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time


STAGE = Path(__file__).resolve().parents[1]
NAME = STAGE.parent.name
LOCAL = Path("D:/worldsim_artifacts") / NAME
REPORT = STAGE.parents[2] / "deliverables/research" / NAME
REMOTE = PurePosixPath("/root/autodl-tmp/_wsjob") / NAME
HOST = "wm-vgpu-1011"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]
SCP = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
EXPECTED = {
    f"{raw:03d}_{camera}.png"
    for raw in (4, 39, 119, 134, 170, 194)
    for camera in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
} | {"metrics.json"}
CAPTURE_FOCUS_FILES = {"044_CAM_FRONT.png", "049_CAM_FRONT.png", "metrics.json"}
STATUS_LABELS = {
    "source_preparation": "CPU 正在复跑完整筛选", "waiting_for_gpu": "等待 GPU 显存就绪", "starting": "启动短程验证",
    "smoke": "真实 GPU 短程验证", "smoke_replay": "从检查点恢复并重放",
    "smoke_check_restore": "核对完整恢复状态", "smoke_review": "验证原机位渲染",
    "smoke_passed": "GPU 短程验证通过", "formal_0_to_2k": "正式训练 0–2K",
    "formal_2k_to_5k": "正式训练 2K–5K", "formal_5k_review": "渲染和验证 5K",
    "formal_5k_to_10k": "正式训练 5K–10K", "formal_10k_review": "渲染和验证 10K",
    "remote_train_and_review_complete": "5K 与 10K 结果已生成",
    "requires_recovery": "训练中断，等待恢复",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def put_json(path, value):
    put(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def safe(remote_path):
    path = PurePosixPath(remote_path)
    if not path.is_relative_to(REMOTE) or not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(path)) or ".." in path.parts:
        raise ValueError(f"Path outside experiment: {path}")
    return path


def remote_bytes(path, optional=False):
    remote_path = safe(path)
    result = subprocess.run([*SSH, f"test -f {remote_path} || exit 44; cat -- {remote_path}"],
                            capture_output=True, timeout=30)
    if optional and result.returncode == 44:
        return None
    result.check_returncode()
    return result.stdout


def remote_json(path, optional=False):
    content = remote_bytes(path, optional)
    return json.loads(content) if content is not None else None


def fetch_json(path, local, digest):
    if not local.exists() or sha(local) != digest:
        blob = remote_bytes(path)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Remote receipt SHA mismatch: {path}")
        json.loads(blob)
        temporary = local.with_suffix(".tmp")
        temporary.write_bytes(blob)
        temporary.replace(local)
    return json.loads(local.read_text(encoding="utf-8"))


def copy_manifest_files(step, remote_delivery, delivery, destination, expected):
    files = {entry["name"]: entry for entry in delivery["files"]}
    if delivery["step"] != step or set(files) != expected:
        raise ValueError(f"Unexpected milestone content: {remote_delivery}")
    destination.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, entry in files.items():
        assert 0 < entry["bytes"] <= 2**20, entry
        path = destination / name
        if not path.is_file() or sha(path) != entry["sha256"]:
            missing.append(f"{HOST}:{safe(remote_delivery.parent / name)}")
    if missing:
        subprocess.run([*SCP, *missing, str(destination)], check=True, timeout=90)
    for name, entry in files.items():
        path = destination / name
        assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], path


def copy_milestone(step, state, contract, screen, bootstrap):
    item = state["stages"][f"formal_{step // 1000}k_review"]
    remote_delivery = safe(item["delivery"])
    delivery = remote_json(remote_delivery)
    destination = LOCAL / "review" / f"step_{step:06d}"
    copy_manifest_files(step, remote_delivery, delivery, destination, EXPECTED)
    put_json(destination / "delivery.json", delivery)
    geometry_arms = state["screen_diagnostics"][str(step)]
    for name in ("screened", "control"):
        entry = geometry_arms[name]
        fetch_json(entry["path"], destination / f"geometry_{name}.json", entry["sha256"])
    put_json(destination / "geometry.json", {
        name: json.loads((destination / f"geometry_{name}.json").read_text(encoding="utf-8"))
        for name in ("screened", "control")
    })
    for name in ("screened", "control"):
        entry = state["capture_diagnostics"][str(step)][name]
        remote_manifest = safe(entry["path"])
        focus_dir = destination / f"capture_focus_{name}"
        focus_dir.mkdir(parents=True, exist_ok=True)
        focus = fetch_json(remote_manifest, focus_dir / "manifest.json", entry["sha256"])
        copy_manifest_files(step, remote_manifest, focus, focus_dir, CAPTURE_FOCUS_FILES)
    step_report = REPORT / f"step_{step:06d}"
    verified = step_report / "browser_validation.json"
    if not verified.is_file():
        subprocess.run([sys.executable, "-B", str(STAGE / "review/build_hugsim_screen.py"),
                        "--screened", str(destination), "--step", str(step), "--report", str(step_report),
                        "--contract", str(contract), "--screen-receipt", str(screen),
                        "--hugsim-receipt", str(bootstrap),
                        "--run-receipt", str(REPORT / "remote_state.json")], check=True, timeout=60)
        subprocess.run([sys.executable, "-B", str(STAGE / "review/verify_hugsim_screen.py"),
                        "--step", str(step), "--report", str(step_report)], check=True, timeout=90)


def landing(state, progress):
    status = state["status"]
    label = STATUS_LABELS.get(status)
    if label is None:
        label = "里程碑检查" if not status.startswith("smoke") else "短程验证检查"
    cards = []
    for step in (5000, 10000):
        name = f"step_{step:06d}"
        if (REPORT / name / "browser_validation.json").is_file():
            cards.append(f'<a class="card" href="{name}/index.html"><b>{step // 1000}K</b><span>原机位完整画面</span></a>')
    detail = f'<p class="muted">最近落盘步数 {progress["step"]:,}</p>' if progress else ''
    refresh = '' if status in ("remote_train_and_review_complete", "requires_recovery") else '<meta http-equiv="refresh" content="30">'
    evidence = []
    for name, content in (("execution", "执行记录"), ("hugsim_static_bootstrap", "筛选后 S1 静态输入"),
                          ("hugsim_selection", "HUGSIM 三道筛选复核"), ("initial_screen", "高斯筛选"),
                          ("smoke", "短程验证"), ("git", "Git 回执")):
        if (REPORT / f"{name}.json").is_file():
            evidence.append(f'<a href="{name}.json">{content}</a>')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">{refresh}
<title>S1 · HUGSIM 静态筛选 · scene-065</title><style>
:root{{color-scheme:dark}}body{{margin:0;background:#0b141e;color:#e6eff8;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1050px;margin:0 auto;padding:30px 20px}}h1{{line-height:1.2}}.muted{{color:#a7c0d6}}
.flow,.cards,footer{{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:25px 0}}
.flow span,.card{{background:#152737;border:1px solid #355064;border-radius:10px;padding:12px 16px}}
.flow b,a{{color:#83dfca}}.card b{{display:block;font-size:26px}}.card span{{display:block}}
</style><main><h1>S1 · HUGSIM 静态筛选</h1><p class="muted">Waymo scene-065 · 三前视 · 原机位</p>
<div class="flow" aria-label="组件与数据流"><span>Waymo 首回波</span><b>→</b><span>速度扩张框</span><b>→</b><span>多帧体素支持</span><b>→</b><span>投影深度核验与赋色</span><b>→</b><span>S1 三摄训练与评估</span></div>
<h2>{escape(label)}</h2>{detail}<div class="cards">{''.join(cards)}</div><footer>{' · '.join(evidence)}</footer></main></html>'''


def once():
    state = remote_json(REMOTE / "state.json", optional=True)
    if state is None:
        state = remote_json(REMOTE / "queue.json")
    REPORT.mkdir(parents=True, exist_ok=True)
    put_json(REPORT / "remote_state.json", state)
    put_json(REPORT / "execution.json", state)
    progress = None
    if state.get("active_run"):
        progress = remote_json(safe(state["active_run"]) / "status.json", optional=True)
    if state.get("contract_sha256"):
        contract = REPORT / "contract.json"
        frozen = fetch_json(REMOTE / "checks/front3_contract.json", contract, state["contract_sha256"])
        bootstrap = REPORT / "hugsim_static_bootstrap.json"
        inputs = fetch_json(REMOTE / "checks/hugsim_static_bootstrap.json", bootstrap,
                            frozen["hugsim_static_bootstrap_sha256"])
        fetch_json(inputs["source_selection"], REPORT / "hugsim_selection.json", inputs["source_selection_sha256"])
        initial = state.get("initial_screens", {}).get("formal_0_to_2k")
        if initial:
            screen = REPORT / "initial_screen.json"
            fetch_json(initial["path"], screen, initial["sha256"])
            native = initial["vetted_native"]
            fetch_json(native["path"], REPORT / "vetted_static_bootstrap.json", native["sha256"])
            for step in (5000, 10000):
                if str(step) in state.get("capture_diagnostics", {}):
                    copy_milestone(step, state, contract, screen, bootstrap)
    if state.get("smoke_receipt"):
        put_json(REPORT / "smoke.json", remote_json(state["smoke_receipt"]))
    put(REPORT / "index.html", landing(state, progress))
    return state["status"], progress["step"] if progress else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        try:
            current = once()
            if current != previous:
                print(*current, flush=True)
                previous = current
            if not args.watch or current[0] == "remote_train_and_review_complete":
                return
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            if not args.watch:
                raise
            print(type(error).__name__, error, flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
