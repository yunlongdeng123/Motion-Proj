"""Publish lightweight 20K progress and deliver the verified milestone locally."""

from html import escape
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[4]
OLDER = WORKSPACE / "_remote/S1_front3_10k_20261209/stage/ops"
sys.path.insert(0, str(OLDER))
import fetch_review as collector


REPORT = WORKSPACE / "deliverables/research/S1_front3_20k_20261209"
LOCAL = Path("D:/worldsim_artifacts/S1_front3_20k_20261209")
REMOTE = PurePosixPath("/root/autodl-tmp/_wsjob/S1_front3_20k_20261209")
STAGES = {
    "queued": "20K 续训已排队",
    "waiting_for_gpu_slot": "等待 GPU 可用",
    "smoke": "从 10K 检查点验证训练与保存",
    "smoke_replay": "验证完整恢复与冷重放",
    "smoke_compare_full_state": "核对恢复状态",
    "smoke_review": "验证原机位评价入口",
    "smoke_passed": "续训前的 GPU 验证已通过",
    "formal_10k_to_20k": "正式 10K → 20K 续训",
    "formal_20k_review": "渲染与评价 20K 检查点",
    "remote_20k_training_and_review_complete": "20K 续训与评价完成",
    "requires_recovery": "远端队列需要恢复",
}
collector.REPORT = REPORT
collector.LOCAL = LOCAL
collector.REMOTE = REMOTE


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.float64)


def compare_raw039():
    name = "039_CAM_FRONT_LEFT.png"
    previous = Path("D:/worldsim_artifacts/S1_front3_10k_20261209/review")
    gt = rgb(WORKSPACE / "deliverables/research/OmniRe_lateral_25k_20261208/images/observed" / name)
    evidence = {}
    for step, root in ((5000, previous), (10000, previous), (20000, LOCAL / "review")):
        image = root / f"step_{step:06d}" / name
        error = rgb(image) - gt
        roi = error[90:183, 140:278]
        evidence[str(step)] = {
            "roi_mae_gray": float(np.abs(roi).mean()),
            "whole_psnr_db": float(-10 * np.log10(np.mean(error**2) / 255**2)),
            "image": image.as_uri(),
        }
    collector.put(REPORT / "raw039_continuation_metrics.json", json.dumps(evidence, indent=2) + "\n")
    return evidence


def page(state, progress, results):
    status = state["status"]
    stage = STAGES.get(status, STAGES.get(status.removesuffix("_complete"), status))
    done = results is not None
    refresh = "" if done else '<meta http-equiv="refresh" content="30">'
    latest = f'<p>最近记录步数 <strong>{progress["step"]:,}</strong> / 20,000</p>' if progress else ""
    validation = ""
    if state.get("smoke_receipt"):
        validation = '<a href="continuation_smoke.json">GPU 验证回执</a> · '
    comparison = ""
    if results:
        rows = "".join(f'<tr><th>{int(s) // 1000}K</th><td>{v["whole_psnr_db"]:.2f}</td>'
                       f'<td>{v["roi_mae_gray"]:.2f}</td></tr>' for s, v in results.items())
        photos = "".join(f'<figure><img src="{v["image"]}" alt="raw039 左前 {int(s) // 1000}K">'
                         f'<figcaption>{int(s) // 1000}K</figcaption></figure>'
                         for s, v in results.items())
        comparison = f"""<p><a href="step_020000/index.html">打开 20K 三摄原机位对照</a></p>
<h2>raw039 左前视</h2><div class="photos">{photos}</div>
<table><thead><tr><th>阶段</th><th>整图 PSNR（dB）</th><th>遮挡区 MAE（灰阶）</th></tr></thead>
<tbody>{rows}</tbody></table>"""
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
{refresh}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三摄 · 20K 续训</title><style>
:root{{color-scheme:dark}}body{{background:#0b141e;color:#e6eff8;font:16px/1.6 system-ui,sans-serif;margin:0}}
main{{max-width:1160px;margin:auto;padding:24px 20px}}a,b{{color:#87e2cf}}h1{{margin-bottom:8px}}
.flow,.photos{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:20px 0}}.flow span{{background:#142838;border:1px solid #355064;border-radius:8px;padding:8px 12px}}
figure{{margin:0;width:min(100%,360px)}}img{{width:100%;display:block}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px 12px;text-align:left;border-bottom:1px solid #355064}}
</style><main><a href="index.html">raw039 遮挡诊断</a><h1>S1 三摄 · 20K 续训</h1>
<div class="flow" aria-label="训练组件"><span>10K 完整状态</span><b>→</b><span>原生日程续训</span><b>→</b><span>20K 原机位评价</span></div>
<h2>{escape(stage)}</h2>{latest}{comparison}
<p>{validation}<a href="continuation_state.json">队列记录</a></p></main></html>
"""


def collect():
    state = collector.ssh_json(REMOTE / "state.json")
    REPORT.mkdir(parents=True, exist_ok=True)
    collector.put(REPORT / "continuation_state.json", json.dumps(state, indent=2) + "\n")
    progress = None
    if state.get("active_run"):
        try:
            progress = collector.ssh_json(PurePosixPath(state["active_run"]) / "status.json")
        except (ValueError, subprocess.SubprocessError):
            pass
    if state.get("smoke_receipt"):
        smoke = collector.ssh_json(PurePosixPath(state["smoke_receipt"]))
        collector.put(REPORT / "continuation_smoke.json", json.dumps(smoke, indent=2) + "\n")
    results = None
    if state["status"] == "remote_20k_training_and_review_complete":
        delivery = state["stages"]["formal_20k_review"]["delivery"]
        collector.copy_milestone(20000, delivery)
        results = compare_raw039()
        collector.put(REPORT / "continuation_delivery.json", json.dumps({
            "status": "20K_LOCAL_REPORT_AND_MEDIA_VERIFIED",
            "formal_added_optimizer_updates": state["added_formal_optimizer_updates"],
            "remote_checkpoint": state["stages"]["formal_10k_to_20k"]["checkpoint"],
            "checkpoint_sha256": state["stages"]["formal_10k_to_20k"]["checkpoint_sha256"],
            "power_actions": state["power_actions"],
        }, indent=2) + "\n")
    collector.put(REPORT / "training.html", page(state, progress, results))
    return state["status"]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            state = collect()
        except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(str(error), flush=True)
        else:
            print(state, flush=True)
            if not args.watch or state in {"remote_20k_training_and_review_complete", "requires_recovery"}:
                return
        time.sleep(30)


if __name__ == "__main__":
    main()
