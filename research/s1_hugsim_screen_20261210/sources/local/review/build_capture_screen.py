"""Publish the two initialization changes and their matched full-frame comparisons."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from capture_focus import CASES, FOCUS_SHA256, measure, read, region_mask, require, sha


WORKSPACE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WORKSPACE / "_remote/S1_front3_initial_screen_20261210/stage/review"))
import build_initial_screen as prior


REPORT = prior.RESEARCH / "S1_front3_capture_screen_20261210"
OBSERVED = prior.RESEARCH / "S1_full_scene_retrain_20261206/reference"
LABELS = {39: "raw039 左前视 · 灰雾", 44: "raw044 前视 · 灰团", 49: "raw049 前视 · 紫雾"}
LABEL_MODELS = {"actual": "Waymo 实拍", "control": "未筛选 · 同预算", "screened": "联合筛选 · 同预算",
                "hugsim": "HUGSIM", "omnire": "OmniRe 40K"}


def load_focus(folder, evidence, arm):
    receipt = read(folder / "metrics.json")
    manifest = read(folder / "manifest.json")
    require(receipt["status"] == "CAPTURE_FOCUS_EVALUATED" and receipt["step"] == evidence["step"],
            f"Supplemental review step differs: {folder}")
    require(receipt["checkpoint_sha256"] == evidence["checkpoint_sha256"][arm]
            and receipt["main_review_metrics_sha256"] == evidence["metrics_sha256"][arm]
            and receipt["main_queries_sha256"] == evidence["queries_sha256"]
            and receipt["focus_queries_sha256"] == FOCUS_SHA256
            and receipt["optimizer_updates_added"] == 0, f"Supplemental replay binding differs: {folder}")
    for key in ("step", "checkpoint_sha256", "main_review_metrics_sha256", "focus_queries_sha256"):
        require(manifest[key] == receipt[key], f"Supplemental manifest disagrees: {folder}")
    rows = {(r["raw"], r["camera"]): r for r in receipt["rows"]}
    require(len(receipt["rows"]) == len(rows) == len(CASES) and rows.keys() == CASES, "Both artifact cases are required")
    files = {row["name"]: row for row in manifest["files"]}
    names = {"044_CAM_FRONT.png", "049_CAM_FRONT.png", "metrics.json"}
    require(len(manifest["files"]) == len(names) and files.keys() == names, "Unexpected supplemental files")
    for name, row in files.items():
        path = folder / name
        require(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"], f"Supplemental file hash differs: {path}")
    return receipt, rows, sha(folder / "metrics.json")


def focus_views(args, evidence):
    folders = {"control": args.focus_control, "screened": args.focus_screened}
    require(all(folder.is_dir() for folder in folders.values()), "Both supplemental capture directories are required")
    receipts = {branch: load_focus(folder, evidence, branch) for branch, folder in folders.items()}
    query = read(Path(__file__).with_name("capture_focus_queries.json"))
    threshold = query["strong_magenta_threshold_gray"]
    rows = []
    for config in query["queries"]:
        raw, cam = key = config["raw"], config["camera"]
        filename = f"{raw:03d}_{cam}.png"
        actual = OBSERVED / filename
        reference = prior.image_array(actual)
        require(sha(actual) == config["observed_png_sha256"], "Supplemental local real RGB SHA differs")
        paths = {"actual": actual}
        metrics = {}
        camera = {}
        mask = region_mask(config["region"])
        for arm, folder in folders.items():
            receipt, record, _ = receipts[arm]
            row = record[key]
            require(row["image"] == filename and sha(folder / filename) == row["sha256"]
                    and row["region"] == config["region"] and row["observed_png_sha256"] == sha(actual)
                    and receipt["strong_magenta_threshold_gray"] == threshold, "Supplemental mask or RGB differs")
            errors = row["physical_camera_errors"]
            require(errors["centre_error_m"] < 1e-4 and errors["intrinsics_error_px"] < 1e-6
                    and errors["model_timestamp_error"] < 1e-8, "Supplemental physical camera mismatch")
            paths[arm] = folder / filename
            metrics[arm] = measure(prior.image_array(paths[arm]), reference, mask, threshold)
            require(all(np.isclose(value, row["rgb"][name], atol=1e-9, rtol=0)
                        for name, value in metrics[arm].items()), "Supplemental CPU RGB metrics differ")
            camera[arm] = dict(physical=errors, legacy=row["legacy_front_difference"])
        rows.append(dict(raw=raw, camera=cam, region=config["region"], metrics=metrics, camera_audit=camera,
                         images={k: prior.local_url(v, args.report) for k, v in paths.items()},
                         sha256={k: sha(v) for k, v in paths.items()}))
    return rows, {name: item[2] for name, item in receipts.items()}


def capture_counts(path):
    source = read(path)
    require(source["status"] == "CAPTURE_FILTERED_STATIC_PLY_VERIFIED", "Capture filter receipt is unverified")
    count_keys = ("source_rows", "eligible_rows", "matched_rows", "unmatched_rows", "removed_rows", "retained_rows")
    counts = {k: source[k] for k in count_keys}
    require(counts["source_rows"] == counts["removed_rows"] + counts["retained_rows"],
            "Capture-time removal does not reconcile source point counts")
    require(counts["eligible_rows"] == counts["matched_rows"] + counts["unmatched_rows"],
            "Capture-time join does not reconcile eligible rows")
    known = {(item["capture_raw"], item["return_index"]) for item in source["known_returns"] if item["removed"]}
    require({(110, 47292), (168, 45846)} <= known, "Expected source returns for raw044/raw049 were not removed")
    return dict(source=source, counts=counts, sha256=sha(path), name="capture_receipt.json")


def rgb_cards(paths, caption=None):
    return '<div class="cards">' + "".join(
        f'<figure><img src="{path}" alt="{escape(LABEL_MODELS[key])}"><figcaption>{LABEL_MODELS[key]}'
        f'{f" · {caption[key]:.2f} dB" if caption and key in caption else ""}</figcaption></figure>'
        for key, path in paths.items()
    ) + "</div>"


def target_panel(data):
    view = next(row for row in data["rows"] if (row["raw"], row["camera"]) == prior.TARGET)
    images = rgb_cards(view["images"], {key: row["psnr_db"] for key, row in view["metrics"].items()})
    first, next_ = view["metrics"]["control"]["roi"], view["metrics"]["screened"]["roi"]
    return f"""<section><h2>{LABELS[39]}</h2>{images}
<p>中心框 RGB MAE（灰阶）<strong>{first["mae_gray"]:.2f} → {next_["mae_gray"]:.2f}</strong>。</p></section>"""


def supplemental_panels(data):
    panels = []
    for row in data["capture_focus"]:
        raw = row["raw"]
        before, after = (row["metrics"][arm] for arm in ("control", "screened"))
        caption = {key: value["psnr_db"] for key, value in row["metrics"].items()}
        geometry = row["region"]
        if geometry["mask"] == "ellipse":
            cx, cy, rx, ry = geometry["ellipse_cxcy_rxry"]
            shape = f"椭圆中心 ({cx}, {cy})，半径 ({rx}, {ry})"
        else:
            x0, y0, x1, y1 = geometry["box_xyxy"]
            shape = f"x ∈ [{x0}, {x1})，y ∈ [{y0}, {y1})"
        legacy = row["camera_audit"]["control"]["legacy"]["camera_centre_difference_m"]
        local_metric = (
            f'区域亮度偏差 <strong>{before["region_luma_bias_gray"]:+.2f} → {after["region_luma_bias_gray"]:+.2f}</strong>。'
            if raw == 44 else
            f'强紫像素 <strong>{before["strong_magenta_pixels"]} → {after["strong_magenta_pixels"]}</strong> / {geometry["pixels"]:,}，'
            f'实拍 {before["observed_strong_magenta_pixels"]}。'
        )
        panels.append(f"""<section><h2>{LABELS[raw]}</h2>{rgb_cards(row["images"], caption)}
<p>区域 RGB MAE <strong>{before["region_mae_gray"]:.2f} → {after["region_mae_gray"]:.2f}</strong>。{local_metric}</p>
<p class="muted">沿用旧诊断的固定像素范围（{shape}）。两支使用同一真实曝光机位，旧单摄原生机位与该机位光心相差 {legacy*100:.2f} cm。</p></section>""")
    return "".join(panels)


def benchmark_html(data):
    if not data["holdout"]:
        return ""
    labels = {**prior.CAMERA_LABELS, "all": "全部 117 张",
              "without_threshold_selection_view": "其余 116 张 · 排除 raw039 左前视"}
    rows = "".join(
        f'<tr><th>{labels[key]}</th><td>{row["control"]:.2f}</td><td>{row["screened"]:.2f}</td>'
        f'<td>{row["delta"]:+.2f}</td><td>{row["improved"]} / {row["views"]}</td></tr>'
        for key, row in data["holdout"].items()
    )
    return f"""<section><h2>三摄留出 PSNR（dB）</h2>
<div class="table"><table><thead><tr><th>范围</th><th>未筛选</th><th>联合筛选</th><th>差值</th><th>提高图像数</th></tr></thead>
<tbody>{rows}</tbody></table></div><p class="muted">116 张口径仅排除用于选择尺度阈值的 raw039 左前视。
raw044 和 raw049 前视用于定向诊断，继续计入固定的 117／116 张口径。</p></section>"""


def capture_html(data):
    c = data["capture_receipt"]["counts"]
    labels = dict(source_rows="静态输入点数", eligible_rows="可按采集时刻核查", matched_rows="匹配源回波",
                  unmatched_rows="未匹配源回波", removed_rows="移除车框内回波", retained_rows="保留静态输入点")
    rows = "".join(f"<tr><th>{labels[key]}</th><td>{value:,}</td></tr>" for key, value in c.items())
    return f"""<section><h2>按 LiDAR 采集时刻排除动态框内点</h2>
<div class="table"><table>{rows}</table></div>
<p>归档溯源中，raw044 灰团的关联回波采自 raw110，索引 47292。raw049 紫雾的关联回波采自 raw168，索引 45846。回执确认两条回波均被排除。</p>
<p class="muted">这里统计原静态点云。随后的初始高斯筛选按世界尺度与初始不透明度计数。</p>
<p><a href="capture_receipt.json">采集时刻筛选回执</a></p></section>"""


def render(data, navigation):
    step = data["step"]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三前视联合筛选 · {step//1000}K</title>
<style>
:root{{color-scheme:dark;--bg:#0b141e;--panel:#132333;--line:#30495c;--text:#e8f2fb;--muted:#b3c6d5;--accent:#83dfca}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1440px;margin:auto;padding:30px 22px 58px}}h1{{font-size:clamp(26px,4vw,42px);margin:12px 0 0}}
h2{{font-size:22px;margin:0 0 10px}}p{{margin:8px 0}}a{{color:var(--accent)}}section{{margin-top:24px}}
.muted{{color:var(--muted)}}.flow{{display:flex;align-items:center;gap:8px;overflow:auto;padding:12px;background:var(--panel);border:1px solid var(--line);border-radius:9px;margin:15px 0}}
.flow span{{white-space:nowrap;flex:1;text-align:center;background:#1d3749;padding:8px 12px;border-radius:6px}}
.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
img{{display:block;width:100%;height:auto;aspect-ratio:3/2}}figcaption{{padding:7px 10px}}
.table{{overflow:auto;border:1px solid var(--line);border-radius:8px}}table{{width:100%;border-collapse:collapse;background:var(--panel);text-align:left;font-variant-numeric:tabular-nums}}
th,td{{padding:7px 10px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}}thead{{background:#1d3749}}
.foot{{font-size:14px;margin-top:20px}}@media(max-width:850px){{.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:430px){{main{{padding:20px 12px 35px}}.cards{{grid-template-columns:1fr}}}}
</style><main><nav>{navigation} · <a href="main_views.html">18 组原位图像</a></nav>
<h1>S1 三前视联合筛选 · {step//1000}K</h1><p class="muted">scene-065 · 物理原机位 · 0 m</p>
<div class="flow" role="img" aria-label="原静态点云按采集时刻剔除车框内回波，初始化后筛选静态高斯，从零训练并评估三摄原机位">
<span>LiDAR 回波 · 当时车框</span><b aria-hidden="true">→</b><span>静态点云清理</span><b aria-hidden="true">→</b>
<span>初始高斯筛选</span><b aria-hidden="true">→</b><span>{step//1000}K 从零训练 · 三摄原位</span></div>
{target_panel(data)}{supplemental_panels(data)}{benchmark_html(data)}{prior.geometry_html(data)}
{capture_html(data)}{prior.protocol_html(data)}
<p><a href="metrics.json">图像、区域指标和校验摘要</a></p>
<p class="muted foot">免责声明　主 18 组原位对照使用原 40K 比较页的实拍。raw044／049 使用 S1 实际曝光整流实拍和固定历史像素范围，强紫阈值为 min(R,B)−G &gt; 15。留出汇总按 S1 有效像素。联合干预结果覆盖两个初始化改动的合计影响。</p>
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screened", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=(5000, 10000))
    parser.add_argument("--capture-receipt", required=True, type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--screen-receipt", type=Path)
    parser.add_argument("--run-receipt", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--focus-screened", type=Path)
    parser.add_argument("--focus-control", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    args.report = (args.report or REPORT / f"step_{args.step:06d}").resolve()
    args.screened = args.screened.resolve()
    args.control = args.control.resolve() if args.control else None
    args.focus_screened = (args.focus_screened or args.screened / "capture_focus_screened").resolve()
    args.focus_control = (args.focus_control or args.screened / "capture_focus_control").resolve()
    if args.geometry is None and (args.screened / "geometry.json").is_file():
        args.geometry = args.screened / "geometry.json"
    result = prior.collect(args)
    result["proofs"] = prior.pack_proofs(args, result)
    result["capture_receipt"] = capture_counts(args.capture_receipt)
    result["capture_focus"], result["capture_focus_metrics_sha256"] = focus_views(args, result)
    navigation = prior.stage_links(args.report, args.step)
    page = render(result, navigation)
    main_views = prior.render(result, navigation + ' · <a href="index.html">灰雾与紫雾对照</a>').replace("初始筛选", "联合筛选")
    args.report.mkdir(parents=True, exist_ok=True)
    receipts = {name: path for name, path in (("contract", args.contract), ("screen", args.screen_receipt),
                ("run", args.run_receipt), ("geometry", args.geometry)) if path is not None}
    for name, source in (*receipts.items(), ("capture", args.capture_receipt)):
        target = args.report / (result["proofs"][name]["name"] if name != "capture" else "capture_receipt.json")
        if target.resolve() != source.resolve():
            shutil.copyfile(source, target)
    prior.write(args.report / "metrics.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    prior.write(args.report / "main_views.html", main_views)
    prior.write(args.report / "index.html", page)
    print(args.report / "index.html")


if __name__ == "__main__":
    main()
