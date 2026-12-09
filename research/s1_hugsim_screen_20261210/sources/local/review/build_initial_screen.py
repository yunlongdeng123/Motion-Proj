"""Render the matched initial-screening experiment at the archived physical cameras."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil
import sys

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[4]
PRIOR_REVIEW = WORKSPACE / "_remote/S1_front3_10k_20261209/stage/review"
sys.path.insert(0, str(PRIOR_REVIEW))
from build_review import CAMERA_LABELS, RESEARCH, image_array, local_url
from render_milestone import CAMERAS, read, score, sha


REPORT = RESEARCH / "S1_front3_initial_screen_20261210"
ARTIFACTS = Path("D:/worldsim_artifacts")
CONTROL = ARTIFACTS / "S1_front3_10k_20261209/review"
RAW_TIMES = (4, 39, 119, 134, 170, 194)
ROI = (140, 90, 278, 183)
TARGET = (39, "CAM_FRONT_LEFT")
MODELS = dict(
    actual="Waymo 实拍", control="未筛选 · 同预算", screened="初始筛选 · 同预算",
    hugsim="HUGSIM", omnire="OmniRe 40K",
)
PROOF_LABELS = {
    "fit_images": "拟合图像数", "heldout_images": "留出图像数", "fit_times": "拟合时刻数",
    "heldout_times": "留出时刻数", "frames": "总时刻数", "resolution": "训练分辨率",
    "fit_views": "拟合图像数", "heldout_views": "留出图像数", "camera_names": "前视相机",
    "camera_count": "相机数", "seed": "随机种子", "training_budget": "训练预算",
    "native_position_lr_horizon": "位置学习率日程", "reference_contract_sha256": "未筛选合同 SHA-256",
    "initial_scale_profile_sha256": "初始尺度审查 SHA-256",
    "fit_near_z_m": "拟合相机近深度（m）", "min_depth_m": "最小深度（m）",
    "max_depth_m": "最大深度（m）", "point_count_before": "筛选前初始点数",
    "point_count_after": "筛选后初始点数", "removed_points": "排除点数",
    "retained_points": "保留点数", "before": "筛选前", "after": "筛选后",
    "removed": "排除", "retained": "保留", "input_sha256": "输入 SHA-256",
    "output_sha256": "筛选输出 SHA-256", "dataset_sha256": "数据清单 SHA-256",
    "contract_sha256": "冻结合同 SHA-256",
    "initial_static_screen": "初始静态高斯", "max_sigma_m": "最大允许尺度（m）",
    "min_opacity": "最小不透明度", "static_rows": "静态高斯点",
    "observed_road_seed_rows": "实测道路支撑点", "size_only": "仅尺度超限",
    "opacity_only": "仅不透明度过低", "size_and_opacity": "两条件同时触发",
    "thresholds": "筛选阈值", "counts": "计数", "source_sha256": "输入源 SHA-256",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def review(folder, step):
    metrics = read(folder / "metrics.json")
    require(metrics["status"] == "MILESTONE_EVALUATED" and metrics["step"] == step
            and metrics["optimize_updates"] == 0, f"Invalid milestone: {folder}")
    require(metrics.get("restored_optimizer_updates", step) == step, f"Wrong restored step: {folder}")
    slots = {(row["raw"], row["camera"]): row for row in metrics["probes"]}
    expected = {(raw, camera) for raw in RAW_TIMES for camera in CAMERAS}
    require(len(metrics["probes"]) == len(expected) and slots.keys() == expected, f"Missing RGB view: {folder}")
    for (raw, camera), row in slots.items():
        name = f"{raw:03d}_{camera}.png"
        require(row["image"] == name and sha(folder / name) == row["sha256"], f"Image SHA mismatch: {folder / name}")
        require(row["centre_error_m"] < 1e-4 and row["intrinsics_error_px"] < 1e-6
                and row["model_timestamp_error"] < 1e-8, f"Camera mismatch: {folder / name}")
    return metrics, slots


def holdout(control, screened):
    if not control["heldout"]["count"] or not screened["heldout"]["count"]:
        return None

    def values(doc):
        return {(row["raw"], row["camera"]): row["valid_psnr_db"] for row in doc["heldout"]["rows"]}

    first, second = values(control), values(screened)
    expected = {(raw, camera) for raw in range(4, 199, 5) for camera in CAMERAS}
    require(first.keys() == second.keys() == expected, "Different holdout sets across branches")
    result = {}
    groups = {camera: [key for key in first if key[1] == camera] for camera in CAMERAS}
    groups["all"] = list(first)
    groups["without_threshold_selection_view"] = [key for key in first if key != TARGET]
    for camera, keys in groups.items():
        items = np.asarray([(first[key], second[key]) for key in keys])
        delta = items[:, 1] - items[:, 0]
        result[camera] = dict(views=len(delta), control=float(items[:, 0].mean()),
                              screened=float(items[:, 1].mean()), delta=float(delta.mean()),
                              improved=int((delta > 0).sum()))
    return result


def collect(args):
    step = args.step
    control_folder = args.control or CONTROL / f"step_{step:06d}"
    before, before_probes = review(control_folder, step)
    after, after_probes = review(args.screened, step)
    require(before["queries_sha256"] == after["queries_sha256"], "Different original-camera requests")
    key = "source_transform_sha256"
    if key in before and key in after:
        require(before[key] == after[key], "Different scene normalization transforms")
    old = RESEARCH / "S1_novel_view_diagnosis_20261207/results"
    observations = RESEARCH / "OmniRe_lateral_25k_20261208/images/observed"
    omni = RESEARCH / "OmniRe_lateral_40k_20261209/images/40k"
    rows = []
    for (raw, camera), probe in after_probes.items():
        require(before_probes[raw, camera]["cohort"] == probe["cohort"], "Different training membership")
        filename = probe["image"]
        synthetic_name = f"{raw:03d}_yaw+0_{camera}.png"
        paths = dict(actual=observations / filename, control=control_folder / filename, screened=args.screened / filename)
        for name, path in (("hugsim", old / "hugsim" / synthetic_name), ("omnire", omni / synthetic_name)):
            if path.is_file():
                paths[name] = path
        reference = image_array(paths["actual"])
        measures = {}
        for name, path in paths.items():
            if name == "actual":
                continue
            image = image_array(path)
            metrics = score(image, reference)
            if (raw, camera) == TARGET:
                x0, y0, x1, y1 = ROI
                metrics["roi"] = score(image[y0:y1, x0:x1], reference[y0:y1, x0:x1])
            measures[name] = metrics
        rows.append(dict(
            raw=raw, camera=camera, cohort=probe["cohort"],
            images={name: local_url(path, args.report) for name, path in paths.items()},
            sha256={name: sha(path) for name, path in paths.items()}, metrics=measures,
        ))
    counts = holdout(before, after)
    return dict(step=step, raw039_roi_xyxy=ROI,
                threshold_selection_view={"raw": TARGET[0], "camera": TARGET[1]},
                queries_sha256=after["queries_sha256"],
                checkpoint_sha256={"control": before["checkpoint_sha256"], "screened": after["checkpoint_sha256"]},
                metrics_sha256={"control": sha(control_folder / "metrics.json"), "screened": sha(args.screened / "metrics.json")},
                rows=rows, holdout=counts)


def check_geometry(body, evidence, branch):
    require(body["status"] == "RAW039_LEFT_GEOMETRY_EVALUATED" and body["step"] == evidence["step"]
            and (body["raw"], body["camera"]) == TARGET, "Geometry receipt has a different milestone or camera")
    require(body["checkpoint_sha256"] == evidence["checkpoint_sha256"][branch]
            and body["review_metrics_sha256"] == evidence["metrics_sha256"][branch],
            "Geometry receipt does not match the delivered milestone")
    require(tuple(body["boxes_xyxy"]["central"]) == ROI, "Geometry ROI differs from the visual comparison")
    left = next(r for r in evidence["rows"] if (r["raw"], r["camera"]) == TARGET)
    if "input_review_sha256" in body:
        require(body["input_review_sha256"] == left["sha256"][branch]
                and body["max_8bit_replay_error"] <= 1 and body["optimizer_updates_added"] == 0,
                "Geometry receipt does not replay the archived physical RGB")


def pack_proofs(args, evidence):
    proofs = {}
    for name, path in (("contract", args.contract), ("screen", args.screen_receipt),
                       ("run", args.run_receipt), ("geometry", args.geometry)):
        if path is None:
            continue
        body = read(path)
        if name == "run":
            if "step" in body:
                require(body["step"] == evidence["step"], "Run receipt has a different milestone")
            if "checkpoint_sha256" in body:
                require(body["checkpoint_sha256"] == evidence["checkpoint_sha256"]["screened"],
                        "Run receipt has a different checkpoint")
        if name == "screen":
            require(body["status"] == "INITIAL_STATIC_SCREEN_COMPLETE" and body["step"] == 0
                    and body["optimizer_updates"] == 0, "Initial screening was not performed before optimization")
            for field in ("static_rows", "observed_road_seed_rows"):
                row = body[field]
                require(row["before"] == row["after"] + row["removed"],
                        f"Inconsistent initial screen counts: {field}")
            static = body["static_rows"]
            require(static["removed"] == sum(static[key] for key in ("size_only", "opacity_only", "size_and_opacity")),
                    "Initial rejection groups do not reconstruct the removed row count")
        if name == "geometry":
            check_geometry(body.get("screened", body), evidence, "screened")
            if "control" in body:
                check_geometry(body["control"], evidence, "control")
        proofs[name] = dict(data=body, sha256=sha(path), name=f"{name}_receipt.json")
    if "screen" in proofs and "contract" in proofs:
        frozen = proofs["contract"]["data"]["initial_static_screen"]
        reported = proofs["screen"]["data"]["thresholds"]
        require(all(reported[key] == frozen[key] for key in ("max_sigma_m", "min_opacity")),
                "Initial screen receipt uses thresholds outside the frozen contract")
    return proofs


def values(data, prefix=""):
    """Render only immutable experiment fields from an optional native receipt."""
    for key, value in data.items():
        label = PROOF_LABELS.get(key, key)
        name = f"{prefix} · {label}" if prefix else label
        if isinstance(value, (str, int, float, bool)):
            yield name, value
        elif isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) for item in value):
            yield name, " / ".join(str(item) for item in value)
        elif isinstance(value, dict):
            yield from values(value, name)


def protocol_html(evidence):
    proofs = evidence["proofs"]
    if not proofs:
        return ""
    selected = {}
    key_includes = ("threshold", "counts", "inputs", "criteria", "immutable")
    for name in ("contract", "screen"):
        if name not in proofs:
            continue
        document = proofs[name]["data"]
        groups = {key: value for key, value in document.items()
                  if (key in PROOF_LABELS or any(term in key for term in key_includes))
                  and key not in ("before", "after", "source_sha256")}
        if "thresholds" in groups:
            groups["thresholds"] = {key: value for key, value in groups["thresholds"].items() if key in PROOF_LABELS}
        for key, val in values(groups):
            selected[key] = val
        if name == "screen":
            for key, label in (("max_sigma_m", "最大尺度 P100（m）"), ("opacity", "初始不透明度 P50")):
                percentile = "p100" if key == "max_sigma_m" else "p50"
                first, second = (document[side][key][percentile] for side in ("before", "after"))
                selected[label] = f"{first:.4g} → {second:.4g}"
    labels = dict(contract="冻结训练合同", screen="初始筛选回执", run="里程碑回执", geometry="raw039 几何诊断")
    links = " · ".join(f'<a href="{info["name"]}">{labels[name]}</a>' for name, info in proofs.items())
    if not selected:
        return f"<p>{links}</p>"
    rows = "".join(f"<tr><th>{escape(str(key))}</th><td>{escape(str(val))}</td></tr>" for key, val in selected.items())
    return f'<section><h2>冻结输入与初始筛选</h2><div class="table"><table>{rows}</table></div><p>{links}</p></section>'


def geometry_html(evidence):
    artifact = evidence["proofs"].get("geometry")
    if artifact is None:
        return ""
    document = artifact["data"]
    current = document.get("screened", document)
    current_stats = current["regions"]["central"]
    file = (ARTIFACTS / "S1_front3_20k_20261209/diagnosis" / f"step_{evidence['step']:06d}"
            / "039_CAM_FRONT_LEFT/evidence.json")
    old_stats = {}
    old_near = None
    if "control" in document:
        old_stats = document["control"]["regions"]["central"]
        old_near = old_stats.get("static_nearer_than_5m_alpha_t")
    elif file.is_file():
        archive = read(file)
        rgb = next(row for row in evidence["rows"] if (row["raw"], row["camera"]) == TARGET)
        require(archive["input_review_sha256"] == rgb["sha256"]["control"], "Archived geometry uses a different RGB")
        old_stats = archive["regions"]["central"]
        old_near = archive["suppression"]["static_nearer_than_5m"]["central_visible_mass_removed"]

    def median(stats, field):
        return (stats.get(field) or {}).get("median")

    near = current_stats.get("static_nearer_than_5m_alpha_t", current.get("static_nearer_than_5m_alpha_t"))
    rows = [
        ("0–5 m 静态层可见贡献", old_near, near),
        ("环境透射率", old_stats.get("environment_transmittance"), current_stats["environment_transmittance"]),
        ("高斯渲染深度中位数（m）", median(old_stats, "rendered_depth_m"), median(current_stats, "rendered_depth_m")),
        ("静态 LiDAR 实测深度中位数（m）",
         median(old_stats, "sparse_static_lidar_depth_m"), median(current_stats, "sparse_static_lidar_depth_m")),
        ("静态 LiDAR 有效像素数", old_stats.get("sparse_static_lidar_pixels"),
         current_stats["sparse_static_lidar_pixels"]),
    ]

    def number(value):
        return "—" if value is None else f"{value:,d}" if isinstance(value, int) else f"{value:.3f}"

    body = "".join(f"<tr><th>{label}</th><td>{number(old)}</td><td>{number(new)}</td></tr>" for label, old, new in rows)
    return f"""<section><h2>raw039 左前视中心框的几何证据</h2>
<div class="table"><table><thead><tr><th>指标</th><th>未筛选</th><th>初始筛选</th></tr></thead><tbody>{body}</tbody></table></div>
<p class="muted">几何指标从同机位的完整 480×320 复渲图归约至中心框。
0–5 m 可见贡献为各静态高斯不透明度乘前向透射率后在框内的均值。LiDAR 深度按稀疏有效点统计。</p>
</section>"""


def stage_links(report, step):
    links = []
    if report.name == f"step_{step:06d}":
        links.append(("实验首页", "../index.html"))
        other = 10000 if step == 5000 else 5000
        other_page = f"step_{other:06d}/index.html"
        if (report.parent / other_page).is_file():
            links.append((f"查看 {other // 1000}K", f"../{other_page}"))
    links.append(("原无筛选训练", local_url(RESEARCH / "S1_front3_10k_20261209/index.html", report)))
    return " · ".join(f'<a href="{path}">{label}</a>' for label, path in links)


def render(data, navigation):
    step = data["step"]
    model_keys = [key for key in MODELS if any(key in row["images"] for row in data["rows"])]
    cards = "".join(f'<figure id="panel-{key}"><div class="frame"><img id="image-{key}" alt="{MODELS[key]}">'
                    f'<span class="roi" aria-hidden="true"></span></div><figcaption>{MODELS[key]}'
                    f'<span id="score-{key}"></span></figcaption></figure>' for key in model_keys)
    raws = "".join(f'<option value="{raw}" {"selected" if raw == 39 else ""}>raw{raw:03}</option>' for raw in RAW_TIMES)
    cameras = "".join(f'<option value="{cam}" {"selected" if cam == "CAM_FRONT_LEFT" else ""}>{label}</option>'
                     for cam, label in CAMERA_LABELS.items())
    serialized = json.dumps(data["rows"], ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    excerpt = ""
    if data["holdout"]:
        labels = {
            **CAMERA_LABELS,
            "all": "全部 117 张",
            "without_threshold_selection_view": "其余 116 张 · 排除 raw039 左前视",
        }
        rows = "".join(
            f'<tr><th>{labels[cam]}</th><td>{row["control"]:.2f}</td><td>{row["screened"]:.2f}</td>'
            f'<td>{row["delta"]:+.2f}</td><td>{row["improved"]} / {row["views"]}</td></tr>'
            for cam, row in data["holdout"].items()
        )
        excerpt = f"""<section><h2>117 张留出实拍 · 有效像素 PSNR（dB）</h2>
<div class="table"><table><thead><tr><th>相机</th><th>未筛选</th><th>初始筛选</th>
<th>差值</th><th>提高视图数</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="muted">raw039 左前视用于定位历史遮挡谱系并选择初始尺度阈值。116 张汇总仅排除此视图，保留 raw039 的前视和右前视。</p></section>"""
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三前视 · 初始筛选 · {step//1000}K</title>
<style>
:root{{color-scheme:dark;--bg:#0b141e;--panel:#132333;--line:#30495c;--text:#e8f2fb;--muted:#b3c6d5;--accent:#83dfca}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1440px;margin:auto;padding:30px 22px 58px}}h1{{font-size:clamp(26px,4vw,42px);margin:12px 0 0}}
h2{{font-size:22px;margin:0 0 10px}}p{{margin:8px 0}}a{{color:var(--accent)}}section{{margin-top:25px}}
.muted{{color:var(--muted)}}.flow{{display:flex;align-items:center;gap:8px;overflow:auto;padding:12px;background:var(--panel);border:1px solid var(--line);border-radius:9px;margin:15px 0}}
.flow span{{white-space:nowrap;flex:1;text-align:center;background:#1d3749;padding:8px 12px;border-radius:6px}}
.controls{{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:12px 0}}label{{display:grid;gap:4px;color:var(--muted)}}
select{{font:inherit;color:var(--text);background:var(--panel);border:1px solid #55738b;border-radius:7px;padding:6px 10px}}
label.toggle{{display:flex;align-items:center;padding:6px 0}}[hidden]{{display:none!important}}
.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.frame{{position:relative}}img{{display:block;width:100%;height:auto;aspect-ratio:3/2}}
figcaption{{display:flex;justify-content:space-between;gap:7px;padding:7px 10px}}figcaption span{{color:var(--accent);white-space:nowrap}}
.roi{{display:none;position:absolute;left:29.1667%;top:28.125%;width:28.75%;height:29.0625%;border:1.5px solid var(--accent);pointer-events:none}}
.show-roi .roi{{display:block}}.table{{overflow:auto;border:1px solid var(--line);border-radius:8px}}
table{{width:100%;border-collapse:collapse;background:var(--panel);text-align:left;font-variant-numeric:tabular-nums}}
th,td{{padding:7px 10px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}}thead{{background:#1d3749}}
.foot{{font-size:14px;margin-top:20px}}
@media(max-width:850px){{.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:430px){{main{{padding:20px 12px 35px}}.cards{{grid-template-columns:1fr}}}}
</style><main>
<nav aria-label="关联报告">{navigation}</nav>
<h1>S1 三前视初始筛选 · {step//1000}K</h1><p class="muted">scene-065 · 三摄物理原机位 · 0 m</p>
<div class="flow" role="img" aria-label="同一场景与三摄输入，经初始筛选对照和等预算从零训练，生成原机位图像与留出指标">
<span>固定三摄 · 场景数据</span><b aria-hidden="true">→</b><span>未筛选 / 初始筛选</span><b aria-hidden="true">→</b>
<span>从零训练 · {step//1000}K</span><b aria-hidden="true">→</b><span>原机位 RGB · 留出 PSNR</span></div>
<section><h2>同机位完整图像</h2>
<div class="controls"><label>时刻<select id="raw">{raws}</select></label><label>相机<select id="camera">{cameras}</select></label>
<label class="toggle" id="roi-toggle"><input type="checkbox" id="mark">标出已知遮挡区域</label><span id="cohort" class="muted"></span></div>
<div class="cards" id="cards">{cards}</div><p class="muted" id="region-metric"></p></section>
{excerpt}{geometry_html(data)}{protocol_html(data)}
<p><a href="metrics.json">逐图指标与 SHA-256</a></p>
<p class="muted foot">免责声明　图卡 PSNR 相对同一份 480×320 Waymo 实拍计算。留出汇总使用训练入口的整流图和有效像素掩码。HUGSIM 图像保留原训练划分，OmniRe 40K 图像属于拟合时刻。</p>
</main><script>
const rows={serialized}, keys={json.dumps(model_keys)};
const raw=document.getElementById("raw"),cam=document.getElementById("camera"), mark=document.getElementById("mark");
const get=id=>document.getElementById(id);
function update(){{
 const row=rows.find(r=>r.raw===Number(raw.value)&&r.camera===cam.value);
 get("cohort").textContent=row.cohort==="fit"?"S1 拟合时刻":"S1 留出时刻";
 const focus=row.raw===39&&row.camera==="CAM_FRONT_LEFT";
 get("roi-toggle").hidden=!focus;
 get("cards").classList.toggle("show-roi",focus&&mark.checked);
 for(const key of keys){{
  get("panel-"+key).hidden=!(key in row.images);
  if(key in row.images)get("image-"+key).src=row.images[key];
  get("score-"+key).textContent=row.metrics[key] ? row.metrics[key].psnr_db.toFixed(2)+" dB" : "";
 }}
 const first=row.metrics.control.roi, next=row.metrics.screened.roi;
 get("region-metric").textContent=focus ?
  "raw039 中心框 RGB MAE · 未筛选 "+first.mae_gray.toFixed(2)+" → 初始筛选 "+next.mae_gray.toFixed(2)+" 灰阶" : "";
}}
raw.addEventListener("change",update);cam.addEventListener("change",update);mark.addEventListener("change",update);update();
</script></html>"""


def write(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screened", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=(5000, 10000))
    parser.add_argument("--control", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--screen-receipt", type=Path)
    parser.add_argument("--run-receipt", type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    args.report = (args.report or REPORT / f"step_{args.step:06d}").resolve()
    args.screened = args.screened.resolve()
    args.control = args.control.resolve() if args.control else None
    if args.geometry is None and (args.screened / "geometry.json").is_file():
        args.geometry = args.screened / "geometry.json"
    evidence = collect(args)
    evidence["proofs"] = pack_proofs(args, evidence)
    page = render(evidence, stage_links(args.report, args.step))
    args.report.mkdir(parents=True, exist_ok=True)
    for name, path in (("contract", args.contract), ("screen", args.screen_receipt),
                       ("run", args.run_receipt), ("geometry", args.geometry)):
        if path is not None:
            target = args.report / evidence["proofs"][name]["name"]
            if path.resolve() != target.resolve():
                shutil.copyfile(path, target)
    write(args.report / "metrics.json", json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write(args.report / "index.html", page)
    print(args.report / "index.html")


if __name__ == "__main__":
    main()
