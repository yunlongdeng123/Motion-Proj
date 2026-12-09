"""Publish matched S1 milestones using the verified HUGSIM initialization receipts."""

import argparse
from html import escape
import json
from pathlib import Path
import re
import shutil
import sys


WORKSPACE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WORKSPACE / "_remote/S1_front3_capture_screen_20261210/stage/review"))
import build_capture_screen as capture


prior = capture.prior
read, require, sha = capture.read, capture.require, capture.sha
REPORT = prior.RESEARCH / "S1_front3_hugsim_screen_20261210"
FIT = [raw for raw in range(199) if raw % 5 != 4]
SCREEN = {"max_sigma_m": 10.0, "min_opacity": .005}
COVERAGE_KEY = "checks/hugsim_static_coverage.json"
EARLY = ((4, "前视 · 道路标线"), (9, "前视 · 道路标线"))
SOURCE_RETURNS = {"110": 47292, "115": 69894, "168": 45846}
HUGSIM_MANIFEST = prior.RESEARCH / "hugsim_alignment_20261206/evidence/frozen_inputs.json"


def checked_rgb_views(selection):
    require(sha(HUGSIM_MANIFEST) == selection["frozen_manifest_sha256"],
            "The HUGSIM RGB archive does not match the replay source")
    published = read(HUGSIM_MANIFEST)["hugsim"]
    stats = {}
    for camera in prior.CAMERAS:
        counts = []
        for raw in FIT:
            row = selection["per_fit_view"][f"{raw:03d}/{camera}"]
            require(row["rgb_sha256"] == published[f"images/{camera}/{raw:06d}.png"]["sha256"]
                    and re.fullmatch(r"[0-9a-f]{64}", row["depth_sha256"])
                    and type(row["projected_votes"]) is int and row["projected_votes"] >= 0,
                    f"Frozen fit-view input differs at {raw:03d}/{camera}")
            counts.append(row["projected_votes"])
        require(sum(counts) > 0, f"No color projections from {camera}")
        stats[camera] = {"fit_views": len(counts), "positive_votes_views": sum(v > 0 for v in counts),
                         "projected_votes": sum(counts)}
    return stats


def check_receipts(args, evidence):
    bootstrap = read(args.hugsim_receipt)
    selection = read(args.selection)
    contract = evidence["proofs"]["contract"]["data"]
    screen = evidence["proofs"]["screen"]["data"]
    run = evidence["proofs"]["run"]["data"]
    require(bootstrap["status"] == "HUGSIM_STATIC_BOOTSTRAP_VERIFIED"
            and sha(args.hugsim_receipt) == contract["hugsim_static_bootstrap_sha256"]
            and bootstrap == contract["hugsim_static_bootstrap"]
            and bootstrap["installed_static_ply_sha256"] == contract["initialized_static_ply_sha256"],
            "Installed static seed input differs from the frozen training contract")
    require(selection["status"] == "HUGSIM_STATIC_SELECTION_REPLAY_VERIFIED"
            and sha(args.selection) == bootstrap["source_selection_sha256"]
            and selection["mapping_sha256"] == bootstrap["source_world_npz_sha256"]
            and all(selection["exact_frozen_match"].get(key) is True for key in
                    ("measured_centroids", "distinct_frame_support", "fitted_physical_camera_queries"))
            and selection["archived_reference"]["original_frozen_cloud_matches_final_ply"] is True,
            "HUGSIM input selection does not match the frozen replay")
    fit_keys = {f"{raw:03d}/{camera}" for raw in FIT for camera in prior.CAMERAS}
    require(bootstrap["fit_raws"] == selection["fit_raws"] == FIT and selection["heldout_raws_used"] == 0
            and selection["fitted_rgb_views"] == contract["fit_views"] == len(fit_keys) == 480
            and selection["per_fit_view"].keys() == fit_keys and contract["heldout_views"] == 117,
            "HUGSIM static input does not use the exact 160 capture / 480 projection fit set")
    returns = selection["known_source_returns"]
    require(returns.keys() == SOURCE_RETURNS.keys() and all(
        returns[raw]["raw"] == int(raw) and returns[raw]["original_velodyne_row"] == index
        and 0 <= returns[raw]["point_equivalence_m"] < .001 and returns[raw]["padded_vehicle_axis_margin_m"] < 0
        for raw, index in SOURCE_RETURNS.items()), "Known source returns do not match the excluded capture returns")
    ground, background, static = (bootstrap[f"{pool}_rows"] for pool in ("ground", "background", "static"))
    require(0 < ground == selection["counts"]["ground"]["rows"]
            and 0 < background == selection["counts"]["background"]["rows"]
            and static == ground + background == selection["final_static_rows"] == screen["static_rows"]["before"]
            and screen["static_rows"]["after"] > 0, "HUGSIM ground/background and native Gaussian counts differ")
    require(contract["initial_static_screen"] == SCREEN
            and contract["configuration_changes"]["hugsim_static_seed_only"] is True
            and screen["observed_road_seed_rows"] == {"before": 0, "after": 0, "removed": 0},
            "Unexpected native static initialization or separate road seed append")
    stage = run["stages"][f"formal_{args.step // 1000}k_review"]
    require(run["contract_sha256"] == sha(args.contract) and stage["step"] == args.step
            and run["initial_screens"]["formal_0_to_2k"]["sha256"] == sha(args.screen_receipt),
            "This milestone or its initial screen is outside the reviewed run")
    sources = {
        "bootstrap": {"data": bootstrap, "sha256": sha(args.hugsim_receipt), "name": "hugsim_receipt.json"},
        "selection": {"data": selection, "sha256": sha(args.selection), "name": "hugsim_selection.json"},
    }
    evidence["hugsim_rgb_projection_coverage"] = checked_rgb_views(selection)
    if (digest := contract["source_sha256"].get(COVERAGE_KEY)) is not None:
        coverage = read(args.coverage)
        require(sha(args.coverage) == digest and coverage["status"] == "HUGSIM_S1_PHYSICAL_VIEW_COVERAGE_VERIFIED"
                and coverage["fit_raws"] == FIT and coverage["fit_views"] == 480 and coverage["heldout_views"] == 117,
                "Sealed HUGSIM physical-camera coverage differs")
        sources["coverage"] = {"data": coverage, "sha256": digest, "name": "hugsim_static_coverage.json"}
    return sources


def early_views(args):
    before = args.control or prior.CONTROL / f"step_{args.step:06d}"
    rows = []
    for directory in (before, args.screened):
        native = read(directory / "metrics.json")["heldout"]["rows"]
        rows.append({(r["raw"], r["camera"]): r["valid_psnr_db"] for r in native})
    return [dict(raw=raw, camera="CAM_FRONT", label=label, control=rows[0][raw, "CAM_FRONT"],
                 screened=rows[1][raw, "CAM_FRONT"]) for raw, label in EARLY]


def input_section(data):
    sources = data["hugsim_static"]
    replay = sources["selection"]["data"]
    native = data["proofs"]["screen"]["data"]["static_rows"]
    boot = sources["bootstrap"]["data"]
    archived = replay["archived_reference"]
    camera_stats = data["hugsim_rgb_projection_coverage"]
    voted = "／".join(str(camera_stats[camera]["positive_votes_views"]) for camera in prior.CAMERAS)
    entries = [
        ("筛选所用 LiDAR 时刻／赋色相机图像", "160／480"),
        ("产生赋色样本的前视／左前视／右前视图像", voted),
        ("跨帧体素匹配后", f'{replay["measured_centroids"]:,}'),
        ("可赋色种子／最终静态种子", f'{replay["colored_before_final_selection"]:,}／{boot["static_rows"]:,}'),
        ("最终地面／非地面种子", f'{boot["ground_rows"]:,}／{boot["background_rows"]:,}'),
        ("S1 静态高斯第 0 步筛选", f'{native["before"]:,} → {native["after"]:,}（排除 {native["removed"]:,}）'),
        ("S1 另行追加道路点数", "0"),
    ]
    names = {"bootstrap": "S1 静态输入回执", "selection": "HUGSIM 三道筛选回执", "coverage": "三前视物理机位复核"}
    proof_links = [f'<a href="{entry["name"]}">{names[key]}</a>' for key, entry in sources.items()]
    proof_links += ['<a href="screen_receipt.json">第 0 步筛选回执</a>', '<a href="contract_receipt.json">冻结训练合同</a>']
    rows = "".join(f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in entries)
    return f"""<section><h2>静态种子与训练输入</h2><div class="table"><table>{rows}</table></div>
<p>速度扩张框按采集时刻排除动态物体。静态回波在 0.10 m 体素内至少跨两个拟合时刻。
赋色需要拟合视图的投影深度差小于 0.30 m。复核通过的地面和非地面点一起送入 S1。</p>
<p>历史伪影关联的 raw110、raw115 和 raw168 三条回波均落入速度扩张框，在体素聚合前被排除。</p>
<p>历史 HUGSIM 对照图所用静态输入来自固定边距框，共 {archived['final_rows']:,} 点。
本次在速度扩张框结果上重新执行体素支持、深度赋色与地面划分。</p>
<p>第 0 步排除最大主轴标准差 &gt; 10 m 或初始不透明度 &lt; 0.005 的静态高斯。既有道路监督照常启用。</p>
<p>{' · '.join(proof_links)}</p></section>"""


def early_section(data):
    rows = "".join(
        f'<tr><th>raw{r["raw"]:03d} {escape(r["label"])}</th><td>{r["control"]:.2f}</td>'
        f'<td>{r["screened"]:.2f}</td><td>{r["screened"] - r["control"]:+.2f}</td></tr>'
        for r in data["early_native_holdout"]
    )
    return f"""<section><h2>开头时刻的留出前视</h2><div class="table"><table><thead><tr><th>图像</th>
<th>未筛选 PSNR（dB）</th><th>HUGSIM 筛选 PSNR（dB）</th><th>差值</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="muted">两帧均按全图有效像素评价。原位浏览页可切换至 raw004。</p></section>"""


def render(data, navigation):
    step = data["step"] // 1000
    cases = capture.target_panel(data) + capture.supplemental_panels(data)
    cases = cases.replace("联合筛选 · 同预算", "HUGSIM 筛选 · 同预算")
    benchmark = capture.benchmark_html(data).replace("联合筛选", "HUGSIM 筛选").replace(
        "用于选择尺度阈值的 raw039 左前视", "已用于历史诊断的 raw039 左前视")
    geometry = prior.geometry_html(data).replace("初始筛选", "HUGSIM 筛选")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>S1 · HUGSIM 静态筛选 · {step}K</title>
<style>
:root{{color-scheme:dark;--bg:#0b141e;--panel:#132333;--line:#30495c;--text:#e8f2fb;--muted:#b3c6d5;--accent:#83dfca}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1440px;margin:auto;padding:30px 22px 58px}}h1{{font-size:clamp(26px,4vw,42px);margin:12px 0 0}}
h2{{font-size:22px;margin:0 0 10px}}p{{margin:8px 0}}a{{color:var(--accent)}}section{{margin-top:24px}}
.muted{{color:var(--muted)}}.flow{{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:12px;background:var(--panel);border:1px solid var(--line);border-radius:9px;margin:15px 0}}
.flow span{{background:#1d3749;padding:8px 10px;border-radius:6px}}.flow b{{color:var(--accent)}}
.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
img{{display:block;width:100%;height:auto;aspect-ratio:3/2}}figcaption{{padding:7px 10px}}
.table{{overflow:auto;border:1px solid var(--line);border-radius:8px}}table{{width:100%;border-collapse:collapse;background:var(--panel);text-align:left;font-variant-numeric:tabular-nums}}
th,td{{padding:7px 10px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}}thead{{background:#1d3749}}
.foot{{font-size:14px;margin-top:20px}}@media(max-width:850px){{.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:430px){{main{{padding:20px 12px 35px}}.cards{{grid-template-columns:1fr}}}}
</style><main><nav>{navigation} · <a href="main_views.html">18 组原位图像</a></nav>
<h1>S1 · HUGSIM 静态筛选 · {step}K</h1><p class="muted">Waymo scene-065 · 三前视 · 物理原机位 · 0 m</p>
<div class="flow" role="img" aria-label="Waymo 首回波依次经过扩张框排除、跨帧体素筛选和投影深度赋色，生成地面与非地面种子，再输入 S1 从零训练">
<span>Waymo 首回波</span><b aria-hidden="true">→</b><span>速度扩张框</span><b aria-hidden="true">→</b>
<span>跨帧体素</span><b aria-hidden="true">→</b><span>投影深度与赋色</span><b aria-hidden="true">→</b>
<span>地面／非地面种子</span><b aria-hidden="true">→</b><span>S1 第 0 步检查与 {step}K 训练</span></div>
{cases}{benchmark}{geometry}{input_section(data)}{early_section(data)}
<p><a href="metrics.json">逐图指标与校验摘要</a> · <a href="run_receipt.json">里程碑执行记录</a></p>
<p class="muted foot">免责声明　raw039 图卡 PSNR 使用原 40K 比较页的实拍。raw044／049 使用 S1 物理原位整流实拍与固定历史像素范围，强紫阈值为 min(R,B)−G &gt; 15。留出汇总按 S1 有效像素。与无筛选 S1 的差值衡量完整初始化方案的合计影响。OmniRe 40K 图卡为拟合视图。</p>
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True, type=int, choices=(5000, 10000))
    for key in ("screened", "contract", "screen-receipt", "hugsim-receipt", "run-receipt"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("control", "report", "selection", "coverage", "geometry", "focus-screened", "focus-control"):
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    args.report = (args.report or REPORT / f"step_{args.step:06d}").resolve()
    args.screened = args.screened.resolve()
    args.selection = args.selection or args.hugsim_receipt.with_name("hugsim_selection.json")
    args.coverage = args.coverage or Path(__file__).resolve().parents[1] / COVERAGE_KEY
    args.focus_screened = args.focus_screened or args.screened / "capture_focus_screened"
    args.focus_control = args.focus_control or args.screened / "capture_focus_control"
    if args.geometry is None and (inferred := args.screened / "geometry.json").is_file():
        args.geometry = inferred
    result = prior.collect(args)
    require(result["holdout"] and result["holdout"]["all"]["views"] == 117, "Milestone must have all 117 held-out views")
    result["proofs"] = prior.pack_proofs(args, result)
    result["hugsim_static"] = check_receipts(args, result)
    result["early_native_holdout"] = early_views(args)
    result["capture_focus"], result["capture_focus_metrics_sha256"] = capture.focus_views(args, result)
    navigation = prior.stage_links(args.report, args.step)
    page = render(result, navigation)
    main_views = prior.render(result, navigation + ' · <a href="index.html">三个伪影对照</a>')
    main_views = main_views.replace("初始筛选", "HUGSIM 筛选").replace(
        "raw039 左前视用于定位历史遮挡谱系并选择初始尺度阈值。", "raw039 左前视已用于历史诊断。")
    sources = {"contract": args.contract, "screen": args.screen_receipt, "run": args.run_receipt, "geometry": args.geometry,
               "bootstrap": args.hugsim_receipt, "selection": args.selection, "coverage": args.coverage}
    args.report.mkdir(parents=True, exist_ok=True)
    for name, entry in {**result["proofs"], **result["hugsim_static"]}.items():
        source, target = sources[name], args.report / entry["name"]
        if target.resolve() != source.resolve():
            shutil.copyfile(source, target)
    prior.write(args.report / "metrics.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    prior.write(args.report / "main_views.html", main_views)
    prior.write(args.report / "index.html", page)
    print(args.report / "index.html")


if __name__ == "__main__":
    main()
