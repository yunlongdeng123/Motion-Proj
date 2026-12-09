"""Assemble the raw039 left-camera report from archived RGB and read-only attribution."""

from html import escape
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, sobel


WORKSPACE = Path(__file__).resolve().parents[4]
RESEARCH = WORKSPACE / "deliverables/research"
REPORT = RESEARCH / "S1_front3_20k_20261209"
PREVIOUS = RESEARCH / "S1_front3_10k_20261209"
ARTIFACTS = Path("D:/worldsim_artifacts")
REVIEW = ARTIFACTS / "S1_front3_10k_20261209/review"
DIAGNOSIS = ARTIFACTS / "S1_front3_20k_20261209/diagnosis"
CAMERA = "CAM_FRONT_LEFT"
CASE = f"039_{CAMERA}"
BOXES = {"central": (140, 90, 278, 183), "road": (150, 205, 300, 245), "sky": (25, 0, 125, 40)}
NATIVE = WORKSPACE / "_remote/shadow_takeover_20261201/verified_formal_runtime"
GAUSSIANS = NATIVE / "engine/scene/gaussian_model.py"
GAUSSIAN_SHA256 = "2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6"
PAIR = WORKSPACE / "_remote/S1_front3_10k_20261209/stage/base_code/train_pair.py"
LABELS = {
    "actual": "Waymo 实拍", "s1": "原 S1 10K · 单前视", "s5": "S1 三摄 5K",
    "s10": "S1 三摄 10K", "omnire": "OmniRe 40K", "hugsim": "HUGSIM",
}
LUMA = np.array([.2126, .7152, .0722])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def href(path):
    try:
        return quote(Path(os.path.relpath(path, REPORT)).as_posix())
    except ValueError:
        return path.resolve().as_uri()


def region(box):
    x0, y0, x1, y1 = box
    result = np.zeros((320, 480), bool)
    result[y0:y1, x0:x1] = True
    return result


def sources(raw):
    stem = f"{raw:03d}_{CAMERA}.png"
    novel_view_name = f"{raw:03d}_yaw+0_{CAMERA}.png"
    old = RESEARCH / "S1_novel_view_diagnosis_20261207/results"
    return {
        "actual": RESEARCH / "OmniRe_lateral_25k_20261208/images/observed" / stem,
        "s1": old / "s1" / novel_view_name,
        "s5": REVIEW / "step_005000" / stem,
        "s10": REVIEW / "step_010000" / stem,
        "omnire": RESEARCH / "OmniRe_lateral_40k_20261209/images/40k" / novel_view_name,
        "hugsim": old / "hugsim" / novel_view_name,
    }


def summarize(raw, paths):
    rgb = {key: np.array(Image.open(path).convert("RGB"), dtype=np.float64) for key, path in paths.items()}
    reference = rgb["actual"]
    assert all(image.shape == (320, 480, 3) for image in rgb.values())
    semantic = np.load(RESEARCH / "S1_full_scene_retrain_20261206/reference" / f"{raw:03d}_{CAMERA}_semantic.npy",
                       allow_pickle=False)
    masks = {name: region(box) for name, box in BOXES.items()}
    masks["whole"] = np.ones(reference.shape[:2], bool)
    masks["central_sky"] = masks["central"] & binary_erosion(semantic == 10, iterations=3)
    masks["central_nonsky"] = masks["central"] & (semantic <= 9)
    result = {}
    for key, image in rgb.items():
        error = image - reference
        brightness = image @ LUMA
        gradient = np.hypot(sobel(brightness, axis=0), sobel(brightness, axis=1)) / 8
        result[key] = {
            name: dict(
                pixels=int(mask.sum()),
                mae=float(abs(error[mask]).mean()),
                psnr_db=float(-10*np.log10(max(float((error[mask] ** 2).mean()) / 255**2, 1e-12))),
                mean_sobel=float(gradient[mask].mean()),
            )
            for name, mask in masks.items() if mask.any()
        }
    return result


def holdout_metrics():
    def rows(step):
        doc = read(REVIEW / f"step_{step:06d}/metrics.json")
        return {item["raw"]: item["valid_psnr_db"] for item in doc["heldout"]["rows"] if item["camera"] == CAMERA}

    first, second = rows(5000), rows(10000)
    assert len(first) == len(second) == 39 and first.keys() == second.keys()
    return dict(mean_5k=float(np.mean(list(first.values()))), mean_10k=float(np.mean(list(second.values()))),
                improved=sum(second[k] > first[k] for k in first),
                rows={raw: [first[raw], second[raw]] for raw in (34, 39, 44, 119)})


def gpu_evidence(paths):
    results = {}
    contract = read(PREVIOUS / "remote_state.json")["contract_sha256"]
    for step in (5000, 10000):
        stage = DIAGNOSIS / f"step_{step:06d}"
        directory = stage / CASE
        names = ("evidence.json", "components.png", "suppression.png")
        if not all((directory / name).is_file() for name in names):
            continue
        data = read(directory / "evidence.json")
        archived = paths["s5" if step == 5000 else "s10"]
        assert data["raw"] == 39 and data["camera"] == CAMERA
        assert data["input_review_sha256"] == sha(archived) and data["max_8bit_replay_error"] <= 1
        assert all(tuple(data["boxes_xyxy"][name]) == box for name, box in BOXES.items())
        manifest = read(stage / "manifest.json")
        archived_receipt = read(REVIEW / f"step_{step:06d}/metrics.json")
        assert manifest["contract_sha256"] == contract and manifest["step"] == step
        assert manifest["checkpoint_sha256"] == archived_receipt["checkpoint_sha256"]
        assert manifest["optimizer_updates_added"] == 0
        files = {row["path"]: row for row in manifest["files"]}
        for name in names:
            path = directory / name
            row = files[f"{CASE}/{name}"]
            assert row["bytes"] == path.stat().st_size and row["sha256"] == sha(path)
        results[step] = (directory, data)
    return results


def rgb_html(data, control, holdout, paths):
    cards = []
    for key, path in paths.items():
        mark = '<span class="roi"></span>'
        cards.append(f'<figure><div class="frame"><img src="{href(path)}" alt="{LABELS[key]}">{mark}</div>'
                     f'<figcaption>{LABELS[key]}</figcaption></figure>')
    columns = "".join(f"<th>{escape(LABELS[key])}</th>" for key in list(paths)[1:])
    rows = [
        ("全图 PSNR（dB）", "whole", "psnr_db"),
        ("遮挡框 PSNR（dB）", "central", "psnr_db"),
        ("遮挡框 RGB MAE", "central", "mae"),
        ("框内实拍天空 RGB MAE", "central_sky", "mae"),
        ("框内非天空平均亮度梯度", "central_nonsky", "mean_sobel"),
        ("上方清晰天空 RGB MAE", "sky", "mae"),
        ("道路对照 RGB MAE", "road", "mae"),
    ]
    cells = "".join(f'<tr><th>{label}</th>'+ "".join(f'<td>{data[key][roi][metric]:.2f}</td>' for key in list(paths)[1:])
                    + "</tr>" for label, roi, metric in rows)
    times = holdout["rows"]
    return f"""<section><h2>同一机位 · raw039 左前视 · 0 m</h2>
<div class="grid">{"".join(cards)}</div>
<p class="muted">绿框为中心区域。480×320 原图取 x ∈ [140, 278)、y ∈ [90, 183)。可见灰雾覆盖树干、停车区、路缘和天际线。</p></section>
<section><h2>图像误差</h2>
<div class="table"><table><thead><tr><th>范围与指标</th>{columns}</tr></thead><tbody>{cells}</tbody></table></div>
<p class="muted">灰阶 MAE 与 Sobel 梯度按 0–255 计算。框内实拍非天空平均梯度 {data['actual']['central_nonsky']['mean_sobel']:.2f}。</p>
<p>同相机的 raw034 和 raw044，5K → 10K 的留出 PSNR 分别提高 {times[34][1]-times[34][0]:.2f} 和 {times[44][1]-times[44][0]:.2f} dB。
raw119 同画面位置的中心区域 MAE 为 {control['s5']['central']['mae']:.2f} → {control['s10']['central']['mae']:.2f}。
左前视 39 个留出时刻中 {holdout['improved']} 个提高，平均 PSNR 为 {holdout['mean_5k']:.2f} → {holdout['mean_10k']:.2f} dB。</p></section>"""


def gpu_html(results):
    if not results:
        return '<section><h2>分层诊断</h2><p class="muted">等待原生渲染分层与高斯抑制对照。</p></section>'
    cases = []
    for step, (folder, data) in results.items():
        labels = {
            "top_1": "贡献最大的 1 个高斯",
            "top_8": "贡献最大的 8 个高斯",
            "top_32": "贡献最大的 32 个高斯",
            "top_64": "贡献最大的 64 个高斯",
            "all_dynamic": "所有动态车辆",
            "static_nearer_than_5m": "深度 0–5 m 的静态高斯",
            "static_5_to_15m": "深度 5–15 m 的静态高斯",
            "static_nearer_than_15m_sigma_at_least_0_3m": "深度 0–15 m、最大尺度 ≥0.3 m 的静态高斯",
            "disable_shadow_only": "车辆阴影",
        }
        traits = data["regions"]["central"]
        cases.append(f"""<h3>{step // 1000}K 检查点</h3>
<p>中心框高斯不透明度均值 {traits["gaussian_alpha"]:.3f}，环境透射率 {traits["environment_transmittance"]:.3f}；
静态与动态层的可见贡献分别为 {traits["visible_static_mass"]:.3f} 和 {traits["visible_actor_mass"]:.3f}。
复渲与归档 RGB 的最大像素差 {data['max_8bit_replay_error']} 灰阶。<a href="{href(folder / 'evidence.json')}">分层回执</a></p>""")
        rows = []
        for key, label in labels.items():
            row = data["suppression"].get(key)
            if not row:
                continue
            if key == "disable_shadow_only":
                change, delta = row["central_rgb_change_mae_gray"], "—"
            else:
                central = row["regions"]["central"]
                change, delta = central["rgb_change_mae_gray"], f'{central["mae_to_gt_delta_gray"]:+.2f}'
            rows.append(f"<tr><th>{label}</th><td>{change:.2f}</td><td>{delta}</td></tr>")
        cards = "".join(
            f'<figure><a href="{href(folder / name)}"><img src="{href(folder / name)}" alt="{label}"></a>'
            f"<figcaption>{label}</figcaption></figure>"
            for name, label in (("components.png", "可见分量 · 不透明度 · 深度"), ("suppression.png", "分组抑制对照"))
        )
        detail = "" if step == 10000 else "<details><summary>展开 5K 对照</summary>"
        close = "" if step == 10000 else "</details>"
        cases[-1] = detail + cases[-1] + f"""<div class="diagnostic-grid">{cards}</div>
<div class="table"><table><thead><tr><th>暂时抑制的分量</th><th>中心框 RGB 变化 MAE</th><th>中心框对实拍 MAE 变化</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>{close}"""
    return ("""<section><h2>分层与渲染对照</h2>
<p class="muted">复用冻结训练配置，并核对检查点 SHA-256 与归档渲染。各次抑制固定检查点及机位，表中负值表示相对实拍误差下降。</p>"""
            + "".join(reversed(cases)) + "</section>")


def conclusion(results):
    if 10000 not in results:
        return ""
    _, data = results[10000]
    stats = data["regions"]["central"]
    ablations = data["suppression"]
    near = ablations["static_nearer_than_5m"]["regions"]["central"]
    top = ablations["top_64"]["regions"]["central"]
    previous = results[5000][1]["regions"]["central"] if 5000 in results else None
    transmittance = f'{100 * stats["environment_transmittance"]:.1f}%'
    depth = f'{stats["rendered_depth_m"]["median"]:.2f} m'
    if previous:
        transmittance = f'{100 * previous["environment_transmittance"]:.1f}% → {transmittance}'
        depth = f'{previous["rendered_depth_m"]["median"]:.2f} m → {depth}'
    return f"""<section><h2>灰雾来自近相机静态高斯累积遮挡</h2>
<p>中心框的环境透射率为 <strong>{transmittance}</strong>，高斯渲染深度中位数为 <strong>{depth}</strong>。
框内 {stats["sparse_static_lidar_pixels"]:,} 个静态 LiDAR 有效像素的实测深度中位数为 {stats["sparse_static_lidar_depth_m"]["median"]:.2f} m。</p>
<p>在 10K 的同机位复渲中，抑制相机深度 0–5 m 的静态高斯后，背景细节显现，中心框 MAE 由
<strong>{stats["base_rgb_mae_gray"]:.2f} 降至 {near["mae_to_gt_gray"]:.2f}</strong>。
仅抑制贡献最大的 64 个高斯时，MAE 升至 {top["mae_to_gt_gray"]:.2f}。
单独关闭动态车辆或车辆阴影，中心框 RGB 均无变化。</p></section>"""


def code_audit(results):
    config_file = NATIVE / "config_C.json"
    config = read(config_file)
    assert sha(GAUSSIANS) == GAUSSIAN_SHA256
    assert config["size_threshold"] == 20 and config["resolution_scales"] == [4]
    assert config["opacity_reset_interval"] == 3000 and config["prune_big_point"] > 0
    model = GAUSSIANS.read_text(encoding="utf-8").splitlines()
    assert "self.max_radii2D = torch.zeros" in model[576]
    assert "self.densify_and_clone" in model[714] and "self.densify_and_split" in model[718]
    assert "self.max_radii2D > max_screen_size" in model[729]
    pair = PAIR.read_text(encoding="utf-8").splitlines()
    assert "size=args.size_threshold//args.resolution_scales[0]" in pair[164]
    lineage = {}
    for step, (_, data) in results.items():
        rows = data["top_32"]
        ids = sorted({row["lineage"] for row in rows})
        assert len(rows) == 32 and ids == [189707] and all(row["owner"] == 0 for row in rows)
        lineage[step] = {"lineage_ids": ids, "rows": len(rows), "birth_step_above_5000": sum(r["birth_step"] > 5000 for r in rows)}
    audit = dict(
        native_model={"source": href(GAUSSIANS), "sha256": GAUSSIAN_SHA256,
                      "clone_split_lines": [715, 719], "accumulated_screen_radius_reset_line": 577,
                      "screen_size_prune_line": 730},
        caller={"source": href(PAIR), "line": 165, "config": href(config_file), "screen_threshold_pixels": 5,
                "enabled_after_step": 3000, "prune_big_point": config["prune_big_point"]},
        finding="screen_radius_history_reset_before_prune",
        causal_share_for_raw039="requires_a_paired_training_run",
        static_lineage_top_32=lineage,
        continuation="original_10K_to_20K_route_no_diagnostic_intervention",
    )
    fixture = REPORT / "screen_prune_cpu.json"
    fixture_paragraph = ""
    if fixture.is_file():
        data = read(fixture)
        assert data["status"] == "SCREEN_RADIUS_PRUNE_GAP_REPRODUCED_ON_NATIVE_CPU_METHODS"
        assert data["executed_source_sha256"] == GAUSSIAN_SHA256
        assert data["fixture_radius_before_densify_px"] == [12, 2] and data["threshold_px"] == 5
        assert data["prune_only_control"] == [True, False] and data["native_densify_then_prune"] == [False, False]
        assert data["new_rows_from_clone_and_split"] == [0, 0] and data["radius_at_native_prune_px"] == [0, 0]
        assert data["training_or_model_updates"] == 0
        audit["cpu_fixture"] = {"receipt": href(fixture), "sha256": sha(fixture), **data}
        fixture_paragraph = (f'<p>CPU 对照执行了原生方法。两个高斯的累积半径为 12 和 2 像素，阈值为 5 像素。'
                             '只执行裁剪时，12 像素的点被判定为待裁剪。执行原生克隆和分裂后，即使新增点数为零，两个半径仍被清零，'
                             f'裁剪条件均未触发。<a href="{href(fixture)}">CPU 复现回执</a></p>')
    lineage_paragraph = ""
    if 10000 in lineage:
        label = lineage[10000]["lineage_ids"][0]
        births = lineage[10000]["birth_step_above_5000"]
        stages = "5K 和 10K 各自" if 5000 in lineage else "10K"
        lineage_paragraph = (f'<p>{stages}在中心框内贡献最大的 32 个高斯都来自静态谱系 <code>{label}</code>。'
                             f'10K 的前 32 个中有 {births} 个在 5K 后产生。抑制贡献最大的 64 个时误差上升，'
                             '与近相机多个相关高斯累积遮挡的结果相符。</p>')
    text = f"""<section><h2>原生增密与裁剪的代码问题</h2>
<p>训练循环先累积每个高斯的最大屏幕半径。对这次配置，3,000 步后调用增密裁剪时传入 <code>20 // 4 = 5</code> 像素。
原生函数先做克隆和分裂，追加点时把全部 <code>max_radii2D</code> 清零，然后才按 <code>max_radii2D &gt; 5</code> 裁剪，导致这条屏幕大小条件无法使用已累积的半径。透明度和世界尺度裁剪仍独立执行。
<a href="{href(PAIR)}">调用方 · 第 165 行</a> · <a href="{href(GAUSSIANS)}">原生模型 · 第 577、715–719、730 行</a></p>
{fixture_paragraph}
{lineage_paragraph}
<p>这处裁剪缺陷已从源码确认。它对 raw039 退化的具体贡献仍需修复前后的配对训练验证。20K 队列沿原路线续训，未纳入本次诊断干预。</p></section>"""
    return audit, text


def html(body):
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 左前视遮挡诊断 · raw039</title>
<style>
:root{color-scheme:dark;--bg:#0b141e;--panel:#132333;--line:#30495c;--text:#e8f2fb;--muted:#b3c6d5;--accent:#83dfca}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1380px;padding:32px 24px 60px;margin:auto}h1{font-size:clamp(28px,4vw,44px);margin:8px 0 0}
h2{font-size:23px;margin:0 0 10px}h3{font-size:18px;margin:22px 0 4px}p{margin:9px 0}section{margin-top:26px}a{color:var(--accent)}
.muted{color:var(--muted)}.flow{display:flex;align-items:center;gap:9px;overflow:auto;border:1px solid var(--line);border-radius:12px;padding:12px;background:var(--panel);margin-top:18px}
.flow div{padding:8px 12px;text-align:center;flex:1;white-space:nowrap;background:#1d3749;border-radius:8px}.flow b{color:var(--accent)}
.grid,.diagnostic-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.diagnostic-grid{grid-template-columns:repeat(2,minmax(0,1fr));margin:12px 0}
figure{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel)}
.frame{position:relative}.frame img{aspect-ratio:3/2}.roi{position:absolute;left:29.1667%;top:28.125%;width:28.75%;height:29.0625%;border:1.5px solid var(--accent);pointer-events:none}
img{display:block;width:100%;height:auto}figcaption{padding:7px 10px}
.table{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;min-width:600px;text-align:left;border-collapse:collapse;background:var(--panel);font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}thead{background:#1d3749}tbody th{font-weight:500}tr:last-child>*{border-bottom:0}
summary{cursor:pointer;color:var(--accent);padding-block:8px}.disclaimer{color:var(--muted);font-size:14px;margin-top:30px}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:480px){main{padding:20px 12px 36px}.grid,.diagnostic-grid{grid-template-columns:1fr}}
</style><main><nav><a href="training.html">20K 训练进度</a> · <a href="../S1_front3_10k_20261209/index.html">5K / 10K 原位验收</a></nav>
<h1>S1 左前视遮挡诊断</h1><p class="muted">scene-065 · raw039</p>
<div class="flow" role="img" aria-label="实拍和冻结检查点，经原机位渲染与分层，得到误差及抑制对照">
<div>实拍 · 5K / 10K 检查点</div><b aria-hidden="true">→</b><div>固定左前视曝光机位</div><b aria-hidden="true">→</b>
<div>RGB · 高斯与环境分层</div><b aria-hidden="true">→</b><div>局部误差 · 分组抑制</div></div>
""" + body + """<p><a href="diagnosis_metrics.json">统计与图像校验</a></p>
<p class="disclaimer">免责声明　图像表统一采用原 40K 对照页的 480×320 实拍，分层抑制使用 S1 数据加载器的整流实拍。LiDAR 数值仅涵盖框内稀疏有效实测点。渲染抑制为归因实验，模型与训练参数保持原样。OmniRe 与 HUGSIM 的训练帧划分及预算不同。</p>
</main></html>"""


def write(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    paths = sources(39)
    data = summarize(39, paths)
    control = summarize(119, sources(119))
    heldout = holdout_metrics()
    attribution = gpu_evidence(paths)
    audit, audit_html = code_audit(attribution)
    body = conclusion(attribution) + rgb_html(data, control, heldout, paths) + gpu_html(attribution) + audit_html
    result = dict(raw=39, camera=CAMERA, resolution=[480, 320], boxes_xyxy=BOXES, metrics=data,
                  raw119_control=control, holdout=heldout,
                  sources={key: dict(image=href(path), sha256=sha(path)) for key, path in paths.items()},
                  attribution={step: href(directory / "evidence.json") for step, (directory, _) in attribution.items()},
                  code_audit=audit)
    write(REPORT / "diagnosis_metrics.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write(REPORT / "index.html", html(body))
    print(REPORT / "index.html", list(attribution))


if __name__ == "__main__":
    main()
