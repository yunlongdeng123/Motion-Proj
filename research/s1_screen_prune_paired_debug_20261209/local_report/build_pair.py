"""Build a local report for matched original and screen-prune debug endpoints."""

import argparse
from pathlib import Path, PureWindowsPath
import os
import sys
from urllib.parse import quote

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpu"))
from build_diagnosis import BOXES, GAUSSIAN_SHA256, RESEARCH, json, read, region, sha, write


REPORT = RESEARCH / "S1_front3_screen_debug_20261209"
BASE = "4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b"
CAMERAS = {"CAM_FRONT": "前视", "CAM_FRONT_LEFT": "左前视", "CAM_FRONT_RIGHT": "右前视"}
MODELS = {"actual": "Waymo 实拍", "control": "原裁剪逻辑", "patched": "屏幕裁剪修复"}
CASES = tuple((raw, camera) for raw in (39, 119) for camera in list(CAMERAS)[1:])
RAW_TIMES = (4, 39, 119, 134, 170, 194)
SAMPLER_FIELDS = ["step", "raw", "camera_name", "observation_id", "pose_timestamp", "time_shift"]


def link(path, report):
    try:
        return quote(Path(os.path.relpath(path, report)).as_posix())
    except ValueError:
        return path.resolve().as_uri()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def rgb(path):
    with Image.open(path) as image:
        require(image.size == (480, 320), f"Unmatched physical capture size: {path}")
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def valid_sha(value):
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def load_endpoint(folder):
    metrics_path = folder / "metrics.json"
    doc = read(metrics_path)
    step = doc["step"]
    require(doc["status"] == "MILESTONE_EVALUATED" and doc["optimize_updates"] == 0,
            f"Unconfirmed read-only evaluation: {folder}")
    require(doc.get("restored_optimizer_updates", step) == step and step > 10000,
            f"Endpoint does not restore the recorded training step: {folder}")
    require(doc.get("optimizer_updates_added", 0) == 0, f"Evaluation added optimizer updates: {folder}")
    require(valid_sha(doc["checkpoint_sha256"]), f"Missing checkpoint SHA: {folder}")
    probes = {(row["raw"], row["camera"]): row for row in doc["probes"]}
    keys = {(raw, camera) for raw in RAW_TIMES for camera in CAMERAS}
    require(len(doc["probes"]) == len(keys) and set(probes) == keys,
            f"Incomplete physical-camera experiment: {folder}")
    for (raw, camera), row in probes.items():
        name = f"{raw:03d}_{camera}.png"
        require(row["image"] == name and sha(folder / name) == row["sha256"], f"Wrong image hash: {folder / name}")
        require(row["centre_error_m"] < 1e-4 and row["intrinsics_error_px"] < 1e-6
                and row["model_timestamp_error"] < 1e-8, f"Physical camera error: {folder / name}")
    heldout = doc["heldout"]
    rows = {(row["raw"], row["camera"]): row["valid_psnr_db"] for row in heldout["rows"]}
    holdout_keys = {(raw, camera) for raw in range(4, 199, 5) for camera in CAMERAS}
    require(heldout["count"] == len(heldout["rows"]) == len(holdout_keys) and set(rows) == holdout_keys,
            f"Unexpected 39×3 holdout coverage: {folder}")
    return doc, probes, rows


def pair_checks(proof, first, second):
    step = first["step"]
    endpoints = {"control": first, "patched": second}
    require(proof["status"] == "PAIR_SCREEN_PRUNE_DEBUG_COMPLETE", "Pair execution receipt remains incomplete")
    require(proof["shared_parent_step"] == 10000 and proof["shared_parent_sha256"] == BASE,
            "Unexpected shared starting checkpoint")
    require(step == second["step"] == proof["paired_endpoint_step"]
            and proof["paired_updates_each"] == step - 10000, "Mismatched endpoint step or update budget")
    require(proof["matched_sampler_fields"] == SAMPLER_FIELDS
            and proof["matched_sampler_rows"] == proof["paired_updates_each"], "Missing matched training stream")
    require(proof["holdout_fitting_excluded"] is True and proof["formal_20k_updates"] == 0,
            "Unexpected fitting or training phase in the pair receipt")
    for key in ("queries_sha256", "source_transform_sha256"):
        if key == "source_transform_sha256" and key not in first and key not in second:
            continue
        require(first[key] == second[key] and valid_sha(first[key]), f"Different physical camera contract: {key}")
    patch = proof["source_patch"]
    require(PureWindowsPath(patch["path"]).as_posix().endswith("engine/scene/gaussian_model.py")
            and patch["original_sha256"] == GAUSSIAN_SHA256
            and valid_sha(patch["patched_sha256"]) and patch["patched_sha256"] != GAUSSIAN_SHA256,
            "Pair receipt does not bind the screen-prune source edit")
    for name, doc in endpoints.items():
        require(proof["runs"][name]["checkpoint_sha256"] == doc["checkpoint_sha256"],
                f"No checkpoint binding on {name}")
    return step


def score(image, target, mask):
    error = (image - target)[mask]
    mse = float(np.square(error).mean())
    return dict(pixels=int(mask.sum()), mae_gray=float(np.abs(error).mean()),
                psnr_db=float(-10*np.log10(max(mse / 255**2, 1e-12))))


def view(raw, camera, folders, report):
    stem = f"{raw:03d}_{camera}"
    file = stem + ".png"
    paths = {"actual": RESEARCH / "OmniRe_lateral_25k_20261208/images/observed" / file,
             **{arm: folder / file for arm, folder in folders.items()}}
    target = rgb(paths["actual"])
    sem = np.load(RESEARCH / "S1_full_scene_retrain_20261206/reference" / (stem + "_semantic.npy"),
                  allow_pickle=False)
    masks = {name: region(box) for name, box in BOXES.items()}
    masks.update(whole=np.ones(sem.shape, bool),
                 central_sky=masks["central"] & binary_erosion(sem == 10, iterations=3),
                 central_nonsky=masks["central"] & (sem <= 9))
    images = {arm: rgb(paths[arm]) for arm in folders}
    metrics = {arm: {name: score(image, target, mask) for name, mask in masks.items() if mask.any()}
               for arm, image in images.items()}
    return dict(raw=raw, camera=camera, paths={key: link(path, report) for key, path in paths.items()},
                sha256={key: sha(path) for key, path in paths.items()}, metrics=metrics)


def compare_holdout(control, patched):
    result = {}
    for cam in (*CAMERAS, "all"):
        values = np.array([(control[key], patched[key]) for key in control if cam == "all" or key[1] == cam])
        delta = values[:, 1] - values[:, 0]
        result[cam] = dict(count=len(values), control=float(values[:, 0].mean()), patched=float(values[:, 1].mean()),
                           delta=float(delta.mean()), improved=int((delta > 0).sum()),
                           regressed=int((delta < 0).sum()))
    return result


def attribution(args, probes, sources):
    results = {}
    for arm, folder in (("control", args.control_diagnosis), ("patched", args.patched_diagnosis)):
        if folder is None:
            continue
        manifest_path = folder / "manifest.json"
        files = None
        if manifest_path.is_file():
            manifest = read(manifest_path)
            require(manifest["checkpoint_sha256"] == sources[arm]["checkpoint_sha256"],
                    f"Different diagnosis checkpoint: {folder}")
            require(manifest["optimizer_updates_added"] == 0, f"Diagnosis was not read-only: {folder}")
            files = {x["path"]: x for x in manifest["files"]}
        for raw, camera in CASES:
            stem = f"{raw:03d}_{camera}"
            case = folder / stem
            path = case / "evidence.json"
            if not path.is_file():
                continue
            row = read(path)
            require(row["raw"] == raw and row["camera"] == camera and row["max_8bit_replay_error"] <= 1,
                    f"Wrong supplemental diagnosis case: {case}")
            require(row["input_review_sha256"] == probes[arm][raw, camera]["sha256"],
                    f"Diagnosis RGB does not match paired endpoint: {case}")
            media = {}
            for name in ("evidence.json", "components.png", "suppression.png"):
                file = case / name
                if file.is_file():
                    if files is not None:
                        require(sha(file) == files[f"{stem}/{name}"]["sha256"], f"Wrong diagnosis artifact SHA: {file}")
                    media[name] = link(file, args.report)
            central = row["regions"]["central"]
            near = row["suppression"].get("static_nearer_than_5m")
            results.setdefault(stem, {})[arm] = dict(
                media=media, sha256=sha(path), gaussian_alpha=central["gaussian_alpha"],
                environment_transmittance=central["environment_transmittance"],
                rendered_depth_m=central["rendered_depth_m"],
                suppression_delta_gray=near["regions"]["central"]["mae_to_gt_delta_gray"] if near else None,
            )
    return results


def format_number(value, signed=False):
    return ("—" if value is None else f"{value:+.2f}" if signed else f"{value:.2f}")


def metrics_table(view_data):
    rows = []
    c, p = (view_data["metrics"][arm] for arm in ("control", "patched"))
    for name, field, title in (
        ("whole", "psnr_db", "全图 PSNR（dB）"), ("central", "mae_gray", "中心框 RGB MAE"),
        ("central_sky", "mae_gray", "框内天空 RGB MAE"), ("central_nonsky", "mae_gray", "框内非天空 RGB MAE"),
        ("road", "mae_gray", "道路对照 RGB MAE"), ("sky", "mae_gray", "清晰天空对照 RGB MAE"),
    ):
        if name not in c:
            continue
        first, second = c[name][field], p[name][field]
        rows.append(f"<tr><th>{title}</th><td>{first:.2f}</td><td>{second:.2f}</td><td>{second-first:+.2f}</td></tr>")
    return "".join(rows)


def attribution_html(attrib):
    if not attrib:
        return ""
    output = ["<h2>分层复渲</h2>"]
    for name, arms in attrib.items():
        raw, camera = name.split("_", 1)
        output.append(f"<h3>raw{raw} · {CAMERAS[camera]}</h3>")
        for arm, item in arms.items():
            depth = item["rendered_depth_m"]
            output.append(f'<p>{MODELS[arm]} · 不透明度 {item["gaussian_alpha"]:.3f}'
                          f' · 环境透射率 {item["environment_transmittance"]:.3f}'
                          f' · 渲染深度中位数 {format_number(depth["median"] if depth else None)} m'
                          f' · 0–5 m 静态抑制 ΔMAE {format_number(item["suppression_delta_gray"], signed=True)}</p>')
            panels = []
            for file in ("components.png", "suppression.png"):
                if file in item["media"]:
                    label = "可见分量与深度" if file == "components.png" else "分组抑制"
                    source = item["media"][file]
                    panels.append(f'<figure><a href="{source}"><img src="{source}" alt="{label}"></a>'
                                  f"<figcaption>{label}</figcaption></figure>")
            output.append(f'<div class="panels">{"".join(panels)}</div><p>'
                          f'<a href="{item["media"]["evidence.json"]}">分层回执</a></p>')
    return "".join(output)


def render(payload):
    c0 = payload["pair_receipt"]["shared_parent_step"]
    step = payload["step"]
    holdout = "".join(
        f'<tr><th>{CAMERAS.get(camera, "三摄平均")}</th><td>{row["control"]:.2f}</td><td>{row["patched"]:.2f}</td>'
        f'<td>{row["delta"]:+.2f}</td><td>{row["improved"]} / {row["count"]}</td></tr>'
        for camera, row in payload["holdout"].items()
    )
    panels = []
    for view_data in payload["views"]:
        raw, camera = view_data["raw"], view_data["camera"]
        title = f"raw{raw:03} · {CAMERAS[camera]}"
        images = "".join(f'<figure><div class="frame"><img src="{path}" alt="{title} {MODELS[key]}">'
                         f'<i class="roi" aria-hidden="true"></i></div><figcaption>{MODELS[key]}</figcaption></figure>'
                         for key, path in view_data["paths"].items())
        panel = (f"<div class='cards'>{images}</div><div class='table'><table><thead><tr><th>指标</th>"
                 f"<th>原逻辑</th><th>修复逻辑</th><th>差值</th></tr></thead><tbody>{metrics_table(view_data)}</tbody></table></div>")
        panels.append(f"<section><h3>{title}</h3>{panel}</section>" if raw == 39 else
                      f"<details><summary>{title} · 对照时刻</summary>{panel}</details>")
    panels = "".join(panels)
    graphics = attribution_html(payload["attribution"])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三摄 · 屏幕裁剪修复配对试验</title>
<style>
:root{{color-scheme:dark;--bg:#0b141e;--panel:#132333;--line:#30495c;--text:#e8f2fb;--muted:#b3c6d5;--accent:#83dfca}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,sans-serif}}
main{{max-width:1340px;margin:auto;padding:30px 22px 55px}}h1{{font-size:clamp(26px,4vw,42px);margin:12px 0 0}}
h2{{font-size:23px;margin:25px 0 10px}}h3{{font-size:19px;margin:16px 0 8px}}p{{margin:8px 0}}a,summary{{color:var(--accent)}}
.muted{{color:var(--muted)}}.flow{{display:flex;align-items:center;gap:8px;overflow:auto;padding:12px;background:var(--panel);border:1px solid var(--line);border-radius:9px;margin:15px 0}}
.flow span{{white-space:nowrap;flex:1;text-align:center;background:#1d3749;padding:8px 12px;border-radius:6px}}
.cards,.panels{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}.panels{{grid-template-columns:repeat(2,minmax(0,1fr))}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}img{{display:block;width:100%;height:auto}}
figcaption{{padding:7px 10px}}.frame{{position:relative}}.frame img{{aspect-ratio:3/2}}
.roi{{position:absolute;left:29.1667%;top:28.125%;width:28.75%;height:29.0625%;border:1.5px solid var(--accent);pointer-events:none}}
.table{{overflow:auto;border:1px solid var(--line);border-radius:8px;margin:10px 0}}table{{border-collapse:collapse;width:100%;min-width:480px;background:var(--panel);font-variant-numeric:tabular-nums;text-align:left}}
th,td{{padding:6px 9px;border-bottom:1px solid var(--line)}}thead{{background:#1d3749}}tbody th{{font-weight:500}}
summary{{cursor:pointer;margin-top:10px}}.foot{{font-size:14px;margin-top:19px}}
@media(max-width:670px){{.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:430px){{main{{padding:20px 12px 32px}}.cards,.panels{{grid-template-columns:1fr}}}}
</style><main>
<nav><a href="../S1_front3_20k_20261209/index.html">raw039 原始遮挡诊断</a></nav>
<h1>屏幕裁剪修复配对试验</h1>
<p class="muted">scene-065 · 共同检查点 {c0:,} · 配对终点 {step:,} · 每支新增 {step-c0:,} 步</p>
<p class="muted">终点沿用原逻辑工程短跑的自然停止步，训练样本、相机、时间戳和时间扰动逐步匹配。</p>
<div class="flow" role="img" aria-label="同一完整训练状态恢复为原裁剪与修复两支，在匹配训练更新后做三摄原位评价">
<span>共同 10K 完整状态</span><b aria-hidden="true">→</b><span>原裁剪 / 修复裁剪</span><b aria-hidden="true">→</b>
<span>匹配样本与训练步数</span><b aria-hidden="true">→</b><span>同机位 RGB · 留出 PSNR</span></div>
<h2>117 个留出视图</h2>
<div class="table"><table><thead><tr><th>相机</th><th>原逻辑 PSNR（dB）</th><th>修复逻辑 PSNR（dB）</th>
<th>差值（dB）</th><th>PSNR 提高</th></tr></thead><tbody>{holdout}</tbody></table></div>
<h2>原机位 RGB</h2><p class="muted">中心框为 x ∈ [140,278)、y ∈ [90,183)。差值为修复值减原逻辑值。</p>
{panels}{graphics}
<p><a href="pair_metrics.json">对照指标与图像 SHA-256</a> · <a href="pair_receipt.json">训练配对回执</a></p>
<p class="muted foot">免责声明　同机位 RGB 使用旧对照页的 480×320 实拍与 0–255 灰阶 MAE。
留出汇总使用训练入口的整流实拍与有效像素掩码。短程结果对应此起点、修复与训练步数。</p>
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--patched", type=Path, required=True)
    parser.add_argument("--pair-receipt", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--control-diagnosis", type=Path)
    parser.add_argument("--patched-diagnosis", type=Path)
    args = parser.parse_args()
    for name in ("control", "patched", "pair_receipt", "report", "control_diagnosis", "patched_diagnosis"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    folders = {"control": args.control, "patched": args.patched}
    control, p_control, h_control = load_endpoint(args.control)
    patched, p_patched, h_patched = load_endpoint(args.patched)
    proof = read(args.pair_receipt)
    step = pair_checks(proof, control, patched)
    document = dict(
        step=step, pair_receipt=proof, pair_receipt_sha256=sha(args.pair_receipt), boxes_xyxy=BOXES,
        checkpoint_sha256={arm: proof["runs"][arm]["checkpoint_sha256"] for arm in folders},
        endpoint_metrics_sha256={arm: sha(folder / "metrics.json") for arm, folder in folders.items()},
        views=[view(raw, camera, folders, args.report) for raw, camera in CASES],
        holdout=compare_holdout(h_control, h_patched),
        attribution=attribution(args, {"control": p_control, "patched": p_patched}, {"control": control, "patched": patched}),
    )
    page = render(document)
    args.report.mkdir(parents=True, exist_ok=True)
    write(args.report / "pair_metrics.json", json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    write(args.report / "pair_receipt.json", args.pair_receipt.read_text(encoding="utf-8"))
    write(args.report / "index.html", page)
    print(args.report / "index.html")


if __name__ == "__main__":
    main()
