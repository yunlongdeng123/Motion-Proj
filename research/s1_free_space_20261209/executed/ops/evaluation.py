"""Evaluate frozen scene-065 ROIs on local copies of native experiment outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label


WIDTH, HEIGHT = 480, 320
LUMA = np.array([0.2126, 0.7152, 0.0722])
HELD_OUT = tuple(range(4, 199, 5))
METRIC_NAMES = ("psnr", "ssim", "lpips")
LAYERS = {"joint": "joint.png", "static_off": "static_base.png", "static_on": "static.png"}
MODEL_LABELS = {"observed": "Observed", "s1_10k": "S1 10K", "ray_10k": "Ray 10K", "c_10k": "C 10K"}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def image_read(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as cache:
            rgb = cache["gt"].transpose(1, 2, 0) * 255
    else:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if rgb.shape != (HEIGHT, WIDTH, 3) or not np.isfinite(rgb).all():
        raise ValueError(f"Invalid native RGB shape or value: {path}: {rgb.shape}")
    if rgb.min() < -0.001 or rgb.max() > 255.001:
        raise ValueError(f"Invalid native RGB range: {path}")
    return rgb


def frozen_image(workspace, entry):
    path = workspace / entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Frozen image changed: {path}")
    return image_read(path)


def high_pass(rgb):
    luma = rgb @ LUMA
    return luma, luma - gaussian_filter1d(luma, 8, axis=1)


def region_masks(target, case):
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    region_type = case["mask"]
    if region_type == "ellipse":
        cx, cy, rx, ry = case["ellipse_cxcy_rxry"]
        region = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    else:
        x0, y0, x1, y1 = case["box_xyxy"]
        region = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    if region_type == "paint":
        luma, hp = high_pass(target)
        eligible = region & (luma > 135) & (hp > 16) & (target.max(2) - target.min(2) < 65)
        regions, _ = label(eligible)
        counts = np.bincount(regions.ravel())
        counts[0] = 0
        if counts.max() == 0:
            raise ValueError(f"No paint in frozen observed frame {case['raw']}")
        region = regions == counts.argmax()
    if region_type not in {"box", "ellipse", "paint"} or int(region.sum()) != case["pixels"]:
        raise ValueError(f"Frozen region changed: {case['id']}")
    corridor = distance_transform_edt(~region) <= 6 if region_type == "paint" else region
    return region, corridor


def measure(image, observed, region, corridor, paint):
    luma, hp = high_pass(image)
    gt_luma, gt_hp = high_pass(observed)
    selected = image[region]
    observed_selected = observed[region]
    magenta = np.minimum(selected[:, 0], selected[:, 2]) - selected[:, 1]
    gt_magenta = np.minimum(observed_selected[:, 0], observed_selected[:, 2]) - observed_selected[:, 1]
    result = {
        "rgb_mae_255": float(np.abs(selected - observed_selected).mean(1).mean()),
        "rgb_mean_255": selected.mean(0).tolist(),
        "magenta_mean_255": float(magenta.mean()),
        "magenta_residual_255": float((magenta - gt_magenta).mean()),
        "magenta_count_gt_15": int(np.count_nonzero(magenta > 15)),
        "magenta_fraction_gt_15": float(np.mean(magenta > 15)),
        "luma_bias_255": float((luma - gt_luma)[region].mean()),
        "corridor_hp_mae_255": float(np.abs(hp - gt_hp)[corridor].mean()),
    }
    if paint:
        prediction = corridor & (luma > 125) & (hp > 12)
        precision = recall = 0.0
        if prediction.any():
            precision = float(np.mean(distance_transform_edt(~region)[prediction] <= 2.5))
            recall = float(np.mean(distance_transform_edt(~prediction)[region] <= 2.5))
        result.update(
            paint_hp_255=float(hp[region].mean()),
            paint_precision_tol2p5=precision,
            paint_recall_tol2p5=recall,
            paint_f1_tol2p5=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        )
    return result


def region_evaluation(case, spec, workspace, interface_paths):
    observed = frozen_image(workspace, spec["observations"][str(case["raw"])])
    region, corridor = region_masks(observed, case)
    source_rgb = {"observed": {"joint": observed}}
    provenance = {}
    for name in case["references"]:
        source_rgb[name] = {
            key: frozen_image(workspace, source)
            for key, source in spec["references"][name]["frames"][str(case["raw"])].items()
        }
    for name, interface in interface_paths.items():
        folder = interface / f"{case['raw']:03}"
        sources = {}
        for layer in ("joint", "static_off", "static_on"):
            path = folder / LAYERS[layer]
            if layer == "static_on" and not path.is_file():
                continue
            sources[layer] = path
        source_rgb[name] = {key: image_read(path) for key, path in sources.items()}
        provenance[name] = {
            key: {"relative_path": f"{folder.name}/{path.name}", "sha256": digest(path)}
            for key, path in sources.items()
        }

    measures = {}
    for name, images in source_rgb.items():
        measures[name] = {
            layer: measure(image, observed, region, corridor, case["mask"] == "paint")
            for layer, image in images.items()
        }
        if "static_on" in images and "static_off" in images:
            delta = np.abs(images["static_on"] - images["static_off"])
            measures[name]["static_on_off"] = {
                "roi_max_delta_255": float(delta[region].max()),
                "corridor_mean_delta_255": float(delta[corridor].mean()),
            }
    return {
        "id": case["id"], "raw": case["raw"], "pixels": int(region.sum()),
        "corridor_pixels": int(corridor.sum()), "metrics": measures, "render_inputs": provenance,
    }, source_rgb


def full_metrics(path):
    validation = json_read(path)["validation"]
    rows = validation["frames"]
    frames = {row["raw"]: {key: float(row[key]) for key in METRIC_NAMES} for row in rows}
    if len(rows) != len(HELD_OUT) or tuple(sorted(frames)) != HELD_OUT or validation["count"] != len(HELD_OUT):
        raise ValueError(f"Unexpected native 39-frame protocol: {path}")
    means = {key: float(np.mean([row[key] for row in frames.values()])) for key in METRIC_NAMES}
    if any(not np.isfinite(list(row.values())).all() for row in frames.values()):
        raise ValueError(f"Nonfinite scene metric: {path}")
    if any(abs(means[key] - float(validation[key])) > 1e-6 for key in METRIC_NAMES):
        raise ValueError(f"Native metric summaries disagree with their frame values: {path}")
    return {"sha256": digest(path), "means": means, "frames": frames}


def paired_metrics(candidate, reference):
    result = {}
    for key in METRIC_NAMES:
        values = np.array([candidate["frames"][raw][key] - reference["frames"][raw][key] for raw in HELD_OUT])
        signed = values if key != "lpips" else -values
        result[key] = {
            "candidate_minus_reference": float(values.mean()),
            "median_delta": float(np.median(values)),
            "improved_frames": int((signed > 0).sum()),
            "regressed_frames": int((signed < 0).sum()),
        }
    return result


def make_figure(path, cases_and_images, step, has_control):
    width, height = 176, 140
    columns = 6 if has_control else 5
    output = Image.new("RGB", (columns * width, len(cases_and_images) * height), "#101822")
    draw = ImageDraw.Draw(output)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for row, (case, images) in enumerate(cases_and_images):
        context = case["figure_reference"]
        names = [
            ("GT", "observed", "joint"), ("S1 10K", "s1_10k", "joint"),
            (MODEL_LABELS[context], context, "joint"),
            (f"Probe {step // 1000}K", "candidate", "joint"),
            ("Probe static, unlit", "candidate", "static_off"),
        ]
        if has_control:
            names.append((f"Control {step // 1000}K", "control", "joint"))
        for col, (subtitle, model, layer) in enumerate(names):
            rgb = np.rint(images[model][layer]).clip(0, 255).astype(np.uint8)
            crop = Image.fromarray(rgb).crop(case["figure_box_xyxy"])
            factor = min((width - 12) / crop.width, (height - 31) / crop.height)
            crop = crop.resize((round(crop.width * factor), round(crop.height * factor)), Image.Resampling.BILINEAR)
            x, y = col * width, row * height
            draw.text((x + 6, y + 3), f"{case['raw']:03}  {subtitle}", fill="#e7eef5", font=font)
            output.paste(crop, (x + (width - crop.width) // 2, y + 24))
    output.save(path, format="JPEG", quality=94, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interfaces", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=(5000, 10000))
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("evaluation_spec.json"))
    parser.add_argument("--control-interfaces", type=Path)
    parser.add_argument("--control-metrics", type=Path)
    args = parser.parse_args()
    if (args.control_interfaces is None) != (args.control_metrics is None):
        parser.error("--control-interfaces and --control-metrics must be supplied together")

    spec = json_read(args.spec)
    native = {"candidate": full_metrics(args.metrics)}
    for name, ref in spec["references"].items():
        if "metrics" not in ref:
            continue
        info = ref["metrics"]
        native[name] = full_metrics(args.workspace / info["path"])
        if native[name]["sha256"] != info["sha256"]:
            raise ValueError(f"Frozen native reference metrics changed: {info['path']}")
    interfaces = {"candidate": args.interfaces}
    if args.control_interfaces is not None:
        interfaces["control"] = args.control_interfaces
        native["control"] = full_metrics(args.control_metrics)
    results, figure = [], []
    for case in spec["cases"]:
        result, images = region_evaluation(case, spec, args.workspace, interfaces)
        results.append(result)
        figure.append((case, images))
    comparison = {
        name: {"reference_step": args.step if name == "control" else 10000,
               "same_budget": name == "control" or args.step == 10000,
               "paired_deltas": paired_metrics(native["candidate"], reference)}
        for name, reference in native.items() if name != "candidate"
    }
    args.output.mkdir(parents=True, exist_ok=True)
    figure_path = args.output / "comparison.jpg"
    figure_part = args.output / "comparison.jpg.part"
    make_figure(figure_part, figure, args.step, "control" in interfaces)
    figure_part.replace(figure_path)
    result = {
        "scene": "Waymo scene-065", "camera": "native front", "resolution_wh": [WIDTH, HEIGHT],
        "step": args.step, "spec_sha256": digest(args.spec), "evaluator_sha256": digest(Path(__file__)),
        "figure": {"path": figure_path.name, "sha256": digest(figure_path)},
        "native_held_out": {"count": len(HELD_OUT), "raws": HELD_OUT, "metrics": native, "comparison": comparison},
        "regions": results,
    }
    json_part = args.output / "evaluation.json.part"
    json_part.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    json_part.replace(args.output / "evaluation.json")
    print(args.output / "evaluation.json")


if __name__ == "__main__":
    main()
