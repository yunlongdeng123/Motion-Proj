"""Render the two fixed CAM_FRONT artifact cases without changing the 18-view review."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

import numpy as np
from PIL import Image


FOCUS_SHA256 = "8af872e67899f812e2537964e827fd4dc9f6e2a0191e2c939e8713d0f85b6bfb"
CASES = {(44, "CAM_FRONT"), (49, "CAM_FRONT")}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def region_mask(region):
    y, x = np.ogrid[:320, :480]
    if region["mask"] == "ellipse":
        cx, cy, rx, ry = region["ellipse_cxcy_rxry"]
        mask = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
    elif region["mask"] == "box":
        x0, y0, x1, y1 = region["box_xyxy"]
        mask = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    else:
        raise ValueError("Unsupported frozen artifact mask")
    require(int(mask.sum()) == region["pixels"], "Frozen artifact mask changed size")
    return mask


def measure(render, observed, mask, threshold):
    require(render.shape == observed.shape == (320, 480, 3), "Expected complete 480×320 RGB")
    signed = render.astype(np.int16)
    ref = observed.astype(np.int16)
    error = signed.astype(np.float64) - ref
    magenta = np.minimum(signed[..., 0], signed[..., 2]) - signed[..., 1]
    target_magenta = np.minimum(ref[..., 0], ref[..., 2]) - ref[..., 1]
    luma = np.array([.2126, .7152, .0722])
    return dict(
        psnr_db=float(-10 * np.log10(max(float(np.square(error).mean()) / 255**2, 1e-12))),
        whole_mae_gray=float(np.abs(error).mean()),
        region_mae_gray=float(np.abs(error[mask]).mean()),
        region_luma_bias_gray=float((error[mask] @ luma).mean()),
        region_pixels=int(mask.sum()),
        strong_magenta_pixels=int(np.count_nonzero(magenta[mask] > threshold)),
        observed_strong_magenta_pixels=int(np.count_nonzero(target_magenta[mask] > threshold)),
    )


def recover_camera_error(bundle, physical, transform, raw):
    legacy = bundle.scene.get(raw)
    original = legacy.c2w.detach().cpu().numpy().astype(np.float64)
    actual = physical.c2w.detach().cpu().numpy().astype(np.float64)
    ray_angle = np.trace(original[:3, :3].T @ actual[:3, :3])
    camera_distance = np.linalg.norm(np.linalg.inv(transform)[:3, :3] @ (original[:3, 3] - actual[:3, 3]))
    k = ("fx", "fy", "cx", "cy")
    return dict(camera_centre_difference_m=float(camera_distance),
                rotation_difference_deg=float(np.rad2deg(np.arccos(np.clip((ray_angle - 1) / 2, -1, 1)))),
                intrinsics_max_px=float(max(abs(float(getattr(legacy, key)) - float(getattr(physical, key))) for key in k)),
                model_timestamp_difference=abs(float(legacy.timestamp) - float(physical.timestamp)))


def run(args):
    import torch
    from screen_geometry import DIAG, STANDARD, load_pinned

    audit = load_pinned("capture_focus_attribution", DIAG)
    standard = load_pinned("capture_focus_standard", STANDARD)
    source, train_run, output = args.source_root.resolve(strict=True), args.run.resolve(strict=True), args.output.resolve()
    require(train_run.is_relative_to(source / "runs"), "Run and source root do not match")
    checkpoint = (args.checkpoint or train_run / f"complete_{args.step:06d}.pt").resolve(strict=True)
    checkpoint_receipt = read(checkpoint.with_suffix(".pt.json"))
    checkpoint_sha = sha(checkpoint)
    require(checkpoint_receipt["step"] == args.step and checkpoint_receipt["sha256"] == checkpoint_sha
            and checkpoint_receipt["bytes"] == checkpoint.stat().st_size, "Checkpoint receipt does not match")
    previous_file = train_run / "review" / f"step_{args.step:06d}" / "metrics.json"
    previous = read(previous_file)
    focus_file = Path(__file__).with_name("capture_focus_queries.json")
    require(sha(focus_file) == FOCUS_SHA256, "Frozen supplemental query file SHA differs")
    focus = read(focus_file)
    require(previous["checkpoint_sha256"] == checkpoint_sha and previous["step"] == args.step
            and len(previous["probes"]) == 18 and previous["queries_sha256"] == focus["main_queries_sha256"],
            "Existing 18-view review and checkpoint do not match")
    require({(q["raw"], q["camera"]) for q in focus["queries"]} == CASES, "Unexpected supplemental probes")
    binding = dict(
        status="CAPTURE_FOCUS_EVALUATED", step=args.step, checkpoint_sha256=checkpoint_sha,
        main_review_metrics_sha256=sha(previous_file), main_queries_sha256=previous["queries_sha256"],
        focus_queries_sha256=FOCUS_SHA256, scoring_region_spec_sha256=focus["region_spec_sha256"],
        strong_magenta_threshold_gray=focus["strong_magenta_threshold_gray"], optimizer_updates_added=0,
    )
    if output.exists():
        previous = read(output / "metrics.json")
        require(all(previous[key] == value for key, value in binding.items()), "Existing supplemental binding differs")
        for row in read(output / "manifest.json")["files"]:
            file = output / row["name"]
            require(file.stat().st_size == row["bytes"] and sha(file) == row["sha256"], f"Mismatched {file}")
        print(json.dumps(dict(status="CAPTURE_FOCUS_ALREADY_VERIFIED", output=str(output))))
        return
    torch.set_num_threads(2)
    require(torch.cuda.is_available(), "Read-only rendering requires the native CUDA rasterizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    rows = []
    with TemporaryDirectory(prefix="capture-focus-runtime-", dir=output.parent) as scratch:
        runtime = Path(scratch)
        with redirect_stdout(sys.stderr):
            train, isolated, transform = audit.frozen_runtime(source, runtime)
            setup = runtime / "setup"
            setup.mkdir()
            cli = SimpleNamespace(method="SH", phase="formal", until=args.step, output=str(setup),
                                  resume=str(checkpoint), shared=False, min_seconds=0, shadow_geometry="R",
                                  shadow_objective="domain", evaluate_only=True, full_interface=False, checkpoint_only=True)
            with isolated:
                _, bundle, _, counters, origin, restored, _ = train.setup(cli, setup, write_restore_probe=False)
        require(restored == args.step == counters["optimizer_updates"] and not counters["smoke"],
                "Unexpected restored formal state")
        for model in (bundle.static, bundle.dynamic):
            model.optimizer.state.clear()
        bundle.set_step(restored)
        with torch.no_grad():
            for q in focus["queries"]:
                camera, errors = standard.physical_camera(bundle, q, transform)
                raw, name = q["raw"], q["camera"]
                target_path = Path(bundle.scene.inner.physical_views.rows[raw, name]["image"])
                require(sha(target_path) == q["observed_png_sha256"], "Rectified source RGB hash differs")
                pred = standard.rgb(bundle.render(camera, aux=False)["render"])
                target = standard.rgb(camera.original_image)
                filename = f"{raw:03d}_{name}.png"
                Image.fromarray(pred).save(staging / filename)
                metric = measure(pred, target, region_mask(q["region"]), focus["strong_magenta_threshold_gray"])
                rows.append(dict(
                    id=q["id"], raw=raw, camera=name, cohort="holdout", image=filename, sha256=sha(staging / filename),
                    observed_png_sha256=q["observed_png_sha256"], physical_camera_errors=errors, region=q["region"],
                    legacy_front_difference=recover_camera_error(bundle, camera, transform, raw), rgb=metric,
                ))
    audit.seal(staging / "metrics.json", dict(**binding, rows=rows, restore_origin=origin))
    files = [staging / row["image"] for row in rows] + [staging / "metrics.json"]
    audit.seal(staging / "manifest.json", dict(
        **binding, files=[dict(name=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in files],
    ))
    staging.rename(output)
    print(json.dumps(dict(status=binding["status"], output=str(output), step=args.step, rows=len(rows))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", choices=(5000, 10000), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
