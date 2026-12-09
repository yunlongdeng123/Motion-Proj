"""Replay raw039 left at a sealed S1 milestone and write a compact geometry receipt."""

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "S1_front3_10k_20261209"
DIAG = ROOT.parent / "S1_front3_20k_20261209/diag/attribute_occlusion.py"
STANDARD = REFERENCE / "review/render_milestone.py"
PINNED = {
    DIAG: "1d5ed409c7ebd519fc6fd68dd3f468b88ce35bfe7038da041c62b72a5cca08f8",
    STANDARD: "6c8e4d665cfa027fee21cc8a89d971a668be016036de732f3bc15094f134341b",
}
CASE = (39, "CAM_FRONT_LEFT")
STATUS = "RAW039_LEFT_GEOMETRY_EVALUATED"


def load_pinned(name, path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != PINNED[path]:
        raise ValueError(f"Pinned diagnostic dependency changed: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize_geometry(audit, masks, mass, count_static, optical_z, sigma, alpha,
                       depth, lidar_depth, rgb, target):
    static = np.arange(len(mass)) < count_static
    near = {
        "static_nearer_than_5m_alpha_t": static & (optical_z > 0) & (optical_z < 5),
        "static_5_to_15m_alpha_t": static & (optical_z >= 5) & (optical_z < 15),
        "static_nearer_than_15m_sigma_at_least_0_3m_alpha_t": (
            static & (optical_z > 0) & (optical_z < 15) & (sigma >= .3)
        ),
    }
    rgb_error = np.abs(rgb.astype(np.int16) - target.astype(np.int16))
    output = {}
    for i, (name, mask) in enumerate(masks.items()):
        measured = lidar_depth[mask & (lidar_depth > 0)]
        visible = mass[:, i]
        output[name] = {
            "pixels": int(mask.sum()),
            "gaussian_alpha": float(alpha[mask].mean()),
            "environment_transmittance": float((1 - alpha[mask]).mean()),
            "visible_static_mass": float(visible[static].sum(dtype=np.float64)),
            "visible_actor_mass": float(visible[~static].sum(dtype=np.float64)),
            "rendered_depth_m": audit.summarize(depth[mask & (alpha > .25)]),
            "sparse_static_lidar_depth_m": audit.summarize(measured),
            "sparse_static_lidar_pixels": int(measured.size),
            "base_rgb_mae_gray": float(rgb_error[mask].mean()),
            **{key: float(visible[keep].sum(dtype=np.float64)) for key, keep in near.items()},
        }
    return output


def geometry(audit, standard, bundle, camera, row, golden, golden_sha):
    import torch
    from gaussian_renderer import merge_kwargs

    with Image.open(row["valid"]) as image:
        valid = np.array(image) > 0
    semantic = np.load(row["semantic"], allow_pickle=False)
    with np.load(row["depth"], allow_pickle=False) as lidar:
        lidar_depth = lidar["depth"]
    masks = audit.regions(valid, semantic)
    audit.require("central" in masks and all(x.shape == (320, 480) for x in (valid, semantic, lidar_depth)),
                  "The frozen geometry inputs or central region have an unexpected shape")
    audit.require(np.isfinite(lidar_depth).all(), "Sparse LiDAR depth is non-finite")
    with torch.no_grad():
        base = bundle.render(camera, aux=False)
        static, dynamic = bundle.states(camera)
        state = merge_kwargs(static, dynamic)
        state = {key: value.detach() if torch.is_tensor(value) else value for key, value in state.items()}
    count_static = len(static["means3D"])
    audit.require(count_static == len(bundle.static.get_xyz)
                  and len(dynamic["means3D"]) == len(bundle.dynamic.get_xyz),
                  "Unexpected merged row layout for native SH/R evaluation")
    audit.require(audit.sha(golden) == golden_sha, "Reviewed physical-camera PNG SHA-256 differs")
    rgb = standard.rgb(base["render"])
    target = standard.rgb(camera.original_image)
    with Image.open(golden) as image:
        replay_error = int(np.abs(rgb.astype(np.int16) - np.array(image.convert("RGB"))).max())
    audit.require(replay_error <= 1, f"Native replay differs from milestone RGB by {replay_error} gray levels")
    alpha = audit.array(base["alpha"][0])
    mass, controls = audit.exact_mass(bundle, camera, state, masks, base["raw_rgb"], alpha)
    xyz = audit.array(state["means3D"])
    view = audit.array(camera.world_view_transform)
    optical_z = (xyz @ view[:3, 2] + float(view[3, 2])) / bundle.scale
    sigma = audit.array(state["scales"].amax(1)) / bundle.scale
    depth = audit.array(base["depth"][0]) / np.maximum(alpha, 1e-6) / bundle.scale
    values = summarize_geometry(audit, masks, mass, count_static, optical_z, sigma,
                                alpha, depth, lidar_depth, rgb, target)
    return dict(regions=values, boxes_xyxy=audit.BOXES, max_8bit_replay_error=replay_error,
                input_review_sha256=golden_sha, checks=controls)


def run(args):
    import torch

    audit = load_pinned("screen_attribute_occlusion", DIAG)
    standard = load_pinned("screen_render_milestone", STANDARD)
    root = args.source_root.resolve(strict=True)
    run_dir = args.run.resolve(strict=True)
    output = args.output.resolve()
    audit.require(run_dir.is_relative_to(root / "runs"), "Pass a training stage within the selected source root")
    audit.require(output.is_relative_to(ROOT) and output.suffix == ".json", "Use a JSON output inside this review job")

    checkpoint = (args.checkpoint or run_dir / f"complete_{args.step:06d}.pt").resolve(strict=True)
    review = (args.review or run_dir / "review" / f"step_{args.step:06d}").resolve(strict=True)
    audit.require(checkpoint.is_relative_to(root / "runs") and review.is_relative_to(root / "runs"),
                  "Checkpoint and review must come from the selected run family")
    receipt = audit.read(checkpoint.with_suffix(".pt.json"))
    digest = audit.sha(checkpoint)
    metrics_path = review / "metrics.json"
    metrics = audit.read(metrics_path)
    queries_path = REFERENCE / "review/original_camera_queries.json"
    query_digest = audit.sha(queries_path)
    audit.require(receipt["step"] == args.step == metrics["step"] and receipt["sha256"] == digest
                  and receipt["bytes"] == checkpoint.stat().st_size
                  and metrics["checkpoint_sha256"] == digest and metrics["queries_sha256"] == query_digest,
                  "Checkpoint, milestone review or frozen camera query binding differs")
    query, = [record for record in audit.read(queries_path) if (record["raw"], record["camera"]) == CASE]
    golden, = [record for record in metrics["probes"] if (record["raw"], record["camera"]) == CASE]
    binding = {
        "status": STATUS, "step": args.step, "checkpoint_sha256": digest,
        "review_metrics_sha256": audit.sha(metrics_path), "queries_sha256": query_digest,
        "raw": CASE[0], "camera": CASE[1], "optimizer_updates_added": 0,
        "diagnostic_source_sha256": audit.sha(Path(__file__)),
        "attribution_source_sha256": PINNED[DIAG], "standard_review_source_sha256": PINNED[STANDARD],
    }
    if output.exists():
        existing = audit.read(output)
        audit.require(all(existing.get(key) == value for key, value in binding.items()),
                      "Existing geometry receipt is bound to a different input")
        return existing

    torch.set_num_threads(2)
    audit.require(torch.cuda.is_available(), "Native Gaussian visibility requires the CUDA rasterizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="geometry-runtime-", dir=ROOT / "tmp") as path:
        runtime = Path(path)
        with redirect_stdout(sys.stderr):
            train, isolated, transform = audit.frozen_runtime(root, runtime)
            setup = runtime / "setup"
            setup.mkdir()
            cli = SimpleNamespace(method="SH", phase=args.phase, until=args.step, output=str(setup),
                                  resume=str(checkpoint), shared=False, min_seconds=0,
                                  shadow_geometry="R", shadow_objective="domain", evaluate_only=True,
                                  full_interface=False, checkpoint_only=True)
            with isolated:
                _, bundle, _, counters, _, restored, _ = train.setup(cli, setup, write_restore_probe=False)
            audit.require(restored == args.step == counters["optimizer_updates"]
                          and counters["smoke"] == (args.phase != "formal"), "Unexpected milestone restore state")
            for model in (bundle.static, bundle.dynamic):
                model.optimizer.state.clear()
            bundle.set_step(restored)
        camera, errors = standard.physical_camera(bundle, query, transform)
        values = geometry(audit, standard, bundle, camera, bundle.scene.inner.physical_views.rows[CASE],
                          review / golden["image"], golden["sha256"])
    receipt = dict(**binding, **values, physical_camera_errors=errors)
    audit.seal(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--phase", choices=("formal", "smoke", "replay"), default="formal")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "step": result["step"], "output": str(args.output),
                      "raw039_left_central": result["regions"]["central"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
