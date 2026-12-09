"""Read-only native checkpoint replay and original-camera evaluation."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import monotonic

import numpy as np
from PIL import Image


CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
HISTORICAL_TRANSFORM = Path("/root/autodl-tmp/_wsjob/shadow_takeover_20261201/inputs/transform_matrix.txt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(prediction, reference):
    error = prediction.astype(np.float64) - reference
    mse = float(np.square(error).mean())
    return dict(psnr_db=-10 * math.log10(max(mse / 255**2, 1e-12)),
                mae_gray=float(np.abs(error).mean()))


def rgb(tensor):
    a = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    if not np.isfinite(a).all():
        raise FloatingPointError("Non-finite RGB in milestone evaluation")
    return np.rint(a.clip(0, 1) * 255).astype(np.uint8)


def physical_camera(bundle, query, source_transform):
    """Verify the loaded physical camera against the independent query."""
    cam = bundle.scene.get_physical(query["raw"], query["camera"])
    source_pose = np.array(query["T_source_world_from_camera"])
    expected = source_transform @ source_pose
    expected[:3, :3] /= float(bundle.scale)
    actual = cam.c2w.detach().cpu().numpy().astype(np.float64)
    k = np.array(query["K"])
    centre = np.linalg.inv(source_transform) @ actual
    centre_error = float(np.linalg.norm(centre[:3, 3] - source_pose[:3, 3]))
    pose_error = float(np.max(np.abs(expected - actual)))
    intrinsics_error = float(np.max(np.abs(np.array([cam.fx, cam.fy, cam.cx, cam.cy])
                                          - [k[0, 0], k[1, 1], k[0, 2], k[1, 2]])))
    timestamp_error = abs(cam.timestamp - query["model_timestamp"])
    if ((cam.image_width, cam.image_height) != (query["width"], query["height"])
            or centre_error >= 1e-4 or pose_error >= 1e-5 or intrinsics_error >= 1e-6
            or timestamp_error >= 1e-8):
        raise ValueError(f"Physical camera mismatch raw{query['raw']} {query['camera']}: "
                         f"centre={centre_error} pose={pose_error} K={intrinsics_error} time={timestamp_error}")
    return cam, dict(centre_error_m=centre_error, model_pose_error=pose_error,
                     intrinsics_error_px=intrinsics_error, model_timestamp_error=timestamp_error)


def evaluate_holdout(bundle, holdout_raws):
    rows = []
    for raw in holdout_raws:
        for camera in CAMERAS:
            cam = bundle.scene.get_physical(raw, camera)
            pred = rgb(bundle.render(cam, aux=False)["render"])
            reference = rgb(cam.original_image)
            if pred.shape != reference.shape:
                raise ValueError(f"Holdout size mismatch for raw{raw} {camera}: {pred.shape} {reference.shape}")
            valid = cam.valid_pixels.detach().cpu().numpy().reshape(pred.shape[:2]).astype(bool)
            if not valid.any():
                raise ValueError(f"No valid holdout pixels for raw{raw} {camera}")
            rows.append(dict(raw=raw, camera=camera, **score(pred, reference),
                             valid_psnr_db=score(pred[valid], reference[valid])["psnr_db"],
                             valid_pixels=int(valid.sum())))
    return dict(
        rows=rows,
        count=len(rows),
        mean_psnr_db={c: float(np.mean([r["psnr_db"] for r in rows if r["camera"] == c])) for c in CAMERAS},
        mean_valid_psnr_db={c: float(np.mean([r["valid_psnr_db"] for r in rows if r["camera"] == c])) for c in CAMERAS},
        scope="rectified 8-bit source RGB at the physical camera; full image and valid pixels",
    )


def run(args):
    import torch

    root = args.run.resolve()
    stage = args.source_root.resolve()
    checkpoint = (args.checkpoint or root / f"complete_{args.step:06d}.pt").resolve(strict=True)
    receipt = read(Path(str(checkpoint) + ".json"))
    digest = sha(checkpoint)
    if digest != receipt["sha256"] or receipt["step"] != args.step:
        raise ValueError("Checkpoint SHA-256 or step mismatch")
    query_path = Path(__file__).with_name("original_camera_queries.json")
    queries = read(query_path)
    final = root / "review" / f"step_{args.step:06d}"
    if final.exists():
        completed = read(final / "metrics.json")
        if (completed["checkpoint_sha256"] != digest or completed["queries_sha256"] != sha(query_path)
                or completed["heldout"]["count"] != (0 if args.only_probes else 117)):
            raise ValueError("Existing evaluation is bound to a different checkpoint, queries or scope")
        for row in completed["probes"]:
            if sha(final / row["image"]) != row["sha256"]:
                raise ValueError(row["image"] + " SHA-256 mismatch")
        print(json.dumps(dict(status="MILESTONE_ALREADY_VERIFIED", output=str(final))), flush=True)
        return

    sys.path[:0] = [str(stage / "code")]
    import train
    from phase_barrier import phase

    torch.set_num_threads(2)
    final.parent.mkdir(parents=True, exist_ok=True)
    area = Path(mkdtemp(prefix=f".{final.name}.building-", dir=final.parent))
    start = monotonic()
    cli = argparse.Namespace(
        method="SH", phase=args.phase, until=args.step, output=str(area / "runtime"),
        resume=str(checkpoint), shared=False, min_seconds=0,
        shadow_geometry="R", shadow_objective="domain", evaluate_only=True, full_interface=False, checkpoint_only=True,
    )
    runtime = Path(cli.output)
    runtime.mkdir()
    _, bundle, _, counters, origin, restored_step, _ = train.setup(cli, runtime, write_restore_probe=False)
    if restored_step != args.step:
        raise ValueError(f"Checkpoint recovery restored step {restored_step}, expected {args.step}")
    bundle.set_step(restored_step)
    transform = np.loadtxt(args.source_transform)
    probes = []
    heldout_raws = list(range(4, 199, 5))
    with phase(True, "milestone_render_evaluation"), torch.no_grad():
        for query in queries:
            cam, errors = physical_camera(bundle, query, transform)
            pred = rgb(bundle.render(cam, aux=False)["render"])
            if pred.shape != (320, 480, 3):
                raise ValueError(f"Unexpected comparison RGB size {pred.shape}")
            name = f'{query["raw"]:03d}_{query["camera"]}.png'
            Image.fromarray(pred).save(area / name)
            probes.append(dict(raw=query["raw"], camera=query["camera"], image=name, sha256=sha(area / name),
                               cohort="holdout" if query["raw"] in heldout_raws else "fit", **errors))
        heldout = dict(count=0) if args.only_probes else evaluate_holdout(bundle, heldout_raws)
    torch.cuda.synchronize()
    payload = dict(
        status="MILESTONE_EVALUATED", step=restored_step, checkpoint_sha256=digest,
        queries_sha256=sha(query_path), source_transform_sha256=sha(args.source_transform),
        elapsed_seconds=monotonic()-start, probes=probes, heldout=heldout, optimize_updates=0,
        restored_optimizer_updates=counters["optimizer_updates"], restore_origin=origin,
    )
    (area / "metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    area.rename(final)
    print(json.dumps(dict(status=payload["status"], output=str(final), step=restored_step,
                          heldout=heldout["count"], seconds=payload["elapsed_seconds"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--checkpoint", type=Path, help="Override the formal checkpoint path for smoke or replay")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-transform", type=Path, default=HISTORICAL_TRANSFORM)
    parser.add_argument("--phase", choices=("formal", "smoke", "replay"), default="formal")
    parser.add_argument("--only-probes", action="store_true")
    arguments = parser.parse_args()
    run(arguments)


if __name__ == "__main__":
    main()
