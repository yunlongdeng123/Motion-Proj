"""Render one lossless strip per timestamp and score the native, three-camera holdout."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from entry import HERE, ROOT, PARENT_SHA, read, sha, write

sys.path.insert(0, str(ROOT / "review"))
from screen_geometry import DIAG, STANDARD, geometry, load_pinned

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
PROBES = (39, 44, 49, 54, 119)


def masked_ssim(a, b, valid):
    """11x11 Gaussian SSIM averaged over RGB channels and wholly valid windows."""
    def smooth(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    a, b = a.astype(np.float64), b.astype(np.float64)
    x, y = smooth(a), smooth(b)
    s1, s2 = smooth(a*a) - x*x, smooth(b*b) - y*y
    cov = smooth(a*b) - x*y
    c1, c2 = (255*.01)**2, (255*.03)**2
    score = ((2*x*y+c1)*(2*cov+c2))/((x*x+y*y+c1)*(s1+s2+c2))
    interior = cv2.erode(valid.astype("uint8"), np.ones((11,11),np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    assert interior.any()
    return float(score[interior].mean())


def color_error(im, gt):
    def magenta(x):
        x = x.astype(np.int16)
        return np.minimum(x[:,:,0], x[:,:,2])-x[:,:,1] > 15
    wrong = magenta(im) & ~magenta(gt)
    count, _, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
    if count == 1:
        return {"absent_in_gt": 0, "largest_pixels": 0, "xyxy": None}
    x, y, w, h, n = stats[1:][np.argmax(stats[1:, -1])].tolist()
    return {"absent_in_gt": int(wrong.sum()), "largest_pixels": n, "xyxy": [x,y,x+w,y+h]}


def run(checkpoint, folder, probes):
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = checkpoint.resolve(strict=True)
    meta = read(checkpoint.with_suffix(".pt.json"))
    step, digest = meta["step"], sha(checkpoint)
    assert digest == meta["sha256"] and checkpoint.stat().st_size == meta["bytes"]
    if step == 20000:
        assert digest == PARENT_SHA
    if folder.is_dir():
        result = read(folder / "manifest.json")
        assert result["sha256"] == digest and result["engineering"] == probes
        assert all(sha(folder / f["file"]) == f["sha256"] for f in result["frames"])
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "tmp") as work, TemporaryDirectory(dir=folder.parent) as staging:
        scratch = Path(work)
        out = Path(staging) / "delivery"
        out.mkdir()
        audit, standard = load_pinned("viz_attribute", DIAG), load_pinned("viz_native", STANDARD)
        train, isolated, transform = audit.frozen_runtime(ROOT, scratch)
        setup = scratch / "setup"
        setup.mkdir()
        cli = SimpleNamespace(method="SH", phase="formal", output=str(setup), until=step, resume=str(checkpoint),
              shared=False, min_seconds=0, shadow_geometry="R", shadow_objective="domain", evaluate_only=True,
              full_interface=False, checkpoint_only=True)
        with isolated:
            _, bundle, _, counters, _, restored, _ = train.setup(cli, setup, write_restore_probe=False)
        assert restored == step == counters["optimizer_updates"] and not counters["smoke"]
        bundle.set_step(step)
        for model in (bundle.static, bundle.dynamic):
            model.optimizer.state.clear()
        queried = {(r["raw"],r["camera"]):r for r in read(ROOT/"review/original_camera_queries.json")}
        archive = {}
        if step == 20000:
            directory = checkpoint.parent/"review/step_020000/paired/trial"
            archive = {(r["raw"], r["camera"]):r for r in read(directory/"manifest.json")["rows"]}
            assert len(archive) == 117
        metrics, frames, diagnostics, pose_checks = [], [], {}, []
        with torch.no_grad():
            for raw in (PROBES if probes else range(199)):
                triplet = []
                for cam_name in CAMERAS:
                    key = raw, cam_name
                    if key in queried:
                        cam, errors = standard.physical_camera(bundle, queried[key], transform)
                        pose_checks.append(dict(raw=raw, camera=cam_name, **errors))
                    else:
                        cam = bundle.scene.get_physical(*key)
                    pred = standard.rgb(bundle.render(cam, aux=False)["render"])
                    assert pred.shape == (320,480,3)
                    triplet.append(pred)
                    if raw % 5 != 4:
                        continue
                    gt = standard.rgb(cam.original_image)
                    valid = cam.valid_pixels.detach().cpu().numpy().reshape(320,480).astype(bool)
                    score = standard.score(pred[valid],gt[valid])
                    metrics.append(dict(raw=raw, camera=cam_name, psnr=score["psnr_db"],
                               ssim=masked_ssim(pred,gt,valid), mae=score["mae_gray"],
                               valid_pixels=int(valid.sum()), valid_sha=sha256(valid.tobytes()).hexdigest(),
                               gt_rgb_sha=sha256(gt.tobytes()).hexdigest()))
                    if archive:
                        prior = archive[key]
                        assert abs(prior["valid_psnr_db"]-score["psnr_db"]) < 1e-9
                        with Image.open(directory/prior["image"]) as saved:
                            assert np.array_equal(pred,np.asarray(saved))
                    if raw in (44,49) and cam_name == "CAM_FRONT":
                        diagnostics[f"raw{raw:03}_magenta"] = color_error(pred,gt)
                    if raw in (39,119) and cam_name == "CAM_FRONT_LEFT":
                        x,y,x1,y1 = (140,90,278,183) if raw == 39 else (262,146,407,183)
                        error = np.abs(pred.astype(np.int16)-gt).mean(axis=2)[y:y1,x:x1]
                        diagnostics[f"raw{raw:03}_left_mae"] = float(error.mean())
                        if raw == 39:
                            golden = scratch / "raw039.png"
                            Image.fromarray(pred).save(golden)
                            g = geometry(audit,standard,bundle,cam,bundle.scene.inner.physical_views.rows[key],
                                         golden,sha(golden))["regions"]["central"]
                            diagnostics["raw039_left_near_static_weight"] = g["static_nearer_than_5m_alpha_t"]
                    if key == (54,"CAM_FRONT_RIGHT"):
                        diagnostics["raw054_right_psnr"] = score["psnr_db"]
                member = f"raw{raw:03}.png"
                Image.fromarray(np.concatenate(triplet,axis=1)).save(out/member,compress_level=3)
                frames.append(dict(raw=raw,file=member,sha256=sha(out/member),bytes=(out/member).stat().st_size))
        assert len(frames) == (len(PROBES) if probes else 199)
        assert len(metrics) == (3*len(PROBES) if probes else 117)
        if not probes:
            assert len(pose_checks) == len(queried)
        summary = {}
        for group in ("all", *CAMERAS):
            subset = [m for m in metrics if group == "all" or m["camera"] == group]
            summary[group] = {k:float(np.mean([m[k] for m in subset])) for k in ("psnr","ssim","mae")}
        write(out/"manifest.json",dict(step=step, sha256=digest, parent_20k_sha256=PARENT_SHA,
              checkpoint=str(checkpoint), cameras=CAMERAS, fps=10, size=[1440,320], engineering=probes,
              optimizer_updates_added=0, frames=frames, heldout=metrics, summary=summary, probes=diagnostics,
              calibration_checks=pose_checks, verified_20k_archived_rgbs=len(archive)))
        out.rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--probes",action="store_true")
    a=parser.parse_args()
    run(a.checkpoint,a.folder,a.probes)
