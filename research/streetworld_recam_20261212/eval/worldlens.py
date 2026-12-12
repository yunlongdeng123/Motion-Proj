"""Run unmodified WorldLens temporal functions on CPU, from lossless camera frames.

Raw reference and original-camera generations have matching camera timing. Closed
loop views can depart from the original path and are evaluated without a GT pair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(HERE / "wl_cache"),
                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
sys.path[:0] = [str(HERE / "wl_deps"), str(HERE / "third_party/WorldLens")]

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
MODEL_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CAMERA_ROOT = Path("/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, desc):
    if not ok:
        raise ValueError(desc)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def records(root):
    prepared = root / "prepared/keep/manifest.json"
    contract = load(root / "keep_contract.json")
    require(sha(prepared) == contract["prepared_manifest_sha256"], "preparation manifest mismatch")
    require(contract["offset_m"] == 0 and contract["fps"] == 10, "unexpected camera configuration")
    rows = load(prepared)["rows"]
    require(len(rows) == 597, "missing prepared images")
    result = {}
    manifests = {"prepared": sha(prepared), "contract": sha(root / "keep_contract.json")}
    for cam in CAMERAS:
        release = root / f"release/keep_{cam}_manifest.json"
        manifests[cam] = sha(release)
        out = load(release)["rows"]
        inp = sorted([r for r in rows if r["camera"] == cam], key=lambda r: r["raw"])
        require(len(out) == len(inp) == 199, cam)
        for i, (r, m) in enumerate(zip(inp, out)):
            require(i == r["raw"] == m["raw"] and m["camera"] == cam, "misaligned inputs")
            require(r["source_target_pose_max_error"] == m["offset_m"] == 0, "nonzero offsets")
            require(r["condition_timestamp_s"] == r["source_timestamp_s"], "timestamp mismatch")
            require(m["donor_raw"] == i and m["stage"] == "recam", "frame provenance mismatch")
        result[cam] = {k: [(Path(r[k]["path"]), r[k]["sha256"]) for r in inp]
                       for k in ("source", "condition")}
        result[cam]["recam"] = [(Path(r["frame_path"]), r["frame_sha256"]) for r in out]
    return result, manifests


def feature_summary(scorer, features, start):
    _, sim, n = scorer.calculate_acm(features)
    tji, tji_score = scorer.calculate_tji(features)
    step = torch.linalg.vector_norm(features[1:] - features[:-1], dim=1).cpu().numpy()
    out = dict(frames=len(features), transitions=n, acm=sim, tji=tji.item(),
               tji_score=tji_score.item(), step_l2_median=float(np.median(step)),
               step_l2_max=float(step.max()), step_l2_max_to_raw=int(step.argmax() + start + 1))
    if start < 99 < start + len(features):
        seam = step[98 - start]
        out.update(step_l2_98_to_99=float(seam),
                   seam_rank_descending=1 + int(np.sum(step > seam)))
    return out


def get_features(scorer, rows, label, col=None, batch=8):
    """Batch the same RGB -> FloatTensor -> clip_transform -> encode_image path."""
    start = time.monotonic()
    tensors, features = [], []
    digest = hashlib.sha256()
    for idx, (file, expected) in enumerate(rows):
        require(sha(file) == expected, str(file))
        digest.update(bytes.fromhex(expected))
        with Image.open(file) as image:
            if col is None:
                require(image.size == (832, 480), str(file))
            else:
                require(image.size == (1248, 240), str(file))
                image = image.crop((416 * col, 0, 416 * (col + 1), 240))
            tensors.append(np.asarray(image.convert("RGB")))
        if len(tensors) == batch or idx + 1 == len(rows):
            f = torch.Tensor(np.stack(tensors)).permute(0, 3, 1, 2)
            embeddings = F.normalize(scorer.clip_model.encode_image(scorer.transform(f)), p=2, dim=-1)
            features.append(embeddings)
            tensors.clear()
    out = torch.cat(features)
    require(out.shape == (len(rows), 512) and bool(torch.isfinite(out).all()), label)
    checks = dict(file_count=len(rows), ordered_sha256_digest=digest.hexdigest(),
                  feature_sha256=hashlib.sha256(out.numpy().tobytes()).hexdigest())
    if col is None:
        oracle = scorer.get_video_image_feature(str(rows[0][0]), scorer.transform)
        checks["max_error_vs_native_first_png"] = (oracle - out[:1]).abs().max().item()
        require(checks["max_error_vs_native_first_png"] < 1e-4, checks)
    print(label, len(rows), round(time.monotonic() - start, 3), "seconds", flush=True)
    return out, checks


def paired_report(scorer, features, field):
    # Match the upstream calculate_single_video's generated-to-gt replacement.
    scorer.method_name = "candidate"
    scorer.embeddings = {f"candidate/{c}": features[c][field] for c in CAMERAS}
    scorer.embeddings.update({f"gt/{c}": features[c]["source"] for c in CAMERAS})
    acm, tji_score, ts, by_video = scorer.calculate_single_time([f"candidate/{c}" for c in CAMERAS])
    extra = {}
    for cam, res in zip(CAMERAS, by_video):
        gen, gt = features[cam][field], features[cam]["source"]
        gen_tji = scorer.calculate_tji(gen)[0]
        gt_tji = scorer.calculate_tji(gt)[0]
        gen_acm, gt_acm = scorer.calculate_acm(gen)[1], scorer.calculate_acm(gt)[1]
        mda, mrs = scorer.motion_align(gen, gt, beta=0.5)
        base = gen_acm * scorer.rel_score(gen_acm, gt_acm).sqrt() * mrs.sqrt()
        require(abs(res["ts"] - base.item()) < 5e-7, "native TS changed")
        calibrated = base * scorer.rel_score(gen_tji.item(), gt_tji.item()).sqrt()
        extra[cam] = dict(native_ts=res["ts"], ts_if_gt_tji_used=calibrated.item(),
                          motion_direction_alignment=mda.item(), motion_rate_similarity=mrs.item(),
                          same_frame_cosine_mean=F.cosine_similarity(gen, gt).mean().item())
    return dict(native_acm=acm, native_tji_score=tji_score, native_ts=ts,
                ts_if_gt_tji_used=float(np.mean([r["ts_if_gt_tji_used"] for r in extra.values()])),
                by_camera=extra)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    source = load(HERE / "official_sources.json")["worldbench/WorldLens"]
    for row in source["files"]:
        require(sha(HERE / "third_party/WorldLens" / row["path"]) == row["sha256"], row["path"])
    require(sha(args.model) == MODEL_SHA and not torch.cuda.is_available(), "CPU or model SHA")
    from worldbench.videogen.generation.temporal_consistency.temporal_consistency import (
        TEMPORAL_CONSISTENCY, clip_transform)
    import clip

    class LosslessAdapter(TEMPORAL_CONSISTENCY):
        embeddings = {}

        def get_video_image_feature(self, video_path, image_transform):
            if video_path in self.embeddings:
                return self.embeddings[video_path]
            return super().get_video_image_feature(video_path, image_transform)

    scorer = LosslessAdapter("candidate", local_save_path=str(args.model))
    scorer.transform = clip_transform(224)
    require(scorer.device == "cpu", scorer.device)
    result = dict(source_commit=source["commit"], device=scorer.device, clip_sha256=MODEL_SHA,
                  clip_source_sha256=sha(Path(clip.__file__).parent / "clip.py"),
                  clip_model_source_sha256=sha(Path(clip.__file__).parent / "model.py"),
                  torch=torch.__version__, runner_sha256=sha(__file__), fps=10,
                  scope="WorldLens CLIP temporal functions on a single Waymo scene, 3 forward cameras.",
                  official_benchmark_score=None, action_following_score=None,
                  note="PNG batch adapter. Unmodified native TS uses generated features for gt_tji too. "
                       "ts_if_gt_tji_used is a separate diagnostic with real reference jitter.",
                  loop_note="Loop observations have no matched real images at changed poses. "
                            "Only within-clip metrics are computed for these images.")
    if not args.loop_only:
        index, result["manifest_sha256"] = records(args.recam_root)
        by_camera = {}
        features = {}
        for cam in CAMERAS:
            features[cam] = {}
            by_camera[cam] = {}
            for key, rows in index[cam].items():
                f, checks = get_features(scorer, rows, cam + "/" + key)
                features[cam][key] = f
                by_camera[cam][key] = dict(**checks, **feature_summary(scorer, f, 0),
                                            raw070_150=feature_summary(scorer, f[70:151], 70))
        result.update(same_camera=by_camera, paired_199={k: paired_report(scorer, features, k)
                                                        for k in ("condition", "recam")})
    if args.loop:
        result["loop"] = {}
        for folder in args.loop:
            paths = [folder / f"raw{i:03d}.png" for i in range(70, 151)]
            rows = [(file, sha(file)) for file in paths]
            require(folder.name not in result["loop"], folder.name)
            summary = {}
            for col, cam in enumerate(CAMERAS):
                f, checks = get_features(scorer, rows, folder.name + "/" + cam, col=col)
                summary[cam] = dict(**checks, **feature_summary(scorer, f, 70))
            result["loop"][folder.name] = dict(by_camera=summary, paired_ts=None,
                mean={name: float(np.mean([s[name] for s in summary.values()]))
                      for name in ("acm", "tji", "tji_score")})
    result["wall_s"] = round(time.monotonic() - started, 3)
    write(args.out, result)
    print(args.out, sha(args.out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=HERE / "assets/ViT-B-32.pt")
    p.add_argument("--recam-root", type=Path, default=CAMERA_ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loop", nargs="+", type=Path)
    p.add_argument("--loop-only", action="store_true")
    args = p.parse_args()
    if args.loop_only and not args.loop:
        p.error("supply --loop with --loop-only")
    run(args)
