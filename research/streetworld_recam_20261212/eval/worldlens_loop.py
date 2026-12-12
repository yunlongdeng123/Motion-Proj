"""Unpaired WorldLens CLIP components on actual policy image streams."""
from __future__ import annotations
from pathlib import Path
import argparse
import time
import hashlib

import worldlens as wl
from case_io import cases


def frames_for(folder, c):
    """Check episode clocks and policy RGB hashes before any feature extraction."""
    packets = []
    digests = hashlib.sha256()
    for step, state in enumerate(c["states"]):
        raw = state["raw"]
        wl.require(raw == c["states"][0]["raw"] + step, "nonconsecutive camera indices")
        file = folder / ("raw%03d.png" % raw)
        with wl.Image.open(file) as im:
            wl.require(im.size == (1248, 240), (file, im.size))
            rgb = wl.np.asarray(im.convert("RGB"))
        packet_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        wl.require(packet_sha == state["rgb_sha"], "triplet differs from policy input")
        digests.update(bytes.fromhex(packet_sha))
        views = state["vision"]["views"]
        wl.require(len(views) == 3, "missing camera")
        for view, img in zip(views, wl.np.split(rgb, 3, axis=1)):
            wl.require(hashlib.sha256(img.tobytes()).hexdigest() == view["rgb_sha"],
                       "individual view differs from policy input")
        packets.append((file, wl.sha(file)))
    wl.require(set(folder.glob("raw*.png")) == {f for f, _ in packets}, "unexpected frames")
    return packets, digests.hexdigest()


@wl.torch.inference_mode()
def run(a):
    start = time.monotonic()
    wl.torch.set_num_threads(4)
    wl.torch.set_num_interop_threads(1)
    src = wl.load(wl.HERE / "official_sources.json")["worldbench/WorldLens"]
    for r in src["files"]:
        wl.require(wl.sha(wl.HERE / "third_party/WorldLens" / r["path"]) == r["sha256"], r["path"])
    wl.require(wl.sha(a.model) == wl.MODEL_SHA and not wl.torch.cuda.is_available(), "CPU/model")
    from worldbench.videogen.generation.temporal_consistency.temporal_consistency import (
        TEMPORAL_CONSISTENCY, clip_transform)
    scorer = TEMPORAL_CONSISTENCY("loop", local_save_path=str(a.model))
    scorer.transform = clip_transform(224)
    result = dict(runner_sha256=wl.sha(__file__), adapter_sha256=wl.sha(wl.__file__),
                  case_io_sha256=wl.sha(wl.HERE / "case_io.py"), source_commit=src["commit"],
                  torch=wl.torch.__version__, device=scorer.device, clip_sha256=wl.MODEL_SHA,
                  status="unpaired CLIP ACM and TJI on actual 10 Hz policy observations by camera",
                  note="No real RGB at changed ego poses. No blind-case extension. "
                       "Scores are computed independently per camera, then averaged. "
                       "All-policy common prefix includes the last captured blind frame.",
                  official_benchmark_score=None, action_following_score=None, paired_ts=None, cases={})
    data = list(cases(a.root / "cases"))
    shared_length = min(len(c["states"]) for _, c in data)
    shared_start = {c["states"][0]["raw"] for _, c in data}
    wl.require(len(shared_start) == 1, "different scenario starting indices")
    result["common_frames"] = shared_length
    result["common_start_raw"] = next(iter(shared_start))
    for p, case in data:
        name = case["case_id"]
        camera_folder = a.root / "frames" / name
        packets, digest = frames_for(camera_folder, case)
        raw = case["states"][0]["raw"]
        summary = {}
        for idx, cam in enumerate(wl.CAMERAS):
            features, info = wl.get_features(scorer, packets, name + "/" + cam, col=idx)
            summary[cam] = dict(**info, **wl.feature_summary(scorer, features, raw),
                                common=wl.feature_summary(scorer, features[:shared_length], raw))
        mean = lambda vals: {k: float(wl.np.mean([row[k] for row in vals]))
                             for k in ("acm", "tji", "tji_score")}
        result["cases"][name] = dict(case_sha256=wl.sha(p), triplet_digest=digest,
                                      triplets_checked=len(packets), views_checked=len(packets) * 3,
                                      by_camera=summary, mean=mean(summary.values()),
                                      common_mean=mean([row["common"] for row in summary.values()]))
    result["views_checked"] = sum(v["views_checked"] for v in result["cases"].values())
    result["wall_s"] = round(time.monotonic() - start, 3)
    wl.write(a.out, result)
    print(a.out, wl.sha(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, default=wl.HERE / "assets/ViT-B-32.pt")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
