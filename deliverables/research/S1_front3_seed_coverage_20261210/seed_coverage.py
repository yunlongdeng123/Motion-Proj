"""Measure which validated scene-065 static surfaces were lost to the pre-colour budget."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


JOBS = Path("/root/autodl-tmp/_wsjob")
FULL = JOBS / "S1_front3_hugsim_screen_20261210"
BASE = JOBS / "S1_front3_10k_20261209"
HUG = JOBS / "hugsim_alignment_20261206/data"
MV = JOBS / "s1_multiview_a9_20261204"
sys.path.insert(0, str(FULL / "ops"))
import replay_hugsim_static as original


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(voxel):
    # Order is the same as np.unique(axis=0) over signed (x,y,z).
    cells = voxel.astype(np.int64) + (1 << 19)
    assert cells.min() >= 0 and cells.max() < 1 << 20
    return (cells[:, 0] << 40) | (cells[:, 1] << 20) | cells[:, 2]


def distinct_captures(origin, positions, counts, frames):
    """Rebuild exact distinct-raw support with only 1D keys in RAM."""
    decoder, pb = original.archived_decoder()
    keys_by_frame, repeats = [], []
    seen, controls = set(), {}
    for raw, payload, _ in decoder.native.records(decoder.RECORD, 198):
        if raw not in original.FIT:
            continue
        frame = pb.Frame.FromString(payload)
        assert frame.timestamp_micros == frames[raw]["timestamp_us"] and frame.context.name == original.CONTEXT
        points, _ = decoder.first_rays(frame, pb)
        ego, keep, own, boxes = original.capture_mask(frame, points)
        offset = np.array([frame.map_pose_offset.x, frame.map_pose_offset.y, frame.map_pose_offset.z])
        if raw in original.CONTROLS:
            controls[raw] = original.control(raw, frame, pb, decoder.native, points, keep, own, boxes, ego, offset, origin)
        local = points[keep] + offset - origin
        _, rows = np.unique(pack(np.floor(local / .1)), return_index=True)
        archived_keys = pack(np.floor(local[rows].astype(np.float32) / .1))
        keys, occurrences = np.unique(archived_keys, return_counts=True)
        keys_by_frame.append(keys)
        repeats.append(np.repeat(keys[occurrences > 1], occurrences[occurrences > 1] - 1))
        seen.add(raw)
    assert seen == original.FIT and set(controls) == set(original.CONTROLS)
    all_keys = np.concatenate(keys_by_frame)
    keys_by_frame.clear()
    unique, distinct = np.unique(all_keys, return_counts=True)
    del all_keys
    effective_counts = distinct.copy()
    duplicates, extra = np.unique(np.concatenate(repeats), return_counts=True)
    hit = np.searchsorted(unique, duplicates)
    assert np.array_equal(unique[hit], duplicates)
    effective_counts[hit] += extra
    valid = effective_counts >= 2
    assert np.array_equal(effective_counts[valid], counts), "Measured centroid ordering or count changed"
    keys = unique[valid]
    cells = np.column_stack([keys >> 40, (keys >> 20) % (1 << 20), keys % (1 << 20)]) - (1 << 19)
    assert np.max(np.abs(positions.astype(float) - (cells + .5) * .1)) < .0501
    return distinct[valid], controls


def view_queries(views, frames, transform):
    locked = {(r["raw"], r["camera"]): r for r in read(HUG / "hugsim/meta_data.json")["frames"]}
    offsets = np.asarray([f["map_offset"] for f in frames])
    times = (np.array([f["timestamp_us"] for f in frames]) - frames[0]["timestamp_us"]) * 1e-6
    result = []
    for v in sorted(views, key=lambda r: (r["raw"], r["camera"])):
        raw, cam = v["raw"], v["camera"]
        l = locked[raw, cam]
        assert v["train"] == l["train"] == (raw in original.FIT)
        t = (v["model_timestamp"] + 1.98) / .2
        pose = np.array(v["T_world_from_camera"])
        pose[:3, 3] += [np.interp(t, times, offsets[:, i]) for i in range(3)]
        assert np.array_equal(transform @ pose, l["camtoworld"]) and np.array_equal(v["K"], l["intrinsics"])
        result.append((v, np.linalg.inv(pose), np.asarray(v["K"]), HUG / "hugsim" / l["rgb_path"]))
    assert len(result) == 597 and sum(v["train"] for v, *_ in result) == 480
    return result


def project(points, query):
    view, pose, cam_k, _ = query
    with np.load(MV / "data/lidar_fast" / f'{view["raw"]:03d}_{view["camera"]}.npz') as data:
        depth = data["depth"]
    hits, pixels = [], []
    h, w = depth.shape
    assert (h, w) == (view["H"], view["W"])
    for start in range(0, len(points), 90000):
        cam = points[start:start + 90000] @ pose[:3, :3].T + pose[:3, 3]
        q = cam @ cam_k.T
        uv = q[:, :2] / q[:, 2:].clip(.01)
        ids = np.flatnonzero((cam[:, 2] > .2) & (uv[:, 0] >= 1) & (uv[:, 0] < w - 1)
                             & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1))
        xy = uv[ids].astype(int)
        pix = xy[:, 1] * w + xy[:, 0]
        d = depth.ravel()[pix]
        near = (d > .2) & (np.abs(d - cam[ids, 2]) < .3)
        hits.append(start + ids[near])
        pixels.append(pix[near])
    return np.concatenate(hits), np.concatenate(pixels), depth


def fit(points, queries, core, selection):
    n = len(points)
    votes, raw_count, last = np.zeros(n, np.int16), np.zeros(n, np.int16), np.full(n, -1, np.int16)
    rgb, gap = np.zeros((n, 3), np.int32), np.zeros(n, np.float64)
    for query in queries:
        v, _, _, photo = query
        if not v["train"]:
            continue
        idx, pix, depth = project(points, query)
        raw = v["raw"]
        key = f'{raw:03d}/{v["camera"]}'
        stamp = selection["per_fit_view"][key]
        assert digest(photo) == stamp["rgb_sha256"] and core[idx].sum() == stamp["projected_votes"]
        with Image.open(photo) as im:
            rgb[idx] += np.asarray(im.convert("RGB")).reshape(-1, 3)[pix]
        votes[idx] += 1
        raw_count[idx[last[idx] != raw]] += 1
        last[idx] = raw
        present = np.zeros(depth.size, bool)
        present[pix[core[idx]]] = True
        missed = ~present[pix]
        frequency = np.bincount(pix[missed], minlength=depth.size)
        gap[idx[missed]] += 1 / frequency[pix[missed]]
    return votes, raw_count, rgb, gap


def heldout(points, queries, masks):
    rows = []
    active = masks["all_verified"]
    assert all(np.all(active[m]) for m in masks.values())
    points = points[active]
    masks = {k: m[active] for k, m in masks.items()}
    for query in queries:
        view = query[0]
        if view["train"]:
            continue
        idx, pix, depth = project(points, query)
        counts = {k: int(np.unique(pix[m[idx]]).size) for k, m in masks.items()}
        rows.append(dict(raw=view["raw"], camera=view["camera"], measured_pixels=int((depth > .2).sum()), **counts))
    assert len(rows) == 117
    return rows


def count_by_camera(rows):
    groups = {cam: [r for r in rows if r["camera"] == cam] for cam in original.CAMERAS}
    groups["all"] = rows
    keys = [k for k in rows[0] if k not in ("raw", "camera")]
    return {name: {"views": len(group), **{k: sum(r[k] for r in group) for k in keys}}
            for name, group in groups.items()}


def main(out):
    started = time.monotonic()
    assert not out.exists()
    hashes = ["checks/hugsim_static_world.npz", "checks/hugsim_static_selection.json", "ops/replay_hugsim_static.py"]
    selection = read(FULL / hashes[1])
    bindings = {f: digest(FULL / f) for f in hashes}
    assert bindings[hashes[0]] == selection["mapping_sha256"] and bindings[hashes[2]] == selection["decoder_source_sha256"]
    measured = HUG / "physics/measured_world.npz"
    assert digest(measured) == selection["frozen_sources"]["physics/measured_world.npz"]
    with gzip.open(HUG / "physics/map_tracks.json.gz", "rt") as f:
        tracks = json.load(f)
    frames = tracks["frames"]
    tf = np.array(read(HUG / "hugsim/world_transform.json")["T_hugsim_from_world"])
    with np.load(measured) as z:
        local, counts, origin = z["static_local"], z["static_observations"], z["origin_world"]
    distinct, controls = distinct_captures(origin, local, counts, frames)
    print("Verified capture support", len(local), flush=True)
    center = np.array(frames[0]["ego"])[:3, 3] + frames[0]["map_offset"]
    world = local + origin
    eligible = np.flatnonzero(np.linalg.norm((world - center)[:, :2], axis=1) < 100)
    assert len(eligible) == selection["measured_near_origin"]
    points = world[eligible]
    pre = np.zeros(len(points), bool)
    pre[np.linspace(0, len(points) - 1, 200000).astype(int)] = True
    core = np.zeros(len(points), bool)
    with np.load(FULL / hashes[0]) as frozen:
        originals = np.concatenate([frozen[k + "_source_voxel_centroid_index"] for k in ("ground","background")])
        ids = np.searchsorted(eligible, originals)
        assert np.array_equal(eligible[ids], originals)
        core[ids] = True
        rgb_reference = np.concatenate([frozen[k + "_rgb"] for k in ("ground","background")])
        vote_reference = np.concatenate([frozen[k + "_fit_rgb_views"] for k in ("ground","background")])
        capture_reference = np.concatenate([np.diff(frozen[k + "_capture_offsets"]) for k in ("ground","background")])
    assert np.array_equal(distinct[originals], capture_reference)
    queries = view_queries(read(MV / "data/views.json"), frames, tf)
    votes, raw_count, rgb, gap = fit(points, queries, core, selection)
    assert np.array_equal(votes[ids], vote_reference)
    colors = (rgb[ids] / votes[ids, None] / 255).astype(np.float32)
    assert np.array_equal(colors, rgb_reference)
    has_support = distinct[eligible] >= 2
    verified = has_support & (votes > 0)
    assert np.array_equal(verified & pre, core) and core.sum() == 122279
    hx = (points[verified] @ tf[:3, :3].T + tf[:3, 3]).astype(np.float32)
    roundtrip = (hx - tf[:3, 3]) @ tf[:3, :3]
    max_roundtrip = float(np.max(np.linalg.norm(roundtrip - points[verified], axis=1)))
    assert max_roundtrip < .15
    lanes = np.concatenate([np.asarray([[p.get("x", 0), p.get("y", 0), p.get("z", 0)]
                                        for p in f["lane"]["polyline"]]) for f in tracks["features"] if "lane" in f])
    d, nearest = cKDTree(lanes[:, :2]).query(roundtrip[:, :2])
    ground = np.zeros(len(points), bool)
    ground[verified] = (abs(roundtrip[:, 2] - lanes[nearest, 2]) < .35) & (d < 12)
    assert int(ground[core].sum()) == 77441
    extra = verified & ~core
    reservoir = np.flatnonzero(extra & (raw_count >= 2))
    budget = int(core.sum())
    assert len(reservoir) >= budget
    uniform = core.copy()
    uniform[reservoir[np.linspace(0, len(reservoir) - 1, budget).astype(int)]] = True
    targeted = core.copy()
    order = np.lexsort((reservoir, -gap[reservoir]))
    targeted[reservoir[order[:budget]]] = True
    masks = {"core": core, "double_uniform": uniform, "double_fit_gaps": targeted, "all_verified": verified}
    summary = {k: {"rows": int(m.sum()), "ground": int(ground[m].sum()), "background": int((~ground[m]).sum())}
               for k, m in masks.items()}
    print("Validated candidate pools", summary, flush=True)
    rows = heldout(points, queries, masks)
    output = dict(status="complete", sources=bindings, audit_sha256=digest(Path(__file__)),
                  data=dict(fit_views=480, heldout_views=117, gate_camera_depth_m=.3, voxel_m=.1,
                            max_final_measured_distance_bound_m=max_roundtrip,
                            matched_original_colors_votes_and_capture_counts=len(originals),
                            inside_100m=len(points), budget_before_color=int(pre.sum()), passed_after_budget=int(core.sum()),
                            extra_verified=int(extra.sum()), extra_verified_two_fit_times=len(reservoir),
                            extra_two_capture_ground=int(ground[extra].sum()), extra_two_capture_background=int((~ground[extra]).sum())),
                  original_controls_excluded=list(sorted(controls)), candidates=summary,
                  heldout=count_by_camera(rows), by_view=rows, optimizer_updates=0,
                  source_method="Original capture-box, distinct-time voxel, same-pixel depth and colour, measured-surface and ground gates. Only the pre-colour cap changes. Both double-budget policies require two distinct depth-confirming fit times for additions.",
                  pixel_metric="Unique pixels with LiDAR depth >0.2m and one candidate projected to the same integer pixel within 0.3m in z. Aggregate denominator is all measured pixels in held-out images, including dynamic surfaces. Gaussian radius/opacity and rendered colour are not measured.",
                  gap_ranking="Sum across fit views of 1/(number of competing matching centroids at the pixel) on measured pixels uncovered by the installed core. Score ties use original centroid order. Uniform control is evenly spaced in the same ordered reservoir.",
                  wall_seconds=time.monotonic()-started)
    with out.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(output["heldout"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
