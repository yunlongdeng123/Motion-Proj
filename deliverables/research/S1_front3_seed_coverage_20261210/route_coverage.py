"""Test a trajectory-relative support region at a matched initial seed budget."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from seed_coverage import (FULL, HUG, MV, original, count_by_camera, digest, distinct_captures,
                           fit, project, read, view_queries)


def spatial_selection(pool, points, score, budget):
    # Allocate each 5 m map tile its proportional share of the candidate budget.
    # Within that quota, prefer candidates matched to previously uncovered training pixels.
    cells = np.floor(points[pool, :2] / 5.).astype(np.int32)
    _, group, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    proportional = (budget * counts) / len(pool)
    quotas = np.floor(proportional).astype(int)
    extra = budget - quotas.sum()
    if extra:
        quotas[np.argsort(-(proportional - quotas), kind="stable")[:extra]] += 1
    order = np.lexsort((pool, -score[pool], group))
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    selected = pool[order[np.arange(len(pool)) - offsets < quotas[group[order]]]]
    assert len(selected) == budget
    return selected


def heldout(points, queries, masks, fixed_center, route_tree):
    active = masks["route_all"]
    points = points[active]
    masks = {k: m[active] for k, m in masks.items()}
    rows, focus = [], {}
    for query in queries:
        v, pose, cam_k, _ = query
        if v["train"]:
            continue
        ids, pixels, depth = project(points, query)
        row = dict(raw=v["raw"], camera=v["camera"], measured_pixels=int((depth > .2).sum()))
        row.update({k: int(np.unique(pixels[m[ids]]).size) for k, m in masks.items()})
        rows.append(row)
        if (v["raw"], v["camera"]) == (119, "CAM_FRONT_LEFT"):
            h, w = depth.shape
            yy, xx = np.mgrid[:h, :w]
            patch = ((xx >= 262) & (xx < 407) & (yy >= 146) & (yy < 183))
            valid = patch & (depth > .2)
            y, x = np.nonzero(valid)
            z = depth[y, x]
            xyz = (np.column_stack([x, y, np.ones_like(x)]) @ np.linalg.inv(cam_k).T) * z[:, None]
            T = np.linalg.inv(pose)
            world = xyz @ T[:3, :3].T + T[:3, 3]
            d0 = np.linalg.norm(world[:, :2] - fixed_center[:2], axis=1)
            dr = route_tree.query(world[:, :2])[0]
            focus = dict(measured=len(z), measured_zyx_camera_z_minmax_m=[float(z.min()), float(z.max())],
                         fixed_origin_xy_minmax_m=[float(d0.min()), float(d0.max())],
                         fit_trajectory_xy_minmax_m=[float(dr.min()), float(dr.max())],
                         beyond_fixed_100m=int((d0 >= 100).sum()),
                         within_trajectory_100m=int((dr < 100).sum()))
            for k, mask in masks.items():
                hit = np.unique(pixels[mask[ids]])
                focus[k] = int(patch.ravel()[hit].sum())
    return rows, focus


def main(out):
    start = time.monotonic()
    assert not out.exists()
    prior = read(out.parent / "seed_coverage.json")
    with gzip.open(HUG / "physics/map_tracks.json.gz", "rt") as f:
        tracks = json.load(f)
    frames = tracks["frames"]
    selection = read(FULL / "checks/hugsim_static_selection.json")
    with np.load(HUG / "physics/measured_world.npz") as z:
        local, origin, counts = z["static_local"], z["origin_world"], z["static_observations"]
    distinct, controls = distinct_captures(origin, local, counts, frames)
    world = local + origin
    centers = np.array([np.array(frames[r]["ego"])[:3,3] + frames[r]["map_offset"] for r in sorted(original.FIT)])
    route_tree = cKDTree(centers[:, :2])
    eligible = np.flatnonzero(route_tree.query(world[:, :2])[0] < 100)
    points = world[eligible]
    inside = np.linalg.norm(points[:, :2] - centers[0, :2], axis=1) < 100
    assert inside.sum() == prior["data"]["inside_100m"]
    tf = np.array(read(HUG / "hugsim/world_transform.json")["T_hugsim_from_world"])
    queries = view_queries(read(MV / "data/views.json"), frames, tf)
    core = np.zeros(len(eligible), bool)
    with np.load(FULL / "checks/hugsim_static_world.npz") as z:
        indexes = np.concatenate([z[k + "_source_voxel_centroid_index"] for k in ("ground","background")])
        n = np.searchsorted(eligible, indexes)
        assert np.array_equal(eligible[n], indexes)
        core[n] = True
        expected_rgb = np.concatenate([z[k + "_rgb"] for k in ("ground","background")])
    votes, raw_count, colors, gap = fit(points, queries, core, selection)
    assert np.array_equal((colors[n] / votes[n, None] / 255.).astype(np.float32), expected_rgb)
    verified = (distinct[eligible] >= 2) & (votes > 0)
    assert np.all(verified[core]) and int((verified & inside).sum()) == prior["candidates"]["all_verified"]["rows"]
    hx = (points[verified] @ tf[:3, :3].T + tf[:3, 3]).astype(np.float32)
    bound = float(np.max(np.linalg.norm((hx - tf[:3, 3]) @ tf[:3, :3] - points[verified], axis=1)))
    assert bound < .15
    pool = np.flatnonzero(verified & ~core & (raw_count >= 2))
    budget = int(core.sum())
    targeted, stratified = core.copy(), core.copy()
    targeted[pool[np.lexsort((pool, -gap[pool]))[:budget]]] = True
    stratified[spatial_selection(pool, points, gap, budget)] = True
    masks = {"core": core, "fixed_all": verified & inside, "route_gaps": targeted,
             "route_tile_gaps": stratified, "route_all": verified}
    assert all(np.all(m[core]) and np.all(verified[m]) for m in masks.values())
    rows, focus = heldout(points, queries, masks, centers[0], route_tree)
    assert len(rows) == 117
    for a, b in zip(rows, prior["by_view"]):
        assert (a["raw"], a["camera"], a["measured_pixels"], a["core"], a["fixed_all"]) == (
            b["raw"], b["camera"], b["measured_pixels"], b["core"], b["all_verified"])
    report = dict(status="complete", source_sha256=digest(Path(__file__)),
                  original_coverage_sha256=digest(out.parent / "seed_coverage.json"),
                  controls_rejected=sorted(controls), fit_cameras=480, fit_raws=len(original.FIT), heldout_views=117,
                  eligible_within_any_fit_ego=len(eligible), color_checks_per_original=len(n),
                  max_distance_to_measured_m=bound, candidates={k: {"count": int(m.sum()),
                  "outside_original_radius": int((m & ~inside).sum())} for k, m in masks.items()},
                  two_fit_time_addition_pool=len(pool), focus_raw119_left=focus,
                  heldout=count_by_camera(rows), by_view=rows, optimizer_updates=0, wall_seconds=time.monotonic()-start,
                  selection="All candidates pass original capture, distinct-time, same-pixel depth/color and measured-surface rules. The radius is measured from the nearest fitted ego location on the trajectory. Additions require two distinct depth-confirming fit timestamps. Gap score uses fitting images exclusively. The tile arm allocates the same addition budget among 5 m XY map tiles by candidate count, then picks the highest gap scores per tile.")
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("candidates","focus_raw119_left","heldout")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
