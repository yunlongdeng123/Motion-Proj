"""Compare initial S1 seed projections and final RGB in a held-out background patch."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData

from seed_coverage import BASE, FULL, JOBS, MV, digest, project, read


def baseline_world():
    lookup_path = JOBS / "S1_free_space_20261209/diagnostics/lookup_original_seeds.py"
    spec = importlib.util.spec_from_file_location("native_original", lookup_path)
    lookup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lookup)
    _, _, world, kept, _, bank, road, road_ids, _ = lookup.original_rows(BASE)
    inv = np.linalg.inv(bank.transform)
    road_world = road["xyz"][road_ids] @ inv[:3, :3].T + inv[:3, 3]
    assert (len(kept), len(road_world)) == (442971, 15927)
    return np.concatenate([world[kept], road_world]), digest(lookup_path)


def source_query(view):
    return (view, np.linalg.inv(np.asarray(view["T_source_world_from_camera"])), np.asarray(view["K"]), None)


def main(output):
    assert not output.exists()
    before, lookup_sha = baseline_world()
    ply = FULL / "inputs/points3d.ply"
    assert digest(ply) == read(FULL / "checks/hugsim_static_bootstrap.json")["installed_static_ply_sha256"]
    vertices = PlyData.read(str(ply))["vertex"].data
    after = np.column_stack([vertices[key] for key in "xyz"]).astype(np.float64)
    views = read(JOBS / "S1_full_scene_retrain_20261206/prepared/views.json")
    v = next(row for row in views if (row["raw"], row["camera"]) == (119, "CAM_FRONT_LEFT"))
    query = source_query(v)
    old_ids, old_pix, depth = project(before, query)
    _, new_pix, _ = project(after, query)
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    box = (262, 146, 407, 183)
    roi = ((xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])).ravel()
    old_coverage, new_coverage = np.zeros(h * w, bool), np.zeros(h * w, bool)
    old_coverage[old_pix] = True
    new_coverage[new_pix] = True
    old_only = roi & old_coverage & ~new_coverage
    image = "119_CAM_FRONT_LEFT.png"
    truth_path = MV / "data/images" / image
    assert digest(truth_path) == next(item["sha256"] for item in read(MV / "data/views.json")
                                     if (item["raw"],item["camera"]) == (119,"CAM_FRONT_LEFT"))
    def rgb(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float64).reshape(-1, 3)
    truth = rgb(truth_path)
    errors, image_sha = {}, {"observed": digest(truth_path)}
    for arm, job in (("s1", BASE), ("screened", FULL)):
        render = job / "runs/r1/formal_5k_to_10k/review/step_010000" / image
        image_sha[arm] = digest(render)
        errors[arm] = np.abs(rgb(render) - truth).mean(axis=1)
    masks = {"full_patch": roi, "all_measured": roi & (depth.ravel() > .2),
             "both": roi & old_coverage & new_coverage, "old_only": old_only,
             "new_only": roi & ~old_coverage & new_coverage}
    stats = {}
    for name, mask in masks.items():
        stats[name] = {"pixels": int(mask.sum()), "rgb_mae_8bit": {
            k: float(e[mask].mean()) if mask.any() else None for k, e in errors.items()}}
    old_region = old_only[old_pix]
    candidate, owner = old_ids[old_region], old_pix[old_region]
    fitted = {}
    for row in views:
        raw = row["raw"]
        if raw % 5 == 4:
            continue
        index, _, _ = project(before[candidate], source_query(row))
        if raw not in fitted:
            fitted[raw] = np.zeros(len(candidate), bool)
        fitted[raw][index] = True
    assert len(fitted) == 160
    twice = np.sum(np.stack(list(fitted.values())), axis=0) >= 2
    pixels = np.unique(owner[twice])
    stats["old_only_two_fit_times"] = {"seeds": int(twice.sum()), "pixels": len(pixels),
        "pixels_with_better_s1_rgb": int((errors["s1"][pixels] < errors["screened"][pixels]).sum()),
        "rgb_mae_8bit": {k: float(e[pixels].mean()) if len(pixels) else None for k, e in errors.items()}}
    report = dict(raw=119, camera="CAM_FRONT_LEFT", roi_xyxy_half_open=box,
        seed_count={"s1": len(before), "hugsim_screened_s1": len(after)}, stats=stats,
        scope="Post-hoc patch to the right of the traffic-light pole. Initial seed center in same sparse LiDAR pixel with |delta z|<0.30 m. Patch chosen from the observed and two rendered whole images. Baseline centers required for the last group also agree at two distinct fit times.",
        by_arm_rgb_sha256=image_sha, native_lookup_sha256=lookup_sha, audit_sha256=digest(Path(__file__)),
        optimizer_updates=0)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
