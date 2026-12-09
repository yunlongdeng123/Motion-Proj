"""Reproduce the frozen HUGSIM static seed selection in both map and source world."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
HOST = Path("/root/autodl-tmp")
JOBS = HOST / "_wsjob"
HUGSIM = JOBS / "hugsim_alignment_20261206"
MV = JOBS / "s1_multiview_a9_20261204"
S1 = JOBS / "S1_front3_10k_20261209"
WAYMO_SITE = HOST / "envs/dggt_data_cpu/lib/python3.10/site-packages"
MANIFEST_SHA256 = "62e490981018068b5164a8896479443d60562ea7ec070117d3dbe3d680376d81"
CONTEXT = "15021599536622641101_556_150_576_150"
FIRST_RETURN_SOURCE_SHA256 = "57b9064b75075bd854c9c7cf420256ab9e4dbffacaf9bb6fdb527a12f8faeffb"
RGB_SOURCE_SHA256 = "8e970a62c0456037efaf1620c1c515c068a283c9c7fdef14e0e5fd06b0e3a48d"
GROUND_SOURCE_SHA256 = "087ccdcc6478240d39bc3f741e98b4d91b84603d2e82d69f2e411711c7a524fa"
LEGACY_MEASURED_SHA256 = "726dfc94f307ff8c7014f012513ddea44ee5897676452b555f43377d5146f1bb"
LEGACY_FIXED_PADDING_SOURCE_SHA256 = "9dab8e00c9169fb1e130dda539dfaafe715e874b1d4e22389a254f51091eac66"
FIT = {r for r in range(199) if r % 5 != 4}
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
CONTROLS = {
    110: (47292, 74184, "09WpZ3p-KpMBXDnhMFEY4w"),
    115: (69894, 98022, "09WpZ3p-KpMBXDnhMFEY4w"),
    168: (45846, 71529, "I0B3UVs_AgF3Zr7ZnEdf-A"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fixed_inputs():
    manifest = HUGSIM / "data/frozen_inputs.json"
    require(sha(manifest) == MANIFEST_SHA256, "Unexpected HUGSIM initial-input manifest")
    records = read(manifest)
    bound = {}
    for folder, files in {
        "physics": ("measured_world.npz", "map_tracks.json.gz", "receipt.json"),
        "hugsim": ("initial_points.npz", "initial_points_frozen.npz", "meta_data.json", "world_transform.json",
                   "points3d.ply", "ground_points3d.ply"),
    }.items():
        for name in files:
            path = HUGSIM / "data" / folder / name
            identity = records[folder][name]
            require(path.stat().st_size == identity["bytes"] and sha(path) == identity["sha256"],
                    f"Frozen native input changed: {path}")
            bound[f"{folder}/{name}"] = identity["sha256"]
    for name, expected in {
        "prepare_physics.py": FIRST_RETURN_SOURCE_SHA256,
        "prepare_hugsim.py": RGB_SOURCE_SHA256,
        "finalize_hugsim_input.py": GROUND_SOURCE_SHA256,
    }.items():
        require(sha(HUGSIM / "code" / name) == expected, f"Frozen HUGSIM source changed: {name}")
        bound[f"code/{name}"] = expected
    return bound, records["hugsim"]


def archived_decoder():
    import google

    require("google.protobuf" not in sys.modules, "Bring up pinned Waymo protobuf before other versions")
    google.__path__ = [str(WAYMO_SITE / "google"), *google.__path__]
    sys.path.append(str(WAYMO_SITE))
    from waymo_open_dataset import dataset_pb2

    require(Path(dataset_pb2.__file__).resolve().is_relative_to(WAYMO_SITE), "Unexpected Waymo decoder")
    sys.path.insert(0, str(HUGSIM / "code"))
    import prepare_physics

    return prepare_physics, dataset_pb2


def capture_mask(frame, points):
    """Match prepare_physics.py's own-return and capture-frame boxes exactly."""
    ego = np.asarray(frame.pose.transform).reshape(4, 4)
    local = (points - ego[:3, 3]) @ ego[:3, :3]
    sensor = np.array([np.asarray(c.extrinsic.transform).reshape(4, 4)[:3, 3]
                       for c in frame.context.laser_calibrations])
    lo = sensor.min(0) - [.2, .2, .2]
    hi = sensor.max(0) + [.2, .2, .2]
    own = ((local[:, 0] > lo[0]) & (local[:, 0] < hi[0]) & (local[:, 1] > lo[1]) & (local[:, 1] < hi[1])
           & (local[:, 2] > .08) & (local[:, 2] < hi[2]))
    keep = ~own
    boxes = {}
    for label in frame.laser_labels:
        b = label.box
        position = ego[:3, :3] @ np.array([b.center_x, b.center_y, b.center_z]) + ego[:3, 3]
        heading = ego[:3, :3] @ np.array([np.cos(b.heading), np.sin(b.heading), 0])
        yaw = float(np.arctan2(heading[1], heading[0]))
        c, s = np.cos(yaw), np.sin(yaw)
        velocity = ego[:3, :3] @ np.array([label.metadata.speed_x, label.metadata.speed_y, 0.])
        padding = np.array([.2 + .1 * abs(velocity[0] * c + velocity[1] * s),
                            .2 + .1 * abs(-velocity[0] * s + velocity[1] * c), .2])
        delta = points - position
        inside = ((abs(delta[:, 0] * c + delta[:, 1] * s) < b.length / 2 + padding[0])
                  & (abs(-delta[:, 0] * s + delta[:, 1] * c) < b.width / 2 + padding[1])
                  & (abs(delta[:, 2]) < b.height / 2 + padding[2]))
        keep &= ~inside
        boxes[label.id] = (position, c, s, padding, b)
    return ego, keep, own, boxes


def control(raw, frame, pb, native, points, keep, own, boxes, ego, offset, origin):
    row, tag, token = CONTROLS[raw]
    top = next(laser for laser in frame.lasers if laser.name == 1)
    matrix = native.matrix(top.ri_return1.range_image_compressed, pb)
    valid = np.flatnonzero((matrix[..., 0] > 0) & (matrix[..., 3] != 1))
    first = int(np.searchsorted(valid, tag))
    require(valid[first] == tag, f"Known raw{raw:03d} return is missing from TOP first-return scan")
    name = f"0065{raw:03d}.bin"
    returns = np.fromfile(S1 / "inputs/velodyne" / name, dtype=np.float32).reshape(-1, 6)
    item = returns[row]
    native_world = (ego @ np.r_[item[:3], 1])[:3]
    err = float(np.linalg.norm(native_world - points[first]))
    require(int(item[5]) == tag and err < .001 and not keep[first] and not own[first],
            f"Raw{raw:03d} control did not reproduce the known excluded capture return")
    position, c, s, padding, b = boxes[token]
    dx, dy, dz = points[first] - position
    delta = np.abs([dx * c + dy * s, -dx * s + dy * c, dz]) - .5 * np.array([b.length, b.width, b.height])
    require((delta < padding).all(), "Expected capture vehicle does not enclose matched control after padding")
    return dict(raw=raw, original_velodyne_row=row, range_image_index=tag, first_return_index=first,
                point_equivalence_m=err, actor_track=token, strict_vehicle_axis_margin_m=float(delta.max()),
                padded_vehicle_axis_margin_m=float((delta - padding).max()), padding_m=padding.tolist(),
                voxel=np.floor((points[first] + offset - origin) / .1).astype(np.int32).tolist())


def measured_replay(prep, pb, frozen, frames):
    origin = frozen["origin_world"]
    map_parts, world_parts, captures, returns = [], [], [], []
    controls = {}
    for raw, payload, _ in prep.native.records(prep.RECORD, 198):
        if raw not in FIT:
            continue
        frame = pb.Frame.FromString(payload)
        frozen_frame = frames[raw]
        require(frame.context.name == CONTEXT and frame.timestamp_micros == frozen_frame["timestamp_us"],
                f"Frozen capture metadata changed at raw{raw:03d}")
        points, _ = prep.first_rays(frame, pb)
        ego, keep, own, boxes = capture_mask(frame, points)
        offset = np.array([frame.map_pose_offset.x, frame.map_pose_offset.y, frame.map_pose_offset.z])
        require(np.array_equal(offset, frozen_frame["map_offset"]) and np.array_equal(ego, frozen_frame["ego"]),
                f"Frozen source-to-map transform changed at raw{raw:03d}")
        if raw in CONTROLS:
            controls[str(raw)] = control(raw, frame, pb, prep.native, points, keep, own, boxes, ego, offset, origin)
        selected = np.flatnonzero(keep)
        local = points[selected] + offset - origin
        voxel = np.floor(local / .1).astype(np.int32)
        _, index = np.unique(voxel, axis=0, return_index=True)
        map_parts.append(local[index].astype(np.float32))
        world_parts.append(points[selected[index]] - origin)
        captures.append(np.full(len(index), raw, dtype=np.int16))
        returns.append(selected[index].astype(np.int32))
        if raw % 20 == 0:
            print(json.dumps(dict(stage="first_returns", raw=raw, same_frame_voxels=len(index))), flush=True)
    require(len(map_parts) == len(FIT) and set(map(int, controls)) == set(CONTROLS), "Incomplete fitted capture replay")
    merged = np.concatenate(map_parts)
    key = np.floor(merged / .1).astype(np.int32)
    _, group, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    keep = counts >= 2
    local_map = np.column_stack([np.bincount(group, weights=merged[:, k], minlength=len(counts))
                                 for k in range(3)]) / counts[:, None]
    accepted_map = local_map[keep].astype(np.float32)
    accepted_count = counts[keep]
    require(np.array_equal(accepted_map, frozen["static_local"]),
            "Replayed map-space voxel centroids differ from the frozen HUGSIM cloud")
    require(np.array_equal(accepted_count, frozen["static_observations"]), "HUGSIM voxel support differs")
    source_local = np.concatenate(world_parts)
    source = np.column_stack([np.bincount(group, weights=source_local[:, k], minlength=len(counts))
                              for k in range(3)]) / counts[:, None]
    print(json.dumps(dict(stage="measured_cloud_exact", seeds=len(accepted_count), source_returns=len(merged))), flush=True)
    return dict(map=accepted_map, world=source[keep] + origin, origin=origin, accepted_groups=np.flatnonzero(keep),
                groups=group, group_count=len(counts), accepted_count=accepted_count,
                raw=np.concatenate(captures), index=np.concatenate(returns), controls=controls)


def fit_colour(measured, archive, frozen_views, views, transform, frames):
    lookup = {(row["raw"], row["camera"]): row for row in frozen_views}
    require(len(lookup) == 597 and len(views) == 597, "Unexpected three-camera coverage")
    times = (np.array([f["timestamp_us"] for f in frames]) - frames[0]["timestamp_us"]) * 1e-6
    offsets = np.array([f["map_offset"] for f in frames])
    E = np.asarray(frames[0]["ego"])
    E[:3, :3] = Rotation.from_matrix(E[:3, :3]).as_matrix()
    E[:3, 3] += offsets[0]
    cv = np.eye(4)
    cv[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    require(np.max(np.abs(cv @ np.linalg.inv(E) - transform)) < 1e-8, "Frozen HUGSIM map transform changed")
    points_map = measured["map"] + measured["origin"]
    eligible = np.flatnonzero(np.linalg.norm((points_map - E[:3, 3])[:, :2], axis=1) < 100)
    indices = eligible[np.linspace(0, len(eligible) - 1, min(200000, len(eligible))).astype(int)]
    points = points_map[indices]
    rgb_sum, weight = np.zeros((len(points), 3)), np.zeros(len(points), dtype=np.int16)
    truth_hash = {}
    seen = set()
    for v in views:
        raw, camera = v["raw"], v["camera"]
        locked = lookup[raw, camera]
        require(v["train"] == locked["train"] == (raw in FIT) and camera in CAMERAS, "Invalid fit/holdout membership")
        if not v["train"]:
            continue
        seen.add((raw, camera))
        T, K = np.array(v["T_world_from_camera"]), np.array(v["K"])
        time = float((v["model_timestamp"] + 1.98) / .2)
        T[:3, 3] += np.array([np.interp(time, times, offsets[:, k]) for k in range(3)])
        require(np.array_equal(transform @ T, locked["camtoworld"]) and np.array_equal(K, locked["intrinsics"])
                and time == locked["timestamp"] and (v["W"], v["H"]) == (locked["width"], locked["height"]),
                f"Frozen HUGSIM physical-camera query changed: {raw}/{camera}")
        P = np.linalg.inv(T)
        p = points @ P[:3, :3].T + P[:3, 3]
        q = p @ K.T
        uv = q[:, :2] / q[:, 2:].clip(.01)
        valid = ((p[:, 2] > .2) & (uv[:, 0] >= 1) & (uv[:, 0] < v["W"] - 1)
                 & (uv[:, 1] >= 1) & (uv[:, 1] < v["H"] - 1))
        i = np.flatnonzero(valid)
        xy = uv[i].astype(int)
        depth_path = MV / "data/lidar_fast" / f"{raw:03d}_{camera}.npz"
        with np.load(depth_path) as depth_data:
            depth = depth_data["depth"]
        depth_sample = depth[xy[:, 1], xy[:, 0]]
        known = (depth_sample > .2) & (abs(depth_sample - p[i, 2]) < .3)
        i, xy = i[known], xy[known]
        image_path = HUGSIM / "data/hugsim" / locked["rgb_path"]
        image_sha = sha(image_path)
        require(image_sha == archive[locked["rgb_path"]]["sha256"], f"Frozen fitted RGB changed: {raw}/{camera}")
        with Image.open(image_path) as im:
            image = np.asarray(im.convert("RGB"))
        rgb_sum[i] += image[xy[:, 1], xy[:, 0]] / 255.
        weight[i] += 1
        truth_hash[f"{raw:03d}/{camera}"] = dict(rgb_sha256=image_sha, depth_sha256=sha(depth_path), projected_votes=len(i))
    require(seen == {(raw, camera) for raw in FIT for camera in CAMERAS}, "Incomplete fit camera replay")
    kept = weight > 0
    rgb = (rgb_sum[kept] / weight[kept, None]).astype(np.float32)
    hx = (points[kept] @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    print(json.dumps(dict(stage="colour_projection", fit_views=len(seen), selected=len(hx))), flush=True)
    return indices[kept], hx, rgb, weight[kept], truth_hash, len(eligible), len(indices)


def final_selection(map_tracks, measured, transform, hx):
    x = (hx - transform[:3, 3]) @ transform[:3, :3]
    lanes = np.concatenate([np.array([[p.get("x", 0), p.get("y", 0), p.get("z", 0)]
                                          for p in f["lane"]["polyline"]])
                            for f in map_tracks["features"] if "lane" in f])
    d, ids = cKDTree(lanes[:, :2]).query(x[:, :2])
    dist, _ = cKDTree(measured["map"]).query(x - measured["origin"])
    keep = dist < .15
    ground = (abs(x[:, 2] - lanes[ids, 2]) < .35) & (d < 12) & keep
    return dict(ground=ground, background=keep & ~ground, total=int(keep.sum()))


def audit_archived_reference(hx, rgb, masks, transform):
    """Verify which measured bundle actually backed the archived colored inputs."""
    dest = HUGSIM / "data/hugsim"
    legacy = HUGSIM / "data/physics_mapped_r3_old/measured_world.npz"
    legacy_code = HUGSIM / "executed/adapter_physical_r2/code/prepare_physics.py"
    require(sha(legacy) == LEGACY_MEASURED_SHA256 and sha(legacy_code) == LEGACY_FIXED_PADDING_SOURCE_SHA256,
            "Archived fixed-padding comparison inputs changed")
    with np.load(legacy) as file:
        points = file["static_local"] + file["origin_world"]
    candidate = (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    ref_tree = cKDTree(candidate)
    with np.load(dest / "initial_points.npz") as initial:
        legacy_before = initial["xyz_hugsim"]
    distance, indices = ref_tree.query(legacy_before)
    require((distance == 0).all() and len(np.unique(indices)) == len(indices),
            "Archived pre-final colored coordinates do not bind uniquely to old fixed-padding cloud")
    with np.load(dest / "initial_points_frozen.npz") as frozen:
        legacy_hx, legacy_rgb, legacy_ground = frozen["xyz_hugsim"], frozen["rgb"], frozen["ground"]
    distance, indices = ref_tree.query(legacy_hx)
    require((distance == 0).all() and len(np.unique(indices)) == len(indices),
            "Archived final colored coordinates do not bind uniquely to old fixed-padding cloud")
    for name, mask in [("ground_points3d.ply", legacy_ground), ("points3d.ply", ~legacy_ground)]:
        v = PlyData.read(str(dest / name))["vertex"].data
        coord = np.column_stack([v[k] for k in "xyz"])
        color = np.column_stack([v[k] for k in ("red", "green", "blue")])
        expected = np.rint(np.clip(legacy_rgb[mask], 0, 1) * 255)
        require(np.array_equal(coord, legacy_hx[mask]) and np.array_equal(color, expected),
                f"Archived HUGSIM color or split differs from {name}")
    match = cKDTree(legacy_hx).query(hx[masks["ground"] | masks["background"]])[0]
    return dict(pre_final_colored_rows=len(legacy_before), final_rows=len(legacy_hx),
                ground=int(legacy_ground.sum()), background=int((~legacy_ground).sum()),
                fixed_padding_measured_cloud_rows=len(points), fixed_padding_measured_cloud_sha256=LEGACY_MEASURED_SHA256,
                fixed_padding_source_sha256=LEGACY_FIXED_PADDING_SOURCE_SHA256,
                exact_archived_coordinate_links=len(legacy_hx),
                exact_current_to_archived_coordinate_matches=int((match == 0).sum()),
                original_frozen_cloud_matches_final_ply=True,
                scope="The original colored HUGSIM assets link to earlier fixed-padding measurements. The new seed pool reruns all gates on the later verified velocity-padded cloud.")


def pool_arrays(measured, mask, colored, weights):
    color_rows = np.flatnonzero(mask)
    groups = measured["accepted_groups"][colored[color_rows]]
    assignment = np.full(measured["group_count"], -1, dtype=np.int32)
    assignment[groups] = np.arange(len(groups), dtype=np.int32)
    parent = assignment[measured["groups"]]
    selected = np.flatnonzero(parent >= 0)
    position = parent[selected]
    order = selected[np.argsort(position, kind="stable")]
    lengths = np.bincount(position, minlength=len(groups))
    offsets = np.r_[0, np.cumsum(lengths)]
    member_capture = measured["raw"][order]
    require(np.all(lengths >= 2) and np.isin(member_capture, sorted(FIT)).all(), "Invalid fitted source member")
    new_capture = np.r_[True, np.diff(member_capture) > 0]
    new_capture[offsets[:-1]] = True
    distinct = np.bincount(parent[order[new_capture]], minlength=len(groups))
    eligible = distinct >= 2
    # Per-frame deduplication occurs before the archived float32 voxel re-key.
    # Preserve all original centroid members and expose a separate unique-capture view.
    final_member = order[eligible[parent[order]]]
    final_capture = order[new_capture & eligible[parent[order]]]
    final_color_rows = color_rows[eligible]
    counts = dict(fewer_than_two_distinct_capture_rows=int((~eligible).sum()),
                  float32_rekey_collisions=int((lengths - distinct).sum()),
                  rows_with_float32_rekey_collision=int((lengths != distinct).sum()))
    return dict(xyz_world=measured["world"][colored[final_color_rows]], fit_rgb_views=weights[final_color_rows],
                capture_offsets=np.r_[0, np.cumsum(distinct[eligible])], capture_raw=measured["raw"][final_capture],
                capture_first_return_index=measured["index"][final_capture],
                member_offsets=np.r_[0, np.cumsum(lengths[eligible])], member_raw=measured["raw"][final_member],
                member_first_return_index=measured["index"][final_member],
                source_voxel_centroid_index=colored[final_color_rows]), final_color_rows, counts


def run(args):
    started = monotonic()
    require(args.mapping.resolve().is_relative_to(ROOT) and args.receipt.resolve().is_relative_to(ROOT),
            "Outputs must stay within the isolated HUGSIM initialization job")
    require(not args.mapping.exists() and not args.receipt.exists(), "Use new replay output paths")
    bindings, archive = fixed_inputs()
    prep, pb = archived_decoder()
    data = HUGSIM / "data"
    with gzip.open(data / "physics/map_tracks.json.gz", "rt") as stream:
        map_tracks = json.load(stream)
    with np.load(data / "physics/measured_world.npz") as frozen:
        measured = measured_replay(prep, pb, frozen, map_tracks["frames"])
    transform = np.array(read(data / "hugsim/world_transform.json")["T_hugsim_from_world"])
    views = MV / "data/views.json"
    frozen_views = read(data / "hugsim/meta_data.json")["frames"]
    colored, hx, rgb, weights, projections, eligible, sampled = fit_colour(
        measured, archive, frozen_views, read(views), transform, map_tracks["frames"])
    masks = final_selection(map_tracks, measured, transform, hx)
    output, counts = {}, {}
    for name in ("ground", "background"):
        mask = masks[name]
        arrays, selected, distinct_counts = pool_arrays(measured, mask, colored, weights)
        arrays["rgb"] = rgb[selected]
        arrays["xyz_hugsim"] = hx[selected]
        require(np.isfinite(arrays["xyz_world"]).all(), f"Nonfinite {name} source world centers")
        counts[name] = dict(rows=len(selected), min_rgb_view_count=int(weights[selected].min()),
                            distinct_capture_frames=int(len(np.unique(arrays["capture_raw"]))),
                            first_return_members=len(arrays["member_raw"]), **distinct_counts)
        masks[name] = np.zeros_like(mask)
        masks[name][selected] = True
        output.update({f"{name}_{key}": val for key, val in arrays.items()})
    archived = audit_archived_reference(hx, rgb, masks, transform)
    with args.mapping.open("xb") as stream:
        np.savez_compressed(stream, **output)
    receipt = dict(status="HUGSIM_STATIC_SELECTION_REPLAY_VERIFIED", mapping_sha256=sha(args.mapping),
                   decoder_source_sha256=sha(Path(__file__)), waymo_context=CONTEXT,
                   source_record=str(prep.RECORD), source_record_sha256=read(data / "physics/receipt.json")["record_sha256"],
                   frozen_manifest_sha256=MANIFEST_SHA256, frozen_sources=bindings, fit_views_source_sha256=sha(views),
                   fit_raws=sorted(FIT), heldout_raws_used=0, fitted_rgb_views=len(projections),
                   measured_centroids=len(measured["map"]), measured_near_origin=eligible,
                   sampled_before_color=sampled, colored_before_final_selection=len(colored),
                   final_rows_before_distinct_capture_audit=masks["total"],
                   final_static_rows=sum(value["rows"] for value in counts.values()),
                   counts=counts, original_world_origin_m=measured["origin"].tolist(),
                   source_center_definition="Mean original uncompensated Waymo scene-world XYZ of the exact same motion-compensated per-frame first-return endpoints used to compute each selected HUGSIM map-aligned centroid, with no per-frame map offset applied to the S1 copy.",
                   capture_index_definition="Index in the exact HUGSIM five-lidar first-return array within a fitted raw frame. Capture CSR has one row per distinct raw, ordered ascending. Member CSR retains the exact endpoints that formed the centroid, including any collisions from the archived float32 re-key.",
                   exact_frozen_match={"measured_centroids": True, "distinct_frame_support": True,
                                       "fitted_physical_camera_queries": True},
                   archived_reference=archived,
                   known_source_returns=measured["controls"], per_fit_view=projections,
                   gpu_operations=0, optimizer_updates=0, wall_seconds=monotonic() - started)
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: receipt[key] for key in ("status", "mapping_sha256", "counts", "measured_centroids",
                                                      "fitted_rgb_views", "wall_seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=ROOT / "checks/hugsim_static_world.npz")
    parser.add_argument("--receipt", type=Path, default=ROOT / "checks/hugsim_static_selection.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
