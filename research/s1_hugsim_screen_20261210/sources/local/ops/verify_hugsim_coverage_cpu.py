"""Compare archived formal HUGSIM cameras to the frozen native S1 train/eval catalogue."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[4]
RESEARCH = WORKSPACE / "deliverables/research"
REMOTE = WORKSPACE / "_remote"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
CASES = (
    (4, "CAM_FRONT", "opening_dash_004"),
    (9, "CAM_FRONT", "opening_dash_009"),
    (39, "CAM_FRONT_LEFT", "raw039_left_occlusion"),
    (44, "CAM_FRONT", "vehicle_haze_044"),
    (49, "CAM_FRONT", "purple_cloud_049"),
)


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def table(rows):
    result = {(view["raw"], view["camera"]): view for view in rows}
    assert len(rows) == len(result) == 597
    assert result.keys() == {(raw, key) for raw in range(199) for key in CAMERAS}
    return result


def compare(args):
    inputs = dict(hugsim=args.hugsim, multiview=args.multiview, s1=args.s1, map_tracks=args.map_tracks)
    hugsim = table(load(args.hugsim)["frames"])
    original = table(load(args.multiview))
    s1 = table(load(args.s1))
    frames = load(args.map_tracks)["frames"]
    assert len(frames) == 199
    time_us = np.asarray([frame["timestamp_us"] for frame in frames])
    clock = (time_us - time_us[0]) * 1e-6
    offsets = np.asarray([frame["map_offset"] for frame in frames])
    ego0 = np.asarray(frames[0]["ego"], dtype=np.float64)
    ego0[:3, 3] += offsets[0]
    cv = np.eye(4)
    cv[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    map_to_hugsim = cv @ np.linalg.inv(ego0)
    matrix_error, position_error, incorrect_key_error = [], [], []
    counts = Counter()
    for key, meta in hugsim.items():
        raw, camera = key
        line, actual = original[key], s1[key]
        fitted = raw % 5 != 4
        assert meta["train"] == line["train"] == fitted
        assert (meta["width"], meta["height"]) == (line["W"], line["H"]) == (actual["W"], actual["H"]) == (480, 320)
        assert meta["intrinsics"] == line["K"] == actual["K"]
        t = (actual["model_timestamp"] + 1.98) / .2
        assert meta["timestamp"] == t and line["model_timestamp"] == actual["model_timestamp"]
        assert line["T_world_from_camera"] == actual["T_source_world_from_camera"]
        offset = np.asarray([np.interp(t, clock, offsets[:, j]) for j in range(3)])
        expected = np.asarray(actual["T_source_world_from_camera"], dtype=np.float64)
        expected[:3, 3] += offset
        error = np.asarray(meta["camtoworld"]) - map_to_hugsim @ expected
        matrix_error.append(float(abs(error).max()))
        position_error.append(float(np.linalg.norm(error[:3, 3])))
        alternate = np.asarray(actual["T_world_from_camera"], dtype=np.float64)
        alternate[:3, 3] += offset
        incorrect_key_error.append(float(np.linalg.norm((np.asarray(meta["camtoworld"]) - map_to_hugsim @ alternate)[:3, 3])))
        counts[camera, "fit" if fitted else "heldout"] += 1
    assert max(matrix_error) < 1e-9 and max(position_error) < 1e-9
    assert all(counts[cam, "fit"] == 160 and counts[cam, "heldout"] == 39 for cam in CAMERAS)
    case_views = [dict(raw=raw, camera=camera, case=label, fitted=hugsim[raw, camera]["train"],
                       exposure_seconds=hugsim[raw, camera]["timestamp"])
                  for raw, camera, label in CASES]
    assert all(not case["fitted"] for case in case_views)
    count_s1_previous = sum(bool(s1[k]["train"]) != bool(hugsim[k]["train"]) for k in hugsim)
    return dict(
        status="HUGSIM_S1_PHYSICAL_VIEW_COVERAGE_VERIFIED", catalogue_views=597, fit_views=480, heldout_views=117,
        fit_raws=[raw for raw in range(199) if raw % 5 != 4], heldout_raws=[raw for raw in range(199) if raw % 5 == 4],
        per_camera={cam: {scope: counts[cam, scope] for scope in ("fit", "heldout")} for cam in CAMERAS},
        source_files={name: dict(sha256=digest(path), file=path.name) for name, path in inputs.items()},
        pose_formula="HUGSIM c2w = CV @ inv(Ego(0)_map) @ (T_source_world_from_camera with interpolated map offset)",
        physical_intrinsics_max_diff_px=0, model_exposure_time_max_diff_s=0, extrinsic_max_abs_error=max(matrix_error),
        camera_centre_max_error_m=max(position_error), alternate_t_world_camera_max_error_m=max(incorrect_key_error),
        prepared_legacy_train_flag_differences=count_s1_previous, named_holdout_views=case_views,
        scope="Camera identity and split verification. Gate survival and selected point coverage are recorded separately.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hugsim", type=Path, default=RESEARCH / "hugsim_alignment_20261206/hugsim/formal_scene/meta_data.json")
    parser.add_argument("--multiview", type=Path, default=RESEARCH / "S1_multiview_A9_20261204/evidence/data/views.json")
    parser.add_argument("--s1", type=Path, default=REMOTE / "S1_full_scene_retrain_20261206/raw/prepared/views.json")
    parser.add_argument("--map-tracks", type=Path, default=REMOTE / "hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = compare(args)
    args.output.write_bytes((json.dumps(evidence, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({key: evidence[key] for key in ("status", "fit_views", "heldout_views", "camera_centre_max_error_m")}))


if __name__ == "__main__":
    main()
