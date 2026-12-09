"""Bind the two supplemental frontal views to recorded exposure and published masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[4]
PRIOR = WORKSPACE / "_remote"
VIEWS = PRIOR / "S1_full_scene_retrain_20261206/raw/prepared/views.json"
REGIONS = PRIOR / "S1_free_space_20261209/ops/evaluation_spec.json"
MAIN = PRIOR / "S1_front3_10k_20261209/stage/review/original_camera_queries.json"
TARGET = Path(__file__).with_name("capture_focus_queries.json")
OBSERVED = WORKSPACE / "deliverables/research/S1_full_scene_retrain_20261206/reference"
CASES = {"vehicle_haze_044", "purple_cloud_049"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=VIEWS)
    parser.add_argument("--regions", type=Path, default=REGIONS)
    parser.add_argument("--main-queries", type=Path, default=MAIN)
    parser.add_argument("--reference-dir", type=Path, default=OBSERVED)
    parser.add_argument("--output", type=Path, default=TARGET)
    args = parser.parse_args()
    cameras = {(row["raw"], row["camera"]): row for row in read(args.views)}
    pose_deltas = []
    for old in read(args.main_queries):
        native = cameras[(old["raw"], old["camera"])]
        for key in ("K", "model_timestamp"):
            if old[key] != native[key]:
                raise ValueError(f"Prepared camera metadata differs from the original query for {old['raw']}")
        key = "T_source_world_from_camera"
        pose_deltas.append(float(np.abs(np.asarray(old[key]) - native[key]).max()))
    if max(pose_deltas) > 1e-12:
        raise ValueError("Prepared physical camera poses do not agree with the original-camera queries")
    selected = []
    for region in read(args.regions)["cases"]:
        if region["id"] not in CASES:
            continue
        raw = region["raw"]
        camera = cameras[(raw, "CAM_FRONT")]
        filename = f"{raw:03d}_CAM_FRONT.png"
        observed = args.reference_dir / filename
        if not observed.is_file():
            observed = Path(camera["image"])
        if sha(observed) != camera["input_sha256"]["image"] or (camera["W"], camera["H"]) != (480, 320):
            raise ValueError("Local Waymo archive is not byte-identical to the prepared rectified image")
        region_key = "ellipse_cxcy_rxry" if region["mask"] == "ellipse" else "box_xyxy"
        selected.append(dict(
            id=region["id"], raw=raw, camera="CAM_FRONT",
            width=camera["W"], height=camera["H"], K=camera["K"], model_timestamp=camera["model_timestamp"],
            T_source_world_from_camera=camera["T_source_world_from_camera"],
            observed_png_sha256=sha(observed),
            region={"mask": region["mask"], region_key: region[region_key], "pixels": region["pixels"]},
        ))
    if len(selected) != len(CASES):
        raise ValueError("Both published artifact regions are required")
    data = dict(main_queries_sha256=sha(args.main_queries), physical_views_sha256=sha(args.views),
                main_query_pose_abs_diff_max=max(pose_deltas),
                region_spec_sha256=sha(args.regions), strong_magenta_threshold_gray=15, queries=selected)
    args.output.write_bytes((json.dumps(data, indent=2).replace("\n", "\r\n") + "\r\n").encode("utf-8"))
    print(sha(args.output))


if __name__ == "__main__":
    main()
