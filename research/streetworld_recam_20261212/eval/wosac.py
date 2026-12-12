"""Run Waymo SDK feature functions on local trajectories without fabricating a WOMD Scenario."""
from __future__ import annotations

import argparse
import gzip
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1")
import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import map_pb2, scenario_pb2, sim_agents_submission_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs as specs
from waymo_open_dataset.wdl_limited.sim_agents_metrics import (
    trajectory_features as kin, interaction_features as inter, map_metric_features as mp)

from case_io import FIELDS, cases, require, sha, write

MAP = Path("/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/data/physics/map_tracks.json.gz")


def official_count_test():
    """Negative unit test of the actual SDK validator. Never used as a scenario."""
    sample = sim_agents_submission_pb2.ScenarioRollouts(scenario_id="unit-test-count-only")
    sample.joint_scenes.add()
    try:
        specs.validate_scenario_rollouts(sample, scenario_pb2.Scenario())
    except ValueError as e:
        require("parallel simulations" in str(e), str(e))
        return str(e)
    raise AssertionError("SDK accepted one rollout")


def edges_of(data, shift):
    edges = []
    for item in data["features"]:
        if "road_edge" not in item:
            continue
        edge = [map_pb2.MapPoint(x=p.get("x", 0) - shift[0],
                                 y=p.get("y", 0) - shift[1],
                                 z=p.get("z", 0) - shift[2])
                for p in item["road_edge"]["polyline"]]
        require(len(edge) > 1, "degenerate road edge")
        edges.append(edge)
    require(edges, "no road edges")
    return edges


def tensor_inputs(states):
    keys = ["ego"] + sorted({str(a["id"]) for s in states for a in s["agents"]})
    indices = {k: j for j, k in enumerate(keys)}
    n, t = len(keys), len(states)
    a = np.zeros((n, t, 7), dtype=np.float64)
    a[:, :, 3:6] = 1  # Nondegenerate placeholders on invalid rows, excluded by the validity mask.
    valid = np.zeros((n, t), bool)
    shift = np.array([states[0]["ego"][k] for k in FIELDS[:3]], float)
    for i, s in enumerate(states):
        for obj in [s["ego"], *s["agents"]]:
            j = indices[str(obj["id"])]
            a[j, i] = [obj[k] for k in FIELDS]
            a[j, i, :3] -= shift
            valid[j, i] = True
    tensors = [tf.constant(x, tf.float32) for x in np.moveaxis(a, 2, 0)]
    return keys, valid, shift, tensors


def stats(x):
    require(len(x) and np.isfinite(x).all(), "invalid feature")
    return dict(n=int(len(x)), mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)),
                p95_abs=float(np.quantile(abs(x), .95)))


def score(data, c):
    states = c["states"]
    n_steps = len(states) - 1
    keys, valid, shift, tensors = tensor_inputs(states)
    x, y, z, length, width, height, heading = tensors
    step = c["dt_s"]
    require(abs(step - specs.STEP_DURATION_SECONDS) < 1e-8, "clock")
    speed, acc, omega, alpha = [a.numpy() for a in kin.compute_kinematic_features(x, y, z, heading, step)]
    vel_valid = valid.copy()
    vel_valid[:, 0] = False
    vel_valid[:, 1:] &= valid[:, :-1]
    acc_valid = vel_valid.copy()
    acc_valid[:, 1:] &= vel_valid[:, :-1]
    features = {}
    for name, values, mask in (("speed_mps", speed, vel_valid), ("accel_mps2", acc, acc_valid),
                               ("yaw_rate_radps", omega, vel_valid), ("yaw_accel_radps2", alpha, acc_valid)):
        features[name] = {"ego": stats(values[0][mask[0]]),
                          "other_boxes": stats(values[1:][mask[1:]]) if mask[1:].any() else None}
    # Every visible actor can affect ego interactions. This is not a WOMD target-agent roster.
    actors = dict(center_x=x, center_y=y, center_z=z, length=length, width=width, height=height,
                  heading=heading, valid=tf.constant(valid), evaluated_object_mask=tf.constant(np.arange(len(keys)) == 0))
    dist = inter.compute_distance_to_nearest_object(**actors).numpy()[0, 1:]
    ttc_args = {k: actors[k] for k in ("center_x", "center_y", "length", "width", "heading",
                                       "evaluated_object_mask")}
    # A newly appearing vehicle has no previous valid position and thus no finite-difference speed.
    ttc = inter.compute_time_to_collision_with_object_in_front(
        **ttc_args, valid=tf.constant(vel_valid), seconds_per_step=step).numpy()[0, 1:]
    # Only the ego is evaluated against map features and needs a map query.
    edges = edges_of(data, shift)
    edge = mp.compute_distance_to_road_edge(**{k: v[:1] for k, v in actors.items()},
                                            road_edge_polylines=edges).numpy()[0, 1:]
    require(np.isfinite(np.stack([dist, ttc, edge])).all(), "non-finite distance or TTC")
    real_dist = dist < inter.EXTREMELY_LARGE_DISTANCE * .5
    overlap = dist < inter.COLLISION_DISTANCE_THRESHOLD
    offroad = edge > mp.OFFROAD_DISTANCE_THRESHOLD
    ids = [str(x["id"]) for x in states[0]["agents"]]
    complete = valid[valid[:, 0]].all(axis=1)
    out = dict(states=len(states), future_steps=n_steps, horizon_match=n_steps == specs.N_SIMULATION_STEPS,
               actors_including_ego=len(keys), other_actors_at_start=len(ids),
               initial_actors_missing_future_steps=int((~complete).sum()),
               newly_observed_actors=int((~valid[:, 0]).sum()),
               kinematics=features, ego_interaction=dict(
                   min_signed_distance_m=float(dist[real_dist].min()) if real_dist.any() else None,
                   closest_step=int(dist.argmin() + 1) if real_dist.any() else None,
                   collision_steps=(np.flatnonzero(overlap) + 1).tolist(),
                   min_following_ttc_s=float(ttc.min()),
                   min_ttc_step=int(ttc.argmin() + 1) if float(ttc.min()) < inter.MAXIMUM_TIME_TO_COLLISION else None,
                   ttc_below_cap_steps=int((ttc < inter.MAXIMUM_TIME_TO_COLLISION).sum())),
               ego_road=dict(road_edges=len(edges), max_signed_distance_m=float(edge.max()),
                             closest_or_furthest_out_step=int(edge.argmax() + 1),
                             offroad_steps=(np.flatnonzero(offroad) + 1).tolist()))
    if all("z" in s["ref_ego"] for s in states):
        ref = np.array([[s["ref_ego"][k] for k in FIELDS[:3]] for s in states], float) - shift
        de = kin.compute_displacement_error(x[0], y[0], z[0], *[tf.constant(f, tf.float32) for f in ref.T])
        out["ego_ref_3d_error_m"] = stats(de.numpy()[1:])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--map", type=Path, default=MAP)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    start = time.monotonic()
    require(not tf.config.list_physical_devices("GPU"), "CPU-only run")
    with gzip.open(a.map, "rt") as f:
        data = json.load(f)
    result = dict(sdk=metadata.version("waymo-open-dataset-tf-2-11-0"), tensorflow=tf.__version__,
                  device="cpu", sdk_sha256={Path(m.__file__).name: sha(m.__file__) for m in (kin, inter, mp, specs)},
                  map_sha256=sha(a.map), runner_sha256=sha(__file__), adapter_sha256=sha(Path(__file__).with_name("case_io.py")),
                  rollouts_required=specs.N_ROLLOUTS, future_steps_required=specs.N_SIMULATION_STEPS,
                  seconds_per_step=specs.STEP_DURATION_SECONDS, current_time_index=specs.CURRENT_TIME_INDEX,
                  negative_test_one_rollout=official_count_test(), simulated_trajectories_per_case=1,
                  status="official feature functions only", realism_meta_metric=None, minADE=None,
                  missing=["Official WOMD Scenario and tracks_to_predict", "32 joint rollouts under one policy",
                           "WOMD history and aligned validity for all current actors"],
                  conventions=[
                      "Subtract initial ego xyz from objects and map before float32 conversion. Original edge directions.",
                      "Geometric box centers. Ego signed 2D box distances, positive means separated. All observed neighbors.",
                      "Positive signed road-edge distance means outside. Map orientation is assumed as delivered.",
                      "Only steps 1..T are scored. Speed needs two samples, acceleration three. No padding.",
                      "Ignore actors for following TTC until they have a previous valid position. "
                      "5 s is the SDK cap including no valid lead. A following TTC does not cover all conflicts."],
                  cases={})
    for path, c in cases(a.cases):
        s = score(data, c)
        result["cases"][c["case_id"]] = dict(case_sha256=sha(path), **s)
        print(c["case_id"], s["ego_interaction"], s["ego_road"], flush=True)
    result["wall_s"] = round(time.monotonic() - start, 3)
    write(a.out, result)
    print(a.out, sha(a.out))


if __name__ == "__main__":
    main()
