"""Version-pinned WOSAC 2025 feature probes on the ego and reactive traffic.

The 2025 implementation uses central differences, rounded corners and 3-D-aware
road-edge selection. Keep the previous SDK output as an independent diagnostic.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "waymo_167"), str(HERE / "tf213")]
import wosac as sdk
import numpy as np
from case_io import require, cases, sha, write


def evaluate(c, data, config):
    states = c["states"]
    keys, valid, shift, tensors = sdk.tensor_inputs(states)
    x, y, z, length, width, height, heading = tensors
    dt = c["dt_s"]
    require(abs(dt - config.step_duration_seconds) < 1e-8, "expected 10Hz")
    selected = set(["ego", *states[0].get("controlled", [])])
    require(all(selected == {"ego", *s.get("controlled", [])} for s in states), "changed controlled roster")
    require(selected.issubset(keys), "controlled actors missing")
    names = [name for name in keys if name in selected]
    mask = np.array([name in selected for name in keys])
    require(valid[mask].all(), "controlled trajectory truncated within case")
    tf = sdk.tf
    speed, accel, omega, alpha = sdk.kin.compute_kinematic_features(x, y, z, heading, dt)
    vv, av = [m.numpy() & valid for m in sdk.kin.compute_kinematic_validity(tf.constant(valid))]
    args = dict(center_x=x, center_y=y, center_z=z, length=length, width=width, height=height,
                heading=heading, valid=tf.constant(valid), evaluated_object_mask=tf.constant(mask))
    d = sdk.inter.compute_distance_to_nearest_object(**args).numpy()
    ttc_args = {name: args[name] for name in ("center_x", "center_y", "length", "width", "heading",
                                             "evaluated_object_mask")}
    ttc = sdk.inter.compute_time_to_collision_with_object_in_front(
        **ttc_args, valid=tf.constant(vv), seconds_per_step=dt).numpy()
    edges = sdk.edges_of(data, shift)
    # One actor at a time to avoid materialising the full actors x map tensor.
    result = {}
    for row, name in enumerate(names):
        pos = keys.index(name)
        select = {k: v[pos:pos+1] for k, v in args.items()}
        edge = sdk.mp.compute_distance_to_road_edge(**select, road_edge_polylines=edges).numpy()[0]
        require(np.isfinite(np.stack([d[row], ttc[row], edge])).all(), "non-finite measurement")
        kin = {}
        for key, field, m in [("speed_mps", speed, vv), ("accel_mps2", accel, av),
                              ("yaw_rate_radps", omega, vv), ("yaw_accel_radps2", alpha, av)]:
            samples = field.numpy()[pos][m[pos]]
            kin[key] = sdk.stats(samples) if len(samples) else None
        closest = int(np.argmin(d[row, 1:])) + 1
        min_ttc = int(np.argmin(np.where(vv[pos], ttc[row], np.inf)))
        require(vv[pos, min_ttc], "no valid TTC")
        closest_road = int(np.argmax(edge[1:])) + 1
        result[name] = dict(kinematics=kin, min_signed_distance_m=float(d[row, closest]),
                            closest_step=closest, collision_steps=(np.flatnonzero(
                            d[row, 1:] < sdk.inter.COLLISION_DISTANCE_THRESHOLD) + 1).tolist(),
                            min_following_ttc_s=float(ttc[row, min_ttc]),
                            min_ttc_step=min_ttc if ttc[row, min_ttc] < sdk.inter.MAXIMUM_TIME_TO_COLLISION else None,
                            valid_ttc_steps=int(vv[pos].sum()),
                            max_signed_road_edge_m=float(edge[closest_road]),
                            offroad_steps=(np.flatnonzero(edge[1:] > sdk.mp.OFFROAD_DISTANCE_THRESHOLD) + 1).tolist())
    return dict(states=len(states), future_steps=len(states)-1, evaluated_actor_count=len(names),
                observed_ids=len(keys), initial_ids=int(valid[:, 0].sum()),
                initial_ids_missing_future=int((~valid[valid[:, 0]].all(axis=1)).sum()),
                road_edges=len(edges), actors=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--map", type=Path, default=sdk.MAP)
    a = p.parse_args()
    start = time.monotonic()
    require(not sdk.tf.config.list_physical_devices("GPU"), "CPU only")
    require(sdk.tf.__version__ == "2.13.0" and np.__version__ == "1.23.5", "TF or numpy version")
    version = sdk.metadata.version("waymo-open-dataset-tf-2-12-0")
    require(version == "1.6.7", "SDK version")
    config = sdk.specs.get_submission_config(sdk.specs.ChallengeType.SIM_AGENTS)
    with gzip.open(a.map, "rt") as f:
        data = json.load(f)
    result = dict(source="waymo-open-dataset-tf-2-12-0", sdk=version, tensorflow=sdk.tf.__version__,
                  numpy=np.__version__, device="cpu", status="WOSAC 2025 component features only",
                  sdk_sha256={Path(m.__file__).name:sha(m.__file__) for m in
                              (sdk.kin, sdk.inter, sdk.mp, sdk.specs)},
                  source_sha256={n: sha(HERE / n) for n in ("case_io.py", "wosac.py", "wosac_2025.py")},
                  map_sha256=sha(a.map), config=vars(config), negative_count_test=sdk.official_count_test(),
                  corner_rounding_factor=sdk.inter.CORNER_ROUNDING_FACTOR,
                  notes=["Only controlled actors and ego evaluated. Every observed actor is an interaction partner.",
                         "Coordinates translated by initial ego center before float32 conversion, original map orientation.",
                         "Use SDK central-difference validity. TTC ignores actors without valid speeds. "
                         "5 s includes no lead. Last step unavailable for central-difference TTC.",
                         "No WOMD Scenario or dynamic map signals. Traffic lights and official score left unobserved."],
                  traffic_light_violations=None, realism_meta_metric=None, minADE=None, cases={})
    for path, c in cases(a.cases):
        scored = evaluate(c, data, config)
        result["cases"][c["case_id"]] = dict(**scored, case_sha256=sha(path))
        print(c["case_id"], {k: (round(v["min_signed_distance_m"], 4), round(v["min_following_ttc_s"], 4),
              len(v["collision_steps"]), len(v["offroad_steps"])) for k, v in scored["actors"].items()}, flush=True)
    result["wall_s"] = round(time.monotonic() - start, 3)
    write(a.out, result)
    print(a.out, sha(a.out))


if __name__ == "__main__":
    main()
