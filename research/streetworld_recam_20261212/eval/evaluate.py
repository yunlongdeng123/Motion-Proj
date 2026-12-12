"""Local trajectory diagnostics and official SimScale comfort components.

Call from the case workspace with
  python eval/evaluate.py --cases loop/cases --out eval/summary.json

The outputs describe each custom case separately. No official leaderboard score
is inferred from a single Waymo Perception segment or from a different planner.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
from pathlib import Path
import sys

import numpy as np
import scipy
from shapely.geometry import LineString, Point, Polygon

from case_io import cases, read, require, sha, write

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "deps"), str(HERE / "third_party/SimScale")]


def load_simscale():
    src = read(HERE / "official_sources.json")["OpenDriveLab/SimScale"]
    for row in src["files"]:
        p = HERE / "third_party/SimScale" / row["path"]
        require(sha(p) == row["sha256"], f"SDK file changed: {p.name}")
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as comfort
    from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
    return src["commit"], comfort, VehicleParameters


METRICS = ("lon_accel_mps2", "lat_accel_mps2", "magnitude_jerk_mps3",
           "lon_jerk_mps3", "yaw_accel_radps2", "yaw_rate_radps")


def dynamics(c, sdk, rear, wheelbase):
    _, comfort, Vehicle = sdk
    i = comfort.StateIndex
    s = c["states"]
    time = np.arange(len(s), dtype=float) * c["dt_s"]
    first = s[0]["ego"]
    vehicle = Vehicle(width=first["width"], front_length=first["length"]/2 + rear,
                      rear_length=first["length"]/2 - rear, cog_position_from_rear_axle=rear,
                      wheel_base=wheelbase, height=first["height"], vehicle_name="scene065",
                      vehicle_type="vehicle")
    require(abs(vehicle.rear_axle_to_center - rear) < 1e-8, "rear axle displacement")
    get = lambda field: np.array([row["ego"][field] for row in s], dtype=float)
    yaw, speed = np.unwrap(get("yaw")), get("v")
    derivative = lambda a: np.gradient(a, time, edge_order=2)
    omega = derivative(yaw)
    a = np.zeros((len(s), i.size()), dtype=float)
    a[:, i.X], a[:, i.Y] = get("x") - rear*np.cos(yaw), get("y") - rear*np.sin(yaw)
    a[:, i.HEADING] = yaw
    a[:, i.VELOCITY_X] = speed
    a[:, i.ACCELERATION_X], a[:, i.ACCELERATION_Y] = derivative(speed), speed * omega
    a[:, i.ANGULAR_VELOCITY], a[:, i.ANGULAR_ACCELERATION] = omega, derivative(omega)
    # Steering is not consumed by the six selected comfort functions.
    require(np.isfinite(a).all(), "invalid rear axle states")
    return a, vehicle, time


def comfort_result(sdk, arr, vehicle, times):
    _, m, _ = sdk
    x = arr[None]
    ok = m.ego_is_comfortable(x, times, vehicle)[0].tolist()
    values = [
        m._extract_ego_acceleration(x, "x", vehicle)[0],
        m._extract_ego_acceleration(x, "y", vehicle)[0],
        m._extract_ego_jerk(x, "magnitude", times, vehicle)[0],
        m._extract_ego_jerk(x, "x", times, vehicle)[0],
        m._extract_ego_yaw_rate(x, times, deriv_order=2, poly_order=3)[0],
        m._extract_ego_yaw_rate(x, times)[0],
    ]
    lo = [m.MIN_LON_ACCEL, -m.MAX_ABS_LAT_ACCEL, -m.MAX_ABS_MAG_JERK,
          -m.MAX_ABS_LON_JERK, -m.MAX_ABS_YAW_ACCEL, -m.MAX_ABS_YAW_RATE]
    hi = [m.MAX_LON_ACCEL, m.MAX_ABS_LAT_ACCEL, m.MAX_ABS_MAG_JERK,
          m.MAX_ABS_LON_JERK, m.MAX_ABS_YAW_ACCEL, m.MAX_ABS_YAW_RATE]
    stats = {}
    for k, a, b, y, passed in zip(METRICS, lo, hi, values, ok):
        fail = np.flatnonzero((y <= a) | (y >= b))
        require(np.isfinite(y).all() and (len(fail) == 0) == passed, "comfort bound mismatch")
        stats[k] = dict(passed=passed, lower=a, upper=b,
                        min=float(y.min()), max=float(y.max()),
                        first_violation_time_s=float(times[fail[0]]) if len(fail) else None)
    return dict(all_six=all(ok), passed_count=sum(ok), measurements=stats,
                failed=[k for k, passed in zip(METRICS, ok) if not passed])


def box(obj):
    x, y, theta = obj["x"], obj["y"], obj["yaw"]
    l, w = obj["length"] / 2, obj["width"] / 2
    c, s = np.cos(theta), np.sin(theta)
    return Polygon([(x + c*dx - s*dy, y + s*dx + c*dy)
                    for dx, dy in [(l, w), (l, -w), (-l, -w), (-l, w)]])


def contact_summary(states):
    closest, contacts = None, []
    for index, state in enumerate(states[1:], 1):
        ego = box(state["ego"])
        for other in state["agents"]:
            footprint = box(other)
            d = float(ego.distance(footprint))
            if closest is None or d < closest["gap_m"]:
                closest = dict(id=other["id"], step=index, t_s=state["t_s"], gap_m=d)
            if d < 1e-7 and ego.intersection(footprint).area > 1e-8:
                contacts.append(dict(id=other["id"], step=index, t_s=state["t_s"]))
    return dict(closest=closest, overlap_steps=sorted({r["step"] for r in contacts}),
                first_overlap=contacts[0] if contacts else None)


def case_result(c, sdk, rear, wheelbase):
    states = c["states"]
    route = LineString(c["route_xy"])
    points = [Point(s["ego"]["x"], s["ego"]["y"]) for s in states]
    distances = np.array([p.distance(route) for p in points])
    progress = np.array([route.project(p) for p in points])
    # A route can contain a guidance segment behind the start. Report its length
    # separately so that the car is not credited for travel before step zero.
    remain = float(route.length - progress[0])
    require(remain > 1e-6, "route ends at the initial state")
    errors = np.array([p.distance(Point(s["ref_ego"]["x"], s["ref_ego"]["y"]))
                       for p, s in zip(points, states)])
    bad_hit = [i for i, s in enumerate(states) if s.get("collision") is True]
    bad_edge = [i for i, s in enumerate(states) if s.get("road", {}).get("road_edge_contact") is True]
    unsupported = [i for i, s in enumerate(states) if s.get("road", {}).get("drivable") is False]
    events = bad_hit + bad_edge
    cut = min(events) if events else len(states) - 1
    coverage = np.clip((progress - progress[0]) / remain, 0., 1.)
    arr, vehicle, times = dynamics(c, sdk, rear, wheelbase)
    require(len(states) >= 5, "comfort analysis needs at least 5 states")
    full = comfort_result(sdk, arr, vehicle, times)
    windows = {}
    for k in range(0, len(states) - 40, 40):
        v = comfort_result(sdk, arr[k:k+41], vehicle, times[k:k+41])
        windows[f"{k}-{k+40}"] = {j: v[j] for j in ["all_six", "passed_count", "failed"]}
    return dict(states=len(states), future_steps=len(states)-1, horizon_s=float(times[-1]),
                closed_loop_ref_xy=dict(mean_error_m=float(np.mean(errors[1:])), final_error_m=float(errors[-1])),
                route=dict(length_m=float(route.length), start_arc_m=float(progress[0]),
                           remaining_at_start_m=remain, projected_progress_m=float(progress[cut] - progress[0]),
                           progress_fraction_at_first_contact_or_end=float(coverage[cut]),
                           progress_fraction_at_end=float(coverage[-1]),
                           cut_step=cut, max_route_deviation_m=float(distances.max())),
                sampled_2d=contact_summary(states), environment=dict(
                    collision_steps=bad_hit, road_edge_contact_steps=bad_edge,
                    drivable_unconfirmed_steps=unsupported,
                    collision_checks=sum("collision" in s for s in states),
                    road_checks=sum("road_edge_contact" in s.get("road", {}) for s in states)),
                simscale_comfort=dict(full=full, windows_4s=windows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rear-axle-to-center", type=float, default=1.458)
    p.add_argument("--wheelbase", type=float, default=2.8)
    a = p.parse_args()
    sdk = load_simscale()
    output = dict(component="OpenDriveLab/SimScale ego_is_comfortable", simscale_commit=sdk[0],
                  runner_sha256=sha(__file__), adapter_sha256=sha(HERE / "case_io.py"),
                  dependencies=dict(numpy=np.__version__, scipy=scipy.__version__,
                                    nuplan_devkit=metadata.version("nuplan-devkit")),
                  assumptions=dict(rear_axle_to_center_m=a.rear_axle_to_center,
                                   wheelbase_m=a.wheelbase,
                                   dynamics="Speed at rear axle. Central differences with one-sided endpoints "
                                            "for yaw and longitudinal speed. Rear lateral acceleration v*yaw_rate.",
                                   comfort="Six official limits on executed motion. No padded human history or plan pairs.",
                                   route="Fraction of route remaining at reset traversed up to the first environment "
                                         "collision, mapped road edge contact or horizon. No credit for route prefix. "
                                         "Unconfirmed road support alone is not counted as a road departure.",
                                   contacts="Future sampled planar footprints. Static and swept tests stay separate."),
                  official_scores=dict(worldlens_ads=None, simscale_epdms=None, wosac_realism=None),
                  cases={})
    for file, case in cases(a.cases):
        r = case_result(case, sdk, a.rear_axle_to_center, a.wheelbase)
        output["cases"][case["case_id"]] = dict(case_sha256=sha(file), **r)
        print(case["case_id"], r["simscale_comfort"]["full"]["failed"], r["route"])
    write(a.out, output)
    print(a.out, sha(a.out))


if __name__ == "__main__":
    main()
