"""Track forward-only, uniformly timed local waypoints with a bicycle proxy.

A camera policy supplies Nx2 metre positions in the *current* ego frame.
The origin is the point propagated by the bicycle model (rear-axle proxy);
x is forward, y is left. Times are dt, 2*dt, ..., N*dt, with no t=0 row.
Convert camera/centre-origin or right-positive outputs before calling.
Positive acceleration increases speed and positive front wheel angle turns left.
No image, neural network or renderer is required by the tracking method.

Run directly for a unit smoke. --output-dir NEW_DIRECTORY saves its JSON receipt.
"""

import argparse
import json
import math
from numbers import Real
from pathlib import Path


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def trajectory_to_control(waypoints_flu_m, waypoint_dt_s, speed_mps, *,
                          wheelbase_m, lookahead_m=3.0, speed_response_s=0.6,
                          max_accel_mps2=2.5, max_brake_mps2=5.0,
                          max_steer_rad=0.5):
    """Return one control command plus its tracking diagnostics.

    Requested speed is first-segment distance / waypoint_dt_s. Pure pursuit
    uses a target interpolated at lookahead_m along the plan, or the end of a
    shorter plan. Call again after replanning in the new ego frame. Limits
    are magnitudes, steering is an absolute wheel angle (rad), not a rate.
    """
    positive = {"waypoint_dt_s": waypoint_dt_s, "wheelbase_m": wheelbase_m,
                "lookahead_m": lookahead_m, "speed_response_s": speed_response_s,
                "max_accel_mps2": max_accel_mps2, "max_brake_mps2": max_brake_mps2,
                "max_steer_rad": max_steer_rad}
    for name, value in positive.items():
        if _number(value, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if max_steer_rad >= math.pi / 2:
        raise ValueError("max_steer_rad must be below pi/2")
    speed_mps = _number(speed_mps, "speed_mps")
    if speed_mps < 0:
        raise ValueError("only forward speeds are supported")

    points = []
    try:
        for forward, left in waypoints_flu_m:
            forward = _number(forward, "x")
            left = _number(left, "y")
            if forward < 0:
                raise ValueError("forward-only waypoints require nonnegative x")
            points.append((forward, left))
    except TypeError as error:
        raise ValueError("expected an iterable of Nx2 waypoints") from error
    if not points:
        raise ValueError("expected at least one future waypoint")

    target_speed = math.hypot(*points[0]) / waypoint_dt_s
    if not math.isfinite(target_speed):
        raise ValueError("first segment gives a nonfinite target speed")
    aim_x, aim_y = points[-1]
    previous_x, previous_y = 0.0, 0.0
    remaining = lookahead_m
    for x, y in points:
        dx, dy = x - previous_x, y - previous_y
        length = math.hypot(dx, dy)
        if not math.isfinite(length):
            raise ValueError("waypoint separation is nonfinite")
        if length >= remaining:
            fraction = remaining / length
            aim_x = previous_x + fraction * dx
            aim_y = previous_y + fraction * dy
            break
        remaining -= length
        previous_x, previous_y = x, y

    chord = math.hypot(aim_x, aim_y)
    steer = math.atan2(2 * wheelbase_m * (aim_y / chord), chord) if chord else 0.0
    accel = (target_speed - speed_mps) / speed_response_s
    accel_cmd = max(-max_brake_mps2, min(max_accel_mps2, accel))
    steer_cmd = max(-max_steer_rad, min(max_steer_rad, steer))
    return {"acceleration_mps2": float(accel_cmd), "front_wheel_angle_rad": float(steer_cmd),
            "target_speed_mps": float(target_speed), "aim_flu_m": [float(aim_x), float(aim_y)],
            "acceleration_limited": bool(accel_cmd != accel),
            "steering_limited": bool(steer_cmd != steer)}


def unit_smoke():
    config = dict(wheelbase_m=2.7, lookahead_m=3.0, speed_response_s=0.6,
                  max_accel_mps2=2.5, max_brake_mps2=5.0, max_steer_rad=0.5)
    dt = 0.5
    cases = {}

    def run(name, points, speed):
        result = trajectory_to_control(points, dt, speed, **config)
        cases[name] = {"waypoints_flu_m": points, "speed_mps": speed, "command": result}
        return result

    straight = run("straight", [[2, 0], [4, 0]], 4.0)
    assert straight["front_wheel_angle_rad"] == straight["acceleration_mps2"] == 0.0
    assert straight["aim_flu_m"] == [3.0, 0.0]
    left = run("left", [[2, 0.5], [4, 1.0]], 4.0)
    right = run("right", [[2, -0.5], [4, -1.0]], 4.0)
    assert left["front_wheel_angle_rad"] > 0
    assert math.isclose(left["front_wheel_angle_rad"], -right["front_wheel_angle_rad"])
    stationary = run("stop", [[0, 0], [0, 0]], 6.0)
    assert stationary["acceleration_mps2"] == -config["max_brake_mps2"]
    assert stationary["front_wheel_angle_rad"] == 0.0
    assert stationary["acceleration_limited"]
    short = run("short", [[0.1, 1.0]], 0.0)
    assert short["aim_flu_m"] == [0.1, 1.0]
    assert short["steering_limited"] and short["acceleration_limited"]
    assert short["front_wheel_angle_rad"] == config["max_steer_rad"]

    rejected = {}
    for name, points, interval, speed, overrides in [
        ("empty", [], dt, 1, {}), ("wrong_shape", [[1, 2, 3]], dt, 1, {}),
        ("missing", None, dt, 1, {}), ("nan", [[math.nan, 0]], dt, 1, {}),
        ("invalid_interval", [[1, 0]], 0, 1, {}), ("reverse", [[-1, 0]], dt, 1, {}),
        ("bool_coordinate", [[True, 0]], dt, 1, {}), ("reverse_speed", [[1, 0]], dt, -1, {}),
        ("invalid_wheelbase", [[1, 0]], dt, 1, {"wheelbase_m": 0}),
        ("invalid_limit", [[1, 0]], dt, 1, {"max_steer_rad": math.pi / 2})]:
        try:
            trajectory_to_control(points, interval, speed, **dict(config, **overrides))
        except ValueError as error:
            rejected[name] = str(error)
        else:
            raise AssertionError(f"expected rejection of {name}")
    return {"status": "passed", "method": "pure_pursuit_proportional_speed",
            "frame": "bicycle_proxy_axle_forward_left_metres", "first_waypoint_time_s": dt,
            "waypoint_dt_s": dt, "configuration": config, "cases": cases, "rejected": rejected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="new directory for unit_smoke.json")
    args = parser.parse_args()
    receipt = json.dumps(unit_smoke(), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "unit_smoke.json").write_text(receipt, encoding="utf-8")
    print(receipt, end="")
