"""Versioned controls; raw model waypoints are never silently replaced."""
import numpy as np
from scipy.optimize import least_squares

from .common import STAGE, load_module
from .dynamics import WHEELBASE, control_rollout

V1 = load_module(STAGE / 'vendor/trajectory_adapter_v1.py', 'driving_legacy_controller')
MPC_CONFIGURATION = dict(horizon_steps=6, waypoint_dt_s=.5, physics_dt_s=.05,
    max_accel_mps2=2., max_brake_mps2=5., max_steering_rad=.5,
    maximum_lateral_acceleration_mps2=3.,
    position_weights=[1., 2.], acceleration_regularization=.03,
    steering_regularization=.12, acceleration_change_weight=.04,
    steering_change_weight=1.5, max_solver_evaluations=32)


def validate(points, speed):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError('finite Nx2 metre waypoints required')
    if not np.isfinite(speed) or speed < 0:
        raise ValueError('finite nonnegative speed required')
    return p[:6]


def command(points, speed, version='v1', previous=(0., 0.)):
    p = validate(points, speed)
    # The archived v1 runner explicitly clamped negative forward coordinates.
    v1points = p.copy()
    v1points[v1points[:, 0] < 0] = 0
    baseline = V1.trajectory_to_control(v1points.tolist(), .5, speed, wheelbase_m=WHEELBASE)
    a = float(np.clip(baseline['acceleration_mps2'], -5., 2.))
    steering = float(baseline['front_wheel_angle_rad'])
    controls = np.tile([a, steering], (len(p), 1))
    status, evaluations = 'legacy', 0
    reachable = p.copy()
    if version == 'v2':
        n = len(p)
        path = np.vstack((np.zeros(2), p))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        def longitudinal(accels):
            v, distance, positions, speeds = speed, 0., [], []
            for acc in accels:
                for _ in range(10):
                    nv = max(0., v+acc*.05)
                    distance += (v+nv)*.5*.05
                    v = nv
                positions.append(distance)
                speeds.append(v)
            return np.asarray(positions), np.asarray(speeds)
        def longitudinal_residual(accels):
            distances, _ = longitudinal(accels)
            return np.r_[distances-arc[1:], accels*.03,
                         np.diff(np.r_[previous[0], accels])*.04]
        longfit = least_squares(longitudinal_residual, controls[:, 0], bounds=(-5., 2.),
                                max_nfev=32, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        controls[:, 0] = longfit.x
        projected_arc, predicted_speed = longitudinal(longfit.x)
        keep = np.r_[True, np.diff(arc)>1e-7]
        knots, polyline = arc[keep], path[keep]
        if len(knots) > 1:
            reachable = np.column_stack([np.interp(projected_arc, knots, polyline[:, j]) for j in range(2)])
            tangent = (polyline[-1]-polyline[-2])/max(knots[-1]-knots[-2], 1e-8)
            reachable += np.maximum(0., projected_arc-knots[-1])[:, None]*tangent
        else:
            reachable = np.column_stack((projected_arc, np.zeros(n)))
        high_speed = np.maximum(np.r_[speed, predicted_speed[:-1]], predicted_speed)
        limits = np.minimum(.5, np.arctan(3.*WHEELBASE/np.maximum(high_speed**2, .25)))
        controls[:, 1] = np.clip(controls[:, 1], -limits+1e-9, limits-1e-9)
        def residual(steers):
            u = np.column_stack((controls[:, 0], steers))
            xy, _ = control_rollout(speed, u)
            return np.r_[((xy-reachable)*np.array([1., 2.])).ravel(),
                         steers*.12, np.diff(np.r_[previous[1], steers])*1.5]
        result = least_squares(residual, controls[:, 1], bounds=(-limits, limits),
            max_nfev=MPC_CONFIGURATION['max_solver_evaluations'],
            ftol=1e-5, xtol=1e-5, gtol=1e-5)
        if np.isfinite(result.x).all() and np.linalg.norm(residual(result.x)) <= np.linalg.norm(residual(controls[:, 1])):
            controls[:, 1] = result.x
            status = 'converged' if result.success else 'bounded_iteration_limit'
        else:
            status = 'legacy_fallback'
        evaluations = result.nfev+longfit.nfev
        a, steering = controls[0].tolist()
    elif version != 'v1':
        raise ValueError(version)
    forecast, speeds = control_rollout(speed, controls)
    if version == 'v2':
        safe_controls = np.tile([float(np.clip(baseline['acceleration_mps2'], -5., 2.)),
                                 baseline['front_wheel_angle_rad']], (len(p), 1))
        safe_forecast, safe_speeds = control_rollout(speed, safe_controls)
        # The first .5s is committed. A distant planning horizon must not buy a
        # smaller future error by sacrificing this immediate execution point.
        if np.linalg.norm(forecast[0]-p[0]) > np.linalg.norm(safe_forecast[0]-p[0])+1e-6:
            controls, forecast, speeds = safe_controls, safe_forecast, safe_speeds
            a, steering = controls[0].tolist()
            reachable = p.copy()
            status = 'first_step_execution_guard'
    minimum = speed*.5 - .5*5*.5**2 if speed >= 2.5 else speed**2/10.
    return dict(accel=a, steer=steering, version=version, solver=status,
        raw_plan_flu_m=p.tolist(), predicted_execution_flu_m=forecast.tolist(),
        reachable_plan_flu_m=reachable.tolist(),
        predicted_speeds_mps=speeds.tolist(), control_sequence=controls.tolist(),
        raw_plan_error_m=float(np.linalg.norm(forecast-p, axis=1).mean()),
        first_straight_reachable_min_m=minimum,
        first_point_below_straight_braking_distance=bool(np.linalg.norm(p[0]) < minimum-1e-6),
        saturation=bool(a <= -4.999 or a >= 1.999 or abs(steering) >= .4999),
        solver_evaluations=int(evaluations))
