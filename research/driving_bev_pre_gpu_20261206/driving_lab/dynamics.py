"""The same SI-unit bicycle integrator used by the recorded GPU episodes."""
import numpy as np

from .common import rigid

EGO_DIMENSIONS = [5.224, 2.05, 1.8]
EGO_CENTER = np.array([1.458, 0., .9])
WHEELBASE = 2.8


def box(T):
    center = np.array(T).copy()
    center[:3, 3] += center[:3, :3] @ EGO_CENTER
    return dict(pose=center, dimensions=EGO_DIMENSIONS, track_id='ego', type=1)


def advance(T, speed, accel, steering, dt=.05):
    T = np.array(T).copy()
    yaw = np.arctan2(T[1, 0], T[0, 0])
    vn = max(0., float(speed + accel * dt))
    mid = yaw + .5 * speed / WHEELBASE * np.tan(steering) * dt
    T[:2, 3] += (speed + vn) * .5 * np.array([np.cos(mid), np.sin(mid)]) * dt
    dyaw = (speed + vn) * .5 / WHEELBASE * np.tan(steering) * dt
    T[:3, :3] = rigid(yaw=dyaw)[:3, :3] @ T[:3, :3]
    return T, vn


def control_rollout(speed, controls, interval=.5, dt=.05):
    T = np.eye(4)
    points, speeds = [], []
    for accel, steer in np.asarray(controls):
        for _ in range(int(round(interval / dt))):
            T, speed = advance(T, speed, accel, steer, dt)
        points.append(T[:2, 3].copy())
        speeds.append(speed)
    return np.asarray(points), np.asarray(speeds)


def box_corners(obj):
    T = np.asarray(obj['pose'])
    dims = np.asarray(obj['dimensions'])
    p = np.array([[a, b, c] for a in [-.5, .5] for b in [-.5, .5] for c in [-.5, .5]]) * dims
    return p @ T[:3, :3].T + T[:3, 3]


def planar(T):
    return [float(T[0, 3]), float(T[1, 3]), float(np.arctan2(T[1, 0], T[0, 0]))]
