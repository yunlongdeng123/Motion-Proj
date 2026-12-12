"""CPU adapter for unmodified StreetWorld controllers and dictionary vehicle states."""
import math
from types import SimpleNamespace
import numpy as np
from streetworld.objects.vehicle.vehicle_type import get_vehicle_type
from streetworld.policy.trajectory_idm_policy import TrajectoryIDMPolicy
from streetworld.type import MetaDriveType


def velocity(v):
    if 'vx' in v and 'vy' in v:
        return np.array([v['vx'], v['vy'], v.get('vz', 0.)], dtype=float)
    return np.array([v['v'] * math.cos(v['yaw']), v['v'] * math.sin(v['yaw']), 0.])


def position(v):
    return np.array([v['x'], v['y'], v.get('z', 0.)], dtype=float)


def size(v):
    return np.array([v['length'], v['width'], v.get('height', 1.5)], dtype=float)


class TrajectoryFollower:
    """Normalised actions from StreetWorld. The physical conversion is an adapter.

    route_xy must contain a future waypoint, as required by the official policy.
    Dynamic state is supplied in world coordinates. Vehicle geometry and parameter
    ranges come from the upstream controller. We set the random engine/brake
    parameters to their range midpoints and expose the normally random target.
    """
    def __init__(self, route_xy, vehicle, target_kmh=40., seed=0, **policy_config):
        route = np.asarray(route_xy, dtype=np.float64)[:, :2]
        if len(route) < 3 or not np.isfinite(route).all():
            raise ValueError("Need >=3 finite trajectory waypoints")
        cls = get_vehicle_type(vehicle['length'])
        def mid(key):
            box = cls.PARAMETER_SPACE[key]
            return float(np.mean([box.low, box.high]))
        self.ctrl = SimpleNamespace(
            metadrive_type=MetaDriveType.VEHICLE, WIDTH=vehicle['width'], LENGTH=vehicle['length'],
            REAR_WHEELBASE=cls.REAR_WHEELBASE, FRONT_WHEELBASE=cls.FRONT_WHEELBASE,
            MASS=cls.MASS, TIRE_RADIUS=cls.TIRE_RADIUS, max_engine_force=mid("max_engine_force"),
            max_brake_force=mid("max_brake_force"), max_steering=mid("max_steering"))
        self._update(vehicle)
        self.policy = TrajectoryIDMPolicy(SimpleNamespace(key_step=True), policy_config)
        if target_kmh is not None:
            self.policy.max_speed = float(target_kmh)
        tangent = route[-1] - route[-2]
        states = {i: dict(position=p, valid=True, velocity=velocity(vehicle)) for i, p in enumerate(route)}
        init = dict(destination=route[-1], destination_yaw=math.atan2(tangent[1], tangent[0]))
        self.policy.reset(self.ctrl, seed, states, init)
        self.accel_limit = 4 * self.ctrl.max_engine_force / self.ctrl.MASS
        self.decel_limit = 4 * self.ctrl.max_brake_force / (self.ctrl.MASS * self.ctrl.TIRE_RADIUS)
        self.steer_limit = math.radians(self.ctrl.max_steering)

    def _update(self, vehicle):
        self.ctrl.position = position(vehicle)
        self.ctrl.speed = float(vehicle['v'])
        self.ctrl.speed_km_h = self.ctrl.speed * 3.6
        self.ctrl.heading = [math.cos(vehicle['yaw']), math.sin(vehicle['yaw'])]

    def act(self, vehicle, others):
        self._update(vehicle)
        surrounding = {str(obj.get('id', i)): dict(position=position(obj), velocity=velocity(obj),
                       size=size(obj), type=MetaDriveType.VEHICLE) for i, obj in enumerate(others)}
        return self.policy.act(dict(surrounding=surrounding))

    def physical(self, vehicle, others):
        steering, throttle = self.act(vehicle, others)
        return steering * self.steer_limit, throttle * (self.accel_limit if throttle >= 0 else self.decel_limit)


if __name__ == '__main__':
    ego = dict(id='ego', x=0., y=0., yaw=0., v=8., length=4.6, width=1.85)
    p = TrajectoryFollower([[i, 0] for i in range(100)], ego)
    free = p.physical(ego, [])
    blocked = p.physical(ego, [dict(ego, id='lead', x=10., v=0.)])
    assert free[1] > 0 > blocked[1] and free[0] == blocked[0] == 0.
    print(dict(free=free, blocked=blocked, max_steer=p.steer_limit, accel_limit=p.accel_limit, decel_limit=p.decel_limit))
