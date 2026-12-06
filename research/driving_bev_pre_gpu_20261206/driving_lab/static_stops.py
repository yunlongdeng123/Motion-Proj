"""Exact static-rule broad-phase cache; measured collision geometry stays untouched."""
import numpy as np
from shapely.geometry import Point
import shapely


def fixed_stops(traffic, dt):
    world = traffic.world
    if not hasattr(traffic, '_static_rule_cache'):
        traffic._static_rule_cache = {}
    stops = []
    signs = [v for v in getattr(world, 'data', {}).get('features', []) if 'stop_sign' in v]
    for tid, agent in traffic.agents.items():
        lane = agent['lane']
        half = np.asarray(agent['obj']['dimensions'])/2.
        if hasattr(world, 'obstacle_tree'):
            p = np.asarray(agent['obj']['pose'])[:3, 3]
            key = (str(lane['id']), float(half[1]), float(half[2]), float(p[2]))
            if key not in traffic._static_rule_cache:
                points = world.obstacles+world.origin
                bounds = lane['line'].bounds
                keep = ((points[:, 2]>p[2]-half[2]+.2) & (points[:, 2]<p[2]+half[2])
                    & (points[:, 0]>=bounds[0]-half[1]-.2) & (points[:, 0]<=bounds[2]+half[1]+.2)
                    & (points[:, 1]>=bounds[1]-half[1]-.2) & (points[:, 1]<=bounds[3]+half[1]+.2))
                ids = np.flatnonzero(keep)
                shape = shapely.points(points[ids, :2])
                near = shapely.distance(lane['line'], shape)<half[1]+.2
                ids = ids[near]
                ss = shapely.line_locate_point(lane['line'], shape[near])
                traffic._static_rule_cache[key] = (ids, ss)
            ids, ss = traffic._static_rule_cache[key]
            # Preserve the original 3D 30m sphere and the original strict s bounds.
            distance = np.linalg.norm(world.obstacles[ids]-(p-world.origin), axis=1)
            select = (distance<=30.) & (ss>agent['s']+half[0]) & (ss<agent['s']+30.)
            if select.any():
                stops.append(dict(lane_id=lane['id'], s=float(ss[select].min())-.2,
                                  reason='measured_static_obstacle'))
        for feature in signs:
            sign = feature['stop_sign']
            if str(lane['id']) not in [str(v) for v in sign.get('lane', [])]:
                continue
            token = tid+':'+str(feature['id'])
            if token in traffic.stop_served:
                continue
            p = sign['position']
            s = lane['line'].project(Point(p.get('x', 0), p.get('y', 0)))
            gap = s-agent['s']-half[0]
            if -1<gap<30:
                if agent['speed']<.1 and gap<3:
                    traffic.stop_dwell[token] = traffic.stop_dwell.get(token, 0.)+dt
                if traffic.stop_dwell.get(token, 0.)>=1.:
                    traffic.stop_served.add(token)
                else:
                    stops.append(dict(lane_id=lane['id'], s=s, reason='mapped_stop_sign'))
    return stops
