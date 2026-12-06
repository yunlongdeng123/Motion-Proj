"""IDM with measured current replay-leader speeds and explicit conflict causes."""
import math

import numpy as np

from .common import angle, legacy, rigid

Physics, LegacyTrafficModule = legacy()


class TrafficV2(LegacyTrafficModule.Traffic):
    version = 'idm_v2_current_state'

    def objects(self, t=None):
        objects = super().objects(t)
        now = self.t if t is None else t
        past_t = max(float(self.world.times[0]), now-.1)
        previous = {o['track_id']: o for o in self.world.objects(past_t)}
        result = []
        for obj in objects:
            obj = dict(obj)
            if 'speed' not in obj and obj['track_id'] in previous and now-past_t > 1e-6:
                A, B = np.asarray(previous[obj['track_id']]['pose']), np.asarray(obj['pose'])
                velocity = (B[:3, 3]-A[:3, 3])/(now-past_t)
                obj['speed'] = max(0., float(velocity @ B[:3, 0]))
                obj['velocity_world_mps'] = velocity.tolist()
                obj['speed_source'] = 'past_and_current_replay_poses'
            result.append(obj)
        return result

    def conflict_stops(self, ego, dt):
        # Same static/stop predicates, cached lane projections; collision data is unchanged.
        from .static_stops import fixed_stops
        stops = fixed_stops(self, dt)
        E = np.asarray(ego['pose'])
        velocity, yawrate = float(ego.get('speed', 0)), float(ego.get('yaw_rate', 0))
        eyaw = np.arctan2(E[1, 0], E[0, 0])
        for tid, agent in self.agents.items():
            if tid in self.world.deleted:
                continue
            lane = agent['lane']
            A = np.asarray(agent['obj']['pose'])
            if abs(angle(eyaw-np.arctan2(A[1, 0], A[0, 0]))) <= .5:
                continue
            for horizon in np.arange(.25, 2.51, .25):
                s = min(lane['length'], agent['s']+agent['speed']*horizon)
                point = lane['line'].interpolate(s)
                lo = lane['line'].interpolate(max(0., s-.2))
                hi = lane['line'].interpolate(min(lane['length'], s+.2))
                yaw = math.atan2(hi.y-lo.y, hi.x-lo.x)
                lateral = agent['lateral']*agent['lateral_sign']
                N = rigid(point.x-np.sin(yaw)*lateral, point.y+np.cos(yaw)*lateral, agent['z'], yaw)
                F = E.copy()
                if abs(yawrate) < 1e-7:
                    F[:2, 3] += E[:2, 0]*velocity*horizon
                else:
                    F[0, 3] += velocity/yawrate*(np.sin(eyaw+yawrate*horizon)-np.sin(eyaw))
                    F[1, 3] += velocity/yawrate*(-np.cos(eyaw+yawrate*horizon)+np.cos(eyaw))
                    F[:3, :3] = rigid(yaw=yawrate*horizon)[:3, :3] @ E[:3, :3]
                if Physics.footprint(dict(ego, pose=F)).intersects(Physics.footprint(dict(agent['obj'], pose=N))):
                    stops.append(dict(lane_id=lane['id'], s=max(agent['s']+.1, s-agent['obj']['dimensions'][0]/2-1.),
                                      reason='ego_priority_conflict', yielding_track=tid))
                    break
        return stops

    def step(self, dt, ego, virtual_stops=None):
        stops = self.conflict_stops(ego, dt) if virtual_stops is None and self.mode == 'reactive' else (virtual_stops or [])
        before = len(self.events)
        super().step(dt, ego, stops)
        for event in self.events[before:]:
            if event['leader'] == 'ego':
                event['cause'] = 'ego_leading_vehicle'
            elif event['leader'] == 'virtual_stop':
                agent = self.agents[event['track_id']]
                candidates = [s for s in stops if s['lane_id'] == agent['lane']['id']]
                event['cause'] = min(candidates, key=lambda s: abs(s['s']-agent['s']))['reason'] if candidates else 'virtual_stop'
            else:
                event['cause'] = 'following_vehicle' if event['leader'] else 'free_driving'
            event['traffic_version'] = self.version
