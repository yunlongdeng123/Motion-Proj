"""CPU controller comparison using frozen world-frame plans and frozen NPC motion."""
import copy
import time

import numpy as np

from .common import legacy
from .controller import command
from .dynamics import advance, box
from .evidence import interpolate_pose


def compare_controller(base, evidence, version):
    old = base['episode']
    T = np.array(old['rows'][0]['ego_pose_world'])
    speed = old['rows'][0]['speed_mps']
    dense, decisions, rows, contacts = [], [], [], []
    previous_control = (0., 0.)
    w = evidence.world
    w.deleted, w.pose_delta, w.override = set(), {}, {}
    oldframes = {round(f['t'], 7): f for f in base['frames']}
    def objects(t):
        frame = oldframes.get(round(t, 7))
        if frame is None:
            frame = min(base['frames'], key=lambda f: abs(f['t']-t))
            assert abs(frame['t']-t) < 1e-5
        return copy.deepcopy(frame['objects'])
    first_contact = None
    for i, original in enumerate(old['rows']):
        t = original['time_s']
        target_world = base['decisions'][i]['plan_world']
        local = np.linalg.solve(T[:2, :2], (target_world-T[:2, 3]).T).T
        start = time.perf_counter()
        control = command(local, speed, version, previous_control)
        control['solver_s'] = time.perf_counter()-start
        previous_control = (control['accel'], control['steer'])
        obj = objects(t)
        road = w.road(box(T), t)
        row = dict(step=i, time_s=t, ego_pose_world=T.copy(), speed_mps=speed, objects=obj, road=road,
                   control=dict(accel=control['accel'], steer=control['steer']),
                   policy=dict(trajectory_flu_m=local.tolist(), inference_s=0., cpu_control=control))
        rows.append(row)
        decisions.append(dict(t=t, plan_world=target_world.copy(), raw_plan=local, control=row['control'],
                              cpu_control=control, inference_s=0., detector_count=None, detector_score=None,
                              perception=dict(available=False, reason='no_new_policy_inference')))
        duration = min(.5, old['start_s']+old['duration_s']-t)
        for sub in range(int(round(duration/.05))):
            now = t+sub*.05
            dense.append(dict(t=now, T=T.copy(), speed=speed, objects=objects(now), decision=i))
            new, nv = advance(T, speed, control['accel'], control['steer'])
            left, right = objects(now), objects(now+.05)
            B = {o['track_id']: o for o in right}
            def at(tt):
                q = float(np.clip((tt-now)/.05, 0., 1.))
                return [dict(o, pose=interpolate_pose(o['pose'], B.get(o['track_id'], o)['pose'], q)) for o in left]
            hit = w.swept_collision(box(T), box(new), now, now+.05, at)
            if hit['collision']:
                q = float(np.clip((hit['time_s']-now)/.05, 0., 1.))
                pose = interpolate_pose(T, new, q)
                first_contact = evidence.explain(pose, hit['time_s'], at(hit['time_s']))
                first_contact['recorded_contact'] = hit
                contacts.append(first_contact)
                dense.append(dict(t=hit['time_s'], T=pose, speed=speed+(nv-speed)*q,
                                  objects=at(hit['time_s']), decision=i))
            T, speed = new, nv
            if first_contact:
                break
        end = min(t+duration, now+.05)
        dense.append(dict(t=end, T=T.copy(), speed=speed, objects=objects(end), decision=i))
        if first_contact:
            break
    frame_map = {round(f['t'], 8): f for f in dense}
    elapsed = max(frame_map)-old['start_s']
    episode = dict(old, rows=rows, duration_s=elapsed, policy_forwards=0,
                   collision_events=[v['recorded_contact'] for v in contacts],
                   end_reason='physical_collision' if contacts else 'frozen_input_horizon',
                   score=None)
    checks = [dict(step=i, ego_pose_error=0., speed_error=0., actor_pose_error=0.) for i in range(len(rows))]
    return dict(frames=[frame_map[k] for k in sorted(frame_map)], decisions=decisions,
                checks=checks, contacts=contacts, episode=episode)
