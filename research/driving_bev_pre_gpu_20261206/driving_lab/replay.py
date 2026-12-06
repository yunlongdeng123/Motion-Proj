"""Reconstruct archived .05s motion from controls and recorded IDM accelerations."""
import copy
import math
import os

import numpy as np
from shapely.geometry import Point

from .common import OUT, RAW, angle, read, rigid
from .dynamics import advance, box, box_corners
from .evidence import interpolate_pose


def apply_edit(world, traffic, episode, row):
    if row['step'] != 1:
        return
    tid = read(RAW/'data/actor_mapping.json')['owner_to_track']['10']
    if episode['case'] == 'delete_a9':
        world.deleted.add(tid)
    elif episode['case'] == 'move_a9':
        initial = np.array(episode['rows'][0]['ego_pose_world'])
        delta = initial[:3, 1]*.8
        world.pose_delta[tid] = delta
        if tid in traffic.agents:
            agent = traffic.agents[tid]
            obj = copy.deepcopy(agent['obj'])
            obj['pose'] = np.asarray(obj['pose']).copy()
            obj['pose'][:3, 3] += delta
            agent['s'] = agent['lane']['line'].project(Point(obj['pose'][:2, 3]))
            q = agent['lane']['line'].interpolate(agent['s'])
            heading = np.arctan2(obj['pose'][1, 0], obj['pose'][0, 0])
            signed = float((obj['pose'][:2, 3]-np.array([q.x, q.y])) @ np.array([-np.sin(heading), np.cos(heading)]))
            agent.update(obj=obj, lateral=abs(signed), lateral_sign=np.sign(signed))


def recorded_traffic_step(traffic, events, dt=.05):
    if traffic.mode == 'replay':
        traffic.t += dt
        return
    here = events.get(round(traffic.t, 6), {})
    for tid, agent in traffic.agents.items():
        if tid in traffic.world.deleted:
            continue
        event = here[tid]
        v = agent['speed']
        nv = max(0., v+event['accel']*dt)
        s = agent['s']+(v+nv)*.5*dt
        lane = agent['lane']
        if s > lane['length']:
            successors = [l for l in traffic.world.lanes if str(l['id']) in [str(k) for k in lane['spec'].get('exit_lanes', [])]]
            if successors:
                s -= lane['length']
                lane = successors[0]
            else:
                s, nv = lane['length'], 0.
        p = lane['line'].interpolate(s)
        p0 = lane['line'].interpolate(max(0., s-.3))
        p1 = lane['line'].interpolate(min(lane['length'], s+.3))
        yaw = math.atan2(p1.y-p0.y, p1.x-p0.x)
        lateral = agent['lateral']*agent['lateral_sign']
        pose = rigid(p.x-np.sin(yaw)*lateral, p.y+np.cos(yaw)*lateral, agent['z'], yaw)
        agent.update(lane=lane, s=s, speed=nv, accel=event['accel'])
        agent['obj'].update(pose=pose, speed=nv)
    traffic.t += dt


def reconstruct(episode, evidence):
    from .common import legacy
    _, module = legacy()
    world = evidence.world
    world.deleted, world.pose_delta, world.override = set(), {}, {}
    traffic = module.Traffic(world, episode['start_s'], episode['traffic'])
    fixture = episode.get('driving_extension', {}).get('fixture', {})
    if fixture:
        tid = fixture['track_id']
        T = np.array(fixture['pose_world'])
        world.pose_delta[tid] = np.array(fixture['world_delta'])
        agent = traffic.agents[tid]
        lane = min(world.lanes, key=lambda l: l['line'].distance(Point(T[:2, 3])))
        s = lane['line'].project(Point(T[:2, 3]))
        p = np.array(lane['line'].interpolate(s).coords[0])
        yaw = np.arctan2(T[1, 0], T[0, 0])
        lateral = float((T[:2, 3]-p) @ np.array([-np.sin(yaw), np.cos(yaw)]))
        agent.update(lane=lane, s=s, speed=fixture['speed_mps'], z=T[2, 3],
                     lateral=abs(lateral), lateral_sign=np.sign(lateral))
        agent['obj'].update(pose=T, speed=fixture['speed_mps'])
    traffic.agents = {k: v for k, v in traffic.agents.items() if k in episode['controlled_tracks']}
    def traffic_objects():
        values = traffic.objects()
        if traffic.mode == 'reactive':
            for o in values:
                if o['track_id'] in traffic.agents:
                    o['speed'] = traffic.agents[o['track_id']]['speed']
        return values
    events = {}
    for event in episode['traffic_events']:
        events.setdefault(round(event['t'], 6), {})[event['track_id']] = event
    dense, decisions, checks, contacts = [], [], [], []
    T = np.asarray(episode['rows'][0]['ego_pose_world'])
    speed = episode['rows'][0]['speed_mps']
    for i, row in enumerate(episode['rows']):
        apply_edit(world, traffic, episode, row)
        objects = traffic_objects()
        observed = {o['track_id']: o for o in row['objects']}
        generated = {o['track_id']: o for o in objects}
        assert set(observed) == set(generated), (i, set(observed)^set(generated))
        error = max(float(np.max(abs(np.array(observed[k]['pose'])-np.array(generated[k]['pose'])))) for k in observed)
        checks.append(dict(step=i, ego_pose_error=float(np.max(abs(T-np.array(row['ego_pose_world'])))),
                           speed_error=abs(speed-row['speed_mps']), actor_pose_error=error))
        assert max(checks[-1][k] for k in ['ego_pose_error', 'speed_error', 'actor_pose_error']) < 2e-6, checks[-1]
        plan = np.asarray(row['policy']['trajectory_flu_m'])[:6]
        planworld = plan @ T[:2, :2].T+T[:2, 3]
        decisions.append(dict(t=row['time_s'], plan_world=planworld, raw_plan=plan,
            control=row['control'], inference_s=row['policy']['inference_s'],
            detector_count=row['policy'].get('detection_count'), detector_score=row['policy'].get('detection_score_max'),
            perception=row['policy'].get('perception', dict(available=False, reason='archived_outputs_do_not_include_detection_boxes'))))
        remaining = min(.5, episode['start_s']+episode['duration_s']-row['time_s'])
        n = int(round(remaining/.05))
        for sub in range(n):
            t = row['time_s']+sub*.05
            if dense and abs(dense[-1]['t']-t) < 1e-7:
                dense.pop()
            old_objects = copy.deepcopy(traffic_objects())
            dense.append(dict(t=t, T=T.copy(), speed=speed, objects=old_objects, decision=i))
            nxt, vn = advance(T, speed, row['control']['accel'], row['control']['steer'])
            recorded_traffic_step(traffic, events)
            new_objects = copy.deepcopy(traffic_objects())
            for hit in episode['collision_events']:
                if t-1e-9 <= hit['time_s'] <= t+.05+1e-9 and not any(abs(v['time_s']-hit['time_s']) < 1e-7 for v in contacts):
                    q = float(np.clip((hit['time_s']-t)/.05, 0, 1))
                    pose = interpolate_pose(T, nxt, q)
                    B = {o['track_id']: o for o in new_objects}
                    contact_objects = []
                    for obj in old_objects:
                        target = B.get(obj['track_id'], obj)
                        contact_objects.append(dict(obj, pose=interpolate_pose(obj['pose'], target['pose'], q)))
                    explanation = evidence.explain(pose, hit['time_s'], contact_objects)
                    explanation['recorded_contact'] = hit
                    contacts.append(explanation)
                    dense.append(dict(t=hit['time_s'], T=pose, speed=speed+(vn-speed)*q,
                                      objects=contact_objects, decision=i, event='collision'))
            T, speed = nxt, vn
        dense.append(dict(t=row['time_s']+remaining, T=T.copy(), speed=speed,
                          objects=copy.deepcopy(traffic_objects()), decision=i))
    ordered = {}
    for frame in dense:
        ordered[round(frame['t'], 8)] = frame
    return dict(frames=[ordered[k] for k in sorted(ordered)], decisions=decisions,
                checks=checks, contacts=contacts, episode=episode)


class View:
    def __init__(self, T):
        yaw = np.arctan2(T[1, 0], T[0, 0])
        self.origin = np.asarray(T)[:3, 3].copy()
        self.R = rigid(yaw=yaw)[:2, :2]
        self.yaw = yaw

    def xy(self, points):
        p = np.asarray(points)
        return np.round((p[..., :2]-self.origin[:2]) @ self.R, 6).tolist()

    def pose(self, T):
        T = np.asarray(T)
        return self.xy(T[:2, 3])+[float(angle(np.arctan2(T[1, 0], T[0, 0])-self.yaw))]


def package_replay(key, reconstructed, evidence, view):
    from scipy.spatial import ConvexHull
    episode = reconstructed['episode']
    actors = {}
    mapping = read(RAW/'data/actor_mapping.json')['track_to_owner']
    for frame in reconstructed['frames']:
        for obj in frame['objects']:
            tid = obj['track_id']
            if tid not in actors:
                owner = mapping.get(tid)
                actors[tid] = dict(id=tid, name='actor'+str(owner) if owner is not None else 'track'+str(len(actors)),
                    dimensions=obj['dimensions'], type=obj['type'], renderable=owner is not None,
                    geometry_source='frozen episode / per-track median GT dimensions')
    ids = list(actors)
    indices = {tid: i for i, tid in enumerate(ids)}
    frames = []
    previous = None
    for f in reconstructed['frames']:
        T = f['T']
        points = np.array(view.xy(box_corners(box(T))))
        corners = points[ConvexHull(points).vertices].tolist()
        objects = []
        previous_objects = {} if previous is None else {v['track_id']: v for v in previous['objects']}
        for obj in f['objects']:
            tid = obj['track_id']
            speed = obj.get('speed')
            if speed is None:
                past = previous_objects.get(tid)
                dt = 0. if previous is None else f['t']-previous['t']
                if past is not None and dt > 1e-6:
                    velocity = (np.asarray(obj['pose'])[:3, 3]-np.asarray(past['pose'])[:3, 3])/dt
                    speed = float(np.linalg.norm(velocity[:2]))
                else:
                    # Current and prior measured label poses, never a future ego trajectory.
                    p = next((v for v in evidence.world.objects(max(evidence.world.times[0], f['t']-.1)) if v['track_id']==tid), obj)
                    speed = float(np.linalg.norm(np.asarray(obj['pose'])[:2, 3]-np.asarray(p['pose'])[:2, 3])/.1)
            objects.append([indices[tid], *view.pose(obj['pose']), round(float(speed), 6), obj.get('source')=='reactive_IDM'])
        boundary = evidence.boundary_polygon(box_corners(box(T)))
        frames.append(dict(t=round(f['t'], 7), ego=view.pose(T)+[round(f['speed'], 6)],
                           road=boundary,
                           ego_corners=corners, objects=objects, decision=f['decision']))
        previous = f
    decisions = []
    base = episode.get('source_dir', RAW/'closed_loop/formal_r1'/key)
    from pathlib import Path
    base = Path(base)
    for i, d in enumerate(reconstructed['decisions']):
        f = episode['rows'][i]
        future = []
        errors = []
        for j, p in enumerate(d['plan_world']):
            target = d['t']+.5*(j+1)
            if target > reconstructed['frames'][-1]['t']+1e-7:
                break
            nearest = min(reconstructed['frames'], key=lambda a: abs(a['t']-target))
            if abs(nearest['t']-target) < 1e-6:
                future.append(nearest['T'][:2, 3])
                errors.append(float(np.linalg.norm(nearest['T'][:2, 3]-p)))
        road = f['road']
        decisions.append(dict(t=d['t'], origin=view.xy(np.asarray(f['ego_pose_world'])[:2, 3]),
            plan=view.xy(d['plan_world']), actual_future=view.xy(future) if future else [],
            tracking_errors_m=errors, first_execution_error_m=errors[0] if errors else None,
            future_comparison='first point: committed .5s action; later points: actual receding-horizon outcome',
            control=d['control'], road=road, perception=d['perception'],
            detector_count=d['detector_count'], detector_score=d['detector_score'],
            camera={name: os.path.relpath(base/f'{i:03}_{name}.png', OUT).replace('\\', '/')
                    for name in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']}))
    contacts = []
    for value in reconstructed['contacts']:
        contacts.append(dict(value, ego_box=view.xy(value['ego_box_corners_world']),
            static_points=view.xy(value['static_points_world']) if value['static_points_world'] else [],
            context_points=view.xy(value['context_points_world']),
            dynamic_boxes=[dict(v, corners=view.xy(v['corners_world'])) for v in value['dynamic_objects']]))
    return dict(id=key.replace('/', '_'), title=' / '.join(key.split('/')), kind='recorded_model_closed_loop',
        backend=episode['backend'], model=episode['model'], traffic=episode['traffic'], scenario=episode['case'],
        variant='记录的模型闭环', comparison_group='/'.join(key.split('/')[:3]),
        source=str(base/'episode.json'), actors=[actors[k] for k in ids], frames=frames, decisions=decisions,
        contacts=contacts, official_score=episode.get('score'),
        metrics=dict(duration_s=episode['duration_s'], end_reason=episode['end_reason'],
            executed_contacts=len(contacts), min_known_drivable_ratio=min(r['road']['known_drivable_footprint_ratio'] for r in frames),
            archived_decision_min_known_drivable_ratio=min(r['road']['known_drivable_footprint_ratio'] for r in episode['rows']),
            road_edge_contact_samples=sum(r['road']['road_edge_contact'] for r in frames),
            boundary_metric='continuous .05s body projection; exact map polygons and edges',
            max_reconstruction_pose_error=max(v['ego_pose_error'] for v in reconstructed['checks']),
            max_reconstruction_actor_error=max(v['actor_pose_error'] for v in reconstructed['checks'])),
        ego_geometry=dict(dimensions=[5.224, 2.05, 1.8], center_offset=[1.458, 0, .9], source='nominal ego proxy, unchanged'),
        perception_capture='not archived; detection count retained; new GPU entry captures real boxes')
