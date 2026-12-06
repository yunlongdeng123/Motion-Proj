"""Paired CPU interaction scenarios with exact analytic road and vehicle geometry."""
import copy
import math

import numpy as np
from shapely.geometry import LineString

from .common import legacy, rigid
from .dynamics import box, planar
from .traffic import TrafficV2


class ScenarioWorld:
    def __init__(self, name):
        self.name = name
        self.times = np.array([0., 30.])
        self.deleted, self.pose_delta = set(), {}
        self.data = dict(features=[])
        self.lanes = [dict(id='straight', line=LineString([[-120, 0], [180, 0]]), length=300.,
                           xyz=np.array([[-120., 0, 0], [180., 0, 0]]),
                           spec=dict(speed_limit_mph=26.843, exit_lanes=[]))]

    def objects(self, t):
        if self.name == 'leader_velocity':
            return [dict(track_id='follower', type=1, dimensions=[4.8, 1.9, 1.6],
                         pose=rigid(-15.+8*(t-1.), 0, .8)),
                    dict(track_id='measured_leader', type=1, dimensions=[4.8, 1.9, 1.6],
                         pose=rigid(10.+8*(t-1.), 0, .8))]
        speed, x = (10., -12.) if self.name == 'cutin' else ((7., -28.) if self.name == 'yield' else (8., -25.))
        return [dict(track_id='follower', type=1, dimensions=[4.8, 1.9, 1.6],
                     pose=rigid(x+speed*(t-1.), 0., .8))]


def scripted_ego(name, treatment, elapsed):
    t = elapsed
    if name == 'follow':
        if treatment and t > 1.5:
            tau = min(t-1.5, 8/3.)
            v, x = max(0., 8-3*tau), 12.+8*tau-1.5*tau*tau
        else:
            v, x = 8., 8*t
        return rigid(x, 0., 0.), v
    if name == 'cutin':
        q = float(np.clip((t-1.)/2., 0., 1.)) if treatment else 0.
        smooth = 10*q**3-15*q**4+6*q**5
        lateral = 3.6*(1-smooth)
        derivative = -3.6*(30*q*q-60*q**3+30*q**4)/2. if 0<q<1 else 0.
        return rigid(10+6*t, lateral, 0., math.atan2(derivative, 6.)), math.hypot(6., derivative)
    if name == 'yield':
        return rigid(0. if treatment else 25., -20+5*t, 0., math.pi/2), 5.
    return rigid(-80.+8*t, 3.6, 0.), 8.


def run_pair(name, treatment, version='v2', duration=8.):
    physics, module = legacy()
    world = ScenarioWorld(name)
    traffic = (TrafficV2 if version == 'v2' else module.Traffic)(world, 1., 'reactive')
    traffic.agents = {k: v for k, v in traffic.agents.items() if k == 'follower'}
    actors = [dict(id='follower', name='跟随车', dimensions=[4.8, 1.9, 1.6], type=1, renderable=False)]
    if name == 'leader_velocity':
        actors.append(dict(id='measured_leader', name='观测前车', dimensions=[4.8, 1.9, 1.6], type=1, renderable=False))
    frames, events = [], []
    min_clearance, contact_count = float('inf'), 0
    previous_accel = 0.
    for i in range(int(duration/.05)+1):
        elapsed = i*.05
        T, speed = scripted_ego(name, treatment, elapsed)
        objects = traffic.objects()
        poses = []
        for j, actor in enumerate(actors):
            obj = next(v for v in objects if v['track_id'] == actor['id'])
            v = traffic.agents[actor['id']]['speed'] if actor['id'] in traffic.agents else 8.
            poses.append([j, *planar(obj['pose']), v, actor['id'] in traffic.agents])
            clearance = physics.footprint(box(T)).distance(physics.footprint(obj))
            min_clearance = min(min_clearance, clearance)
            contact_count += int(physics.obb_overlap(box(T), obj))
        ebox = box(T)
        corners = physics.corners(ebox)[:, :2]
        from scipy.spatial import ConvexHull
        polygon = corners[ConvexHull(corners).vertices].tolist()
        plan = [(T[:3, 3]+T[:3, 0]*speed*.5*j)[:2].tolist() for j in range(1, 7)]
        frames.append(dict(t=elapsed, ego=planar(T)+[speed], ego_corners=polygon,
                           objects=poses, decision=i))
        if i == int(duration/.05):
            break
        nextT, next_speed = scripted_ego(name, treatment, elapsed+.05)
        traffic.step(.05, dict(box(nextT), speed=next_speed))
        event = traffic.events[-1]
        if event.get('leader') == 'ego' or event.get('cause') == 'ego_priority_conflict':
            if not events or events[-1]['type'] != event.get('cause', 'ego_leading_vehicle'):
                events.append(dict(t=elapsed, type=event.get('cause', 'ego_leading_vehicle'),
                                   track_id='follower', accel=event['accel'], gap=event['gap']))
        previous_accel = event['accel']
    decisions = []
    for f in frames:
        T, speed = scripted_ego(name, treatment, f['t'])
        plans = [scripted_ego(name, treatment, f['t']+.5*j)[0][:2, 3].tolist() for j in range(1, 7)]
        actual = [plans[j] for j in range(6) if f['t']+.5*(j+1)<=duration+1e-7]
        decisions.append(dict(t=f['t'], origin=f['ego'][:2], plan=plans,
            actual_future=actual, tracking_errors_m=[0.]*len(actual), first_execution_error_m=0. if actual else None,
            planning_source='analytic scripted route; not a learned driving model', control=dict(accel=0., steer=0.),
            perception=dict(available=False, reason='analytic_cpu_scenario'), camera={}, road={}))
    title = {'follow':'同车道跟车制动', 'cutin':'自车切入', 'yield':'交叉冲突让行', 'leader_velocity':'观测前车速度修正'}[name]
    variant = ('自车干预' if treatment else '无自车干预') if name != 'leader_velocity' else ('IDM v2 当前速度' if version=='v2' else 'IDM v1 零速回退')
    nameid = f'mechanism_{name}_{version}_{int(treatment)}'
    return dict(id=nameid, title=title+' / '+variant, kind='analytic_cpu_mechanism',
        backend='analytic', model='scripted_ego', traffic='IDM '+version, scenario=name,
        variant=variant, comparison_group='mechanism_'+name,
        actors=actors, frames=frames, decisions=decisions, contacts=[], official_score=None,
        map_id='analytic_cross' if name=='yield' else 'analytic_straight',
        events=events, traffic_events=traffic.events,
        metrics=dict(duration_s=duration, contact_samples=contact_count, minimum_clearance_m=min_clearance,
                     minimum_recorded_following_gap_m=min((v['gap'] for v in traffic.events if v['gap'] is not None), default=None),
                     minimum_npc_accel_mps2=min(v['accel'] for v in traffic.events),
                     final_npc_speed_mps=traffic.agents['follower']['speed']),
        ego_geometry=dict(dimensions=[5.224, 2.05, 1.8], center_offset=[1.458, 0, .9], source='declared nominal proxy'),
        source='analytic controlled scenario; no image policy or scene reconstruction')


def mechanism_suite():
    cases, checks = [], []
    for name in ['follow', 'cutin', 'yield']:
        left, right = run_pair(name, False), run_pair(name, True)
        delta = []
        accel_delta = []
        for a, b in zip(left['frames'], right['frames']):
            delta.append(float(np.linalg.norm(np.array(a['objects'][0][1:3])-np.array(b['objects'][0][1:3]))))
        for a, b in zip(left['traffic_events'], right['traffic_events']):
            accel_delta.append(abs(a['accel']-b['accel']))
        first = next((i*.05 for i, d in enumerate(accel_delta) if d > .05), None)
        result = dict(name=name, max_npc_response_m=max(delta), first_response_time_s=first,
                      intervention_time_s=1.5 if name=='follow' else (1. if name=='cutin' else 0.),
                      maximum_acceleration_difference_mps2=max(accel_delta),
                      treated_contact_samples=right['metrics']['contact_samples'])
        assert result['max_npc_response_m'] > .1 and first is not None, result
        for c in [left, right]:
            c['metrics']['paired_response'] = result
            c.pop('traffic_events')
        cases.extend([left, right])
        checks.append(result)
    before = run_pair('leader_velocity', False, 'v1', 5.)
    after = run_pair('leader_velocity', False, 'v2', 5.)
    fix = dict(name='replay_leader_current_speed', v1_first_accel=before['traffic_events'][0]['accel'],
               v2_first_accel=after['traffic_events'][0]['accel'])
    assert fix['v2_first_accel'] > fix['v1_first_accel']+1., fix
    for c in [before, after]:
        c.pop('traffic_events')
    cases.extend([before, after])
    checks.append(fix)
    return cases, checks
