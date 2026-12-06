"""Same current-state traffic probe used by the GPU entry, on the real scene map."""
import copy

import numpy as np

from .common import RAW, legacy, read
from .dynamics import advance, box
from .evidence import EvidenceWorld, interpolate_pose
from .replay import View, package_replay
from .traffic import TrafficV2


def run(brake):
    from . import live
    evidence = EvidenceWorld()
    world = evidence.world
    traffic = TrafficV2(world, 3.4, 'reactive')
    mapping = read(RAW/'data/actor_mapping.json')['owner_to_track']
    supported = set.intersection(*[set(o['track_id'] for o in world.objects(t)) for t in [3.4, 9.4]])
    traffic.agents = {k: v for k, v in traffic.agents.items() if k in set(mapping.values()) & supported}
    previous = live.ALIGN_REMOTE
    try:
        live.ALIGN_REMOTE = RAW
        fixture = live.place_follower(traffic, world, 3.4)
    finally:
        live.ALIGN_REMOTE = previous
    T = world.ego_pose(3.4)
    initial = T.copy()
    speed = fixture['speed_mps']
    frames, rows, decisions, contacts = [], [], [], []
    physics, _ = legacy()
    follower = next(o for o in traffic.objects() if o['track_id']==fixture['track_id'])
    initial_overlaps = [o['track_id'] for o in traffic.objects() if o['track_id']!=fixture['track_id'] and o['type'] in [1,2,4] and physics.obb_overlap(follower, o)]
    assert not initial_overlaps, initial_overlaps
    first = None
    i = 0
    for i in range(120):
        elapsed = i*.05
        t = 3.4+elapsed
        accel = -3. if brake and elapsed>=1.5 else 0.
        objects = copy.deepcopy(traffic.objects())
        if i % 10 == 0:
            plan, futureT, fv = [], np.eye(4), speed
            for sub in range(60):
                a = -3. if brake and elapsed+sub*.05>=1.5 else 0.
                futureT, fv = advance(futureT, fv, a, 0.)
                if sub % 10 == 9:
                    plan.append(futureT[:2, 3].copy())
            plan = np.asarray(plan)
            control = dict(accel=accel, steer=0.)
            row = dict(step=len(rows), time_s=t, ego_pose_world=T.copy(), speed_mps=speed,
                objects=objects, road=world.road(box(T), t), control=control,
                policy=dict(trajectory_flu_m=plan.tolist(), inference_s=0.))
            rows.append(row)
            decisions.append(dict(t=t, raw_plan=plan, plan_world=plan @ T[:2, :2].T+T[:2, 3],
                control=control, inference_s=0., detector_count=None, detector_score=None,
                perception=dict(available=False, reason='scene-map current-state CPU action probe')))
        frames.append(dict(t=t, T=T.copy(), speed=speed, objects=objects, decision=len(rows)-1))
        nxt, vn = advance(T, speed, accel, 0.)
        traffic.step(.05, dict(box(nxt), speed=vn))
        target = {o['track_id']:o for o in traffic.objects()}
        def at(tt):
            q=float(np.clip((tt-t)/.05, 0., 1.))
            return [dict(o, pose=interpolate_pose(o['pose'], target.get(o['track_id'], o)['pose'], q)) for o in objects]
        hit = world.swept_collision(box(T), box(nxt), t, t+.05, at)
        if hit['collision']:
            q = float(np.clip((hit['time_s']-t)/.05, 0., 1.))
            impact = interpolate_pose(T, nxt, q)
            event = evidence.explain(impact, hit['time_s'], at(hit['time_s']))
            event['recorded_contact'] = hit
            contacts.append(event)
            frames.append(dict(t=hit['time_s'], T=impact, speed=speed+(vn-speed)*q, objects=at(hit['time_s']), decision=len(rows)-1))
            first = hit
        T, speed = nxt, vn
        if first:
            break
    duration=(i+1)*.05
    frames.append(dict(t=3.4+duration,T=T.copy(),speed=speed,objects=copy.deepcopy(traffic.objects()),decision=len(rows)-1))
    ordered={round(f['t'],8):f for f in frames}
    e=dict(model='scripted_ego',backend='scene065_probe',traffic='reactive',case='follow_brake' if brake else 'follow_cruise',
        start_s=3.4,duration_s=duration,rows=rows,end_reason='physical_collision' if first else 'probe_horizon',score=None)
    restored=dict(frames=[ordered[k] for k in sorted(ordered)],decisions=decisions,contacts=contacts,
        checks=[dict(ego_pose_error=0.,actor_pose_error=0.)],episode=e)
    c=package_replay('scene_probe_'+e['case'],restored,evidence,View(initial))
    c.update(kind='scene_cpu_mechanism', map_id='waymo065',
             comparison_group='scene065_follow_current_state', variant='实景 CPU 自车制动' if brake else '实景 CPU 自车匀速',
             title='scene-065 / A9 后方跟车 / '+('制动' if brake else '匀速'),
             source='real measured map/track sizes; same placement and current-state controller as GPU handoff; no image inference',
             events=[], fixture=fixture)
    for d in c['decisions']:
        d['camera']={}
        d['planning_source']='explicit scripted action probe on real map'
    return c, traffic.events


def suite():
    left, a=run(False)
    right, b=run(True)
    tid=left['fixture']['track_id']
    A={round(v['t'],7):v for v in a if v['track_id']==tid}
    B={round(v['t'],7):v for v in b if v['track_id']==tid}
    common=sorted(A.keys() & B.keys())
    first=next((t for t in common if abs(A[t]['accel']-B[t]['accel'])>.05),None)
    assert first is not None
    states=[]
    for x,y in zip(left['frames'],right['frames']):
        if abs(x['t']-y['t'])>1e-6:
            break
        p=next(v for v in x['objects'] if left['actors'][v[0]]['id']==tid)
        q=next(v for v in y['objects'] if right['actors'][v[0]]['id']==tid)
        states.append(float(np.linalg.norm(np.array(p[1:3])-np.array(q[1:3]))))
    result=dict(source='scene-065 current-state CPU paired action probe', first_response_time_s=first-3.4,
        intervention_time_s=1.5, max_npc_response_m=max(states),
        ego_as_leader_events=sum(v['leader']=='ego' for v in b if v['track_id']==tid),
        baseline_duration_s=left['metrics']['duration_s'],brake_duration_s=right['metrics']['duration_s'],
        baseline_contacts=len(left['contacts']),brake_contacts=len(right['contacts']))
    assert result['first_response_time_s']>=1.5-1e-6 and result['max_npc_response_m']>.01
    for c in [left,right]:
        c['metrics']['paired_response']=result
        c['events']=[dict(t=first-3.4,type='scene065_NPC_first_response',track_id=tid)]
    return [left,right],result
