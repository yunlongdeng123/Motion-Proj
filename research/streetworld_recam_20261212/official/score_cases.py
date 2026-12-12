"""Score world trajectories with unmodified StreetWorld MetricCalculator.

Adapt only the observations and event labels. Initial pose is a handoff anchor.
Input positions are vehicle centers in world coordinates, headings in radians,
and controlled vehicle speeds at their rear axles. NPC velocity is rotated to
the actor frame without prior subtraction, matching SurroundingObservation.
"""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point
from streetworld.misc.metric_calculator import MetricCalculator


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def angle_rate(v, old, dt):
    return 0. if old is None else math.remainder(v['yaw']-old['yaw'], 2*math.pi) / dt


def vec(v):
    return np.array([v['x'], v['y'], v.get('z',0.)], dtype=np.float64)


def velocity(v, old, dt, rear_distance=0.):
    c, s = math.cos(v['yaw']), math.sin(v['yaw'])
    lateral = rear_distance*angle_rate(v, old, dt)
    return np.array([v['v']*c-lateral*s, v['v']*s+lateral*c, 0.], dtype=np.float64)


def score(case, with_trace=False):
    route = np.array(case['route_xy'], dtype=np.float64)[:, :2]
    dt = float(case['dt_s'])
    assert len(case['states']) > 1 and abs(dt-.1) < 1e-8
    speed_limit = 80./3.6
    calc = MetricCalculator()
    calc.reset(route, speed_limit, warmup_step=0)
    rows, last_ego, last_velocity, last_others = [], None, None, {}
    reference_route = LineString(route)
    for index, row in enumerate(case['states']):
        ego = row['ego']
        t = row['t_s']
        assert abs(t-index*dt) < 1e-6
        heading = float(ego['yaw'])
        c, s = math.cos(heading), math.sin(heading)
        w2a = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
        vel = velocity(ego,last_ego,dt,1.458)
        accel = np.zeros(3) if last_velocity is None else (vel-last_velocity)/dt
        rate = angle_rate(ego,last_ego,dt)
        if 'road' in row:
            assert bool(row['on_lane']) == (float(row['road']['lane_center_distance_m']) <= 2.25)
        states = dict(ego_pos=vec(ego),ego_rot=[0.,0.,heading],linear_velocity=vel,
                      accelerate=accel,angular_velocity=[0.,0.,rate],
                      current_lane=True if row['on_lane'] else None)
        nearby = {}
        min_ttc = math.inf
        for v in row['agents']:
            name = str(v['id'])
            assert name not in nearby
            rear_distance = .27*v['length'] if name in row.get('controlled',[]) else 0.
            obj_velocity = velocity(v,last_others.get(name),dt,rear_distance)
            dr = vec(v)-vec(ego)
            nearby[name] = dict(position=w2a @ dr,velocity=w2a @ obj_velocity)
            # Independent check in world coordinates using squared radial distance.
            dist2 = np.dot(dr[:2],dr[:2])
            approach = np.dot(dr[:2],(vel-obj_velocity)[:2])
            if dist2 < 1e-6:
                min_ttc = 0.
            elif approach > 1e-3*math.sqrt(dist2):
                min_ttc = min(min_ttc,dist2/approach)
        obs = dict(states=states,surrounding=nearby)
        label = dict(reason='crash_object' if row['collision'] else 'alive',episode_length=index,
                     relative_timestamp=round(t*1e6))
        calc.update(obs,label)
        actual_ttc = calc._compute_min_ttc(obs)
        if actual_ttc is None:
            assert math.isinf(min_ttc)
        else:
            assert math.isclose(min_ttc,float(actual_ttc),rel_tol=1.e-8,abs_tol=1.e-8)
        progress = reference_route.project(Point(ego['x'],ego['y']))
        assert abs(progress-calc.route_progress) < 1.e-6
        rows.append(dict(t_s=t, route_progress_m=progress, on_lane=bool(row['on_lane']),
                         collision=bool(row['collision']), ttc_s=None if math.isinf(min_ttc) else float(min_ttc),
                         acceleration_m_s2=float(math.hypot(*accel[:2])),yaw_rate_rad_s=rate,
                         objects=len(nearby)))
        last_others = {str(v['id']):v for v in row['agents']}
        last_ego, last_velocity = ego,vel
    metrics = {k:float(x) for k,x in calc.finalize().items()}
    first, last = rows[0], rows[-1]
    evaluated=rows[1:]
    delta = last['route_progress_m'] - first['route_progress_m']
    remaining = reference_route.length - first['route_progress_m']
    assert remaining > 0.
    checks = dict(NC=float(not any(r['collision'] for r in evaluated)),
                  DAC=sum(r['on_lane'] for r in evaluated)/len(evaluated),
                  TTC=sum(r['ttc_s'] is None or r['ttc_s']>=5. for r in evaluated)/len(evaluated),
                  COM=sum(r['acceleration_m_s2']<=2. and abs(r['yaw_rate_rad_s'])<=.5 for r in evaluated)/len(evaluated),
                  RC=min(1.,max(0.,delta/remaining)),RE=delta/((last['t_s']-first['t_s'])*speed_limit))
    err = max(abs(v-checks[k]) for k,v in metrics.items())
    assert err<1e-8 and np.isfinite(list(metrics.values())).all()
    result = dict(case_id=case['case_id'], eval_steps=calc.eval_steps, observations=len(rows), metrics=metrics,
                  object_observations=sum(r['objects'] for r in evaluated), ref_length_m=reference_route.length,
                  start_progress_m=first['route_progress_m'], end_progress_m=last['route_progress_m'],
                  elapsed_s=last['t_s']-first['t_s'], first_collision_s=next((r['t_s'] for r in evaluated if r['collision']),None),
                  min_ttc_s=min((r['ttc_s'] for r in evaluated if r['ttc_s'] is not None),default=None),
                  independent_max_abs_error=err)
    if with_trace:
        result['trace'] = rows
    return result


def self_test():
    # Rotated and translated pair. Lead is stationary, center distance is 32 m
    # initially, 30 m at handoff+0.2 s. Collision and lane flags are intentionally
    # injected at one step to exercise the mapping, not inferred from these poses.
    for theta in (0., .4, 1.57, -2.9):
        c, s = math.cos(theta), math.sin(theta)
        def point(d):
            return [1000.+c*d, -500.+s*d]
        states = []
        for i in range(6):
            ego = dict(id='ego',x=point(i)[0],y=point(i)[1],yaw=theta,v=10.)
            lead = dict(id='lead',x=point(32)[0],y=point(32)[1],yaw=theta,v=0.)
            states.append(dict(t_s=i*.1,ego=ego,agents=[lead],collision=(i==4),on_lane=i!=5))
        r=score(dict(case_id='test',dt_s=.1,route_xy=[point(0),point(10)],states=states))
        assert np.allclose(list(r['metrics'].values()),[0.,.8,0.,1.,.5,.45])
        assert math.isclose(r['min_ttc_s'],2.7)
        for row in states:
            row.update(agents=[],collision=False)
        r=score(dict(case_id='test',dt_s=.1,route_xy=[point(0),point(10)],states=states))
        assert np.allclose(list(r['metrics'].values()),[1.,.8,1.,1.,.5,.45])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--trace',action='store_true')
    args=parser.parse_args()
    self_test()
    print('8 coordinate, collision, lane, TTC and trajectory tests passed')
    if not args.cases:
        return
    entries = {}
    for path in sorted(args.cases.glob('*.json')):
        obj = json.loads(path.read_text())
        if 'states' not in obj or 'case_id' not in obj:
            continue
        result = score(obj,args.trace)
        assert result['case_id'] not in entries
        result.update(file=path.name,sha256=sha(path))
        entries[result['case_id']] = result
        print(result['case_id'],result['eval_steps'],result['metrics'])
    assert entries
    document = dict(implementation='streetworld.misc.metric_calculator.MetricCalculator',
                    calculator_sha256=sha(inspect.getfile(MetricCalculator)), adapter_sha256=sha(__file__),
                    first_frame='anchor only', actor_center_offset_m=1.458, max_kmh=80.,
                    lane_max_distance_m=2.25, comfort_max_acceleration_m_s2=2.,
                    comfort_max_abs_yaw_rate_rad_s=.5, ttc_s=5.,
                    first_derivatives='backward 0.1 s finite difference, zero initial angular rate',
                    velocity_frame='Controlled speed at rear axle, other tracks projected along heading',
                    collision_source='Input collision flag mapped to generic StreetWorld crash_object',
                    case_count=len(entries),cases=entries)
    if args.output:
        with args.output.open('x') as f:
            f.write(json.dumps(document,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
