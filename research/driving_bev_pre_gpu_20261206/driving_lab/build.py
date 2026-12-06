"""Build the trajectory-first viewer and a machine-readable CPU readiness report."""
import json
import shutil
import time

import numpy as np
from shapely.geometry import mapping

from .common import OUT, RAW, STAGE, WORKSPACE, read, sha, write
from .evidence import EvidenceWorld
from .fixed_inputs import compare_controller
from .replay import View, package_replay, reconstruct
from .scenarios import mechanism_suite


def slim(value):
    # Bound display size while keeping sub-millimetre metric precision.
    if isinstance(value, float):
        return round(value, 7)
    if isinstance(value, list):
        return [slim(v) for v in value]
    if isinstance(value, dict):
        return {k: slim(v) for k, v in value.items()}
    return value


def save_case(case):
    case = slim(case)
    write(OUT/'cases'/f'{case["id"]}.json', case)
    (OUT/'cases'/f'{case["id"]}.js').write_text('window.DRIVING_CASES=window.DRIVING_CASES||{};window.DRIVING_CASES['+
        json.dumps(case['id'])+']='+json.dumps(case, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+';', encoding='utf-8')
    return {k: case[k] for k in ['id', 'title', 'kind', 'backend', 'model', 'traffic', 'scenario', 'variant', 'comparison_group', 'metrics']}


def road_map(evidence, view):
    from shapely import affinity
    w = evidence.world
    features = []
    for spec in w.data['features']:
        kind = next(k for k in spec if k != 'id')
        shape = spec[kind]
        pts = shape.get('polyline', shape.get('polygon'))
        if not pts:
            continue
        xy = np.asarray(view.xy([[p.get('x', 0), p.get('y', 0)] for p in pts]))
        if (xy.max(0) < [-80, -90]).any() or (xy.min(0) > [140, 90]).any():
            continue
        features.append(dict(id=str(spec['id']), kind=kind, points=xy.tolist(),
                             type=shape.get('type'), source='Waymo HD map geometry'))
    def polygon(poly):
        moved = affinity.translate(poly, xoff=-view.origin[0], yoff=-view.origin[1])
        moved = affinity.rotate(moved, -view.yaw*180/np.pi, origin=(0, 0))
        return mapping(moved)
    return dict(id='waymo065', features=features, known_corridor=polygon(w.known_corridor),
        candidate_corridor=polygon(w.candidate_corridor),
        source_origin_world=view.origin.tolist(), source_world_yaw_rad=float(view.yaw),
        source_sha256=sha(RAW/'data/physics/map_tracks.json.gz'))


def analytic_maps():
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union
    shapes = [('analytic_straight', box(-120, -1.8, 180, 5.4)),
              ('analytic_cross', unary_union([box(-120, -1.8, 180, 1.8),
                 box(-1.8, -60, 1.8, 60), box(23.2, -60, 26.8, 60)]))]
    results = []
    for name, geom in shapes:
        polys = [geom] if geom.geom_type=='Polygon' else geom.geoms
        features = [dict(kind='road_edge', points=list(poly.exterior.coords)) for poly in polys]
        if name=='analytic_straight':
            features.append(dict(kind='road_line', points=[[-120, 1.8], [180, 1.8]]))
        results.append(dict(id=name, features=features, known_corridor=mapping(geom),
                            candidate_corridor=mapping(geom), source='analytic declared exact 3.6m lanes'))
    return results


def main(reuse_recorded=False):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'cases').mkdir(exist_ok=True)
    evidence = EvidenceWorld()
    root = RAW/'closed_loop/formal_r1'
    paths = sorted(root.glob('*/*/*/*/episode.json'))
    assert len(paths) == 72
    first = read(root/'multiview/uniad/reactive/native/episode.json')
    view = View(np.asarray(first['rows'][0]['ego_pose_world']))
    catalog, replay_checks, controller_checks, source_hashes = [], [], [], {}
    previous = read(OUT/'cpu_readiness.json') if reuse_recorded else None
    previous_checks = {v['case']: v for v in previous['replay_checks']} if previous else {}
    cpu_bases = []
    for i, path in enumerate(paths):
        e = read(path)
        e['score'] = read(path.parent/'official_score.json')
        source_hashes[str(path.relative_to(WORKSPACE))] = sha(path)
        key = str(path.parent.relative_to(root)).replace('\\', '/')
        if previous:
            assert previous['source_hashes'][str(path.relative_to(WORKSPACE))] == sha(path)
            packaged = read(OUT/'cases'/(key.replace('/', '_')+'.json'))
            catalog.append({k: packaged[k] for k in ['id', 'title', 'kind', 'backend', 'model', 'traffic', 'scenario', 'variant', 'comparison_group', 'metrics']})
            replay_checks.append(previous_checks[key])
            if e['backend']=='multiview' and e['case']=='native':
                cpu_bases.append((key, reconstruct(e, evidence)))
            continue
        replay = reconstruct(e, evidence)
        packaged = package_replay(key, replay, evidence, view)
        packaged['map_id'] = 'waymo065'
        catalog.append(save_case(packaged))
        replay_checks.append(dict(case=key, sampled_frames=len(replay['frames']),
            max_ego_pose_error=max(v['ego_pose_error'] for v in replay['checks']),
            max_actor_pose_error=max(v['actor_pose_error'] for v in replay['checks']),
            contact_reconstruction_count=len(replay['contacts'])))
        if e['backend']=='multiview' and e['case']=='native':
            cpu_bases.append((key, replay))
        print('ARCHIVED_REPLAY', i+1, '/72', key, flush=True)
    for key, base in cpu_bases:
        members = []
        for version in ['v1', 'v2']:
            replay = compare_controller(base, evidence, version)
            case = package_replay(key, replay, evidence, view)
            case.update(id='cpu_'+case['id']+'_'+version, kind='frozen_plan_cpu_control',
                variant='固定输入 CPU '+version, title=case['title']+' / CPU '+version,
                map_id='waymo065', comparison_group='cpu_'+key.replace('/', '_'),
                source='Original world-frame plans and archived NPC motion held fixed; no new images or policy inference',
                official_score=None)
            errors = []
            for i, dec in enumerate(case['decisions']):
                ctrl = replay['decisions'][i]['cpu_control']
                row = replay['episode']['rows'][i]
                pose = np.asarray(row['ego_pose_world'])
                def world_xy(p):
                    return view.xy(np.asarray(p) @ pose[:2, :2].T+pose[:2, 3])
                dec['reachable_plan'] = world_xy(ctrl['reachable_plan_flu_m'])
                dec['control_forecast'] = world_xy(ctrl['predicted_execution_flu_m'])
                dec['controller_diagnostics'] = ctrl
                dec['camera_reference'] = 'archived original state; not a newly rendered observation'
                errors.append(ctrl['raw_plan_error_m'])
            case['metrics'].pop('max_reconstruction_pose_error', None)
            case['metrics'].pop('max_reconstruction_actor_error', None)
            case['metrics'].update(mean_frozen_plan_forecast_error_m=float(np.mean(errors)),
                mean_committed_point_error_m=float(np.mean([v['first_execution_error_m'] for v in case['decisions'] if v['first_execution_error_m'] is not None])),
                new_policy_forwards=0, horizon_limit='available archived planning decisions only')
            if version == 'v1':
                n = min(len(replay['frames']), len(base['frames']))
                exact = max(float(np.max(abs(a['T']-b['T']))) for a, b in zip(replay['frames'][:n], base['frames'][:n]))
                case['metrics']['v1_recorded_pose_replay_max_error'] = exact
                assert exact < 1e-5, (key, exact)
            catalog.append(save_case(case))
            members.append(dict(version=version, **case['metrics']))
            print('FIXED_PLAN_CPU', key, version, case['metrics'], flush=True)
        controller_checks.append(dict(source=key, members=members))
    mechanisms, mechanism_checks = mechanism_suite()
    for case in mechanisms:
        catalog.append(save_case(case))
    from .scene_probes import suite as real_scene_suite
    scene_cases, scene_check = real_scene_suite()
    for case in scene_cases:
        catalog.append(save_case(case))
    write(OUT/'scene_probe_acceptance.json', scene_check)
    maps = [road_map(evidence, view), *analytic_maps()]
    (OUT/'maps.js').write_text('window.DRIVING_MAPS='+json.dumps(slim(maps), ensure_ascii=False, separators=(',', ':'))+';', encoding='utf-8')
    summary = dict(status='CPU_IMPLEMENTED_GPU_NOT_RUN', recorded_episodes=len(paths),
        cases=len(catalog), fixed_plan_cpu_cases=2*len(cpu_bases), mechanism_cases=len(mechanisms),
        real_scene_mechanism_cases=len(scene_cases), scene_mechanism_check=scene_check,
        replay_checks=replay_checks, controller_comparisons=controller_checks, mechanisms=mechanism_checks,
        new_gpu_forwards=0, reconstruction_changes=0, remote_commands=0, power_actions=0,
        source_hashes=source_hashes, annotation='679f571e-e058-4189-8fc1-be83d64c6dee')
    write(OUT/'cpu_readiness.json', summary)
    write(OUT/'catalog.json', catalog)
    (OUT/'catalog.js').write_text('window.DRIVING_CATALOG='+json.dumps(slim(catalog), ensure_ascii=False, separators=(',', ':'))+';', encoding='utf-8')
    for name in ['index.html', 'viewer.js', 'style.css']:
        shutil.copy2(STAGE/'web'/name, OUT/name)
    if not (OUT/'queue_live.js').exists():
        (OUT/'queue_live.js').write_text('window.DRIVING_QUEUE={};',encoding='utf-8')
    shutil.copy2(STAGE/'gpu_contract.json', OUT/'gpu_contract.json')
    print('CPU_BUILD_COMPLETE', len(catalog), flush=True)
    return summary
