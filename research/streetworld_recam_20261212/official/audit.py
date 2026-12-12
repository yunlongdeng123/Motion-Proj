"""Verify all lightweight receipts against remote source and physics traces."""
from collections import Counter
from hashlib import sha256
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parent
UPSTREAM='https://github.com/zju3dv/StreetWorld'
REV='73846ed44eadf3767f59d4fd08a7e6ef86f91d0b'


def load(name):
    return json.loads((ROOT/name).read_text())


def sha(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()


def git(sub,*args):
    return subprocess.check_output(['git','-C',str(ROOT/'repo'/sub),*args],text=True).strip()


def native():
    records, raw, results = {},{},{}
    for name in ('replay','trajectory','idm'):
        folder=Path('native02')/name
        r=load(folder/'receipt.json')
        assert sha(folder/'frames.json')==r['frames_sha256'] and sha('run_native.py')==r['runner_sha256']
        f=raw[name]=load(folder/'frames.json')
        trace=r.pop('trace')
        assert len(f)==len(trace)==r['scene_updates']==197
        assert all({k:v for k,v in frame.items() if k!='objects'}==row for frame,row in zip(f,trace))
        assert all(row['t_us']==i*100000 for i,row in enumerate(trace))
        assert r['reason']=='arrive_dest' and r['physics_steps']==5*r['decisions']==980
        assert r['rgb_requests']==0 and r['configured_participants']==17
        # On terminal disposal the original AgentManager returns the previous observation.
        assert trace[-1]['pos']==trace[-2]['pos']
        records[name]=r
    for name in ('trajectory','idm'):
        shared, shifts, ego = [], [], []
        for i,(a,b) in enumerate(zip(raw['replay'],raw[name])):
            ids=sorted(set(a['objects'])&set(b['objects']))
            shared.append(len(ids))
            shifts.extend(math.dist(a['objects'][k][:2],b['objects'][k][:2]) for k in ids)
            ego.append(math.dist(a['pos'][:2],b['pos'][:2]))
        results[name]=dict(shared_object_samples=sum(shared),max_object_delta_m=max(shifts),
                           max_actor_delta_m=max(ego), changed_object_samples=sum(s>1.e-5 for s in shifts))
        assert max(shifts)>0
    return dict(runs=records,paired_to_replay=results,decisions=588,physics_steps=2940,
                terminal_policy='Upstream retains the previous actor observation on disposal',
                control='ExpertILQRPolicy, 30 target points, trajectory/control dt 100 ms',
                environment='Unmodified ScenarioEnv + Bullet. No RGB requests. Read-only traffic metadata adapter.')


def bullet():
    entries={k:load(f'bullet03/{k}/receipt.json') for k in ('recam','brake','blind','repeat')}
    original, repeated = entries['recam'].copy(),entries.pop('repeat').copy()
    for r in (original,repeated):
        del r['elapsed_s']
    assert original==repeated
    summary={}
    for key,r in entries.items():
        assert r['source_hashes']['run_recam_bullet.py']==sha('run_recam_bullet.py')
        assert r['source_hashes']['bridge.py']==sha('bridge.py')
        assert r['physics_steps']==r['decisions']*5
        policy_counts=Counter(r['actual_policies'].values())
        assert policy_counts==dict(EnvInputPolicy=1,TrajectoryIDMPolicy=3,ReplayPolicy=27)
        assert r['finite_static_replay_lifetimes']==['T24']
        source=load('../loop/r1/cases/recam.json')['states']
        for i,row in enumerate(r['trace']):
            assert row['raw']==70+i and row['roster']==source[i]['roster']
            assert row['bullet_bodies']==len(row['roster'])+2
            assert not row['roster_difference'] and len(row['views'])==3
            assert 'A9' in row['roster']
            if key=='blind':
                assert row['supplied']==[]
            else:
                assert sorted(row['supplied'])==row['detections']
        details={k:r[k] for k in ('decisions','physics_steps','sensor_calls','camera_images','scene_updates','reason','elapsed_s')}
        summary[key]=dict(**details,policies=policy_counts,
            input_sha256=sha(f'bullet03/{key}/receipt.json'),
            npc_body_checks=sum(len(t['roster']) for t in r['trace']),
            min_npc=min(len(t['roster']) for t in r['trace']),max_npc=max(len(t['roster']) for t in r['trace']),
            A9_matched_steps=sum('A9' in t['detections'] for t in r['trace']),
            A9_supplied_steps=sum('A9' in t['supplied'] for t in r['trace']),
            final_crash_ids=sorted(k for k,v in r['end_states'].items() if v.startswith('crash')),
            mean_fill_fraction=sum(v['fill'] for s in r['trace'] for v in s['views'])/r['decisions']/3,
            min_control_input_center_distance_A9_m=min(math.dist(t['ego'][:2],t['controlled']['A9'][:2]) for t in r['trace']))
    assert summary['blind']['final_crash_ids']==['A9','actor']
    assert all(not summary[k]['final_crash_ids'] for k in ('recam','brake'))
    assert summary['blind']['decisions']==21
    differences={}
    for key in ('blind','brake'):
        pairs=list(zip(entries['recam']['trace'],entries[key]['trace']))
        assert all(a['roster']==b['roster'] for a,b in pairs)
        positions=[math.dist(a['controlled']['rear'][:2],b['controlled']['rear'][:2]) for a,b in pairs]
        ego=[math.dist(a['ego'][:2],b['ego'][:2]) for a,b in pairs]
        equal_rgb=[a['rgb_sha']==b['rgb_sha'] for a,b in pairs]
        if key=='brake':
            assert all(a==b for a,b in pairs[:15]) and all(equal_rgb[:16])
            assert all(v==0 for v in positions[:17]) and positions[17]>0
        assert pairs[0][0]['ego']==pairs[0][1]['ego'] and pairs[0][0]['controlled']==pairs[0][1]['controlled']
        assert equal_rgb[0]
        differences[key]=dict(shared_steps=len(pairs),identical_rosters=len(pairs),
             identical_rgb_steps=sum(equal_rgb),first_distinct_rgb_s=equal_rgb.index(False)/10,
             first_actor_delta_s=next(i/10 for i,d in enumerate(ego) if d>1.e-6),
             first_rear_delta_s=next(i/10 for i,d in enumerate(positions) if d>1.e-6),
             max_rear_displacement_delta_m=max(positions),max_actor_displacement_delta_m=max(ego))
    return dict(runs=summary,paired_to_recam=differences,cold_repeat_identical=True,
                repeat_receipt_sha256=sha('bullet03/repeat/receipt.json'),repeat_extra_decisions=80,
                body_verification='Before every control action, each logged ID has an attached Bullet body',
                models='Three reactive cars plus a visually gated actor. Other traffic follows ReplayPolicy.',
                scene='No mesh. Single plane plus Waymo XY lane queries. Preserve kinematic elevations.',
                controller='Three ReCam RGB-D warps, SSDlite and box association. Actor uses matched world geometry.',
                static_replay_lifetime=['T24'],
                scoring='Control route extends beyond the logged segment. RC and RE are not comparable to R1.',
                **{k:sum(x[k] for x in summary.values()) for k in ('decisions','physics_steps','npc_body_checks','camera_images','sensor_calls')})


def main():
    heads={name:git(path,'rev-parse','HEAD') for name,path in
           [('StreetWorld','.'),('trajdata','submodules/trajdata'),('st-renderer','submodules/st-renderer')]}
    assert heads=={'StreetWorld':REV,'trajdata':'5ce3b86e1442ca216584b2c89e244d210a407edb',
                   'st-renderer':'457559622c7451c11e5e16ea73195da56481013b'}
    for path in ('.','submodules/trajdata','submodules/st-renderer'):
        assert not git(path,'status','--porcelain')
    files=['examples/drive_expert_ilqr.py','engine/physics_world.py','engine/collision_callback.py',
           'envs/scenario_env.py','envs/base_env.py','manager/agent_manager.py','manager/scenario_data_manager.py',
           'objects/vehicle/base_vehicle.py','objects/vehicle/vehicle_type.py','obs/assembly_obs.py',
           'obs/surrounding_obs.py','policy/trajectory_idm_policy.py','policy/idm_policy.py','policy/replay_policy.py',
           'policy/expert_ilqr_policy.py','misc/metric_calculator.py','misc/reward_calculator.py']
    sources={f:sha('repo/streetworld/'+f) for f in files}
    pair=load('pair.json')
    assert pair['script_sha256']==sha('native_pair.py') and pair['repeat_identical']
    scores=load('loop_metrics_r1.json')
    assert scores['calculator_sha256']==sources['misc/metric_calculator.py']
    assert scores['adapter_sha256']==sha('score_cases.py') and scores['case_count']==6
    for r in scores['cases'].values():
        assert r['sha256']==sha('../loop/r1/cases/'+r['file']) and r['independent_max_abs_error']<1.e-8
    meta=load('data/metadata_receipt.json')
    assert meta['metadata_only_npz_sha256']==sha('data/0001.npz') and meta['map_sha256']==sha('data/map_cache.npz')
    summary=dict(upstream=UPSTREAM,project='https://zju3dv.github.io/StreetWorld/',heads=heads,
                 dataset='https://huggingface.co/datasets/lvchangfu/streetworld-benchmark',dataset_rev=meta['revision'],
                 upstream_clean=True,upstream_sha256=sources,cpu_python=platform.python_version(),
                 runtime={name:metadata.version(name) for name in ('Panda3D','torch','torchvision','gymnasium',
                 'numpy','scipy','shapely','opencv-python-headless','scikit-learn','pandas','protobuf','matplotlib')},
                 scripts={p.name:sha(p.name) for p in ROOT.glob('*.py')},
                 native=native(),bullet=bullet(),
                 synthetic={k:v['summary'] for k,v in pair['cases'].items()},synthetic_repeat_identical=True,
                 r1_metrics_sha256=sha('loop_metrics_r1.json'), r1_eval_steps=sum(x['eval_steps'] for x in scores['cases'].values()),
                 r1_max_error=max(x['independent_max_abs_error'] for x in scores['cases'].values()),
                 diagnostics=['Gymnasium 1.4.0 failed on Python 3.10.8. Used 0.29.1.',
                 'Three-step native smoke passed. Three initial receipts failed after terminal disposal. Read max speed at reset, re-ran.',
                 'Two-car 18 m spacing ended the replay branch before the horizon. Used 30 m to measure interaction before contact.',
                 'Four-step scene-065 smoke flattened two elevated playback actors. Kept measured replay elevations.',
                 'First 181 decisions left T24 active after its last sample. Enabled ReplayPolicy retirement and repeated all three.',
                 'Upstream Bullet teardown warnings retained. Body membership validated at decision times in the final three episodes.',
                 'Upstream NPC randomness is not completely seeded. Only explicit replay checks are labelled identical.'],
                 gpu_compute=False,power_actions=0,training_updates=0)
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary['bullet'],indent=2))
    print('Audit passed',sha('summary.json'))


if __name__=='__main__':
    main()
