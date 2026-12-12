"""Aggregate outcomes only after validating trajectory and sensor provenance."""
from pathlib import Path
import hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
gate=read(ROOT/'online_gate.json')
assert gate['validator'] and gate['seconds']>=600
results={}
for offline in (True,False):
    w=ROOT.parent/'wosac'/('cases' if offline else 'cases_live')
    base=read(w/'vision_summary.json')
    for name in ('native17','rgb17','native_guard17','rgb_guard17'):
        key=name if offline else 'live_'+name
        dst=ROOT/key
        s=read(dst/'sample.json')
        assert s['replayed_triplets']==40 and s['unique_float32']==32 and s['detector_frames']==2600
        assert sha(dst/'events.json')==s['events_sha']
        p=w/'vision'/key
        x=read(p/'score.json')
        assert x['validator_pass'] and x['vision_audit']['equal_float32'] and x['vision_audit']['sampler_sha']==sha(dst/'sample.json')
        assert x['rollouts_sha']==base[key]['rollouts_sha']
        row=dict(base[key],noise_sha=s['noise_sha'],input_sha=s['input_sha'],duration_s=s['elapsed_s'],frames=s['detector_frames'],
            median_end_x=np.median([v['x'] for v in s['samples']]),replays=s['replayed_triplets'],
            signed_depth_error=None,failed_frames=sum(v['degraded'] for v in s['samples']),npc=x['vision_audit']['npc_step_count'])
        if not offline:assert gate['config']['code']==s['code_sha']
        else:
            fill=[v['front_fill'] for q in read(dst/'events.json') for v in q]
            row['front_fill_p95']=float(np.percentile(fill,95));row['front_fill_peak']=max(fill)
        results[key]=row
assert len({r['noise_sha'] for r in results.values()})==len({r['input_sha'] for r in results.values()})==1
out=dict(results=results,smoke=dict(seed=113,elapsed_s=gate['seconds'],frames=2600,verified=True),
    paired=True,gate=sha(ROOT/'online_gate.json'),audit=sha(Path(__file__)))
(ROOT/'joint_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
for k,r in results.items():print(k,r['realism'],r['minADE_m'],r['ego_collision_n'])
