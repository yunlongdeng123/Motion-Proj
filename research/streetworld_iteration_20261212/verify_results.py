"""Run python -B verify_results.py in the published directory. Standard library only."""
from pathlib import Path
from statistics import mean
import hashlib,json,math
root=Path(__file__).resolve().parent
def read(path):return json.loads((root/path).read_bytes())
def sha(path):return hashlib.sha256((root/path).read_bytes()).hexdigest()
def close(a,b,tol=1e-9):
    assert abs(a-b)<tol,(a,b)
def main():
    manifest=read('release.json')
    for k,v in manifest.items():assert sha(k)==v,k
    data=read('simscale/delivery/full_paired.json')
    g=data['groups'];full=read('results/sim_full.json')
    assert full['status']=='PASS' and len(g)==full['n_groups']==225 and len(set(row['recording'] for row in g))==34
    assert sum(r['count'] for r in g)==5912 and full['total_policy_evaluations']==35472
    assert data['key_order']==[m+'_'+str(seed) for m in ('real','both') for seed in (41,157,419)]
    model=[mean(r['scores'][i] for r in g) for i in range(6)]
    for i,p in enumerate(full['combined']['per_seed']):
        close(p['real'],model[i]);close(p['both'],model[i+3]);close(p['delta'],model[i+3]-model[i])
    close(full['combined']['delta']['score'],mean(model[3:])-mean(model[:3]))
    gate=read('results/online_gate.json');summary=read('results/joint_summary.json')
    assert gate['validator'] and gate['seconds']>=600 and gate['replay']==40
    assert summary['gate']==sha('results/online_gate.json') and len(summary['results'])==8
    rows=summary['results']
    assert len({v['noise_sha'] for v in rows.values()})==len({v['input_sha'] for v in rows.values()})==1
    for key,r in rows.items():
        assert r['npc']==66560 and r['replays']==40 and r['frames']==2600
        if not key.startswith('live_'):continue
        d=read(f'wosac/cases_live/vision/{key}/score.json')
        assert d['validator_pass'] and d['vision_audit']['equal_float32'] and d['rollouts_sha']==r['rollouts_sha']
        assert d['vision_audit']['visual_event_sha']==r['verification']['visual_event_sha']
        assert d['vision_audit']['max_error_float64']<1.e-7 and d['vision_audit']['npc_step_count']==66560
        assert (d['n_joint'],d['objects'],d['steps'])==(32,27,80)
        close(d['buckets']['realism_meta_metric'],r['realism'])
        close(d['scores']['min_average_displacement_error'],r['minADE_m'])
    a=read('results/gap.json')
    for name,row in a['table'].items():
        errs=[abs(r[name]-r['true']) for r in a['rows'] if r[name] is not None]
        assert len(errs)==row['valid']==80
        close(mean(errs),row['mae_m'])
    p=read('results/pose_pair.json')
    assert p['scored_views']==240 and not p['includes_anchor'] and not p['validation']['closed_loop']
    pairs=[read(f'results/negative_{i}.json') for i in range(2)]
    assert sum(r['rgb_match'] for r in pairs)==160 and not any(r['negative_pixels'] for r in pairs)
    assert sum(r['single']['confirm']['side_unpaired'] for r in pairs)==30
    assert not any(r['single']['visibility']['side_unpaired'] for r in pairs)
    sim=read('results/queue_summary.json')
    assert len(sim['cases'])==30 and sim['extension']==sha('results/extended.json')
    for name,b in sim['cases'].items():
        if not name.startswith('trend/'):continue
        assert not b['contacts']['new'] and (b['scene']=='still')==(b['release_s'] is None)
    print('Verified',len(manifest),'files,',len(rows),'paired visual arms,',len(g),'SimScale groups and',len(sim['cases']),'queue probes.')
if __name__=='__main__':main()
