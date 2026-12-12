"""Validate the remote runtime and compact results without exporting a trajectory or any images."""
from pair_data import *
def get(name):return read(W/(name+'.json'))
def main():
    geo,geometry=setup()
    assert json.loads(json.dumps(geometry,default=float))==get('geometry')
    g=get('render');e=get('exposure_render')
    for folder,hashes in [('frames',{k:v['sha'] for k,v in g['rows'].items()}),('exposure_frames',e['rows'])]:
        assert len(hashes)==81
        for i in Q:
            assert sha(W/f'{folder}/{i:03}.npz')==hashes[str(i)]
    assert sha(W/'render.py')==g['source_sha'] and sha(W/'pair_data.py')==g['query_sha']
    host=read(V/'host_check.json')
    for name in ('libsplat.so','cpu_live.py','splat.py','guardian.py','live_joint.py','driver.py','bridge_flow.py','perception.py','continuity.py'):
        assert sha(V/name)==host['code']['visual/'+name]
    params=get('sample_check')
    assert params['samples']==243 and params['pixel_identical'] and sha(W/'surface.py')==params['code_sha']
    check=get('repeat_step')
    assert len(check['cases'])==8 and all(r['exact'] and r['forwards']==81 for r in check['cases'].values())
    obs={m:read(W/f'observations/{m}.json') for m in check['cases']}
    assert all(d['model_sha']==g['detector']==check['model'] and len(d['data'])==81 for d in obs.values())
    for m,arm in [('native','native'),('recam','rgb')]:
        assert obs[m]['data'][0]['sha']==host['probe'][arm]
    detail={}
    sens=get('sensitivity')
    for suffix in ('','2'):
        a=get('actions'+suffix)['actions']
        p=get('pixel'+suffix)['results']
        ts=get('temporal'+suffix)['results']
        for m in a['base']:
            stats={}
            for k in ['base','guarded']:
                s=a[k][m]['nonanchor']
                assert s['n']==80 and s['steer']==0
                assert math.isclose(s['a'],sens[k][m]['all_81']['a_mae'],abs_tol=1e-12)
                stats[k]=s
                stats[k+'_bins']={b:{x:a[k][m][b][x] for x in ['n','a','v_target','side_change','gap']} for b in ['0-3','3-6','6-8','8+','one_per_meter']}
            if m in p:
                assert sum(p[m]['bin_'+b]['views'] for b in ['0-3','3-6','6-8','8+'])==240
                stats['pixels']=p[m]
                stats['temporal']=ts[m]['nonanchor']
                stats['temporal_full_ts']=ts[m]['native_ts']
            if m in detail:assert detail[m]==stats
            detail[m]=stats
    groups=['supported','hidden_in_anchor','owner_mismatch','depth_mismatch','out_of_bounds']
    pixels=detail['native']['pixels']
    assert sum(pixels['region_'+g]['pixels'] for g in groups)==240*416*240
    for gname in groups[1:]:
        assert len(set(q['pixels']['region_'+gname]['mae_255'] for q in detail.values() if 'pixels' in q))==1
    out=dict(scope='offline pose pairs; observed motion used as queries; no actions fed back; one anchor raw070; raw071-150 scored',
             actor_policy='current-frame SE(3) vehicle displacement from measured box centres and yaw; exposure sensitivity separate',
             geometry=geometry,coverage=get('coverage'),metrics=detail,sensitivity=sens,exposure=get('exposure_scores'),
             validation=dict(detector_forward_triplets=81*(8+8+3),frozen_detector_sha=check['model'],independent_replay=check,
             anchor_image_sha=host['probe'],backend_source_sha=sha(V/'host_check.json'),sample=params,files_rehashed=162,
             cpu_affinity=sorted(os.sched_getaffinity(0)),gpu=False,training=False,closed_loop=False),
             provenance={f.name:sha(f) for f in sorted(W.glob('*.py'))})
    write(W/'details.json',out)
    print('verified',len(detail),'methods',len(out['provenance']),'files',time.ctime())
if __name__=='__main__':main()
