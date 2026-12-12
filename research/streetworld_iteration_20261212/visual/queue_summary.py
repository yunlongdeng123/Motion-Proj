"""Validate all probes, derive contact counts and round four participant tracks for display."""
from queue_test import *
from fusion import sources
def collect():
    p=WOS/'inputs/local065.json'
    m=Adaptive(read(p),113,int(sha(p)[:8],16))
    selection=[0,10,24,31]
    idx=[int(np.flatnonzero(m.ids==n)[0]) for n in selection]
    def project(x):
        poses=x[:,idx,:].copy()
        poses[:,:,:2]-=m.start[0,:2]
        return poses[:,:,[0,1,3]].round(4)
    paths={'prescribed':ROOT/'queue_test/113_go_hold'}
    paths.update({k:ROOT/f'extension/{k}' for k in ['hold','adapt','surface']})
    draw={}
    for name,path in paths.items():
        x=np.load(path/'trajectory.npy')
        draw[name]=project(x)
        if name=='prescribed':
            assert overlap(x,m)['new']==[[24,31]]
        else:
            result=read(path/'result.json')['summary']
            assert digest(x)==result['state_sha'] and overlap(x,m)==result['contacts']
            assert not result['contacts']['new'] and not result['contacts']['ego']
    assert np.array_equal(draw['prescribed'][:,3],draw['adapt'][:81,3])
    for k in ['hold','surface']:assert np.array_equal(draw[k][:,1:],draw['adapt'][:,1:])
    res={};checks={}
    for group,n in [('queue_test',4),('queue_safe',9),('fusion',7),('trend',10)]:
        for f in sorted((ROOT/group).rglob('out.json')):
            key=f.parent.relative_to(ROOT).as_posix()
            a=read(f);r=a['metrics']
            x=np.load(f.parent/'trajectory.npy')
            assert digest(x)==r['source'] and overlap(x,m)==r['contacts']
            assert np.isfinite(x).all() and x.shape==(81,27,4) and len(a['series'])==80
            assert max(abs(x[i,0,0]-x[0,0,0]-v['x']) for i,v in enumerate(a['series']))<1e-8
            if group=='trend':assert read(f.parent/'provenance.json')['summary']==sha(f)
            if group=='fusion':assert read(f.parent/'version.json')['summary']==sha(f)
            metrics={k:v for k,v in r.items()if k!='files'}
            metrics.update(frames=80,first_release=r['release_s'],release_steps=sum(v['mode']=='release' for v in a['series']),
                max_speed_after_6_mps=max(v['v'] for v in a['series'][60:]),receipt=sha(f))
            res[key]=metrics
        checks[group]=sum(1 for k in res if k.startswith(group+'/'))
        assert checks[group]==n,checks
    out=dict(cases=res,checks=checks,participants=selection,dimensions=m.dims[idx,:2].round(4),display=draw,
        steps=80,dt=.1,interpolation_s=.01,version=sources(),audit=sha(__file__),extension=sha(ROOT/'extended.json'),input=sha(p))
    write(ROOT/'queue_summary.json',out)
    for k in sorted(res):
        v=res[k]
        print(k,v['contacts']['new'],v['release_s'],round(v['after_lead_moves_m'],3))
if __name__=='__main__':collect()
