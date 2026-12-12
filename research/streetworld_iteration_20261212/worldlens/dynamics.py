"""Causal readout diagnostics for unchanged UniAD predictions. No learning or future labels."""
from arena import *
from analysis import series
import sys
def candidate(rows,i,mode):
    assert i>=1 and rows[i]['raw']==i
    r=rows[i];p=np.array(r['plan'])
    if mode=='original':return p
    if mode=='difference':return np.diff(np.vstack(([0.,0.],p)),axis=0)
    # current speed estimated from preceding two poses; no future input
    v=max(r['speed'],0.)
    j=max(1,i-5)
    a=np.clip((v-max(rows[j]['speed'],0.))/(r['ts']-rows[j]['ts']),-3.,2.) if i>j else 0.
    if mode=='constant_velocity':a=0.
    speed=np.maximum(v+a*np.arange(7)*.5,0.)
    ds=(speed[1:]+speed[:-1])*.25
    # compare speed-only baseline to same longitudinal model following UniAD geometry.
    if mode=='speed_projection':
        bearing=np.arctan2(*p[:3].T)
        # robust estimate of heading ignoring late collision-optimization outliers
        heading=np.clip(np.median(bearing),-.15,.15)
        angle=heading*np.minimum((np.arange(6)+.5)*.5,1.)
    else:
        assert mode in ('constant_velocity','history_only')
        angle=ds*0.
    return np.cumsum(ds[:,None]*np.stack([np.sin(angle),np.cos(angle)],axis=1),axis=0)
def evaluate(ds,log,rows,mode):
    pred=np.array([candidate(rows,i,mode) for i in range(1,169)])
    target=np.array([[(np.linalg.inv(ds.T[i]@L2E)@ds.T[i+j]@L2E)[:2,3] for j in range(5,31,5)] for i in range(1,169)])
    error=np.linalg.norm(pred-target,axis=2)
    speed=np.linalg.norm(np.diff(pred,axis=1,prepend=np.zeros((len(pred),1,2))),axis=2)*2
    acc=np.diff(speed,axis=1)*2
    driven=openloop(log,[dict(raw=i+1,plan=p) for i,p in enumerate(pred)],first=1)
    results=dict(de1_m=series(error[:,:2].mean(1)),de3_m=series(error.mean(1)),first84_de1_m=error[:84,:2].mean(),last84_de1_m=error[84:,:2].mean(),mean_3s_m=pred[:,-1,1].mean(),segment_peak_acceleration=series(acc.max(1)),scores=driven['scores'])
    return results,pred
def main():
    base=W/sys.argv[1]
    ds=Dataset();log=log_dataset()
    metrics={}
    for src in sys.argv[2:]:
        modes=['original','difference','constant_velocity','history_only','speed_projection'] if src=='actual' else ['speed_projection']
        for mode in modes:
            vals,pred=evaluate(ds,log,read(base/(src+'.json')),mode)
            if mode=='speed_projection':
                if src=='actual':orig=pred
                vals['paired1_m']=series(np.linalg.norm(pred-orig,axis=2)[:,:2].mean(1))
            metrics[src+'_'+mode]=vals
            print(src,mode,vals['de1_m']['mean'],vals['de3_m']['mean'],vals['scores'],flush=True)
    write(W/('dynamics_'+sys.argv[2]+'.json'),dict(first=1,last=168,n=168,runs=metrics,source_sha=sha(W/'dynamics.py'),scope='post hoc CPU readout sensitivity. Raw 000 excluded: v_init uses next pose. Each later anchor uses causal backward speed; Eq15 primary results unchanged.'))
if __name__=='__main__':main()
