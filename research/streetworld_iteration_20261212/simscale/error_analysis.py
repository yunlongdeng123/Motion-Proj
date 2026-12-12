"""Descriptive cross-check, all models frozen. No tuning or updates."""
from pathlib import Path
import numpy as np
import torch
from prepare import emit,read,sha
from adapt import holdout,SEEDS
from learn import restore,pools,fingerprint

def evaluate(data,models):
    states=torch.from_numpy(data['x'])
    labels=torch.from_numpy(data['y'])
    sessions=data['session']
    ids=sorted(set(sessions))
    stationary=(states[:,:,3].abs().max(1).values<.1).numpy()
    output={}
    for arm,series in models.items():
        errors=[]
        with torch.no_grad():
            for m in series:
                e=m(states)-labels
                xy=e[:,:,:2].abs().mean(axis=1)
                ade=torch.linalg.vector_norm(e[:,:,:2],dim=-1).mean(axis=1)
                errors.append(torch.column_stack((xy,ade)).numpy())
        mean=np.mean(errors,axis=0)
        per=np.array([mean[sessions==s].mean(axis=0) for s in ids])
        if arm=='real':ref=per
        paired=per[:,-1]-ref[:,-1]
        draws=np.random.default_rng(41731).choice(paired,size=(10000,len(ids))).mean(axis=1)
        out=dict(n=len(labels),recordings=len(ids),longitudinal_mae_m=float(per[:,0].mean()),
                 lateral_mae_m=float(per[:,1].mean()),ADE_m=float(per[:,-1].mean()),
                 delta_m=float(paired.mean()),recording_cluster_interval_m=np.percentile(draws,[2.5,97.5]).tolist(),
                 by_motion={})
        for key,mask in [('stopped',stationary),('moving',~stationary)]:
            if np.any(mask):
                out['by_motion'][key]=dict(n=int(mask.sum()),clip_ADE_m=float(mean[mask,-1].mean()))
        output[arm]=out
    return output

def main():
    fresh,_=holdout(read('followup/plan.json'))
    roots={'real':'formal','both':'formal','mirror':'followup','filtered':'followup','mirror_filtered':'followup'}
    models={k:[] for k in roots}
    for arm,parent in roots.items():
        for seed in SEEDS:
            key=arm+'_'+str(seed)
            path=Path(parent)/key
            m,*_=restore(path/'end.pt')
            report=read(path/('training.json' if parent=='followup' else 'report.json'))
            assert fingerprint(m)==report['model_sha']
            models[arm].append(m.eval())
    metrics={'fresh_real':evaluate(fresh,models)}
    for key,z in pools().items():
        keep=z['split']=='audit'
        metrics[key]=evaluate({k:v[keep] for k,v in z.items()},models)
    for arm,r in read('delivery/followup.json')['table'].items():
        assert abs(r['ade_m']-metrics['fresh_real'][arm]['ADE_m'])<1.e-5
    rep=dict(status='PASS',script_sha=sha(__file__),training_sha=sha('delivery/training.json'),
             followup_sha=sha('delivery/followup.json'),updates=0,measures=metrics,
             note='Descriptive, post hoc. Equal recording weights except motion strata pooled by clip. No selection, no EPDMS reranking.')
    emit('delivery/error_analysis.json',rep)
    for name,rows in metrics.items():
        print(name,{k:round(v['ADE_m'],4) for k,v in rows.items()})
if __name__=='__main__':main()
