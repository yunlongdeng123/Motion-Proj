"""Follow-up on real-only regression. The frozen native score table is never touched."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
import torch
from prepare import (DEST,LOG,recording,read,emit,sha,SENSORS,AgentInput,Scene,StateSE2,
                     history,convert_absolute_to_relative_se2_array)
import learn
from filter_fit import training_only

ROOT=Path('followup')
# Factorial design. All models have the same causal input, initialization, loss,
# optimizer and budget. Reflections are not included in unique examples.
ARMS={'real':(False,False),'mirror':(True,False),'filtered':(False,True),'mirror_filtered':(True,True)}
SEEDS=(41,157,419)
SCALE_X=torch.tensor([1.,-1.,-1.,1.,-1.,1.,-1.])
SCALE_Y=torch.tensor([1.,-1.,-1.])

def freeze():
    split=read(DEST/'split.json')
    idx=read(DEST/'navhard.json')
    hard={recording(g['log']) for g in idx['groups']}
    mini={recording(p.stem) for p in (LOG/'mini').glob('*.pkl')}
    holdout=set(split['test_recordings'])-hard-mini
    assert len(holdout)==11
    assert not holdout.intersection(split['eligible_train_recordings']+split['dev_recordings']+split['audit_recordings'])
    logs=sorted(p.stem for p in (LOG/'test').glob('*.pkl') if recording(p.stem) in holdout)
    plan=dict(arms=ARMS,seeds=SEEDS,remaining_test_logs=logs,source_recordings=sorted(holdout),
              future_blind=True,unique_anchors=learn.N,updates=learn.STEPS,mixed_sources=[1680,120,120],
              protocol='Predefined factorial comparison; no selection on new recordings. Fixed threshold from dev_v3.',
              heldout_metric='Real four-second ADE, equal means by acquisition recording, lower is better.',
              comparison='Compare real-only vs mirror, filtered 12.5 percent, and their combination.',
              files={k:sha(k) for k in ('adapt.py','filter_fit.py','learn.py','prepare.py')})
    ROOT.mkdir(exist_ok=True)
    p=ROOT/'plan.json'
    plan['time_utc']=read(p)['time_utc'] if p.exists() else datetime.now(timezone.utc).isoformat()
    if p.exists():
        # Keep the original pre-evaluation plan. Two complete sessions had no
        # annotated routes. The only change is validating and reporting coverage.
        previous=read(p)['files']['adapt.py']
        assert previous in (sha(__file__),'a6d6f63add2b674eb2f2d613c83614edc2f631c9827989e0ca4931294f0ce5c5')
        plan['files']['adapt.py']=previous
    emit(p,plan)
    return plan

def train(arm,seed,db):
    start=time.monotonic()
    reflect,mix=ARMS[arm]
    key=arm+'_'+str(seed)
    dst=ROOT/key
    dst.mkdir()
    learn.ARMS['small']=(1680,120,120)
    x,y,items=learn.choose(db,'small' if mix else 'real',seed)
    assert len(items)==len(set(items))==learn.N
    emit(dst/'anchors.json',items)
    m,o,g=learn.new_model(seed)
    initial=learn.fingerprint(m)
    order=None
    rng=torch.Generator().manual_seed(220000+seed)
    mirrored=0
    losses=[]
    for i in range(learn.STEPS):
        if i%(learn.N//learn.BS)==0:
            if reflect:
                flip=torch.rand(learn.N,generator=rng)<.5
                mirrored+=int(flip.sum())
                xb=x.clone();yb=y.clone()
                xb[flip]*=SCALE_X;yb[flip]*=SCALE_Y
                assert torch.equal(xb[flip]*SCALE_X,x[flip])
                assert torch.equal(yb[flip]*SCALE_Y,y[flip])
            else:
                xb=x;yb=y
        order,loss,norm=learn.step(m,o,g,i,order,xb,yb)
        losses.append(loss)
    learn.save(dst/'end.pt',m,o,g,learn.STEPS,arm,seed,order)
    loaded,*_=learn.restore(dst/'end.pt')
    model_sha=learn.fingerprint(m)
    assert learn.fingerprint(loaded)==model_sha
    if arm=='real':
        assert model_sha==read('formal/selection.json')['fingerprints'][key]
    dev=learn.metrics(loaded,db,'dev')
    out=dict(seed=seed,arm=arm,init_sha=initial,model_sha=model_sha,anchor_sha=sha(dst/'anchors.json'),
             mirrored_draws=mirrored,steps=learn.STEPS,unique_anchors=len(items),draws=learn.STEPS*learn.BS,
             train_seconds=time.monotonic()-start,dev_log_ade={k:v['log_ade'] for k,v in dev.items()},
             last_epoch_loss=float(np.mean(losses[-30:])))
    emit(dst/'training.json',out)
    print('trained',key,out['dev_log_ade'],flush=True)
    return out

def holdout(plan):
    xs=[];ys=[];sessions=[];tokens=[];reject=Counter();seen=set()
    missing_route=Counter()
    for name in plan['remaining_test_logs']:
        with (LOG/'test'/(name+'.pkl')).open('rb') as f:
            items=pickle.load(f)
        for i in range(0,len(items)-11,12):
            sample=items[i:i+12]
            if not sample[3]['roadblock_ids']:
                missing_route[recording(name)]+=1
                reject['no_route']+=1;continue
            if np.any(np.abs(np.diff([r['timestamp'] for r in sample])-500000)>100000):
                reject['clock_gap']+=1;continue
            x=history(AgentInput.from_scene_dict_list(sample[:4],Path('.'),4,SENSORS))
            pos=np.asarray([Scene._build_ego_status(r).ego_pose for r in sample[3:]])
            y=convert_absolute_to_relative_se2_array(StateSE2(*pos[0]),pos[1:]).astype(np.float32)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            key=hashlib.sha256(np.round(np.r_[x.flatten(),y.flatten()].astype(np.float64)*1e5).astype('<i8').tobytes()).hexdigest()
            if key in seen:
                reject['identical_history_and_label']+=1;continue
            xs.append(x);ys.append(y);sessions.append(recording(name));tokens.append(sample[3]['token']);seen.add(key)
    assert len(tokens)==len(set(tokens))==775
    missing=set(plan['source_recordings'])-set(sessions)
    assert len(missing)==2 and sorted(missing_route[g] for g in missing)==[82,191]
    reject['unscorable_sessions']={s:missing_route[s] for s in sorted(missing)}
    print('holdout',len(xs),len(set(sessions)),reject,flush=True)
    return dict(x=np.array(xs),y=np.array(ys),session=np.array(sessions),split=np.array(['new']*len(xs))),reject

def run():
    plan=freeze()
    db=training_only()
    counts={}
    for seed in SEEDS:
        for arm in ARMS:
            key=arm+'_'+str(seed)
            path=ROOT/key/'training.json'
            counts[key]=read(path) if path.exists() else train(arm,seed,db)
    emit(ROOT/'trained.json',counts)
    # Read withheld label rows only after all twelve checkpoint fingerprints are fixed.
    fresh,rejected=holdout(plan)
    result={}
    for key in sorted(counts):
        m,*_=learn.restore(ROOT/key/'end.pt')
        assert learn.fingerprint(m)==counts[key]['model_sha']
        result[key]=learn.metrics(m,{'test':fresh},'new')['test']
    table={}
    for arm in ARMS:
        rows=[result[f'{arm}_{s}'] for s in SEEDS]
        logs=sorted(rows[0]['by_session'])
        ade=np.array([[r['by_session'][k] for k in logs] for r in rows])
        if arm=='real':ref=ade.copy()
        paired=(ade-ref).mean(axis=0)
        draws=np.random.default_rng(41731).choice(paired,size=(10000,len(logs))).mean(axis=1)
        table[arm]=dict(ade_m=float(ade.mean()),seed_ade_m=ade.mean(axis=1).tolist(),
                        pooled_fde_m=float(np.mean([r['final_de'] for r in rows])),
                        paired_delta_vs_real_m=float(paired.mean()),recordings_better=int((paired<0).sum()),
                        paired_cluster_bootstrap_95_pct_m=np.percentile(draws,[2.5,97.5]).tolist())
    emit('delivery/followup.json',dict(plan=plan,script_sha=sha('adapt.py'),training=counts,table=table,
        sessions_evaluated=len(set(fresh['session'])),note='Two sessions have no route-bearing 12-frame windows. All original eligibility rules retained.',
        per_seed=result,clips=len(fresh['x']),rejected=rejected,formal_updates=sum(r['steps'] for r in counts.values()),
        original_baseline_exact_replays=3*learn.STEPS,new_mixed_or_mirrored_updates=9*learn.STEPS,
        scope='Additional real-log trajectory holdout. Separate from official NAVSIM EPDMS.'))
    print('complete',table,flush=True)

if __name__=='__main__':run()
