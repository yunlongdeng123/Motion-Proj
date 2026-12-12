"""Cross-check selection and recompute paired, recording-clustered metrics."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from prepare import read,emit,sha,recording,DEST
from learn import pools,metrics,choose,restore,fingerprint,POOLS
from native import COLS,INDEX

OUT=Path('delivery')
MODELS=Path('formal')
EVAL=Path('scores')
REG=read('preregistered.json')
SEEDS=REG['seeds']
ARMS=('real','both')
KEYS=[k+'_'+str(seed) for k in ARMS for seed in SEEDS]
mean=lambda a:float(np.mean(a))

def training():
    checks=read(MODELS/'development.json')
    evaluation=read(MODELS/'audit.json')
    manifest=read(MODELS/'selection.json')
    assert len(checks)==len(SEEDS)*len(ARMS)
    assert manifest['arms']==list(ARMS) and manifest['seeds']==SEEDS
    assert {r['init_sha'] for r in checks} and len(set(r['init_sha'] for r in checks))==len(SEEDS)
    db=pools()
    hist={}
    used={}
    for r in checks:
        arm=r['arm']; seed=r['seed']; key=f'{arm}_{seed}'
        assert arm in ARMS and seed in SEEDS
        assert r['unique_examples']==1920 and r['steps']==900 and r['total_draws']==57600
        assert r['step_replays']==0 and r['finite']
        path=MODELS/key
        assert sha(path/'end.pt')==r['checkpoint_sha'] and sha(path/'train_tokens.json')==r['data_sha']
        m,*_=restore(path/'end.pt')
        assert fingerprint(m)==r['model_sha']==manifest['fingerprints'][key]
        fresh=metrics(m,db,'audit')
        assert evaluation[key]==fresh
        _,_,tokens=choose(db,arm,seed)
        assert tokens==read(path/'train_tokens.json')
        used[key]=tokens
        hist[key]={k:r[k] for k in ('model_sha','checkpoint_sha','data_sha','init_sha','model_params','steps','seconds',
                                   'unique_examples','total_draws','loss_first_epoch','loss_last_epoch','sources')}
    for seed in SEEDS:
        a,b=(k+'_'+str(seed) for k in ARMS)
        assert hist[a]['init_sha']==hist[b]['init_sha']
        assert len(set(used[a])&set(used[b]))==960
    audit={}
    for source in POOLS:
        values={}
        for arm in ARMS:
            rows=[evaluation[f'{arm}_{s}'][source] for s in SEEDS]
            values[arm]=dict(n=rows[0]['n'],sessions=rows[0]['sessions'],
                             equal_recording_ADE_m=mean([r['log_ade'] for r in rows]),
                             clip_ADE_m=mean([r['ade'] for r in rows]),clip_FDE_m=mean([r['final_de'] for r in rows]),
                             seed_log_ADE_m=[r['log_ade'] for r in rows])
        values['paired_log_ADE_delta_m']=values['both']['equal_recording_ADE_m']-values['real']['equal_recording_ADE_m']
        audit[source]=values
    dev={}
    total=0; replays=0
    for key in ('engineering','dev_v1','dev_v2','dev_v3'):
        r=read(key+'/development.json')
        total+=sum(x['steps'] for x in r)
        replays+=sum(x['step_replays'] for x in r)
        dev[key]={}
        for arm in sorted({x['arm'] for x in r}):
            rows=[x for x in r if x['arm']==arm]
            dev[key][arm]=dict(seeds=[x['seed'] for x in rows],
                mean_recording_ADE_m={k:mean([x['dev'][k]['log_ade'] for x in rows]) for k in POOLS},
                weighted_dev=mean([x['dev_score'] for x in rows]))
    split=read(DEST/'split.json')
    return dict(status='PASS',paired_initialization=True,seeds=SEEDS,shared_real_per_pair=960,
                real_train_recordings=len(split['mini_train_recordings']),dev_recordings=len(split['dev_recordings']),
                audit_recordings=len(split['audit_recordings']),training_test_recording_intersection=0,
                command_or_future_inputs=False,train=hist,holdout=audit,development=dev,
                formal_updates=sum(r['steps'] for r in checks),development_updates=total,
                additional_restore_replays=replays,preregistered_sha256=sha('preregistered.json'),
                audit_sha256=sha(MODELS/'audit.json'))

def aggregate(vec,gps,score_index):
    # Equal-weight mapping means. Keep all three policy seeds paired.
    avg=vec.mean(axis=(1,2))
    seed=vec.mean(axis=1)
    delta=(vec[1]-vec[0])[:,:,score_index]
    per_group=delta.mean(axis=1)
    # Cluster bootstrap on distinct acquisition sessions. Do not treat adjacent
    # plans, synthetic alternatives or different training seeds as independent logs.
    _,indices=np.unique(gps,return_inverse=True)
    sums=np.bincount(indices,weights=per_group)
    counts=np.bincount(indices)
    ids=np.random.default_rng(41731).integers(0,len(sums),size=(10000,len(sums)))
    boot=sums[ids].sum(axis=1)/counts[ids].sum(axis=1)
    return dict(real=dict(zip(COLS,avg[0].tolist())),both=dict(zip(COLS,avg[1].tolist())),
                delta=dict(zip(COLS,(avg[1]-avg[0]).tolist())),
                per_seed=[dict(seed=s,real=float(seed[0,i,score_index]),both=float(seed[1,i,score_index]),
                               delta=float(seed[1,i,score_index]-seed[0,i,score_index])) for i,s in enumerate(SEEDS)],
                paired_recording_bootstrap_95_percent=np.percentile(boot,[2.5,97.5]).tolist(),
                mappings_better=int((per_group>1.e-12).sum()),mappings_worse=int((per_group< -1.e-12).sum()),
                mappings_tied=int((abs(per_group)<=1.e-12).sum()))

def native(phase):
    whole=phase=='full'
    receipt=read(EVAL/('remainder.json' if whole else 'start.json'))
    indices=REG['start']+(REG['remainder'] if whole else [])
    assert len(indices)==len(set(indices))==receipt['groups_cumulative']
    contract=sha(EVAL/'contract.json')
    assert contract==receipt['contract']
    assert read(EVAL/'contract.json')['preregistered_sha']==sha('preregistered.json')
    assert read(EVAL/'contract.json')['gate_sha']==sha('smoke/completed.json')
    assert read(EVAL/'contract.json')['training_sha']==sha(MODELS/'development.json')
    totals=0; max_residual=0.; seen=set(); sessions=[]; cities=[]; seal=sha256()
    metrics={k:[] for k in ('combined','stage1','stage2')}
    groups=[]
    for idx in indices:
        f=EVAL/f'{idx:03d}.json'
        record=read(f)
        seal.update(f.read_bytes())
        g=INDEX['groups'][idx]
        assert record['group']==idx and record['contract']==contract and record['log']==g['log']
        ids={g['main'],g['prev']} | {t for p in g['second'] for t in p}
        assert len(ids)==record['tokens'] and not (seen&ids)
        seen|=ids
        totals+=len(ids)
        sessions.append(recording(g['log']))
        cities.append(g['city'])
        observed={s:[] for s in metrics}
        for key in KEYS:
            stored=record['models'][key]
            token_rows={r['token']:r for r in stored['token_rows']}
            assert set(token_rows)==ids
            to_vec=lambda row:np.asarray([row[k] for k in COLS],dtype=np.float64)
            pairs=[]
            for k,t in enumerate((g['main'],g['prev'])):
                first=to_vec(token_rows[t])
                second=[token_rows[p[k]] for p in g['second']]
                weights=np.asarray([s['weight'] for s in second])
                assert np.all(weights>=0) and abs(weights.sum()-1)<1e-9
                averaged=weights@np.stack([to_vec(s) for s in second])
                pairs.append([first*averaged,first,averaged])
            for kind,value in zip(metrics,np.mean(pairs,axis=0)):
                assert np.isfinite(value).all()
                max_residual=max(max_residual,float(np.max(np.abs(value-to_vec(stored[kind])))))
                observed[kind].append(value)
        for kind in observed:
            metrics[kind].append(np.asarray(observed[kind]).reshape(2,len(SEEDS),len(COLS)))
        groups.append(dict(group=idx,recording=sessions[-1],city=g['city'],count=len(ids),
                           scores=[float(v[-1]) for v in observed['combined']]))
    assert totals==receipt['tokens_cumulative'] and max_residual<1.e-10
    by_part={k:aggregate(np.stack(vals,axis=1),sessions,COLS.index('score')) for k,vals in metrics.items()}
    emit(OUT/(phase+'_paired.json'),dict(key_order=KEYS,groups=groups))
    return dict(status='PASS',reg=sha('preregistered.json'),phase=phase,n_groups=len(indices),n_recordings=len(set(sessions)),
                paired_seed_count=len(SEEDS),by_city=Counter(cities),stage1_tokens=2*len(indices),stage2_tokens=totals-2*len(indices),
                valid_tokens=totals,total_policy_evaluations=len(KEYS)*totals,all_groups_in_contract=True,
                independent_max_component_error=max_residual,raw_receipt_chain_sha256=seal.hexdigest(),
                interval='10,000 paired resamples of acquisition sessions conditional on the three fixed seeds, percentile interval.',
                group_data_sha256=sha(OUT/(phase+'_paired.json')),receipt=receipt,**by_part)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['training','screen','full'])
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    report=training() if args.phase=='training' else native(args.phase)
    emit(OUT/(args.phase+'.json'),report)
    if args.phase=='training':print(report['holdout'])
    else:print(report['phase'],report['n_groups'],report['combined'])
