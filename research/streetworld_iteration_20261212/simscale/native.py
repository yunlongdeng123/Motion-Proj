"""Score complete, unfiltered NAVSIM v2.2 reactive mappings with SimScale."""
from functools import lru_cache
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import pickle
import resource
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from hydra.utils import instantiate
from omegaconf import OmegaConf
import numpy as np
import pandas as pd
import torch
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Scene,Trajectory,AgentInput
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.script.run_pdm_score import (pdm_score,create_scene_aggregators,compute_final_scores,
                                                   calculate_individual_mapping_scores)
from prepare import read,emit,sha,history,SYN,LOG,SENSORS,DEST
from learn import restore,fingerprint
C=Path('upstream/navsim/planning/script/config')
COLS=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
      'traffic_light_compliance','ego_progress','time_to_collision_within_bound','lane_keeping',
      'history_comfort','two_frame_extended_comfort','score']
STAGE2=TrajectorySampling(num_poses=8,interval_length=.5)
INDEX=read(DEST/'navhard.json')
assert sha(DEST/'navhard.json')==read(DEST/'native_receipt.json')['index_sha256']
assert not torch.cuda.is_available()

@lru_cache(maxsize=1)
def get_log(log):
    with (LOG/'test'/(log+'.pkl')).open('rb') as f:
        return pickle.load(f)

def scene_for(token):
    log,loc,city=INDEX['rows'][token]
    if isinstance(loc,int):
        f=get_log(log)[loc:loc+12]
        scene=Scene.from_scene_dict_list(f,Path('.'),4,8,SENSORS)
        hist=history(AgentInput.from_scene_dict_list(f[:4],Path('.'),4,SENSORS))
        assert np.allclose(hist,history(scene.get_agent_input()),atol=5e-6)
    else:
        scene=Scene.load_from_disk(SYN/loc,Path('.'),SENSORS)
        hist=history(scene.get_agent_input())
    assert scene.scene_metadata.initial_token==token and hist.shape==(4,7) and np.isfinite(hist).all()
    return scene,hist

class Scoring:
    def __init__(self,root):
        self.root=root
        picked=read(root/'selection.json')
        self.models={}
        for seed in picked['seeds']:
            for arm in picked['arms']:
                key=arm+'_'+str(seed)
                m,*_=restore(root/key/'end.pt')
                m.eval()
                assert fingerprint(m)==picked['fingerprints'][key]
                self.models[key]=m
        self.s=instantiate(OmegaConf.load(C/'common/default_common.yaml').proposal_sampling)
        self.sim=PDMSimulator(self.s)
        self.scorer=PDMScorer(proposal_sampling=self.s,config=instantiate(OmegaConf.load(C/'pdm_scoring/scorer/pdm_scorer.yaml').config))
        cfg=OmegaConf.load(C/'common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml')
        self.policy=instantiate(cfg.reactive,self.s)
        self.processor=MetricCacheProcessor(None,True,self.s)

    def single(self,token,cache,poses):
        traj=Trajectory(poses,STAGE2)
        row,states=pdm_score(cache,traj,self.s,self.sim,self.scorer,self.policy)
        assert states.shape==(41,11) and np.isfinite(states).all()
        start=cache.ego_state.rear_axle
        x,y,h=poses[-1]
        end=relative_to_absolute_poses(start,[StateSE2(x,y,h)])[0]
        row['token']=token
        row['start_time']=cache.timepoint.time_s
        row['start_point_x']=start.x
        row['start_point_y']=start.y
        row['endpoint_x']=end.x
        row['endpoint_y']=end.y
        row['ego_simulated_states']=[states]
        return row

    def group(self,idx,outdir,contract,replay):
        group=INDEX['groups'][idx]
        target=outdir/f'{idx:03d}.json'
        if target.exists():
            record=read(target)
            assert record['contract']==contract
            return record
        a,b=group['main'],group['prev']
        pairs=[tuple(p) for p in group['second']]
        tokens=[a,b]+[t for p in pairs for t in p]
        raw={k:[] for k in self.models}
        t0=time.perf_counter()
        tc=0.; te=0.
        inp=hashlib.sha256()
        preds={k:hashlib.sha256() for k in self.models}
        repeats=0
        for j,token in enumerate(tokens):
            ts=time.perf_counter()
            scene,x=scene_for(token)
            inp.update(x.tobytes())
            # The policy is called before map queries, metric caching and simulation.
            with torch.no_grad():
                inputs=torch.from_numpy(x[None])
                poses={k:m(inputs)[0].numpy().copy() for k,m in self.models.items()}
            scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],os.environ['NUPLAN_MAP_VERSION'])
            cache=self.processor.compute_metric_cache(scenario)
            # Give every arm the same fresh cache object, just as after disk loading.
            payload=pickle.dumps(cache,protocol=pickle.HIGHEST_PROTOCOL)
            del cache
            tc+=time.perf_counter()-ts
            ts=time.perf_counter()
            for k,y in poses.items():
                assert np.isfinite(y).all()
                preds[k].update(y.tobytes())
                row=self.single(token,pickle.loads(payload),y)
                if replay and j in (0,2) and k==next(iter(self.models)):
                    again=self.single(token,pickle.loads(payload),y)
                    for field in row:
                        np.testing.assert_equal(row[field].iloc[0],again[field].iloc[0])
                    repeats+=1
                raw[k].append(row)
            te+=time.perf_counter()-ts
        by_model={}
        mapping={(a,b):pairs}
        for key,rows in raw.items():
            data=pd.concat(rows)
            assert len(data)==len(set(tokens)) and set(data['token'])==set(tokens)
            enriched=create_scene_aggregators(mapping,data,self.s)
            df=compute_final_scores(enriched)
            assert np.isfinite(df[COLS+['weight']].to_numpy()).all()
            scored=df[COLS+['token','weight']]
            combined,stage1,stage2=calculate_individual_mapping_scores(scored,mapping)
            # Independently check the group product and normalized weights.
            indexed=scored.set_index('token')
            parts=[]
            for j,tok in enumerate((a,b)):
                sub=indexed.loc[[p[j] for p in pairs]]
                assert abs(sub.weight.sum()-1)<1e-9
                score=float(indexed.loc[tok,'score'])*float(sub.score@sub.weight)
                parts.append(score)
            assert abs(np.mean(parts)-combined['score'])<1.e-10
            by_model[key]=dict(combined=combined.to_dict(),stage1=stage1.to_dict(),stage2=stage2.to_dict(),
                               token_rows=scored.to_dict('records'),predictions_sha=preds[key].hexdigest())
        rep=dict(contract=contract,pid=os.getpid(),group=idx,city=group['city'],log=group['log'],
                 tokens=len(tokens),models=by_model,history_sha=inp.hexdigest(),exact_replays=repeats,
                 seconds=time.perf_counter()-t0,cache_seconds=tc,score_seconds=te,
                 peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        emit(target,rep)
        return rep

@lru_cache(maxsize=1)
def runner(model):
    return Scoring(Path(model))

def work(args):
    model,index,outpath,digest,replay=args
    try:
        r=runner(model).group(index,Path(outpath),digest,replay)
        print(f'group={index} n={r["tokens"]} sec={r["seconds"]:.1f} cache={r["cache_seconds"]:.1f} score={r["score_seconds"]:.1f} rss={r["peak_rss_mb"]:.0f}',flush=True)
        return index,r['tokens'],r['seconds']
    except Exception:
        print(f'ERROR group={index}',flush=True)
        traceback.print_exc()
        raise

def run(args):
    root=Path(args.models)
    dst=Path(args.out)
    dst.mkdir(exist_ok=True,parents=True)
    assert 1<=args.jobs<=6
    selection=read(root/'selection.json')
    full=INDEX['screen']+[i for i in range(len(INDEX['groups'])) if i not in INDEX['screen']]
    order=full[:args.limit] if args.limit else full
    gate=None
    if args.mode=='test':
        gate=read(args.gate)
        assert gate['active_seconds']>=600 and gate['status']=='PASS'
        assert gate['native_sha']==sha(__file__) and gate['learning_sha']==sha('learn.py')
    else:
        assert selection['seeds']==[1009]
    conf=dict(index_sha=sha(DEST/'navhard.json'),native_sha=sha(__file__),learning_sha=sha('learn.py'),
              choice_sha=sha(root/'selection.json'),mode=args.mode,order=order,
              basis='One hash-chosen complete mapping per recording, then remaining mappings in upstream order.',
              upstream='07c3305c5cd4c4d517ce913749bb6f713b81e9b1',
              smoke_sha=sha(args.gate) if gate else None)
    emit(dst/'contract.json',conf)
    digest=sha(dst/'contract.json')
    t=time.monotonic()
    completed=0;total=0;active=0.
    def log(index,n,sec):
        nonlocal completed,total,active
        completed+=1
        total+=n
        active+=sec
        print('completed',completed,total,'elapsed',round(time.monotonic()-t,2),'active',round(active,2),flush=True)
    if args.mode=='smoke':
        for i in order:
            log(*work((root,i,dst,digest,True)))
            if active>=600:break
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            for start,end in [(0,len(INDEX['screen'])),(len(INDEX['screen']),len(order))]:
                futures=[executor.submit(work,(root,i,dst,digest,False)) for i in order[start:end]]
                for f in as_completed(futures):
                    log(*f.result())
                if futures:
                    emit(dst/('screen_complete.json' if start==0 else 'all_complete.json'),
                         dict(contract=digest,groups=completed,tokens=total))
    stats=dict(status='PASS',groups=completed,tokens=total,active_seconds=active,seconds=time.monotonic()-t,
               native_sha=sha(__file__),learning_sha=sha('learn.py'),contract=digest)
    if args.mode=='smoke':
        dev=read(root/'development.json')
        assert all(r['step_replays']==1 and r['finite'] for r in dev)
        stats.update(training_updates=sum(r['steps'] for r in dev),replayed_updates=sum(r['step_replays'] for r in dev),
                     model_reloads=len(dev),evaluation_replays=completed*2,
                     evaluations=len(dev)*total,dev_sha=sha(root/'development.json'))
        assert active>=600
    emit(dst/'completed.json',stats)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','test'])
    parser.add_argument('models')
    parser.add_argument('out')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--gate',default='smoke/completed.json')
    parser.add_argument('--jobs',type=int,default=6)
    run(parser.parse_args())
