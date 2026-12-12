"""Cross-check one complete native group using upstream run_pdm_score and disk caches."""
from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataclasses import SensorConfig,Trajectory
from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.script.run_pdm_score import (run_pdm_score,create_scene_aggregators,compute_final_scores,
                                                 calculate_individual_mapping_scores)
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from native import INDEX,STAGE2,C,COLS,LOG,SYN,scene_for
from prepare import read,emit,history,conf,HARD,sha
from learn import restore

class Agent(AbstractAgent):
    requires_scene=False
    def __init__(self,path):
        super().__init__(STAGE2)
        self.path=path
    def name(self):return 'paired'
    def initialize(self):
        self.net=restore(self.path)[0].eval()
    def get_sensor_config(self):return SensorConfig.build_no_sensors()
    def compute_trajectory(self,agent_input):
        with torch.no_grad():
            poses=self.net(torch.from_numpy(history(agent_input)[None]))[0].numpy()
        return {'trajectory':Trajectory(poses,STAGE2)}

def run(args):
    group=INDEX['groups'][args.group]
    a,b=group['main'],group['prev']
    second=[tuple(p) for p in group['second']]
    synthetic=[t for p in second for t in p]
    tokens=[a,b]+synthetic
    job=args.dest
    synthetic_path=job/'synthetic'
    synthetic_path.mkdir(exist_ok=True,parents=True)
    for token in synthetic:
        fname=INDEX['rows'][token][1]
        p=synthetic_path/fname
        if not p.exists():p.symlink_to((SYN/fname).resolve())
    cache_dir=job/'cache'
    (cache_dir/'metadata').mkdir(exist_ok=True,parents=True)
    config=OmegaConf.load(C/'common/default_common.yaml')
    sim_cfg=OmegaConf.load(C/'pdm_scoring/default_run_pdm_score.yaml')
    scoring=OmegaConf.load(C/'pdm_scoring/scorer/pdm_scorer.yaml')
    traffic=OmegaConf.load(C/'common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml')
    selected=conf(HARD)
    selected.update(log_names=[group['log']],tokens=[a,b],synthetic_scene_tokens=synthetic,
                    reactive_synthetic_initial_tokens=synthetic)
    cfg=OmegaConf.create(dict(proposal_sampling=config.proposal_sampling,
             scorer=scoring,simulator=sim_cfg.simulator,traffic_agents_policy=traffic,
             agent={'_target_':'parity.Agent','path':str(args.models/args.arm/'end.pt')},
             metric_cache_path=str(cache_dir),synthetic_sensor_path='.',original_sensor_path='.',
             navsim_log_path=str(LOG/'test'),synthetic_scenes_path=str(synthetic_path),
             train_test_split={'scene_filter':selected}))
    sampling=instantiate(cfg.proposal_sampling)
    processor=MetricCacheProcessor(str(cache_dir),True,sampling)
    entries=[]
    for t in tokens:
        scene,hist=scene_for(t)
        scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],os.environ['NUPLAN_MAP_VERSION'])
        fname=processor._build_file_path(scenario)
        if not fname.exists():processor.compute_and_save_metric_cache(scenario)
        assert fname.exists()
        entries.append(str(fname))
    (cache_dir/'metadata/entries.csv').write_text('file_name\n'+'\n'.join(entries)+'\n')
    frames=run_pdm_score([dict(cfg=cfg,log_file=group['log'],tokens=tokens)])
    result=pd.concat(frames)
    assert result.valid.all() and set(result.token)==set(tokens)
    mapping={(a,b):second}
    df=compute_final_scores(create_scene_aggregators(mapping,result,sampling))
    now=df[COLS+['token','weight']]
    combined,s1,s2=calculate_individual_mapping_scores(now,mapping)
    original=read(args.source/f'{args.group:03d}.json')['models'][args.arm]
    indexed=lambda table:table.set_index('token').sort_index()[COLS+['weight']].to_numpy()
    delta=abs(indexed(now)-indexed(pd.DataFrame(original['token_rows'])))
    assert np.max(delta)<1e-10
    max_comb=max(abs(q[col]-original[key][col]) for key,q in [('combined',combined),('stage1',s1),('stage2',s2)] for col in COLS)
    assert max_comb<1e-10
    emit(job/'receipt.json',dict(status='PASS',group=args.group,artifacts_sha=sha(args.source/f'{args.group:03d}.json'),
           arm=args.arm,groups=1,tokens=len(tokens),components=COLS+['weight'],values=delta.size,
           max_token_abs_error=float(np.max(delta)),max_group_abs_error=float(max_comb),
           source='navsim.planning.script.run_pdm_score.run_pdm_score',cache='MetricCacheProcessor.compute_and_save_metric_cache',
           note='Engineering seed only. No score used to choose the trained policy.'))
    print('PARITY',len(tokens),np.max(delta),max_comb,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',type=int,default=105)
    p.add_argument('--dest',type=Path,default=Path('parity'))
    p.add_argument('--source',type=Path,default=Path('smoke'))
    p.add_argument('--models',type=Path,default=Path('engineering'))
    p.add_argument('--arm',default='both_1009')
    run(p.parse_args())
