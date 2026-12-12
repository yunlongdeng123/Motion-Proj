"""Small immutable receipts. No archive, array, sensor, or model is exported."""
from pathlib import Path
from importlib.metadata import distribution,distributions
import hashlib
import platform
import subprocess
import os
from prepare import emit,sha,read

def manifest():
    dest=Path('delivery')
    dest.mkdir(exist_ok=True)
    versions={}
    for k in ('nuplan-devkit','pyogrio','rasterio','Fiona','SQLAlchemy','pandas','shapely','numpy','hydra-core',
              'scipy','geopandas','torch','pyquaternion','aioboto3','rtree','pytest','pyarrow','pyyaml','tqdm'):
        versions[k]=distribution(k).version
    overlays={d:{x.metadata['Name']:x.version for x in distributions(path=[d])} for d in ('deps','add')}
    current=Path('upstream')
    assert not subprocess.check_output(['git','-C',str(current),'status','--porcelain'])
    commit=subprocess.check_output(['git','-C',str(current),'rev-parse','HEAD'],text=True).strip()
    assert commit=='07c3305c5cd4c4d517ce913749bb6f713b81e9b1'
    parts=['navsim/common/dataclasses.py','navsim/common/dataloader.py','navsim/evaluate/pdm_score.py',
           'navsim/planning/metric_caching/metric_cache_processor.py','navsim/planning/script/run_pdm_score.py',
           'navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py',
           'navsim/planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py',
           'navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml',
           'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml']
    files=['acquire.py','cpu.sh','driver.py','learn.py','prepare.py','native.py','filter_fit.py',
           'variant.py','parity.py','summarize.py','environment.py','setup.sh']
    src={k:sha(k) for k in files}
    reg=read('preregistered.json')
    assert all(src[k]==v for k,v in reg['code'].items())
    rep=dict(status='PASS',root=str(Path.cwd()),python=platform.python_version(),versions=versions,isolated_overlays=overlays,
             upstream_repo='https://github.com/OpenDriveLab/SimScale',commit=commit,git_clean=True,
             sha256={p:sha(current/p) for p in parts},scripts=src,smoke=read('smoke/completed.json'),
             parity=read('parity/receipt.json'),preparation={k:read('prepared/'+k+'_receipt.json') for k in ('native','mini','recovery','pdm')},
             assets={k:read('data/'+k+'.json') for k in ('maps','mini','test','scenes','pdm','recovery')},
             split_sha256=sha('prepared/split.json'),upstream_selection=read('preregistered.json'),
             formal_protocol=read('formal/protocol.json'),formal_selection=read('formal/selection.json'),
             device='CPU',cuda_mask=os.environ['CUDA_VISIBLE_DEVICES'])
    emit(dest/'evidence.json',rep)

if __name__=='__main__':
    manifest()
