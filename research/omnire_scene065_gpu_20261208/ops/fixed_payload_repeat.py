"""用采集的真实输入重放原生更新；仅省去重复的全场景文件解码。"""
from pathlib import Path
from types import SimpleNamespace
import sys,copy,json,numpy as np,torch
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from gpu_engine import update,compare
from full_state import restore,pack,cpu
from omegaconf import OmegaConf
from utils.misc import import_str
from datasets.base.pixel_source import ScenePixelSource
state=torch.load(ROOT/'runs/smoke_r2/recovery_input.pt',map_location='cpu')
input_payload=torch.load(ROOT/'runs/smoke_r2/fixed_input_payload.pt',map_location='cpu')
cfg=OmegaConf.create(state['config']);working=copy.deepcopy(cfg)
for name in list(working.model):
    if name not in state['model']['models']:working.model.pop(name)
trainer=import_str(working.trainer.type)(**working.trainer,num_timesteps=199,model_config=working.model,
    num_train_images=597,num_full_images=597,test_set_indices=[],scene_aabb=state['scene_aabb'],device=torch.device('cuda'))
source=SimpleNamespace(device=torch.device('cpu'),data_cfg=cfg.data.pixel_source,num_imgs=597,num_cams=3,
    buffer_ratio=cfg.data.pixel_source.sampler.buffer_ratio,camera_data={int(k):SimpleNamespace(device=torch.device('cpu')) for k in state['camera_sampler']})
for k,v in state['sampler'].items():setattr(source,k,copy.deepcopy(v))
for k,values in state['camera_sampler'].items():
    for key,value in values.items():setattr(source.camera_data[int(k)],key,copy.deepcopy(value))
candidate=torch.arange(597);seen=[]
def next_input(downscale):
    assert downscale==1
    picked=ScenePixelSource.propose_training_image(source,candidate)
    expected=int(input_payload[0]['img_idx'].flatten()[0]);assert int(picked)==expected,(picked,expected)
    value=cpu(input_payload);seen.append(cpu(value));return value
dataset=SimpleNamespace(pixel_source=source,train_image_set=SimpleNamespace(next=next_input))
for name in trainer.gaussian_classes:trainer.models[name].num_train_images=3
records=[];states=[];fingerprint=cpu(state)
for _ in range(2):
    restore(state,trainer,dataset)
    compare(fingerprint,state) # restore and prior update may not mutate snapshot
    compare(state,pack(trainer,dataset,state['next_step'],state['config'],state['roster']))
    records.append(update(trainer,dataset,state['next_step'],cfg.trainer.optim.cache_buffer_freq))
    states.append(pack(trainer,dataset,state['next_step']+1,state['config'],state['roster']))
    compare(fingerprint,state)
compare(seen[0],seen[1]);rows=[]
def diff(a,b,path='root'):
    if torch.is_tensor(a):
        assert a.shape==b.shape and a.dtype==b.dtype
        if torch.equal(a,b):return
        assert a.is_floating_point(),path
        delta=(a.double()-b.double()).abs();norm=delta/(1+torch.maximum(a.double().abs(),b.double().abs()))
        rows.append(dict(path=path,max_abs=float(delta.max()),max_normalized=float(norm.max()),different=int((a!=b).sum()),elements=a.numel()))
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:diff(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for i,(x,y) in enumerate(zip(a,b)):diff(x,y,path+'.'+str(i))
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
    else:assert a==b,(path,a,b)
diff(states[0],states[1])
out=dict(status='FIXED_INPUT_NATIVE_REPETITION_MEASURED',input_tensors_bitwise_equal=True,restored_states_bitwise_equal=True,
    saved_payload_immutable=True,updates=2,results=records,non_float_mismatches=[],floating_differences=rows,
    max_normalized=max([x['max_normalized'] for x in rows] or [0.]),source='recorded actual RGB/depth/calibration/rays; native sampler RNG replay; original CUDA training update; no full data-loader qualification claim')
(ROOT/'fixed_payload_repeat.json').write_text(json.dumps(out,indent=2)+'\n');print('FIXED_PAYLOAD_RESULT',out['max_normalized'],len(rows),records)
