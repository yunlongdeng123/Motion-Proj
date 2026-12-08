"""同一数据对象、相同输入、相同状态的原生更新重复；定位CUDA数值变化。"""
from pathlib import Path
import sys,json,copy,numpy as np,torch
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
sys.path.insert(0,str(ROOT/'ops'))
from gpu_engine import construct,update,compare
from full_state import restore,pack,cpu
from omegaconf import OmegaConf
state=torch.load(ROOT/'runs/smoke_r2/recovery_input.pt',map_location='cpu')
cfg=OmegaConf.create(state['config']);trainer,dataset,roster=construct(cfg,state)
captured=[];next_image=dataset.train_image_set.next
def capture(*args,**kwargs):
    im,cam=next_image(*args,**kwargs);captured.append((cpu(im),cpu(cam)));return im,cam
dataset.train_image_set.next=capture
states=[];results=[]
for index in range(2):
    restore(state,trainer,dataset)
    compare(state,pack(trainer,dataset,state['next_step'],state['config'],roster))
    results.append(update(trainer,dataset,state['next_step'],cfg.trainer.optim.cache_buffer_freq))
    states.append(pack(trainer,dataset,state['next_step']+1,state['config'],roster))
compare(captured[0],captured[1])
differences=[];non_float=[]
def delta(a,b,path='root'):
    if torch.is_tensor(a):
        assert a.shape==b.shape
        if torch.equal(a,b):return
        if not a.is_floating_point():non_float.append(path);return
        d=(a.double()-b.double()).abs();norm=d/(1+torch.maximum(a.double().abs(),b.double().abs()))
        differences.append(dict(path=path,max_abs=float(d.max()),max_normalized=float(norm.max()),different=int((a!=b).sum()),elements=a.numel()))
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:delta(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for i,(x,y) in enumerate(zip(a,b)):delta(x,y,path+'.'+str(i))
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b),path
    else:assert a==b,path
delta(states[0],states[1]);assert not non_float,non_float
assert results[0]['image_id']==results[1]['image_id']
result=dict(status='FIXED_INPUT_NATIVE_REPETITION_MEASURED',input_tensors_bitwise_equal=True,
    restored_states_bitwise_equal=True,updates=2,results=results,non_float_mismatches=non_float,
    floating_differences=differences,max_normalized=max([x['max_normalized'] for x in differences] or [0.]),
    source='unchanged official CUDA forward/backward and same gpu_engine.update; one persistent dataset object')
(ROOT/'fixed_input_repeat.json').write_text(json.dumps(result,indent=2)+'\n')
torch.save(captured[0],ROOT/'runs/smoke_r2/fixed_input_payload.pt')
print('FIXED_INPUT_REPETITION',result['max_normalized'],len(differences),results)
