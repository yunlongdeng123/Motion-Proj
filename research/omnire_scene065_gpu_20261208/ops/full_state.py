"""训练恢复侧车：完整 Adam、增密统计、误差采样和 RNG；不改模型算法。"""
from pathlib import Path
import copy
import random
import numpy as np
import torch

STATS=('xys_grad_norm','vis_counts','max_2Dsize','step','cur_frame','in_test_set')
SAMPLER=('image_error_buffer','image_error_buffered','_downscale_factor','_old_downscale_factor')


def cpu(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu(x) for x in v)
    return copy.deepcopy(v)


def pack(trainer,dataset,next_step,config,roster):
    source=dataset.pixel_source
    return dict(schema='OmniRe.full_state.v1',next_step=int(next_step),config=cpu(config),roster=roster,
        model=cpu(trainer.state_dict()),optimizer=cpu(trainer.optimizer.state_dict()),
        scene_aabb=cpu(getattr(trainer,'aabb',None)),
        groups=[dict(name=g['name'],shapes=[list(p.shape) for p in g['params']]) for g in trainer.optimizer.param_groups],
        statistics={k:{a:cpu(getattr(m,a)) for a in STATS if hasattr(m,a)} for k,m in trainer.models.items()},
        grad_scaler=cpu(trainer.grad_scaler.state_dict()) if hasattr(trainer,'grad_scaler') else None,
        sampler={a:cpu(getattr(source,a)) for a in SAMPLER if hasattr(source,a)},
        camera_sampler={str(k):{a:cpu(getattr(c,a)) for a in ['image_error_maps','downscale_factor'] if hasattr(c,a)}
                        for k,c in source.camera_data.items()},
        rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def save(path,trainer,dataset,next_step,config,roster):
    p=Path(path);assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');torch.save(pack(trainer,dataset,next_step,config,roster),tmp);tmp.replace(p)


def restore(state,trainer,dataset):
    assert state['schema']=='OmniRe.full_state.v1'
    # Caller constructs the same active model classes before this restore.
    def to_device(v):
        if torch.is_tensor(v):return v.to(getattr(trainer,'device','cpu'))
        if isinstance(v,dict):return {k:to_device(x) for k,x in v.items()}
        if isinstance(v,list):return [to_device(x) for x in v]
        if isinstance(v,tuple):return tuple(to_device(x) for x in v)
        return copy.deepcopy(v)
    trainer.load_state_dict(to_device(state['model']))
    trainer.initialize_optimizer()
    groups=[dict(name=g['name'],shapes=[list(p.shape) for p in g['params']]) for g in trainer.optimizer.param_groups]
    assert groups==state['groups'],'optimizer parameter names/shapes changed'
    # Adam CPU step tensors can otherwise alias and mutate the saved payload.
    trainer.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    def put(obj,key,value):
        old=getattr(obj,key,None)
        device=old.device if torch.is_tensor(old) else getattr(obj,'device',torch.device('cpu'))
        setattr(obj,key,value.to(device).clone() if torch.is_tensor(value) else copy.deepcopy(value))
    for name,values in state['statistics'].items():
        # Official load_state_dict injects `step` into non-Gaussian modules.
        # Restore the original Python attribute set as well as tensor values.
        for key in STATS:
            if key not in values and key in trainer.models[name].__dict__:
                delattr(trainer.models[name],key)
        for key,v in values.items():put(trainer.models[name],key,v)
    frames=[v['cur_frame'] for v in state['statistics'].values() if 'cur_frame' in v]
    if frames and hasattr(trainer,'cur_frame'):
        put(trainer,'cur_frame',frames[0])
    if state['grad_scaler'] is not None:trainer.grad_scaler.load_state_dict(state['grad_scaler'])
    for key,v in state['sampler'].items():put(dataset.pixel_source,key,v)
    for name,values in state['camera_sampler'].items():
        key=next(k for k in dataset.pixel_source.camera_data if str(k)==name)
        for a,v in values.items():put(dataset.pixel_source.camera_data[key],a,v)
    random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy']);torch.set_rng_state(state['rng']['torch'].cpu())
    if torch.cuda.is_available():torch.cuda.set_rng_state_all([v.cpu() for v in state['rng']['cuda']])
    return state['next_step']


def verify_cpu(output):
    """真实 Adam、采样误差缓冲及增密统计的保存/恢复下一步验证。"""
    import json
    from types import SimpleNamespace
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.randn(9,3));self.step=0
            self.models={'Background':SimpleNamespace(device=torch.device('cpu'),xys_grad_norm=torch.rand(9),
                vis_counts=torch.ones(9),max_2Dsize=torch.rand(9),step=0)}
            self.initialize_optimizer()
        def initialize_optimizer(self):self.optimizer=torch.optim.Adam([dict(params=[self.weight],name='Background#xyz',lr=.01)])
        def state_dict(self):
            v=super().state_dict();v['step']=self.step;return v
        def load_state_dict(self,v):
            self.step=v.pop('step');return super().load_state_dict(v)
    def data():return SimpleNamespace(pixel_source=SimpleNamespace(image_error_buffer=torch.arange(1,10).float(),
        image_error_buffered=True,_downscale_factor=1.,_old_downscale_factor=[],camera_data={0:SimpleNamespace(device=torch.device('cpu'),
        image_error_maps=torch.rand(2,3,4),downscale_factor=1.)}))
    def advance(t,d):
        idx=torch.multinomial(d.pixel_source.image_error_buffer,3,replacement=False)
        x=torch.randn(3,3)+np.random.rand()+random.random()
        t.optimizer.param_groups[0]['lr']=.01*np.exp(-t.step*.03)
        t.optimizer.zero_grad();loss=(t.weight[idx]*x).square().mean();loss.backward();t.optimizer.step()
        t.models['Background'].xys_grad_norm+=1;t.step+=1
        return idx.clone(),loss.detach().clone(),t.weight.detach().clone()
    torch.manual_seed(17);np.random.seed(17);random.seed(17)
    t,d=Small(),data()
    for _ in range(4):advance(t,d)
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    save(p,t,d,4,{},{});expected=advance(t,d)
    state=torch.load(p,map_location='cpu',weights_only=False);u,e=Small(),data();next_step=restore(state,u,e)
    actual=advance(u,e)
    assert all(torch.equal(a,b) for a,b in zip(expected,actual))
    assert torch.equal(t.models['Background'].xys_grad_norm,u.models['Background'].xys_grad_norm)
    result=dict(status='CPU_SMALL_REAL_ADAM_RECOVERY_PASSED',next_step=next_step,
        sampled_indices_equal=True,next_loss_difference=0.,next_weights_max_difference=0.,
        scope='small CPU graph; native densification/cold CUDA replay remains a mandatory GPU gate')
    p.with_suffix('.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':
    import sys
    verify_cpu(sys.argv[1])
