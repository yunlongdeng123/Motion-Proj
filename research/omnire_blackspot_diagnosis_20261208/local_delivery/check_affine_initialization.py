"""CPU-only mechanism audit; no scene checkpoint is updated."""
from pathlib import Path
import ast,copy,difflib,json
import torch
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208/audit20k')
source=(BASE/'sources/modules_original.py').read_text(encoding='utf-8')
old='''        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)'''
new='''        layer = self.decoder[-1]
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)'''
assert source.count(old)==1;fixed=source.replace(old,new,1)
def load(text):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='AffineTransform')
    namespace=dict(torch=torch,nn=torch.nn,Tensor=torch.Tensor)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'official_affine_class','exec'),namespace)
    return namespace['AffineTransform']
Original,Fixed=load(source),load(fixed)
def instantiate(cls):
    torch.manual_seed(0);return cls(class_name='Affine',n=597,device=torch.device('cpu'))
images=dict(img_idx=torch.tensor([357,358,359]));rgb=torch.tensor([[.35,.47,.60]]*3);target=rgb+torch.tensor([[.02,-.01,.03],[-.03,.04,-.02],[.06,-.02,-.04]])
def backward(m):
    m.zero_grad();a=m(images);pred=(a[:,:,:3]@rgb[:,:,None]+a[:,:,3:])[...,0];loss=(pred-target).square().mean();loss.backward()
    return dict(loss=float(loss.detach()),grad_max={k:float(p.grad.abs().max()) if p.grad is not None else None for k,p in m.named_parameters()},image_transform_spread=float((a-a[:1]).abs().max().detach()))
actual=instantiate(Original);actual.load_state_dict(torch.load(BASE/'sources/affine20k_state.pt',map_location='cpu',weights_only=False));actual_result=backward(actual)
assert actual_result['grad_max']['embedding.weight']==0 and actual_result['grad_max']['decoder.0.weight']==0 and actual_result['grad_max']['decoder.2.weight']==0
probes={}
for name,cls in [('original_fresh',Original),('last_layer_only_zero_candidate',Fixed)]:
    m=instantiate(cls);identity=torch.cat([torch.eye(3),torch.zeros(3,1)],1)
    initial_error=float((m(images)-identity).abs().max().detach());opt=torch.optim.Adam(m.parameters(),lr=.001);history=[]
    for _ in range(2):history.append(backward(m));opt.step()
    probes[name]=dict(initial_identity_max_error=initial_error,synthetic_steps=history,final_transform_spread=float((m(images)-m(images)[:1]).abs().max().detach()))
assert probes['original_fresh']['synthetic_steps'][-1]['grad_max']['embedding.weight']==0
assert probes['last_layer_only_zero_candidate']['synthetic_steps'][-1]['grad_max']['embedding.weight']>0
dest=BASE/'repro_candidate';dest.mkdir(exist_ok=True)
(dest/'modules_affine_fix.py').write_text(fixed,encoding='utf-8')
(dest/'affine_gradient.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),fixed.splitlines(True),fromfile='a/models/modules.py',tofile='b/models/modules.py')),encoding='utf-8')
result=dict(actual_20k=actual_result,synthetic_cpu_mechanism_checks=probes,scene_training_updates=0,cpu_synthetic_affine_updates=4,
    current_vendor_changed=False,current_checkpoints_changed=False,candidate_scene_quality='NOT_TESTED',primary_source='https://github.com/ziyc/drivestudio/pull/38')
(BASE/'affine_gradient_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
