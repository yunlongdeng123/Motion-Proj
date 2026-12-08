"""CPU 合同与查询代码校验；不把 CUDA 入口语法检查当作实际渲染。"""
from pathlib import Path
import ast,copy,json,sys
import numpy as np
import torch
from omegaconf import OmegaConf
from gpu_engine import ROOT,VENDOR,compare
from render_queries import inputs

def main():
    torch.set_num_threads(1)
    checks=[]
    for p in sorted((ROOT/'ops').glob('*.py')):
        ast.parse(p.read_text());checks.append('syntax:'+p.name)
    original=OmegaConf.load(VENDOR/'configs/omnire_extended_cam.yaml')
    full=OmegaConf.load(ROOT/'configs/omnire_full_smpl.yaml');no=OmegaConf.load(ROOT/'configs/omnire_no_smpl.yaml')
    assert full.model==original.model and full.trainer==original.trainer
    assert full.seed==original.seed==0
    excluded=copy.deepcopy(full);excluded.model.pop('SMPLNodes');excluded.data.pixel_source.load_smpl=False
    assert excluded==no
    checks+=['native_extended_model_losses_lr_topology_unchanged','no_smpl_only_explicit_branch_removed']
    packets=json.loads((ROOT/'query_packets.json').read_text())
    E0=np.array(packets['origin_world_from_omnire']);errors=[];rays=0
    for packet in packets['packets']:
        for spec in packet['cameras']:
            # Same source code path used by the future native renderer.
            im,cam=inputs(spec,packet['raw'],'native',device='cpu')
            d=im['viewdirs'];assert torch.isfinite(d).all()
            assert float(abs(d.norm(dim=-1)-1).max())<1e-5
            T=np.array(spec['T_source_world_from_camera']);yy,xx=np.indices((320,480))
            ids=np.arange(0,320*480,2003);K=np.array(spec['K'])
            v=np.stack(((xx.flatten()[ids]+.5-K[0,2])/K[0,0],(yy.flatten()[ids]+.5-K[1,2])/K[1,1],np.ones(len(ids))),-1)
            v=v@T[:3,:3].T;v/=np.linalg.norm(v,axis=-1,keepdims=True)
            actual=d.reshape(-1,3)[ids].numpy()@E0[:3,:3].T
            errors.append(float(abs(actual-v).max()));rays+=len(ids)
    assert max(errors)<5e-7
    # Comparison routine must reject a changed optimizer/RNG/model field.
    compare({'x':torch.tensor([1.]),'a':np.array([2])},{'x':torch.tensor([1.]),'a':np.array([2])})
    try:compare({'x':torch.tensor([1.])},{'x':torch.tensor([2.])})
    except AssertionError:checks.append('cold_comparison_rejects_changed_tensor')
    else:raise AssertionError('comparison silently accepted different state')
    result=dict(status='CPU_CONTRACT_AND_QUERY_RAYS_PASSED',checks=checks,views=378,ray_checks=rays,
        world_direction_max_component_error=max(errors),gpu_kernels_executed=0,
        source_scope='native CUDA entry points assembled and syntax checked; actual smoke pending')
    (ROOT/'cpu_contract_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
