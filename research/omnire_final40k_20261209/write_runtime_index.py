from pathlib import Path
import json
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
ART=Path('D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208')
rows=[]
for stage,file,next_step in [('5k','full_005000.pt',5001),('25k','full_025000.pt',25001),('40k','full_040000.pt',40001)]:
    p=ART/'weights'/file;receipt=p.with_name(p.name+'.receipt.json')
    if p.exists() and receipt.exists():
        m=json.loads(receipt.read_text());assert p.stat().st_size==m['bytes']
        proof=p.with_name(p.name+'.validation.json')
        if not proof.exists() or json.loads(proof.read_text())['sha256']!=m['sha256']:
            import torch
            state=torch.load(p,map_location='cpu',weights_only=False);count=[0,0]
            def finite(v):
                if torch.is_tensor(v):
                    count[0]+=1
                    if v.is_floating_point():assert torch.isfinite(v).all();count[1]+=v.numel()
                elif isinstance(v,dict):
                    for x in v.values():finite(x)
                elif isinstance(v,(tuple,list)):
                    for x in v:finite(x)
            finite(state['model']);finite(state['optimizer']);assert state['next_step']==next_step
            proof.write_text(json.dumps(dict(sha256=m['sha256'],next_step=next_step,all_model_and_adam_tensors_finite=True,tensors=count[0],floating_scalars=count[1],native_cuda_restore='remote engineering smoke and 5K continuation are separate evidence'),indent=2));del state
        rows.append(dict(stage=stage,path=str(p),bytes=m['bytes'],sha256=m['sha256'],schema='OmniRe.full_state.v1',next_step=next_step,finite_validation=str(proof)))
result=dict(checkpoints=rows,remote_root='/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208',
    parent_data_vendor_environment='/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208',
    native_commit='e59bda4fa681f829dbb1d65f0de582b0f633c450',python='3.9',torch='2.2.2+cu118',gsplat='1.3.0',pytorch3d='v0.7.5; 2f11ddc5ee7d6bd56f2fb6744a16776fab6536f7',
    working_directory='/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/vendor/drivestudio',
    example='/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/env/bin/python /root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/ops/render_queries.py --checkpoint <full-state> --output <new-dir>',
    dependencies='full original dataset, pinned vendor, compiled CUDA dependencies, ops and query packets remain on remote; weights alone do not contain the original dataset',
    power='KEEP_ON_EXPLICIT_USER',source_original_s1_sha256='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428')
(BASE/'weights_and_runtime.json').write_text(json.dumps(result,indent=2)+'\n');(ART/'weights_and_runtime.json').write_text(json.dumps(result,indent=2)+'\n')
print('WEIGHT_INDEX_ACTUAL_CHECKPOINTS',len(rows))
