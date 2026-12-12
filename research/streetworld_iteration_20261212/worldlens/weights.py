"""CPU-only state-dict compare for unchanged UniAD_SIM inference constructor."""
from cpu_probe import model,torch,Path
from inputs import *
from collections import Counter
def main():
    saved=torch.load(CKPT,map_location='cpu')['state_dict']
    live=model.module.state_dict()
    trainable=dict(model.module.named_parameters())
    missing=sorted(set(live)-set(saved));extra=sorted(set(saved)-set(live))
    unequal=[];nonfinite=[]
    for k in sorted(set(saved)&set(live)):
        if not torch.isfinite(live[k]).all().item():nonfinite.append(k)
        if not torch.equal(live[k].cpu(),saved[k].cpu().to(live[k].dtype)):unequal.append(k)
    summary=dict(checkpoint=sha(CKPT),saved_tensors=len(saved),runtime_tensors=len(live),parameter_tensors=len(trainable),runtime_elements=sum(v.numel() for v in trainable.values()),missing=missing,extra={k:list(saved[k].shape) for k in extra},unequal=unequal,nonfinite=nonfinite,parameter_groups=dict(Counter(k.split('.')[0] for k in trainable)),active_replacements={k:list(live[k].shape) for k in ['query_embedding.weight','reference_points.weight','reference_points.bias'] if k in live},planning_adapter_keys=[k for k in live if 'planning_head.bev_adapter.' in k],active_adapter=model.module.planning_head.with_adapter,active_collision_optim=model.module.planning_head.use_col_optim,anchor_sha256=sha(W/'data/others/motion_anchor_infos_mode6.pkl'))
    print(summary);write(W/'weights.json',summary)
    assert len(extra)==5 and not nonfinite and not unequal and not missing
if __name__=='__main__':main()
