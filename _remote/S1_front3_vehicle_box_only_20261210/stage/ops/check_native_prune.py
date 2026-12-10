"""Run the training model's step-zero prune chain on CPU with the full scene row order."""
import os
from pathlib import Path
import sys

import numpy as np
import torch

from prepare_boxes import ROOT,OUT,read,save_json
sys.path[:0]=[str(ROOT/p) for p in ('code','base_code','engine')]
from models import RoadStatic
from capture_box_init import apply_capture_mask, value_hash


def main():
    torch.set_num_threads(1)
    mask=OUT/'native_capture_mask.npz'
    with np.load(mask) as z:
        xyz=torch.from_numpy(z['xyz_model'])
        keep=torch.from_numpy(~z['remove'])
    meta=read(OUT/'native_selection.json')
    n=len(xyz)
    ids=torch.arange(n)
    signal=(ids%8191).float()/8191
    model=object.__new__(RoadStatic)
    model.surgery=None
    model.research_generation=0
    model.research_next_uid=n
    model.research_uid=ids.clone()
    model._sgcm_lineage_ids=ids.clone()
    model._sgcm_clone_blocked=(ids%13==7)
    shapes={'xyz':('_xyz',(3,)), 'f_dc':('_features_dc',(1,3)), 'f_rest':('_features_rest',(15,3)),
            'opacity':('_opacity',(1,)), 'scaling':('_scaling',(3,)), 'rotation':('_rotation',(4,)),
            't':('_t',(1,)), 'scaling_t':('_scaling_t',(1,)), 'velocity':('_velocity',(3,))}
    groups=[]
    for name,(attribute,shape) in shapes.items():
        source=xyz if name=='xyz' else signal.reshape((n,)+(1,)*len(shape)).expand((n,)+shape).clone()
        param=torch.nn.Parameter(source)
        setattr(model,attribute,param)
        groups.append(dict(name=name,params=[param],lr=1.e-3))
    model.optimizer=torch.optim.Adam(groups,lr=.001)
    per_row=['xyz_gradient_accum','t_gradient_accum','denom','max_radii2D','abc_confidence','abc_birth','abc_error']
    for name in per_row:
        setattr(model,name,ids.clone() if name=='abc_birth' else signal.clone())
    row_state=per_row+['_sgcm_clone_blocked','research_uid','_sgcm_lineage_ids']
    expected={name:value_hash(getattr(model,name),keep) for name in row_state}
    control_rng=torch.get_rng_state().clone()
    receipt=apply_capture_mask(model,mask,OUT/'native_selection.json')
    assert all(torch.equal(g['params'][0],getattr(model,shapes[g['name']][0])) for g in groups)
    assert all(value_hash(getattr(model,name))==expected[name] for name in row_state)
    assert model.research_next_uid==n and model.research_generation==1 and torch.equal(torch.get_rng_state(),control_rng)
    assert receipt['rows_after']==meta['total_after'] and not torch.cuda.is_initialized()
    # A second invocation must fail before changing a row.
    try:
        apply_capture_mask(model,mask,OUT/'native_selection.json')
    except ValueError as exc:
        assert 'Seed counts differ' in str(exc)
    else:
        raise AssertionError('Duplicate pruning unexpectedly succeeded')
    save_json(OUT/'cpu_prune.json',dict(status='PASS_NATIVE_CPU_PRUNE',rows_before=n,rows_after=len(model.get_xyz),
            mask_sha256=receipt['mask_sha256'],parameter_groups=len(groups),per_row_states=len(row_state),optimizer_state_empty=True,
            rng_state_equal=True,repeat_screen_rejected=True,position_source='verified native initial order',
            other_parameters='deterministic CPU fixtures in native tensor shapes',gpu_forwards=0,optimizer_updates=0))
    print('Native CPU row/optimizer/lineage contract verified',n,len(model.get_xyz))


if __name__=='__main__':
    main()
