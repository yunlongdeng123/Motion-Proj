"""Official UniAD client and FIFO; only broken legacy display code is disabled."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
REPO=Path('/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/runtime_sources/UniAD_SIM')
sys.path[:0]=[str(REPO),str(REPO/'tools/closeloop'),str(ROOT)]
os.chdir(REPO)
import numpy as np
import torch

for name,value in [('float',float),('int',int),('bool',bool),('complex',complex),('object',object)]:
    if name not in np.__dict__:setattr(np,name,value)
cap=int(os.environ.get('HUGSIM_NATIVE_POLICY_CAP_MIB','4096'))
torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)

import dataparser
original_parse=dataparser.parse_raw
last={};counter=0


def traced_parse(raw,*args,**kwargs):
    result=original_parse(raw,*args,**kwargs)
    from input_contract import patch_result,metadata
    mode=os.environ.get('HUGSIM_INPUT_MODE','native')
    patch_result(result,raw[1],mode,float(os.environ.get('HUGSIM_INPUT_RECT_Y','0')))
    last['input_fields']=dict(mode=mode,can_bus=metadata(result)['can_bus'].tolist(),l2g_r_mat=result['l2g_r_mat'].detach().cpu().numpy().tolist(),l2g_t=result['l2g_t'].detach().cpu().numpy().tolist())
    last['info']=raw[1]
    last['tensor_sha256']=hashlib.sha256(result['img'].detach().cpu().numpy().tobytes()).hexdigest()
    return result
if os.environ.get('HUGSIM_NATIVE_DISABLE_TAP') != '1' or os.environ.get('HUGSIM_INPUT_MODE','native')!='native':
    dataparser.parse_raw=traced_parse

import mmcv.parallel
original_parallel=mmcv.parallel.MMDataParallel


class RecordedParallel(original_parallel):
    def __call__(self,*args,**kwargs):
        global counter
        if not hasattr(self,'alignment_head_snapshot'):
            from head_probe import attach
            self.alignment_head_snapshot=attach(self.module)
        result=super().__call__(*args,**kwargs)
        row=result[0];points=row if 'boxes_3d' in row else row.get('pts_bbox',{})
        def arr(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
        data=dict(step=counter,trajectory_lidar_right_forward_m=arr(row['planning']['result_planning']['sdc_traj'][0]).tolist(),
            tensor_sha256=last['tensor_sha256'],input_timestamp=last['info']['timestamp'],
            source='actual UniAD result; head and FIFO unchanged; input patch explicitly recorded',fabricated=False,
            input_fields=last['input_fields'],head_probe=self.alignment_head_snapshot(),
            actual_result_keys=list(row),actual_nested_bbox_keys=list(row.get('pts_bbox',{})),
            memory_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        for suffix,label in [('', 'tracking'),('_det','detection')]:
            points=row if 'boxes_3d'+suffix in row else row.get('pts_bbox',{})
            obj=points.get('boxes_3d'+suffix)
            if obj is None:continue
            corners=arr(obj.corners).tolist() if len(obj.tensor) else []
            data[label]=dict(corners_lidar=corners,scores=arr(points['scores_3d'+suffix]).tolist(),labels=arr(points['labels_3d'+suffix]).tolist())
            if not suffix and 'track_ids' in points:data[label]['track_ids']=arr(points['track_ids']).tolist()
        output=Path(sys.argv[sys.argv.index('--output')+1]);dest=output/'policy';dest.mkdir(parents=True,exist_ok=True)
        (dest/f'{counter:04}.json').write_text(json.dumps(data,allow_nan=False)+'\n');counter+=1
        return result
if os.environ.get('HUGSIM_NATIVE_DISABLE_TAP') != '1':
    mmcv.parallel.MMDataParallel=RecordedParallel

source=(REPO/'tools/closeloop/e2e.py').read_text()
for line in ['from tools.closeloop.visualizer import draw_bev, draw_proj\n',
             'from visualizer import save_visualize_img, to_video\n']:
    assert source.count(line)==1
    source=source.replace(line,'')
start=source.index('        # results post processing\n')
end=source.index('        if results is not None:\n',start)
removed=source[start:end]
assert "results[0]['pts_bbox']['score_list']" in removed and 'process.start()' in removed
source=source[:start]+"        # Display-only compatibility: raw results are archived by the passive tap.\n"+source[end:]
source=source.replace('            to_video(output_folder)\n','            # Video is produced by official closed_loop.py.\n')
exec(compile(source,str(REPO/'tools/closeloop/e2e.py')+'[display-compatibility]','exec'),dict(__name__='__main__',__file__=str(REPO/'tools/closeloop/e2e.py')))
