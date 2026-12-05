"""Held-out real body-frame first-return LiDAR, excluded from every new fit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import json,sys
import numpy as np
from align_common import ROOT,MV,RECORD,write,sha
from physics import PhysicalWorld
from prepare_physics import first_rays
sys.path.insert(0,str(MV/'code'));import waymo_numpy_cpu as native
from fast_matrix import matrix
native.matrix=matrix

def main():
    w=PhysicalWorld();split=json.loads((ROOT/'data/geometry/split.json').read_text());raws=set(split['regression_raw']+split['incremental_holdout_raw']);mapping=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track'];target={mapping[str(k)]:k for k in [10,21,4,8]};clouds={k:[] for k in target.values()};pb=native.protobuf()
    for raw,payload,_ in native.records(RECORD,198):
        if raw not in raws:continue
        frame=pb.Frame.FromString(payload);points,_=first_rays(frame,pb);points+=w.offset(float(w.times[raw]))
        for o in w.objects(float(w.times[raw])):
            if o['track_id'] not in target:continue
            T=np.asarray(o['pose']);local=(points-T[:3,3])@T[:3,:3];local=local[(abs(local)<=np.array(o['dimensions'])/2+.08).all(1)];n=min(len(local),2000)
            if n:clouds[target[o['track_id']]].append(np.c_[local[np.linspace(0,len(local)-1,n).astype(int)],np.full(n,raw)])
    counts={}
    for aid,parts in clouds.items():
        p=np.concatenate(parts);np.savez_compressed(ROOT/f'data/geometry/actor_validation_{aid}.npz',xyz_body_m=p[:,:3].astype('float32'),raw=p[:,3].astype('int32'));counts[str(aid)]=len(p)
    write(ROOT/'data/geometry/actor_validation_receipt.json',dict(status='COMPLETE',counts=counts,raws=sorted(raws),source_sha256=sha(RECORD),independent_of_new_fitting=True,geometry='held-out visible body surface returns; no fabricated wheel or contour truth'))
if __name__=='__main__':main()
