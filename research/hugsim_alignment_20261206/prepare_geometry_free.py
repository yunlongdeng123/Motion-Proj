"""Geometry fitting ray evidence excludes the20 new holdout and39 regression times."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import sys,json
import numpy as np
from align_common import ROOT,MV,RECORD,write
from prepare_physics import first_rays
sys.path.insert(0,str(MV/'code'));import waymo_numpy_cpu as native
from fast_matrix import matrix as fast_matrix
native.matrix=fast_matrix
def main():
    split=json.loads((ROOT/'data/geometry/split.json').read_text());fit=set(split['fit_raw']);pb=native.protobuf();origin=None;parts=[]
    for raw,payload,_ in native.records(RECORD,198):
        if raw not in fit:continue
        f=pb.Frame.FromString(payload)
        if origin is None:origin=np.array(f.pose.transform).reshape(4,4)[:3,3]
        points,origins=first_rays(f,pb);offset=np.array([f.map_pose_offset.x,f.map_pose_offset.y,f.map_pose_offset.z]);sel=np.arange(0,len(points),max(1,len(points)//2500))[:2500];p0=origins[sel]+offset-origin;v=points[sel]-origins[sel];length=np.linalg.norm(v,axis=1);distance=np.arange(.5,60,.25);valid=distance[None]<(length[:,None]-.35);p=p0[:,None]+v[:,None]/length[:,None,None].clip(.01)*distance[None,:,None];parts.append(np.unique(np.floor(p[valid]/.25).astype('int32'),axis=0))
    key,n=np.unique(np.concatenate(parts),axis=0,return_counts=True);np.savez_compressed(ROOT/'data/geometry/free.npz',origin_world=origin,keys=key,observations=n,voxel_m=np.array(.25));write(ROOT/'data/geometry/free_receipt.json',dict(fit_raw=sorted(fit),minimum_clearance_before_first_hit_m=.35,voxel_m=.25,free_voxels=len(key),independent_holdout_used=False));print('GEOMETRY_FREE_COMPLETE',len(key),flush=True)
if __name__=='__main__':main()
