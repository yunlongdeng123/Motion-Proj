"""Sparse, observed training-only road witnesses for deletion supervision."""
import numpy as np
import json
from pathlib import Path
import torch
from plyfile import PlyData
from pair_losses import labels_of,erode
from front3_data import historical_front

def project(points,cam):
    hom=np.c_[points,np.ones(len(points))]
    view=hom@cam.world_view_transform.detach().cpu().numpy()
    clip=hom@cam.full_proj_transform.detach().cpu().numpy()
    ndc=clip[:,:2]/np.maximum(clip[:,3:4],1e-8)
    uv=(ndc+1)*np.array([cam.image_width,cam.image_height])/2-.5
    return np.rint(uv).astype(int),view[:,2]

def build_witnesses(scene,args,sgcm):
    # Every source sample retains its acquisition frame. No validation evidence.
    d=PlyData.read(args.source_path+'/points3d.ply')['vertex'].data
    world=np.stack([d[k] for k in ['x','y','z']],1)
    raw=np.rint((d['nx']+1.98)/.02).astype(int)
    assert not np.any(raw%5==4)
    transform=np.loadtxt(args.source_path+'/transform_matrix.txt')
    points=world@transform[:3,:3].T+transform[:3,3]
    plane=sgcm.plane_model
    ground=abs(points@plane[:3]+plane[3])/sgcm.model_scale<.18
    cams=sorted((c for c in scene.getTrainCameras() if historical_front(c)),key=lambda c:c.timestamp)
    cache={int(round((c.timestamp+1.98)/.02)):c for c in cams}
    source_points=[];colors=[];source_raw=[]
    for r,cam in cache.items():
        ids=np.flatnonzero(ground&(raw==r))
        if not len(ids):continue
        uv,z=project(points[ids],cam);h,w=cam.image_height,cam.image_width
        good=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        ids=ids[good];uv=uv[good];z=z[good]
        bg=erode((labels_of(cam)==0).float(),2).cpu().numpy()[0]>.5
        sky=cam.sky_mask.cpu().numpy()[0]
        dep=cam.pts_depth.cpu().numpy()[0]
        ok=bg[uv[:,1],uv[:,0]]&(~sky[uv[:,1],uv[:,0]])
        measured=dep[uv[:,1],uv[:,0]]
        # A LiDAR background point is colored only where its own surface was visible.
        ok&=(measured>0)&(abs(measured-z)<max(.30*sgcm.model_scale,.005))
        ids=ids[ok];uv=uv[ok]
        if len(ids):
            source_points.append(points[ids]);colors.append(cam.original_image[:,uv[:,1],uv[:,0]].T.numpy())
            source_raw.append(np.full(len(ids),r))
    if not source_points:return {},{'source_observed_points':0,'witness_pixels':0,'frames':0}
    points=np.concatenate(source_points);colors=np.concatenate(colors);source_raw=np.concatenate(source_raw)
    out={};total=0
    for r,cam in cache.items():
        ids=np.flatnonzero((abs(source_raw-r)>=5)&(abs(source_raw-r)<=60))
        uv,z=project(points[ids],cam);h,w=cam.image_height,cam.image_width
        good=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        ids=ids[good];uv=uv[good];z=z[good]
        labels=labels_of(cam).cpu().numpy()[0];dep=cam.pts_depth.cpu().numpy()[0]
        # This path targets A9; other vehicles are never used as road truth.
        good=(labels[uv[:,1],uv[:,0]]==10)&(dep[uv[:,1],uv[:,0]]>0)
        good&=z>dep[uv[:,1],uv[:,0]]+.30*sgcm.model_scale
        ids=ids[good];uv=uv[good];z=z[good]
        if not len(ids):continue
        # One closest background witness per target pixel; reject photometric
        # conflicts across source observations rather than average a car/road mix.
        linear=uv[:,1]*w+uv[:,0];order=np.lexsort((z,linear));linear=linear[order];ids=ids[order];uv=uv[order]
        unique,first,counts=np.unique(linear,return_index=True,return_counts=True)
        selected=[]
        for start,count in zip(first,counts):
            c=colors[ids[start:start+count]]
            if count>=2 and np.max(c.std(0))>.06:continue
            selected.append(start)
        if not selected:continue
        selected=np.asarray(selected);xy=uv[selected];c=colors[ids[selected]]
        mask=np.zeros((1,h,w),np.float32);rgb=np.zeros((3,h,w),np.float32)
        mask[0,xy[:,1],xy[:,0]]=1;rgb[:,xy[:,1],xy[:,0]]=c.T
        # A road surface observed in another frame is NOT deletion-state RGB
        # truth when a retained vehicle can occlude it now. Use fixed tracked
        # 3D-box projections, independent of learned alpha or model mistakes.
        roster=json.loads((Path(args.editable_root)/'actor_roster.json').read_text())
        target_track=roster['10']
        observation=json.loads((Path(args.editable_observations)/f'observations/{r:03d}.json').read_text())
        for box in observation['boxes']:
            if box['track']==target_track:continue
            half=np.asarray(box['dimensions'])/2+.25
            local=np.array([[x,y,z] for x in [-half[0],half[0]] for y in [-half[1],half[1]] for z in [-half[2],half[2]]])
            matrix=transform@np.array(box['world_from_actor']).reshape(4,4)
            corners=local@matrix[:3,:3].T+matrix[:3,3]
            uv_box,depth_box=project(corners,cam)
            if np.all(depth_box<=0):continue
            if np.any(depth_box<=0):
                # Near-plane ambiguity receives no background RGB target.
                mask[:]=0
                break
            lo=uv_box.min(0)-2;hi=uv_box.max(0)+3
            x0,y0=np.maximum(lo,[0,0]);x1,y1=np.minimum(hi,[w,h])
            if x1>x0 and y1>y0:mask[:,y0:y1,x0:x1]=0
        rgb*=mask
        if not mask.any():continue
        out[r]=(torch.from_numpy(rgb),torch.from_numpy(mask));total+=int(mask.sum())
    return out,{'source_observed_points':len(points),'witness_pixels':total,'frames':len(out),
        'source_raws':sorted(set(map(int,source_raw))),
        'policy':'training-only observed static road, source visible-depth agreement, target behind A9; exclude retained tracked 3D-box projections expanded25cm+2px; no unknown RGB invented'}
