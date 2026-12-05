"""Matched front-three HUGSIM inputs, original measured geometry and explicit provenance."""
import json,os,pickle,shutil,time
import numpy as np
import cv2
from align_common import ROOT,MV,OLD,write,rigid
from physics import PhysicalWorld

def ply(path,xyz,rgb):
    dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('nx','<f4'),('ny','<f4'),('nz','<f4'),('red','u1'),('green','u1'),('blue','u1')];v=np.zeros(len(xyz),dtype=dtype)
    for i,k in enumerate(['x','y','z']):v[k]=xyz[:,i]
    for i,k in enumerate(['red','green','blue']):v[k]=np.rint(np.clip(rgb[:,i],0,1)*255)
    with open(path,'wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(v))+'\n'+''.join('property '+('uchar' if t=='u1' else 'float')+' '+k+'\n' for k,t in dtype)+'end_header\n').encode());v.tofile(f)
def main():
    out=ROOT/('data/hugsim'+os.environ.get('HUGSIM_SUFFIX',''));out.mkdir(parents=True,exist_ok=False);world=PhysicalWorld();views=json.loads((MV/'data/views.json').read_text());E=world.ego_pose(0);cv=np.eye(4);cv[:3,:3]=[[0,-1,0],[0,0,-1],[1,0,0]];M=cv@np.linalg.inv(E);write(out/'world_transform.json',dict(T_hugsim_from_world=M.tolist()))
    x=world.xyz+world.origin;eligible=np.flatnonzero(np.linalg.norm((x-E[:3,3])[:,:2],axis=1)<100);ids=eligible[np.linspace(0,len(eligible)-1,min(200000,len(eligible))).astype(int)];x=x[ids];sumrgb=np.zeros((len(x),3));weight=np.zeros(len(x));roadvotes=np.zeros(len(x));frames=[];verts={};start=time.time()
    C=np.eye(4);C[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]] # object length,down,width -> vehicle FLU
    owners={};source=json.loads((ROOT.parent/'closed_loop_counterfactual_20261203/assets/scene.json').read_text())
    # Resolve the complete track identity from an actual simultaneous labelled frame.
    for f in source['frames']:
        labels=world.frames[f['raw']]['boxes']
        for actor in f['actors']:
            p=np.array(actor['pose'])[:3,3];near=min(labels,key=lambda b:np.linalg.norm(np.array(b['xyz'])-p));distance=np.linalg.norm(np.array(near['xyz'])-p)
            if distance<.1:owners[str(actor['id'])]=near['track_id']
    assert owners['10']=='NTjq-OhZ_97OMJ4xwJAxXg';write(ROOT/'data/actor_mapping.json',dict(owner_to_track=owners,track_to_owner={v:int(k) for k,v in owners.items()}))
    # Keep the same editable actor roster in both backends, including stationary actors.
    roster=set(owners.values())
    for v in views:
        raw=v['raw'];cam=v['camera'];dst=out/'images'/cam/f'{raw:06}.png';dst.parent.mkdir(parents=True,exist_ok=True);os.link(MV/v['image'],dst)
        T=np.array(v['T_world_from_camera']);K=np.array(v['K']);dynamic={};time_s=float((v['model_timestamp']+1.98)/.2);T[:3,3]+=world.offset(time_s)
        for obj in world.objects(time_s):
            tid=obj['track_id']
            if tid not in roster:continue
            body=np.array(obj['pose']);body[:3,3]-=body[:3,2]*obj['dimensions'][2]/2;dynamic[tid]=(M@body@C).tolist()
            l,w,h=obj['dimensions'];verts[tid]=[[a*l,b*h,c*w] for a in [-.5,.5] for b in [-1,0] for c in [-.5,.5]]
        frames.append(dict(rgb_path=str(dst.relative_to(out)),camtoworld=(M@T).tolist(),intrinsics=K.tolist(),width=v['W'],height=v['H'],timestamp=time_s,dynamics=dynamic,raw=raw,camera=cam,train=v['train']))
        if not v['train']:continue
        P=np.linalg.inv(T);p=x@P[:3,:3].T+P[:3,3];q=p@K.T;uv=q[:,:2]/q[:,2:].clip(.01);good=(p[:,2]>.2)&(uv[:,0]>=1)&(uv[:,0]<v['W']-1)&(uv[:,1]>=1)&(uv[:,1]<v['H']-1);i=np.flatnonzero(good);xy=uv[i].astype(int)
        depth=np.load(MV/'data/lidar_fast'/f'{raw:03}_{cam}.npz')['depth'];known=(depth[xy[:,1],xy[:,0]]>.2)&(abs(depth[xy[:,1],xy[:,0]]-p[i,2])<.3);i=i[known];xy=xy[known]
        image=cv2.cvtColor(cv2.imread(str(dst)),cv2.COLOR_BGR2RGB);sumrgb[i]+=image[xy[:,1],xy[:,0]]/255.;weight[i]+=1
        # Initial ground selection by measured height around road-lane centreline.
        if raw%20==0:print('HUGSIM_PREP',raw,cam,int((weight>0).sum()),flush=True)
    valid=weight>0;x=x[valid];rgb=sumrgb[valid]/weight[valid,None];hx=x@M[:3,:3].T+M[:3,3]
    # Local road elevation follows measured low surfaces; no generated RGB/depth.
    from scipy.spatial import cKDTree
    tree=cKDTree(x[:,:2]);_,near=tree.query(x[:,:2],k=16);z=np.quantile(x[near,2],.15,axis=1);ground=(abs(x[:,2]-z)<.12)
    ply(out/'points3d.ply',hx[~ground],rgb[~ground]);ply(out/'ground_points3d.ply',hx[ground],rgb[ground]);np.savez_compressed(out/'initial_points.npz',xyz_hugsim=hx.astype('float32'),rgb=rgb.astype('float32'),ground=ground)
    write(out/'meta_data.json',dict(frames=frames,verts=verts));front=np.array([f['camtoworld'] for f in frames if f['camera']=='CAM_FRONT']);pickle.dump((front,None,None),open(out/'ground_param.pkl','wb'))
    write(out/'receipt.json',dict(status='PREPARED',images=len(frames),train=sum(f['train'] for f in frames),test=sum(not f['train'] for f in frames),initial_non_ground=int((~ground).sum()),initial_ground=int(ground.sum()),actors=len(verts),source='same original rectified front3 and train-only measured LiDAR; no diffusion',semantic_backend='pending frozen Cityscapes segmentation',changes_from_authors_preprocessing=['measured LiDAR instead of estimated monocular depth','actual exposure-aligned rectified camera poses','matched 160/39 time split'],elapsed_s=time.time()-start));print('HUGSIM_INPUTS_PREPARED',flush=True)
if __name__=='__main__':main()
