"""Fresh S1 geometry branch:140 fitting,39 regression,20 incremental holdout times."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import json,sys,time
import cv2,numpy as np
from scipy.spatial import cKDTree
from align_common import ROOT,MV,RECORD,write,sha
from physics import PhysicalWorld
from prepare_physics import first_rays
sys.path.insert(0,str(MV/'code'));import waymo_numpy_cpu as native
from fast_matrix import matrix as fast_matrix
native.matrix=fast_matrix

def main():
    out=ROOT/('data/geometry'+os.environ.get('GEOMETRY_SUFFIX',''));out.mkdir(parents=True,exist_ok=False);pb=native.protobuf();world=PhysicalWorld();mapping=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track'];target={mapping[str(a)]:a for a in [10,21,4,8]};held=[i for i in list(range(60,72))+list(range(150,162)) if i%5!=4];fit=[i for i in range(199) if i%5!=4 and i not in held];assert len(held)==20 and len(fit)==140
    views=json.loads((MV/'data/views.json').read_text())
    for v in views:
        v['T_source_world_from_camera']=v['T_world_from_camera'];T=np.array(v['T_world_from_camera']);T[:3,3]+=world.offset(float((v['model_timestamp']+1.98)/.2));v['T_world_from_camera']=T.tolist()
    byraw={i:[v for v in views if v['raw']==i] for i in range(199)};lane=np.concatenate([l['xyz'] for l in world.lanes]);tree=cKDTree(lane[:,:2]);road=[];evaluation=[];body={a:[] for a in target.values()};crops=[];started=time.time();cv2.setNumThreads(2)
    for raw,payload,_ in native.records(RECORD,198):
        f=pb.Frame.FromString(payload);E=np.array(f.pose.transform).reshape(4,4);points,origins=first_rays(f,pb);local=(points-E[:3,3])@E[:3,:3];sensors=np.array([np.array(c.extrinsic.transform).reshape(4,4)[:3,3] for c in f.context.laser_calibrations]);lo=sensors.min(0)-[.2,.2,.2];hi=sensors.max(0)+[.2,.2,.2];keep=~((local[:,0]>lo[0])&(local[:,0]<hi[0])&(local[:,1]>lo[1])&(local[:,1]<hi[1])&(local[:,2]>.08)&(local[:,2]<hi[2]));points+=world.offset(float(world.times[raw]));objects=world.objects(float(world.times[raw]))
        for o in objects:
            T=np.asarray(o['pose']);p=(points-T[:3,3])@T[:3,:3];dims=np.array(o['dimensions']);inside=(abs(p)<dims/2+.08).all(1);label=next(x for x in f.laser_labels if x.id==o['track_id']);velocity=(E[:3,:3]@np.array([label.metadata.speed_x,label.metadata.speed_y,0.]))@T[:3,:3];swept=(abs(p)<dims/2+.2+.1*abs(velocity)).all(1);keep&=~swept
            if raw in fit and o['track_id'] in target:
                actor=target[o['track_id']];b=p[inside];b=b[np.linspace(0,len(b)-1,min(len(b),1500)).astype(int)] if len(b) else b;body[actor].append(b.astype('float32'))
        x=points[keep];d,idx=tree.query(x[:,:2]);z=lane[idx,2];ground=(d<8)&(abs(x[:,2]-z)<.3);x=x[ground]
        colors=np.zeros((len(x),3));weights=np.zeros(len(x))
        for v in byraw[raw]:
            T=np.linalg.inv(np.array(v['T_world_from_camera']));p=x@T[:3,:3].T+T[:3,3];q=p@np.array(v['K']).T;uv=q[:,:2]/q[:,2:].clip(.01);good=(p[:,2]>.2)&(p[:,2]<60)&(uv[:,0]>=1)&(uv[:,0]<v['W']-1)&(uv[:,1]>=1)&(uv[:,1]<v['H']-1);ids=np.flatnonzero(good);xy=uv[ids].astype(int);depth=np.load(MV/'data/lidar_fast'/f'{raw:03}_{v["camera"]}.npz')['depth'];visible=(depth[xy[:,1],xy[:,0]]>.2)&(abs(depth[xy[:,1],xy[:,0]]-p[ids,2])<.25);ids,xy=ids[visible],xy[visible]
            image=cv2.cvtColor(cv2.imread(str(MV/v['image'])),cv2.COLOR_BGR2RGB);colors[ids]+=image[xy[:,1],xy[:,0]]/255;weights[ids]+=1
        valid=weights>0;x=x[valid];color=colors[valid]/weights[valid,None];_,index=np.unique(np.floor(x/.18).astype(int),axis=0,return_index=True);batch=np.c_[x[index],color[index],np.full(len(index),raw)].astype('float32');(road if raw in fit else evaluation).append(batch)
        if raw in fit or raw in held or raw%5==4:
            for v in byraw[raw]:
                full=cv2.imread(str(MV/'data/raw_images'/f'{raw:03}_{v["camera"]}.png'));h,w=full.shape[:2];K=np.array(v['K']);K[0]*=w/v['W'];K[1]*=h/v['H'];cal=next(c for c in f.context.camera_calibrations if c.name=={'CAM_FRONT':1,'CAM_FRONT_LEFT':2,'CAM_FRONT_RIGHT':3}[v['camera']]);dist=np.array(cal.intrinsic[4:9]);full=cv2.undistort(full,K,dist);W2C=np.linalg.inv(np.array(v['T_world_from_camera']))
                for obj in world.objects(float((v['model_timestamp']+1.98)/.2)):
                    if obj['track_id'] not in target:continue
                    T=np.asarray(obj['pose']);l,ww,hh=obj['dimensions'];corner=np.array([[a*l,b*ww,c*hh] for a in [-.5,.5] for b in [-.5,.5] for c in [-.5,.5]])@T[:3,:3].T+T[:3,3];p=corner@W2C[:3,:3].T+W2C[:3,3]
                    if p[:,2].min()<=.2:continue
                    uv=p@K.T;uv=uv[:,:2]/uv[:,2:];lo=np.maximum(np.floor(uv.min(0)-24).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)+24).astype(int),[w,h]);cw,ch=hi-lo
                    if cw<32 or ch<32:continue
                    aid=target[obj['track_id']];path=out/'crops'/f'{raw:03}_{v["camera"]}_{aid}.png';path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),full[lo[1]:hi[1],lo[0]:hi[0]]);kc=K.copy();kc[0,2]-=lo[0];kc[1,2]-=lo[1];crops.append(dict(raw=raw,actor_id=aid,camera=v['camera'],image=str(path.relative_to(ROOT)),K=kc.tolist(),T_world_from_camera=v['T_world_from_camera'],T_source_world_from_camera=v['T_source_world_from_camera'],W=int(cw),H=int(ch),model_timestamp=v['model_timestamp'],train=raw in fit,native_source_wh=[w,h],crop_xyxy=[*lo.tolist(),*hi.tolist()]))
        if raw%10==0:print('GEOMETRY_INPUT',raw,sum(len(a) for a in road),flush=True)
    allroad=np.concatenate(road);key=np.floor(allroad[:,:3]/.18).astype(int);_,inv,n=np.unique(key,axis=0,return_inverse=True,return_counts=True);sums=np.stack([np.bincount(inv,weights=allroad[:,j],minlength=len(n)) for j in range(6)],1);values=sums/n[:,None];valid=n>=2;values=values[valid];n=n[valid];take=np.linspace(0,len(values)-1,min(len(values),60000)).astype(int);values,n=values[take],n[take];xyz=values[:,:3];_,idx=cKDTree(xyz[:,:2]).query(xyz[:,:2],k=min(24,len(xyz)));local=xyz[idx]-xyz[idx].mean(1)[:,None];_,vec=np.linalg.eigh(np.einsum('nki,nkj->nij',local,local));normal=vec[:,:,0];normal*=np.where(normal[:,2:]>0,1,-1)
    np.savez_compressed(out/'road.npz',xyz_world=xyz.astype('float32'),rgb=values[:,3:6].astype('float32'),normal_world=normal.astype('float32'),observations=n);evalroad=np.concatenate(evaluation);np.savez_compressed(out/'independent_road.npz',xyz_world=evalroad[:,:3],raw=evalroad[:,6].astype(int))
    for aid,clouds in body.items():
        p=np.concatenate(clouds);_,idx=np.unique(np.floor(p/.025).astype(int),axis=0,return_index=True);np.savez_compressed(out/f'actor_{aid}.npz',xyz_body_m=p[idx])
    write(out/'views.json',[dict(v,train=v['raw'] in fit) for v in views]);write(out/'crops.json',crops);write(out/'split.json',dict(fit_raw=fit,regression_raw=[i for i in range(199) if i%5==4],incremental_holdout_raw=held,note='Incremental holdout was excluded from every new RGB/LiDAR initialization and optimization. Original S1 may have seen it.'))
    write(out/'receipt.json',dict(status='COMPLETE',fit_times=len(fit),regression_times=39,incremental_holdout_times=20,road_points=len(xyz),actor_points={str(a):len(np.load(out/f'actor_{a}.npz')['xyz_body_m']) for a in body},native_resolution_crops=len(crops),source_sha256=sha(RECORD),diffusion_teacher_count=0,elapsed_s=time.time()-started));print('GEOMETRY_INPUT_COMPLETE',len(xyz),len(crops),flush=True)
if __name__=='__main__':main()
