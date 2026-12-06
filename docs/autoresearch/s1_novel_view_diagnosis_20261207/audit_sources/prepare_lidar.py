"""Real static LiDAR support, held-out depth, and multi-frame side seeds; no GPU."""
import json,time
from pathlib import Path
import cv2,numpy as np
import waymo_numpy_cpu as native
from fast_matrix import matrix as fast_matrix
from prepare_views import SOURCE,NAMES

ROOT=Path(__file__).resolve().parents[1]
def main():
 out=ROOT/'data/lidar_fast';out.mkdir(exist_ok=False);pb=native.protobuf()
 original_matrix=native.matrix;native.matrix=fast_matrix
 views=json.loads((ROOT/'data/views.json').read_text());byraw={r:[v for v in views if v['raw']==r] for r in range(199)}
 collected=[];counts=[];start=time.time();cv2.setNumThreads(2)
 for raw,payload,crc in native.records(SOURCE,198):
  frame=pb.Frame.FromString(payload)
  if raw==0:
   sample=next(x for x in frame.lasers if x.name==1).ri_return1.range_image_compressed
   a=original_matrix(sample,pb);b=fast_matrix(sample,pb);assert np.array_equal(a,b)
   (out/'packed_decode_control.json').write_text(json.dumps({'shape':a.shape,'bitwise_equal_original_decoder':True,'matrix_source':'TOP first return at raw000'}))
  cloud,detail=native.lidar(frame,pb);x=cloud[:,:3].astype('float64')
  keep=np.ones(len(x),bool)
  for lab in frame.laser_labels:
   b=lab.box
   if b.length<=0 or b.width<=0:continue
   delta=x-np.array([b.center_x,b.center_y,b.center_z]);c,s=np.cos(b.heading),np.sin(b.heading)
   localx=delta[:,0]*c+delta[:,1]*s;localy=-delta[:,0]*s+delta[:,1]*c
   inside=(abs(localx)<b.length/2+.2)&(abs(localy)<b.width/2+.2)&(abs(delta[:,2])<b.height/2+.2)
   keep&=~inside
  x=x[keep];E=np.array(frame.pose.transform).reshape(4,4);world=x@E[:3,:3].T+E[:3,3]
  seed_xyz=[];seed_rgb=[];seed_side=[]
  for v in byraw[raw]:
   T=np.linalg.inv(np.array(v['T_world_from_camera']));pc=world@T[:3,:3].T+T[:3,3];K=np.array(v['K']);pr=pc@K.T
   uv=pr[:,:2]/np.maximum(pr[:,2:],1e-8);good=(pc[:,2]>.2)&(pc[:,2]<90)&(uv[:,0]>=1)&(uv[:,0]<v['W']-1)&(uv[:,1]>=1)&(uv[:,1]<v['H']-1)
   ids=np.flatnonzero(good);xy=np.floor(uv[ids]).astype('int32');depth=np.full(v['W']*v['H'],np.inf,dtype='float32');idx=xy[:,1]*v['W']+xy[:,0]
   np.minimum.at(depth,idx,pc[ids,2].astype('float32'));depth=depth.reshape(v['H'],v['W']);depth[~np.isfinite(depth)]=0
   np.savez_compressed(out/f"{raw:03}_{v['camera']}.npz",depth=depth)
   if raw%5!=4 and v['camera']!='CAM_FRONT':
    im=cv2.cvtColor(cv2.imread(str(ROOT/v['image'])),cv2.COLOR_BGR2RGB)
    visible=abs(pc[ids,2]-depth[xy[:,1],xy[:,0]])<.2
    ids,xy=ids[visible],xy[visible]
    # Keep geometry not observed through the original front frustum.
    front=byraw[raw][0];tf=np.linalg.inv(np.array(front['T_world_from_camera']));pf=world[ids]@tf[:3,:3].T+tf[:3,3];uf=pf@np.array(front['K']).T;uf=uf[:,:2]/np.maximum(uf[:,2:],1e-8)
    novel=(pf[:,2]<.2)|(uf[:,0]<-5)|(uf[:,0]>=front['W']+5)|(uf[:,1]<-5)|(uf[:,1]>=front['H']+5)
    ids,xy=ids[novel],xy[novel]
    seed_xyz.append(world[ids]);seed_rgb.append(im[xy[:,1],xy[:,0]].astype('float32')/255.)
  if seed_xyz:
   xyz=np.concatenate(seed_xyz);rgb=np.concatenate(seed_rgb);key=np.floor(xyz/.15).astype('int32')
   _,ind=np.unique(key,axis=0,return_index=True)
   collected.append(np.c_[xyz[ind],rgb[ind],np.full(len(ind),raw)].astype('float32'))
  counts.append({'raw':raw,'points_all_returns':len(cloud),'static_points':len(x),'CRC32C':crc,'laser_details':detail})
  if raw%10==0:print('LIDAR',raw,len(cloud),sum(len(c) for c in collected),flush=True)
 merged=np.concatenate(collected);keys=np.floor(merged[:,:3]/.15).astype('int32');unique,inv,number=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
 sums=np.stack([np.bincount(inv,weights=merged[:,j],minlength=len(unique)) for j in range(6)],1);values=sums/number[:,None]
 accepted=np.flatnonzero(number>=2);accepted=accepted[np.linspace(0,len(accepted)-1,min(200000,len(accepted))).astype(int)]
 np.savez_compressed(out/'static_side_seeds.npz',xyz_world=values[accepted,:3].astype('float32'),rgb=values[accepted,3:6].astype('float32'),observations=number[accepted],voxel_m=np.array(.15))
 receipt={'status':'EXTRACTED','seed_frames':'TRAIN160 only','seed_views':'left/front-right beyond original front frustum','seed_count':len(accepted),'min_distinct_training_frame_observations':2,'voxel_m':.15,'seed_cap':200000,'dynamic_box_exclusion_margin_m':.2,'depth':'nearest static return, all5 LiDAR x2returns, NLZ excluded, TOP per-pixel deskew; per-camera exposure pose','GPU_used':False,'elapsed_s':time.time()-start,'frames':counts}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print('LIDAR_COMPLETE',len(accepted),time.time()-start,flush=True)
if __name__=='__main__':main()
