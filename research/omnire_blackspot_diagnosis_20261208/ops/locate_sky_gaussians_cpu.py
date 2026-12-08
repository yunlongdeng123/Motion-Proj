"""Locate near background Gaussian candidates using saved geometry only."""
from pathlib import Path
import json,os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,cv2
from PIL import Image,ImageDraw
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');OUT=ROOT/'audit20k/near_sky_gaussians_r1';OUT.mkdir(exist_ok=False)
packet=next(p for p in json.loads((ROOT/'query_packets.json').read_text())['packets'] if p['raw']==119 and p['case']=='yaw+0')
spec=packet['cameras'][0];T=np.linalg.inv(np.array(spec['T_omnire_from_camera']));K=np.array(spec['K'])
source=ROOT/'renders/5k_native_r2/119/yaw+0/CAM_FRONT'
with np.load(source/'gaussians.npz') as z:d={k:z[k].copy() for k in z.files}
cam=d['means']@T[:3,:3].T+T[:3,3];depth=cam[:,2];ids=np.flatnonzero((d['class_id']==0)&(d['opacity'].reshape(-1)>.01)&(depth>.05)&(depth<10))
points=cam[ids];uv=points[:,:2]/points[:,2:3]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
valid=(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320);ids,uv=ids[valid],uv[valid]
sky=cv2.erode((np.array(Image.open(ROOT/'audit20k/input_masks/119_0_sky.png'))>0).astype('uint8'),np.ones((7,7),'uint8')).astype(bool)
pixel=np.floor(uv).astype('int32');inside=sky[pixel[:,1],pixel[:,0]];ids,uv=ids[inside],uv[inside]
q=d['quats_wxyz'][ids];q=q/np.linalg.norm(q,axis=1,keepdims=True);w,x,y,z=q.T
R=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
C=(R*d['sigma_xyz'][ids,None,:]**2)@np.swapaxes(R,1,2);Cc=T[None,:3,:3]@C@T[None,:3,:3].transpose(0,2,1)
p=cam[ids];J=np.zeros((len(ids),2,3));J[:,0,0]=K[0,0]/p[:,2];J[:,1,1]=K[1,1]/p[:,2];J[:,0,2]=-K[0,0]*p[:,0]/p[:,2]**2;J[:,1,2]=-K[1,1]*p[:,1]/p[:,2]**2
cov=J@Cc@J.transpose(0,2,1);eig,axes=np.linalg.eigh(cov);sig=np.sqrt(np.maximum(eig,0))
ranking=np.argsort(d['opacity'][ids,0]*sig[:,1]*sig[:,0])[::-1][:350]
im=Image.open(source/'rgb.png').convert('RGB');draw=ImageDraw.Draw(im)
for i in ranking:
 t=np.linspace(0,2*np.pi,33);ellipse=np.stack([np.cos(t)*sig[i,0],np.sin(t)*sig[i,1]],axis=1)@axes[i].T+uv[i]
 draw.line([tuple(v) for v in ellipse],fill=(255,188,96),width=1)
draw.text((8,304),'5K / projected near-background candidates, 1-sigma',fill='white');im.save(OUT/'projected_sky_candidates.png')
with np.load(source/'components.npz') as z:
 a=z['alpha'].squeeze();m=sky&(a>.05);depthmap=z['depth'].squeeze();delta=a-z['background_alphaT']
 stats=dict(background_visible_opacity_fraction=float(z['background_alphaT'][m].sum()/a[m].sum()),non_background_opacity_max=float(abs(delta[m]).max()),a9_opacity_max=float(z['a9_alphaT'][m].max()),
 supported_true_sky_pixels=int(m.sum()),sky_ED_p10_p50_p90_m=np.percentile(depthmap[m],[10,50,90]).tolist(),sky_depth_std_p10_p50_p90_m=np.percentile(z['depth_std'].squeeze()[m],[10,50,90]).tolist(),sky_ED_under10m_fraction=float((depthmap[m]<10).mean()))
twenty=[]
for raw in [119,194]:
 with np.load(ROOT/f'audit20k/native_views_r2/official_loader/{raw}/native/0/fields.npz') as n:
  s=np.array(Image.open(ROOT/f'audit20k/input_masks/{raw}_0_sky.png'))>0;s=cv2.erode(s.astype('uint8'),np.ones((7,7),'uint8')).astype(bool);m=s&(n['opacity'].squeeze()>.05)
  twenty.append(dict(raw=raw,opacity_supported_pixels=int(m.sum()),sky_ED_p10_p50_p90_m=np.percentile(n['depth'].squeeze()[m],[10,50,90]).tolist(),opacity_mean=float(n['opacity'].squeeze()[m].mean())))
np.savez_compressed(OUT/'near_sky_candidates.npz',original_gaussian_indices=ids,centers_camera=cam[ids],centers_world=d['means'][ids],sigma_xyz=d['sigma_xyz'][ids],quats_wxyz=d['quats_wxyz'][ids],opacity=d['opacity'][ids],uv=uv,projected_sigma_px=sig)
result=dict(source_stage='5K physical original camera raw119',candidate_count=len(ids),candidate_depth_p10_p50_p90_m=np.percentile(depth[ids],[10,50,90]).tolist(),candidate_sigma_major_px_p50_p95=np.percentile(sig[:,1],[50,95]).tolist(),
 candidate_sigma_world_m_p50_p95=np.percentile(d['sigma_xyz'][ids].max(axis=1),[50,95]).tolist(),actual_rendered_layer_statistics=stats,twentyK_supported_sky_depth=twenty,
 role='candidate centers project into eroded measured sky, background class, opacity>0.01, 0.05<cameraZ<10m; ellipse is projected covariance, not exact per-kernel visibility',
 provenance='stored post-training Gaussian arrays do not retain LiDAR-vs-random initialization lineage; not inferred from current positions',scene_training_updates=0,gpu_renders=0,user_background_training_untouched=True)
(OUT/'near_sky_geometry.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
