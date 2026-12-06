"""Strict S1 restore in a private source root; original training files stay immutable."""
import argparse,copy,hashlib,importlib.util,json,sys,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

SOURCE=Path('/root/autodl-tmp/_wsjob/shadow_takeover_20261201')
CHECKPOINT=SOURCE/'runs/S1/complete_010000.pt'
EXPECTED='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428'
LEGACY=Path('/root/autodl-tmp/_wsjob/closed_loop_pre_gpu_20261202/native/native_backend.py')

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()

def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)

class Runtime:
 def __init__(self,output):
  self.output=Path(output).resolve();self.output.mkdir(parents=True,exist_ok=False)
  start=time.time();assert torch.cuda.is_available();assert digest(CHECKPOINT)==EXPECTED
  spec=importlib.util.spec_from_file_location('frozen_backend_helpers',LEGACY);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
  self.scratch=Path(tempfile.mkdtemp(prefix='restore_',dir=self.output))
  self.private=legacy.private_runtime(SOURCE,self.scratch)
  train=legacy.import_runtime(self.private)
  scene_module=sys.modules['scene'];original_loader=scene_module.readWaymoInfo_add
  def isolated_loader(args):
   original=Path(args.source_path).resolve();inputs=legacy.private_inputs(original,self.scratch/'inputs')
   new=copy.deepcopy(args);new.source_path=str(inputs);info=original_loader(new)
   assert np.allclose(np.loadtxt(inputs/'transform_matrix.txt'),np.loadtxt(original/'transform_matrix.txt'),rtol=0,atol=1e-7)
   return info
  # Read-only setup would write a redundant full restore checkpoint. Suppress
  # that write only; the original checkpoint.restore validation still runs.
  cli=argparse.Namespace(method='SH',phase='formal',until=10000,shadow_geometry='R',shadow_objective='domain',resume=str(CHECKPOINT),shared=False)
  out=self.scratch/'setup';out.mkdir()
  with patch.object(scene_module,'readWaymoInfo_add',isolated_loader),patch.object(train,'save',lambda *a,**kw:None):
   scene,b,sgcm,counters,origin,step,witness=train.setup(cli,out)
  assert step==10000
  self.scene,self.bundle,self.sgcm=scene,b,sgcm
  self.counters,self.origin,self.witness=counters,origin,witness
  self.scale=float(b.scale);self.checkpoint_sha256=EXPECTED
  self.receipt={'checkpoint':str(CHECKPOINT),'checkpoint_sha256':EXPECTED,'frozen_helper_sha256':digest(LEGACY),'strict_original_restore':True,'redundant_restore_copy_suppressed':True,'new_optimizer_updates':0,'device':torch.cuda.get_device_name(),'setup_seconds':time.time()-start,'points':{'static':len(b.static.get_xyz),'dynamic':len(b.dynamic.get_xyz)}}
  write(self.output/'restore_receipt.json',self.receipt)
  print('S1_RESTORED',json.dumps(self.receipt),flush=True)

 def camera(self,raw,K,T_world_camera,width,height,timestamp=None):
  from utils.graphics_utils import getProjectionMatrixCenterShift
  world=np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
  pose=world@np.asarray(T_world_camera);pose[:3,:3]/=self.scale;view=np.linalg.inv(pose)
  cam=copy.copy(self.bundle.scene.get(int(raw)));cam.raw=int(raw)
  if timestamp is not None:cam.timestamp=float(timestamp)
  cam.R,cam.T=view[:3,:3].T.copy(),view[:3,3].copy()
  cam.image_width,cam.image_height=int(width),int(height);cam.resolution=(int(width),int(height))
  cam.fx,cam.fy,cam.cx,cam.cy=float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2])
  cam.FoVx=2*np.arctan(width/(2*cam.fx));cam.FoVy=2*np.arctan(height/(2*cam.fy))
  cam.world_view_transform=torch.tensor(view.T.copy(),device='cuda',dtype=torch.float32)
  cam.c2w=torch.tensor(pose,device='cuda',dtype=torch.float32);cam.camera_center=cam.c2w[:3,3].contiguous()
  cam.projection_matrix=getProjectionMatrixCenterShift(cam.znear,cam.zfar,cam.cx,cam.cy,cam.fx,cam.fy,width,height).T.cuda()
  cam.full_proj_transform=cam.world_view_transform@cam.projection_matrix
  y,x=torch.meshgrid(torch.arange(height,device='cuda'),torch.arange(width,device='cuda'),indexing='ij')
  cam.grid=torch.stack((x,y),-1).float()
  return cam

 def reference_pose(self,raw):
  cam=self.bundle.scene.get(raw);return np.linalg.inv(cam.world_view_transform.detach().cpu().numpy().T.astype(np.float64))

 def render(self,raw,c2w,delete_a17=False,*,delete_actor_id=None):
  # Compatible with the established single-camera Episode interface.
  cam=copy.copy(self.bundle.scene.get(raw));view=np.linalg.inv(np.asarray(c2w,dtype=np.float64))
  cam.R,cam.T=view[:3,:3].T.copy(),view[:3,3].copy()
  cam.world_view_transform=torch.tensor(view.T.copy(),dtype=torch.float32,device='cuda');cam.c2w=cam.world_view_transform.T.inverse()
  cam.full_proj_transform=cam.world_view_transform@cam.projection_matrix;cam.camera_center=cam.c2w[:3,3].contiguous()
  with torch.no_grad():p=self.bundle.render(cam,delete=18 if delete_a17 else delete_actor_id,aux=False)
  return np.rint(p['render'].permute(1,2,0).detach().cpu().numpy().clip(0,1)*255).astype('uint8')

def main():
 from PIL import Image
 out=Path(sys.argv[1]);r=Runtime(out/'runtime');rows=[]
 for raw in [4,39,119,194]:
  cam=r.bundle.scene.get(raw)
  for actor in [None,10]:
   with torch.no_grad():p=r.bundle.render(cam,delete=actor,aux=False)
   x=np.rint(p['render'].permute(1,2,0).cpu().numpy().clip(0,1)*255).astype('uint8')
   name='joint' if actor is None else 'delete_a9';f=out/f'{raw:03}_{name}.png';Image.fromarray(x).save(f)
   golden=SOURCE/f'runs/S1/interfaces/010000/{raw:03}/{name}.png'
   if golden.exists():
    old=np.array(Image.open(golden).convert('RGB'));d=np.abs(x.astype('int16')-old.astype('int16'));assert d.max()<=1
    rows.append({'raw':raw,'kind':name,'max_8bit':int(d.max()),'mae_8bit':float(d.mean()),'golden_sha256':digest(golden),'output_sha256':digest(f)})
 write(out/'golden_replay.json',{'status':'PASSED','rows':rows,'new_optimizer_updates':0})
 print('S1_GOLDEN_PASSED',len(rows),flush=True)

if __name__=='__main__':main()
