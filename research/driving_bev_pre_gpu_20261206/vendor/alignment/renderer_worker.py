"""Native render workers: common metric cameras and the same current actor poses."""
import contextlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from align_common import ROOT,MV,OLD
def main():
    backend,out=sys.argv[1:3];out=Path(out);out.mkdir(parents=True,exist_ok=False);mapping=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track'];current={};deleted=None
    clocks=json.loads(__import__('gzip').open(ROOT/'data/physics/map_tracks.json.gz','rt').read())['frames'];times=(np.array([f['timestamp_us'] for f in clocks])-clocks[0]['timestamp_us'])*1e-6;offsets=np.array([f['map_offset'] for f in clocks])
    with contextlib.redirect_stdout(sys.stderr):
        if backend in ['s1','multiview','edited','geometry']:
            sys.path.insert(0,str(MV/'code'));import os;os.environ['S1_MV_ROOT']=str(MV)
            from scene_runtime import SceneRuntime
            renderer=SceneRuntime('s1' if backend=='geometry' else backend,out/'runtime');bank=renderer.bundle.bank;native=bank.pose
            def pose(t):
                p,q,av=native(t);p,q,av=p.clone(),q.clone(),av.clone()
                from scipy.spatial.transform import Rotation
                for aid,tid in mapping.items():
                    j=bank.index.get(int(aid))
                    if j is None:continue
                    if tid not in current:av[j]=False;continue
                    T=np.array(current[tid]);av[j]=True;p[j]=torch.tensor(renderer.world[:3,:3]@T[:3,3]+renderer.world[:3,3],device='cuda',dtype=p.dtype);quat=Rotation.from_matrix(renderer.world_rotation@T[:3,:3]).as_quat()[[3,0,1,2]];q[j]=torch.tensor(quat,device='cuda',dtype=q.dtype)
                return p,q,av
            bank.pose=pose
            if backend=='geometry':
                from geometry_train import GeometryModel
                state=torch.load(os.environ.get('ALIGN_GEOMETRY_MODEL',str(ROOT/'geometry/formal_joint/complete.pt')),map_location='cpu',weights_only=False);module=GeometryModel(renderer.r,ROOT/'data/geometry',state=state['model']);module.bind()
        elif backend=='hugsim':
            repo=ROOT/'vendor/HUGSIM';sys.path.insert(0,str(repo));import os;os.chdir(repo)
            from scene.gaussian_model import GaussianModel
            from scene.obj_model import ObjModel
            from scene.cameras import Camera
            from gaussian_renderer import render
            model_path=Path(os.environ.get('ALIGN_HUGSIM_MODEL',str(ROOT/'hugsim/formal_scene')));checkpoint=torch.load(model_path/'inference.pth',map_location='cuda',weights_only=False);bg=GaussianModel(1,feat_mutable=True,affine=True);bg.restore(checkpoint[0],None);actors={}
            for tid in mapping.values():
                path=model_path/('dynamic_'+tid+'.pth')
                if not path.exists():continue
                actor=ObjModel(1,feat_mutable=False);actor.restore(torch.load(path,map_location='cuda',weights_only=False)[0],None);actors[tid]=actor
            M=np.array(json.loads((ROOT/'data/hugsim/world_transform.json').read_text())['T_hugsim_from_world']);C=np.eye(4);C[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]];dims=json.loads((ROOT/'data/hugsim/meta_data.json').read_text())['verts'];background=torch.zeros(3,device='cuda')
        else:raise ValueError(backend)
    print(json.dumps(dict(ready=True,backend=backend)),flush=True)
    for line in sys.stdin:
        req=json.loads(line)
        if req.get('op')=='close':break
        current.clear();current.update(req['actor_poses']);start=time.perf_counter();images={};metrics={};offset=np.array([np.interp(req['time_s'],times,offsets[:,i]) for i in range(3)])
        if backend in ['s1','multiview','edited','geometry']:
            for tid in current:
                P=np.array(current[tid]);P[:3,3]-=offset;current[tid]=P.tolist()
        with contextlib.redirect_stdout(sys.stderr),torch.inference_mode():
            for name,spec in req['cameras'].items():
                T=np.array(spec['T_world_camera']);K=np.array(spec['K']);w,h=spec['width'],spec['height']
                if backend in ['s1','multiview','edited','geometry']:
                    T=T.copy();T[:3,3]-=offset
                    d=None if req.get('deleted_track') is None else next((int(k) for k,v in mapping.items() if v==req['deleted_track']),None)
                    result=renderer.render_sensor(req['time_s'],T,K,w,h,d);rgb=result['rgb']
                else:
                    dynamics={}
                    for tid,pose in current.items():
                        if tid not in actors or tid==req.get('deleted_track'):continue
                        P=np.array(pose);height=max(np.array(dims[tid])[:,1])-min(np.array(dims[tid])[:,1]);P[:3,3]-=P[:3,2]*height/2;dynamics[tid]=torch.tensor(M@P@C,dtype=torch.float32,device='cuda')
                    cam=Camera(w,h,np.zeros((h,w,3),dtype='float32'),K,M@T,'query',data_device='cpu',timestamp=req['time_s'],dynamics=dynamics);result=render(cam,None,bg,actors,{},background);rgb=result['render'].permute(1,2,0).cpu().numpy()
                images[name]=np.rint(np.clip(rgb,0,1)*255).astype('uint8')
        np.savez(req['output'],**images);torch.cuda.empty_cache();print(json.dumps(dict(output=req['output'],render_seconds=time.perf_counter()-start,backend=backend)),flush=True)
if __name__=='__main__':main()

