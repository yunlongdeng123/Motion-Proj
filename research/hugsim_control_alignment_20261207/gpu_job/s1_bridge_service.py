"""Frozen native S1 RGB/depth, with all actor poses supplied by the HUGSIM planner."""
import json
import os
from pathlib import Path
from multiprocessing.connection import Listener
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'s1_multiview_a9_20261204/code'))


def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(8192*2**20/torch.cuda.get_device_properties(0).total_memory)
    from scene_runtime import SceneRuntime
    stage=ROOT/'services'/str(time.time_ns());r=SceneRuntime('s1',stage)
    contract=json.loads((ROOT/'scene065_adapter_contract.json').read_text());M=np.asarray(contract['T_hugsim_from_world']);invM=np.linalg.inv(M)
    C=np.asarray(contract['T_body_hugsim_to_flu']);invC=np.linalg.inv(C);world=np.asarray(r.world)
    original=r.original_pose;socket=ROOT/'s1_bridge.sock'
    if socket.exists():
        assert not (ROOT/'s1_service_ready.json').exists(),'Existing service receipt requires explicit recovery audit'
        socket.unlink()
    count=0;max_actor_error=0.;started=time.time()
    with Listener(str(socket),family='AF_UNIX',authkey=b'local-s1-native-renderer') as listener:
        os.chmod(socket,0o600);ready=dict(status='READY',pid=os.getpid(),socket=str(socket),S1_sha256=r.checkpoint_sha256,restore_path=str(stage),new_optimizer_updates=0)
        (ROOT/'s1_service_ready.json').write_text(json.dumps(ready,indent=2)+'\n');print(json.dumps(ready),flush=True)
        while True:
            connection=listener.accept()
            try:
                while True:
                    request=connection.recv()
                    if request=='shutdown':connection.send({'status':'STOPPED'});return
                    mapping=json.loads((ROOT/f"control/scene065_{request['variant']}_mapping.json").read_text());overrides={}
                    for aid,B in request['planning'].items():
                        spec=mapping[aid];center=np.eye(4);center[1,3]=-spec['dimensions'][2]/2
                        Tw=invM@np.asarray(B)@center@invC;Tn=world@Tw;Tn[:3,:3]/=r.scale
                        q=Rotation.from_matrix(Tn[:3,:3]).as_quat()[[3,0,1,2]]
                        recovered=np.linalg.inv(world)@np.r_[Tn[:3,3],1.]
                        error=float(abs(recovered[:3]-Tw[:3,3]).max());max_actor_error=max(max_actor_error,error)
                        assert error<1e-8,error
                        overrides[spec['owner']]=(Tn[:3,3],q,Tw)
                    def poses(t):
                        p,q,av=original(t);p,q,av=p.clone(),q.clone(),torch.zeros_like(av)
                        for owner,(position,quaternion,Tw) in overrides.items():
                            j=r.bundle.bank.index[owner];p[j]=p.new_tensor(position);q[j]=q.new_tensor(quaternion);av[j]=True
                        return p,q,av
                    r.bundle.bank.pose=poses
                    rgbs={};depths={};semantics={}
                    with torch.inference_mode():
                        for name,cam_spec in request['cameras'].items():
                            h,w=cam_spec['height'],cam_spec['width']
                            if 'BACK' in name:
                                rgbs[name]=np.zeros((h,w,3),np.uint8);depths[name]=np.zeros((h,w),np.float32);semantics[name]=np.zeros((h,w),np.uint8);continue
                            Twc=invM@np.asarray(cam_spec['T_native_camera']);cam=r.r.camera(38,np.asarray(cam_spec['K']),Twc,w,h,-1.22);cam.raw=38
                            result=r.bundle.render(cam,aux=False)
                            rgbs[name]=(result['render'].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                            depths[name]=(result['depth'][0]/result['alpha'][0].clamp_min(1e-6)/r.scale).cpu().numpy().astype(np.float32)
                            semantics[name]=np.zeros((h,w),np.uint8)
                    count+=1
                    connection.send(dict(status='OK',observation=dict(rgb=rgbs,depth=depths,semantic=semantics)))
                    (ROOT/'s1_service_progress.json').write_text(json.dumps(dict(requests=count,pid=os.getpid(),timestamp_s=request['native_timestamp_s'],variant=request['variant'],elapsed_wall_s=time.time()-started,active_actors=len(overrides),max_actor_position_roundtrip_m=max_actor_error,actor_pose_source='official HUGSIM planning; no logged actor advancement',semantic_image='unavailable zero field; not consumed by UniAD or native collision'))+'\n')
            except EOFError:pass
            finally:connection.close()


if __name__=='__main__':main()
