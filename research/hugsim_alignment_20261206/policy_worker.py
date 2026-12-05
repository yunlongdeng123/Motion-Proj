"""Pinned official networks with audited physical-state adapters and input diagnostics."""
import contextlib,copy,hashlib,json,sys,time,types
from pathlib import Path
from queue import Queue
import numpy as np
import torch
from align_common import OLD,angle,sha

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def main():
    kind,mode=sys.argv[1:3];cap=4096 if kind=='ltf' else 6144
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory);sys.path.insert(0,str(OLD));history=[];lastdiag={}
    with contextlib.redirect_stdout(sys.stderr):
        if kind=='ltf':
            from ltf_inference import create_model,infer
            model,builder,official=create_model(OLD/'weights/ltf_state_dict.pt')
            def parser(raw):
                value=official(raw)
                if mode=='physical_state':
                    s=raw[1]['physical'];st=value['input'].ego_statuses[-1];st.ego_velocity=np.array(s['velocity_body_mps'][:2]);st.ego_acceleration=np.array(s['acceleration_body_mps2'][:2]);cmd=np.zeros(4);cmd[{0:2,1:0,2:1}[int(raw[1]['command'])]]=1;st.driving_command=cmd;st.ego_pose=np.array([s['pose_relative_flu'][0][3],s['pose_relative_flu'][1][3],s['yaw_relative_rad']])
                return value
        else:
            source=(OLD/'mmlab_policy.py').read_text().replace('ROOT=Path(__file__).resolve().parent','ROOT=Path('+repr(str(OLD))+')').replace("required=(12 if kind=='vad' else 18)*(1<<30)",'required=8*(1<<30)')
            module=types.ModuleType('alignment_mmlab');module.__file__=str(OLD/'mmlab_policy.py');exec(compile(source,module.__file__,'exec'),module.__dict__);model=module.MMLabPolicy(kind);official=model.parser
            def parser(raw,cameras,norm,queue):
                value=official(raw,cameras,norm,queue);meta=value['img_metas'][0][0];lastdiag.clear()
                if mode=='physical_state':
                    s=raw[1]['physical'];T=np.asarray(s['pose_relative_flu']);yaw=float(s['yaw_relative_rad']);from scipy.spatial.transform import Rotation
                    cb=meta['can_bus'].copy();cb[:3]=T[:3,3];cb[3:7]=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]];cb[7:10]=s['acceleration_body_mps2'];cb[10:13]=[0,0,s['yaw_rate_radps']];cb[13:16]=s['velocity_body_mps'];cb[-2]=yaw%(2*np.pi);cb[-1]=np.degrees(yaw%(2*np.pi));meta['can_bus']=cb;meta['scene_token']=s['scene_token']
                    if kind=='vad':
                        poses=np.array(s['history_positions_world']);current=np.array(s['pose_world']);local=(poses-current[:3,3])@current[:3,:3];increments=np.diff(local[:,:2],axis=0);rf=np.column_stack((-increments[:,1],increments[:,0]));value['ego_his_trajs']=torch.tensor(rf[None,None],dtype=value['ego_his_trajs'].dtype,device='cuda')
                import cv2
                expected=np.stack([(cv2.resize(raw[0]['rgb'][cam],(1600,900)).astype('float32')-norm['mean'].astype('float32')).transpose(2,0,1) for cam in cameras])
                tensor_error=float(np.max(abs(value['img'][0].detach().cpu().numpy()-expected)));assert tensor_error<=1e-6
                lastdiag.update(can_bus=meta['can_bus'].copy(),scene_token=meta['scene_token'],timestamp=raw[1]['timestamp'],lidar2img=[np.array(x).tolist() for x in meta['lidar2img']],history=None if kind=='uniad' else value['ego_his_trajs'].detach().cpu().numpy().tolist(),image_preprocess_max_abs_error=tensor_error,channel_order='BGR from checkpoint training pipeline' if mode=='physical_state' else 'author RGB input retained')
                return value
            model.parser=parser
    weight=OLD/'weights'/('ltf_state_dict.pt' if kind=='ltf' else ('uniad_hugsim_active.pt' if kind=='uniad' else 'VAD_base_inference.pt'));provenance={} if kind=='ltf' else model.provenance
    print(json.dumps(dict(ready=True,model=kind,protocol=mode,cap_mib=cap,weights_path=str(weight),weights_sha256=sha(weight),model_provenance=provenance,executed_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('op')=='close':break
        if request.get('op')=='reset':
            if kind!='ltf':
                model.history=Queue(maxsize=10);net=model.model.module
                if hasattr(net,'prev_frame_info'):net.prev_frame_info=dict(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)
                if hasattr(net,'test_track_instances'):net.test_track_instances=None
            print(json.dumps(dict(reset=True)),flush=True);continue
        with np.load(request['path'],allow_pickle=False) as d:
            images={k:d[k] for k in d.files if k.startswith('CAM_')};info=json.loads(str(d['info']))
        info['ego_pos']=np.array(info['ego_pos'])
        if mode=='physical_state':
            s=info['physical'];info['model_lidar_to_global']=(np.array(s['pose_relative_flu'])@np.array(s['T_ego_from_model_lidar'])).tolist()
            if kind in ['vad','uniad']:images={k:v[...,::-1].copy() for k,v in images.items()}
        for p in info['cam_params'].values():
            for k in ['l2c','v2c']:p[k]=np.array(p[k])
        start=time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            if kind=='ltf':
                output,features=infer(model,builder,parser,({'rgb':images},info));plan=output['trajectory'][0,:,:2];extra=dict(features={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()) for k,v in features.items()},predicted_future_heading_rad=output['trajectory'][0,:,2])
            else:plan,extra=model.infer(({'rgb':images},info));extra['adapter_inputs']=lastdiag.copy()
        assert np.isfinite(plan).all()
        if mode=='physical_state' and kind in ['vad','uniad']:
            from trajectory_reference import lidar_to_rear
            original=np.array(plan);plan,headings=lidar_to_rear(plan,np.array(info['physical']['T_ego_from_model_lidar'])[:2,3]);extra.update(raw_trajectory_model_reference_flu_m=original,estimated_future_heading_rad=headings,raw_reference_point='calibrated top-LiDAR origin, verified in training-label source',trajectory_reference_point='Waymo vehicle origin; heading estimated from the XY-only network plan',reference_offset_body_m=np.array(info['physical']['T_ego_from_model_lidar'])[:3,3])
        print(json.dumps(dict(trajectory_flu_m=plan,waypoint_dt_s=.5,inference_s=time.perf_counter()-start,protocol=mode,model=kind,memory_peak_mib=torch.cuda.max_memory_allocated()/2**20,**extra),default=plain,allow_nan=False),flush=True)
if __name__=='__main__':main()
