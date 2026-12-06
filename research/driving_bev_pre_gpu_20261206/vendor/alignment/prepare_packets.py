"""Explicit sensor and state packets at 2Hz, from original rectified observations."""
import json,math,sys
import cv2,numpy as np
from align_common import ROOT,MV,OLD,write,angle
from physics import PhysicalWorld

def make_info(world,t,start,cams,model_reference,token='alignment-065'):
    T=world.ego_pose(t);initial=world.ego_pose(start);rel=np.linalg.solve(initial,T);C=np.eye(4);C[:3,:3]=[[0,-1,0],[0,0,-1],[1,0,0]];pcv=C@rel@C.T
    from scipy.spatial.transform import Rotation
    eps=.05;p0=world.ego_pose(max(0,t-eps));p1=world.ego_pose(min(world.times[-1],t+eps));den=min(world.times[-1],t+eps)-max(0,t-eps)
    velocity=(p1[:3,3]-p0[:3,3])/den;body=velocity@T[:3,:3];yaw0=np.arctan2(p0[1,0],p0[0,0]);yaw1=np.arctan2(p1[1,0],p1[0,0]);omega=float(angle(yaw1-yaw0)/den)
    a=np.zeros(3)
    if t>eps and t<world.times[-1]-eps:a=(p1[:3,3]-2*T[:3,3]+p0[:3,3])/eps**2@T[:3,:3]
    basis=np.eye(4);basis[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    physical=dict(pose_world=T.tolist(),pose_relative_flu=rel.tolist(),T_ego_from_model_lidar=model_reference.tolist(),yaw_relative_rad=float(np.arctan2(rel[1,0],rel[0,0])),yaw_rate_radps=omega,velocity_body_mps=body.tolist(),acceleration_body_mps2=a.tolist(),history_positions_world=[(world.ego_pose(max(0,t-d))@model_reference)[:3,3].tolist() for d in [1.,.5,0.]],history_times_s=[max(0,t-d) for d in [1.,.5,0.]],history_reference='calibrated model LiDAR origin for the VAD history-label convention',scene_token=token)
    return dict(ego_pos=pcv[:3,3].tolist(),ego_rot=Rotation.from_matrix(pcv[:3,:3]).as_euler('XYZ').tolist(),ego_velo=float(max(0,body[0])),ego_steer=-float(np.arctan(2.8*omega/max(.01,body[0]))),accelerate=float(a[0]),steer_rate=-omega,command=2,timestamp=t-start,cam_params={k:{n:v.tolist() if isinstance(v,np.ndarray) else v for n,v in p.items()} for k,p in cams.items()},model_lidar_to_global=(basis@rel@model_reference).tolist(),physical=physical)
def main():
    out=ROOT/'data/packets';out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(OLD));from hugsim_rig import calibration,CAMERAS
    cams,_=calibration('actual');reference=np.array(json.loads((OLD/'real_cameras/model_reference.json').read_text())['T_ego_from_model_lidar']);world=PhysicalWorld();rows=[]
    views=json.loads((MV/'data/views.json').read_text())
    for raw in range(90,121,5):
        info=make_info(world,float(world.times[raw]),float(world.times[100]),cams,reference);images={}
        for name in CAMERAS:
            intr=cams[name]['intrinsic'];w,h=intr['W'],intr['H']
            if name.startswith('CAM_BACK'):images[name]=np.zeros((h,w,3),dtype='uint8')
            else:
                image=cv2.cvtColor(cv2.imread(str(MV/'data/images'/f'{raw:03}_{name}.png')),cv2.COLOR_BGR2RGB);images[name]=cv2.resize(image,(w,h))
        E=world.ego_pose(float(world.times[raw]));records=[]
        for v in [v for v in views if v['raw']==raw]:
            tc=float((v['model_timestamp']+1.98)/.2);T=np.array(v['T_world_from_camera']);T[:3,3]+=world.offset(tc);effective=np.linalg.solve(E,T);info['cam_params'][v['camera']]['l2c']=(np.linalg.inv(effective)@reference).tolist();records.append(dict(camera=v['camera'],exposure_s=tc,T_ego_reference_from_camera_exposure=effective.tolist()))
        info['sensor_protocol']='real rectified images, per-camera exposure-corrected effective extrinsics';info['camera_exposures']=records;path=out/f'{raw:03}.npz';np.savez(path,info=json.dumps(info),**images);rows.append(dict(raw=raw,time_s=float(world.times[raw]),path=str(path),physical=info['physical']))
    write(out/'receipt.json',dict(source='original rectified camera images',policy_dt_s=.5,rows=rows));print('PACKETS_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()

