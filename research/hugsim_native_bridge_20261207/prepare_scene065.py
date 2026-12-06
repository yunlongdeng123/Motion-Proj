"""Convert existing scene-065 assets/calibration to native HUGSIM configs, without training."""
import copy
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
JOBS=ROOT.parent;ALIGN=JOBS/'hugsim_alignment_20261206';MV=JOBS/'s1_multiview_a9_20261204'


def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')


def main():
    model=ROOT/'assets/bridge_scenes/scene-065';model.mkdir(parents=True,exist_ok=True)
    reference=ALIGN/'hugsim/formal_scene'
    for src,name in [(reference/'inference.pth','scene.pth'),(reference/'meta_data.json','meta_data.json')]:
        dst=model/name
        if not dst.exists():dst.symlink_to(src)
    protocol=json.loads((reference/'protocol.json').read_text());cfg=protocol['config'];cfg['model_path']=str(model)
    OmegaConf.save(OmegaConf.create(cfg),model/'cfg.yaml')
    scene=json.loads((JOBS/'closed_loop_counterfactual_20261203/assets/scene.json').read_text());f=next(f for f in scene['frames'] if f['raw']==38);nxt=next(f for f in scene['frames'] if f['raw']==39)
    M=np.asarray(json.loads((ALIGN/'data/hugsim/world_transform.json').read_text())['T_hugsim_from_world'])
    views=json.loads((MV/'data/views.json').read_text());cal={}
    for v in views:
        if v['raw']==38:cal[v['camera']]=v
    TE={cam:np.linalg.inv(v['T_world_from_ego_exposure'])@np.asarray(v['T_world_from_camera']) for cam,v in cal.items()}
    E0=M@np.asarray(f['ego'])@TE['CAM_FRONT']
    euler=Rotation.from_matrix(E0[:3,:3]).as_euler('XYZ',degrees=True)
    lidar=np.eye(4);lidar[:3,:3]=[[0,1,0],[-1,0,0],[0,0,1]];lidar[2,3]=2.0
    # The official parser always rescales K by two after resizing to 1600x900.
    # Export 800x450 K so that this authored operation remains correct.
    camera=OmegaConf.to_container(OmegaConf.load(ROOT/'vendor/HUGSIM/configs/sim/waymo_camera.yaml'))
    camera['cam_rect']={'rot':[0.,0.,0.],'trans':[0.,0.,0.]}
    projection_checks=[]
    for cam,v in cal.items():
        relative=np.linalg.inv(TE['CAM_FRONT'])@TE[cam];v2c=np.linalg.inv(relative);l2c=np.linalg.inv(TE[cam])@lidar
        K=np.diag([800/v['W'],450/v['H'],1.])@np.asarray(v['K'])
        camera['cams'][cam]=dict(extrinsics=dict(v2c_rot=Rotation.from_matrix(v2c[:3,:3]).as_euler('XYZ',degrees=True).tolist(),v2c_trans=v2c[:3,3].tolist(),
            l2c_rot=Rotation.from_matrix(l2c[:3,:3]).as_euler('XYZ',degrees=True).tolist(),l2c_trans=l2c[:3,3].tolist()),
            intrinsics=dict(W=800,H=450,cx=float(K[0,2]),cy=float(K[1,2]),fovx=math.degrees(2*math.atan(800/(2*K[0,0]))),fovy=math.degrees(2*math.atan(450/(2*K[1,1])))))
        recovered=E0@np.linalg.inv(v2c);expected=M@np.asarray(f['ego'])@TE[cam]
        projection_checks.append(dict(camera=cam,pose_max_error=float(abs(recovered-expected).max()),K=K.tolist(),source_exposure_offset_ms=v['exposure_offset_ms']))
    OmegaConf.save(OmegaConf.create(camera),ROOT/'control/scene065_camera.yaml')
    with (reference/'ground_param.pkl').open('rb') as stream:ground,_,_=pickle.load(stream)
    from scipy.spatial import cKDTree
    measured=np.load(ALIGN/'data/hugsim/initial_points_frozen.npz');gx=measured['xyz_hugsim'][measured['ground']]
    distances,near=cKDTree(gx[:,[0,2]]).query(np.asarray(ground)[:,[0,2],3],k=24)
    heights=np.median(gx[near,1],axis=1)-np.asarray(ground)[:,1,3];valid=distances[:,0]<1.5
    assert valid.sum()>10
    height=float(np.median(heights[valid]));assert .5<height<4,height
    route=np.asarray(ground)[:,[0,2],3];directions=np.arctan2(np.diff(route[:,0]),np.diff(route[:,1]));commands=[]
    for i in range(len(route)):
        delta=directions[min(i+15,len(directions)-1)]-directions[min(i,len(directions)-1)];delta=np.arctan2(np.sin(delta),np.cos(delta))
        commands.append(0 if delta>.15 else 1 if delta<-.15 else 2)
    ground_file=model/'ground_param.pkl'
    if ground_file.is_symlink():ground_file.unlink()
    with ground_file.open('wb') as stream:pickle.dump((ground,height,commands),stream)
    mapping=json.loads((ALIGN/'data/actor_mapping.json').read_text())['owner_to_track'];C=np.eye(4);C[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
    roster=[];plan=[]
    for actor in f['actors']:
        owner=actor['id'];tid=mapping[str(owner)];dim=actor['dimensions'];T=np.asarray(actor['pose']).copy();T[:3,3]-=T[:3,2]*dim[2]/2
        B=M@T@C;x,z=B[0,3],B[2,3];yaw=math.atan2(-B[0,0],B[2,0])
        near=np.argmin(np.linalg.norm(np.asarray(ground)[:,[0,2],3]-[x,z],axis=1));G=np.asarray(ground)[near];q=np.linalg.inv(G)@np.array([x,0,z,1.]);q[1]=0.;native_y=(G@q)[1]+float(height)
        other=next(a for a in nxt['actors'] if a['id']==owner);v=float(np.dot(np.asarray(other['pose'])[:3,3]-np.asarray(actor['pose'])[:3,3],np.asarray(actor['pose'])[:3,0])/.1)
        asset=ROOT/'assets/scene065_actors'/str(owner);asset.mkdir(parents=True,exist_ok=True)
        ckpt=reference/f'dynamic_{tid}.pth';assert ckpt.exists()
        if not (asset/'gs.pth').exists():(asset/'gs.pth').symlink_to(ckpt)
        write(asset/'wlh.json',[dim[1],dim[0],dim[2]])
        roster.append(dict(owner=owner,track_id=tid,asset=str(asset),dimensions=dim,initial_bottom_native=B.tolist(),initial_velocity_mps=v))
        plan.append([float(x),float(z),float(B[1,3]-native_y),float(yaw),v,str(asset),'ConstantPlanner',{}])
    for variant in ['native','delete_a9']:
        chosen=[(r,p) for r,p in zip(roster,plan) if variant!='delete_a9' or r['owner']!=10]
        scenario=dict(mode=variant,scene_name='scene-065',load_HD_map=False,start_euler=euler.tolist(),start_ab=E0[[0,2],3].tolist(),start_velo=float(np.linalg.norm(np.asarray(nxt['ego'])[:2,3]-np.asarray(f['ego'])[:2,3])/.1),start_steer=0.,iteration=30000,plan_list=[p for r,p in chosen])
        OmegaConf.save(OmegaConf.create(scenario),ROOT/f'control/scene065_{variant}.yaml')
        write(ROOT/f'control/scene065_{variant}_mapping.json',{f'agent_{i}':r for i,(r,p) in enumerate(chosen)})
    base=OmegaConf.load(ROOT/'control/nuscenes_base.yaml');base.model_base=str(ROOT/'assets/bridge_scenes');OmegaConf.save(base,ROOT/'control/scene065_base.yaml')
    receipt=dict(status='CPU_PREPARED',source_raw=38,T_hugsim_from_world=M.tolist(),T_body_hugsim_to_flu=C.tolist(),source_scene='original scene-065 canonical poses, measured dimensions and actual exposure-aligned front-three calibration',
        source_S1_sha256='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428',projection_checks=projection_checks,roster=roster,
        fixed_physics='same existing HUGSIM scene-065 semantic Gaussian cloud and ground route in both renderer conditions',
        native_ground_conversion=dict(camera_height_m=height,measured_support_samples=int(valid.sum()),commands='15-source-frame future route heading; right/left threshold 0.15rad; straight otherwise',source_params_had_height_and_commands=None),
        native_controller='unmodified ConstantPlanner for the same actor roster; UniAD/iLQR/ego/collision/scorer remain native',new_training_updates=0)
    assert max(c['pose_max_error'] for c in projection_checks)<1e-9
    write(ROOT/'scene065_adapter_contract.json',receipt);print(json.dumps(dict(status='CPU_PREPARED',actors=len(roster),max_pose_error=max(c['pose_max_error'] for c in projection_checks))),flush=True)


if __name__=='__main__':main()
