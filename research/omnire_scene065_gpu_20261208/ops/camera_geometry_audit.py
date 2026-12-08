"""量化官方帧位姿与相同实拍曝光相机查询的区别，不改训练标定。"""
from pathlib import Path
import json,numpy as np
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
DATA=ROOT/'data/processed/validation/065'
views=json.loads(Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/prepared/views.json').read_text())
conv=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1.]])
rows=[]
for v in views:
    cam=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'].index(v['camera']);raw=int(v['raw'])
    trained=np.loadtxt(DATA/f'ego_pose/{raw:03}.txt')@np.loadtxt(DATA/f'extrinsics/{cam}.txt')@conv
    actual=np.array(v['T_source_world_from_camera']);delta=np.linalg.inv(trained)@actual
    angle=float(np.rad2deg(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))
    rows.append(dict(raw=raw,camera=v['camera'],centre_difference_m=float(np.linalg.norm(trained[:3,3]-actual[:3,3])),
        angle_difference_deg=angle,exposure_offset_ms=v['exposure_offset_ms']))
def stats(key):
    a=np.array([x[key] for x in rows]);return dict(median=float(np.median(a)),p90=float(np.quantile(a,.9)),max=float(a.max()))
result=dict(status='CPU_MEASURED_CAMERA_POSE_CONVENTIONS',rows=rows,
    centre_m=stats('centre_difference_m'),angle_deg=stats('angle_difference_deg'),exposure_offset_ms=stats('exposure_offset_ms'),
    official_training='ego frame pose multiplied by calibrated camera extrinsic; official learned CamPose remains enabled in training',
    same_pose_queries='measured exposure camera pose; novel_view=True disables additional camera refinement',
    factual_baseline='native loader view with learned CamPose enabled saved separately',
    method_changes=0)
(ROOT/'camera_geometry_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='rows'})
