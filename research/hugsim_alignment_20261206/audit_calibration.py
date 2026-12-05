"""Measured per-camera exposure extrinsics and metric projection consistency."""
import json
import numpy as np
from align_common import ROOT,write

def main():
    rows=[]
    for path in sorted((ROOT/'data/packets').glob('*.npz')):
        with np.load(path) as p:info=json.loads(str(p['info']))
        E=np.array(info['physical']['pose_world']);ref=np.array(info['physical']['T_ego_from_model_lidar']);P=np.array([[x,y,z,1] for x in [-1,0,1] for y in [-1,0,1] for z in [3,8,20,40]]).T
        for item in info['camera_exposures']:
            T=np.array(item['T_ego_reference_from_camera_exposure']);l2c=np.array(info['cam_params'][item['camera']]['l2c']);model=np.linalg.solve(E@ref,E@T@P);recovered=l2c@model;error=float(np.max(abs(recovered-P)));assert error<1e-6;rows.append(dict(raw=int(path.stem),camera=item['camera'],time_s=item['exposure_s'],metric_roundtrip_max_m=error,points=P.shape[1]))
    write(ROOT/'evidence/calibration_exposure_acceptance.json',dict(status='PASSED',rows=rows,points=sum(v['points'] for v in rows),max_error_m=max(v['metric_roundtrip_max_m'] for v in rows),history_dt_s=.5,world='map-aligned metric',camera_clock='each real camera exposure; generated closed-loop observations use declared synchronous clock'))
if __name__=='__main__':main()
