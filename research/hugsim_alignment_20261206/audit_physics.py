"""Whole factual trajectory audit; no thresholds are fitted to observed contacts."""
import json,time
import numpy as np
from align_common import ROOT,write
from physics import PhysicalWorld

def main():
    w=PhysicalWorld();rows=[];start=time.time()
    for raw,t in enumerate(w.times):
        T=w.ego_pose(float(t));T[:3,3]+=T[:3,:3]@np.array([1.458,0,.9]);box=dict(pose=T,dimensions=[5.224,2.05,1.8],type=1,track_id='ego')
        rows.append(dict(raw=raw,time_s=float(t),collision=w.collision(box,t),road=w.road(box,t)))
    static=[r['raw'] for r in rows if r['collision']['static_collision']];dynamic=[r['raw'] for r in rows if r['collision']['dynamic_contacts']]
    result=dict(status='PASSED' if not static and not dynamic else 'SCIENTIFIC_QUERY_FAILURE',rows=rows,static_contact_raws=static,dynamic_contact_raws=dynamic,elapsed_s=time.time()-start,point_cloud='map-aligned measured first-return surface; moving scan-time volumes excluded',unknown='absence of a surface is not free space',collision='measured static surface points and vertically separated dynamic OBBs',ego_geometry=dict(dimensions_m=[5.224,2.05,1.8],centre_in_vehicle_m=[1.458,0,.9]))
    write(ROOT/'evidence/factual_physics_199.json',result);print('FACTUAL_PHYSICS',result['status'],static,dynamic,flush=True)
if __name__=='__main__':main()
