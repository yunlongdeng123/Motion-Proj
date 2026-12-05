"""Trace nominal-log collisions to original returns before changing classification."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import sys,json,time
import numpy as np
from scipy.spatial import cKDTree
from align_common import ROOT,MV,RECORD,write
from physics import PhysicalWorld
from prepare_physics import first_rays
sys.path.insert(0,str(MV/'code'));import waymo_numpy_cpu as native
from fast_matrix import matrix as fast_matrix
native.matrix=fast_matrix
def main():
    world=PhysicalWorld();t=world.times[39];T=world.ego_pose(t);C=T.copy();C[2,3]+=.75;ids=world.obstacle_tree.query_ball_point(C[:3,3]-world.origin,4);p=world.obstacles[ids]+world.origin;q=(p-C[:3,3])@C[:3,:3];mask=(abs(q[:,0])<2.4)&(abs(q[:,1])<1)&(q[:,2]>-.6)&(q[:,2]<.75);targets=p[mask];tree=cKDTree(targets);pb=native.protobuf();rows=[]
    for raw,payload,_ in native.records(RECORD,198):
        f=pb.Frame.FromString(payload);points,origins=first_rays(f,pb);offset=np.array([f.map_pose_offset.x,f.map_pose_offset.y,f.map_pose_offset.z]);mapped=points+offset;d,idx=tree.query(mapped);keep=np.flatnonzero(d<.06)
        if not len(keep):continue
        E=np.array(f.pose.transform).reshape(4,4);local=(points[keep]-E[:3,3])@E[:3,:3]
        for k,point in enumerate(local):
            boxes=[]
            for lab in f.laser_labels:
                b=lab.box;delta=point-[b.center_x,b.center_y,b.center_z];c,s=np.cos(b.heading),np.sin(b.heading);pbox=np.array([delta[0]*c+delta[1]*s,-delta[0]*s+delta[1]*c,delta[2]]);outside=np.maximum(abs(pbox)-np.array([b.length,b.width,b.height])/2,0);boxes.append((float(np.linalg.norm(outside)),lab.id,[lab.metadata.speed_x,lab.metadata.speed_y]))
            near=min(boxes,key=lambda v:v[0]);rows.append(dict(raw=raw,target=int(idx[keep[k]]),distance_m=float(d[keep[k]]),point_vehicle=point.tolist(),nearest_label_distance_m=near[0],nearest_track=near[1],label_velocity=near[2]))
        if raw%20==0:print('TRACE',raw,len(rows),flush=True)
    write(ROOT/'evidence/occupancy_source_trace.json',dict(targets_world=targets.tolist(),rows=rows));print('TRACE_COMPLETE',len(targets),len(rows),flush=True)
if __name__=='__main__':main()
