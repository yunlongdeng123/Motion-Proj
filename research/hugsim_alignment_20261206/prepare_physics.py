"""Original CRC-checked Waymo rays, complete maps/labels and measured static surfaces."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import gzip, json, sys, time
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from align_common import ROOT, MV, RECORD, write, sha
sys.path.insert(0,str(MV/'code'))
import waymo_numpy_cpu as native
from fast_matrix import matrix as fast_matrix
native.matrix=fast_matrix

def first_rays(frame,pb):
    """All five first returns; TOP endpoints and origins use each pixel's pose."""
    E=np.asarray(frame.pose.transform).reshape(4,4)
    lasers={x.name:x for x in frame.lasers};p=native.matrix(lasers[1].ri_return1.range_image_pose_compressed,pb)
    rot=native.rotation(p[...,0],p[...,1],p[...,2])
    allpoints=[];allorigins=[]
    for cal in sorted(frame.context.laser_calibrations,key=lambda c:c.name):
        im=native.matrix(lasers[cal.name].ri_return1.range_image_compressed,pb);h,w,_=im.shape
        inc=np.asarray(cal.beam_inclinations,dtype='float32') if cal.beam_inclinations else ((.5+np.arange(h))/h*(cal.beam_inclination_max-cal.beam_inclination_min)+cal.beam_inclination_min)
        inc=inc[::-1];ex=np.asarray(cal.extrinsic.transform).reshape(4,4)
        az=((np.arange(w,0,-1)-.5)/w*2-1)*np.pi-np.arctan2(ex[1,0],ex[0,0]);d=im[...,0]
        x=np.stack((np.cos(az)[None]*np.cos(inc)[:,None]*d,np.sin(az)[None]*np.cos(inc)[:,None]*d,np.sin(inc)[:,None]*np.ones((1,w))*d),-1)
        x=x@ex[:3,:3].T+ex[:3,3]
        if cal.name==1:
            origins=np.einsum('hwij,j->hwi',rot,ex[:3,3])+p[...,3:]
            x=np.einsum('hwij,hwj->hwi',rot,x)+p[...,3:]
        else:
            origins=np.broadcast_to(E[:3,:3]@ex[:3,3]+E[:3,3],x.shape)
            x=x@E[:3,:3].T+E[:3,3]
        valid=(d>0)&(im[...,3]!=1)
        allpoints.append(x[valid]);allorigins.append(origins[valid])
    return np.concatenate(allpoints),np.concatenate(allorigins)

def main():
    out=ROOT/('data/physics'+os.environ.get('PHYSICS_SUFFIX',''));out.mkdir(parents=True,exist_ok=False)
    pb=native.protobuf();from google.protobuf.json_format import MessageToDict
    frames=[];features=[];tracks={};static=[];free=[];rayrows=[];counts=[];started=time.time();origin=None
    for raw,payload,crc in native.records(RECORD,198):
        f=pb.Frame.FromString(payload);E=np.asarray(f.pose.transform).reshape(4,4)
        if raw==0:
            origin=E[:3,3].copy()
            features=[MessageToDict(v,preserving_proto_field_name=True) for v in f.map_features]
            context=f.context.name
        points,origins=first_rays(f,pb);ego_local=(points-E[:3,3])@E[:3,:3]
        # Do not turn own-vehicle returns into stationary roadside obstacles.
        sensor_positions=np.array([np.array(c.extrinsic.transform).reshape(4,4)[:3,3] for c in f.context.laser_calibrations]);lo=sensor_positions.min(0)-[.2,.2,.2];hi=sensor_positions.max(0)+[.2,.2,.2]
        self_return=(ego_local[:,0]>lo[0])&(ego_local[:,0]<hi[0])&(ego_local[:,1]>lo[1])&(ego_local[:,1]<hi[1])&(ego_local[:,2]>.08)&(ego_local[:,2]<hi[2])
        keep=~self_return;boxes=[]
        for lab in f.laser_labels:
            b=lab.box;track=tracks.setdefault(lab.id,len(tracks));position=E[:3,:3]@np.array([b.center_x,b.center_y,b.center_z])+E[:3,3]
            heading=E[:3,:3]@np.array([np.cos(b.heading),np.sin(b.heading),0]);yaw=float(np.arctan2(heading[1],heading[0]));c,s=np.cos(yaw),np.sin(yaw)
            velocity=E[:3,:3]@np.array([lab.metadata.speed_x,lab.metadata.speed_y,0.]);padding_x=.2+.1*abs(velocity[0]*c+velocity[1]*s);padding_y=.2+.1*abs(-velocity[0]*s+velocity[1]*c)
            delta=points-position;inside=(abs(delta[:,0]*c+delta[:,1]*s)<b.length/2+padding_x)&(abs(-delta[:,0]*s+delta[:,1]*c)<b.width/2+padding_y)&(abs(delta[:,2])<b.height/2+.2)
            keep&=~inside
            boxes.append(dict(track_id=lab.id,track_index=track,type=int(lab.type),xyz=position.tolist(),yaw=yaw,dimensions=[b.length,b.width,b.height],speed_vehicle=[lab.metadata.speed_x,lab.metadata.speed_y]))
        offset=f.map_pose_offset;map_offset=np.array([offset.x,offset.y,offset.z])
        frames.append(dict(raw=raw,timestamp_us=int(f.timestamp_micros),ego=E.tolist(),map_offset=[offset.x,offset.y,offset.z],boxes=boxes))
        train=raw%5!=4
        if train:
            p=points[keep]+map_offset-origin
            # Distinct-frame evidence; retain one endpoint per 10cm voxel per frame.
            k=np.floor(p/.1).astype('int32');_,idx=np.unique(k,axis=0,return_index=True)
            static.append(np.c_[p[idx],np.full(len(idx),raw)].astype('float32'))
            # Free evidence only before the FIRST actual return, including dynamic returns.
            sel=np.arange(0,len(points),max(1,len(points)//1800))[:1800]
            p0=origins[sel]+map_offset-origin;p1=points[sel]+map_offset-origin;vector=p1-p0;length=np.linalg.norm(vector,axis=1)
            distance=np.arange(.5,40.0,.25);valid=distance[None]<(length[:,None]-.35)
            sample=p0[:,None,:]+vector[:,None,:]/length[:,None,None].clip(.01)*distance[None,:,None]
            keys=np.floor(sample[valid]/.25).astype('int32');free.append(np.unique(keys,axis=0))
            rayrows.append(np.c_[p0,p1].astype('float32'))
        counts.append(dict(raw=raw,points=len(points),self_returns_excluded=int(self_return.sum()),static_endpoints=int(keep.sum()),crc=crc))
        if raw%10==0:
            write(ROOT/'status.json',dict(phase='PHYSICS_EXTRACTION',raw=raw,power_policy='KEEP_ON',elapsed_s=time.time()-started))
            print('PHYSICS',raw,len(points),flush=True)
    merged=np.concatenate(static);key=np.floor(merged[:,:3]/.1).astype('int32');unique,inv,n=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    xyz=np.stack([np.bincount(inv,weights=merged[:,a],minlength=len(n)) for a in range(3)],1)/n[:,None]
    # Clouds were unique within a frame, so n is a distinct-frame count.
    accepted=n>=2;xyz=xyz[accepted].astype('float32');votes=n[accepted]
    freekeys,freevotes=np.unique(np.concatenate(free),axis=0,return_counts=True)
    np.savez_compressed(out/'measured_world.npz',origin_world=origin,static_local=xyz,static_observations=votes,free_keys=freekeys,free_observations=freevotes,free_voxel_m=np.array(.25),rays_local=np.concatenate(rayrows))
    with gzip.open(out/'map_tracks.json.gz','wt',encoding='utf8') as g:json.dump(dict(features=features,frames=frames,track_indices=tracks),g,separators=(',',':'))
    receipt=dict(status='COMPLETE',context=context,record=str(RECORD),record_sha256=sha(RECORD),frames=len(frames),tracks=len(tracks),labels=sum(len(x['boxes']) for x in frames),map_counts=dict(Counter(next(k for k in x if k!='id') for x in features)),static_points=len(xyz),free_voxels=len(freekeys),ray_count=sum(len(x) for x in rayrows),static_training_raw='raw%5 !=4',free_evidence='sampled first-return rays only; no carving beyond a return',minimum_static_distinct_frames=2,map_alignment='all static endpoints and ray origins are in map-aligned metric world: source_world + per-frame map_pose_offset; actor/camera simulation states use the same map world; S1 backend explicitly inverts the current offset',elapsed_s=time.time()-started,counts=counts)
    write(out/'receipt.json',receipt);print('PHYSICS_COMPLETE',len(xyz),len(freekeys),flush=True)
if __name__=='__main__':main()
