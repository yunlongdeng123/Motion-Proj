"""Metric physical queries, complete object roster and explicit unknown space."""
import gzip,json,math,hashlib
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon,LineString
from align_common import ROOT,rigid,angle

def corners(box):
    T=np.asarray(box['pose']);l,w,h=np.asarray(box['dimensions']);x=np.array([[a,b,c] for a in [-.5,.5] for b in [-.5,.5] for c in [-.5,.5]])*np.array([l,w,h]);return x@T[:3,:3].T+T[:3,3]
def footprint(box):
    T=np.asarray(box['pose']);l,w,_=box['dimensions'];p=np.array([[l/2,w/2,0],[l/2,-w/2,0],[-l/2,-w/2,0],[-l/2,w/2,0]])
    return Polygon((p@T[:3,:3].T+T[:3,3])[:,:2])
def obb_overlap(a,b):
    A,B=np.asarray(a['pose']),np.asarray(b['pose']);ea,eb=np.array(a['dimensions'])/2,np.array(b['dimensions'])/2;R=A[:3,:3].T@B[:3,:3];t=A[:3,:3].T@(B[:3,3]-A[:3,3]);absR=abs(R)+1e-12
    if np.any(abs(t)>ea+absR@eb+1e-10):return False
    if np.any(abs(t@R)>eb+absR.T@ea+1e-10):return False
    for i in range(3):
        for j in range(3):
            i1,i2=(i+1)%3,(i+2)%3;j1,j2=(j+1)%3,(j+2)%3
            ra=ea[i1]*absR[i2,j]+ea[i2]*absR[i1,j];rb=eb[j1]*absR[i,j2]+eb[j2]*absR[i,j1]
            if abs(t[i2]*R[i1,j]-t[i1]*R[i2,j])>ra+rb+1e-10:return False
    return True

class PhysicalWorld:
    def __init__(self,path=None):
        path=path or ROOT/'data/physics';a=np.load(path/'measured_world.npz');self.origin=a['origin_world'];self.xyz=a['static_local'];self.votes=a['static_observations'];self.tree=cKDTree(self.xyz)
        self.free_voxel=float(a['free_voxel_m']);self.free_keys=a['free_keys'];self.free={tuple(x) for x in self.free_keys}
        self.data=json.loads(gzip.open(path/'map_tracks.json.gz','rt').read());self.frames=self.data['frames'];self.times=(np.array([f['timestamp_us'] for f in self.frames])-self.frames[0]['timestamp_us'])*1e-6
        self.lanes=[];self.edges=[];self.crossings=[]
        for f in self.data['features']:
            if 'lane' in f:
                spec=f['lane'];p=np.array([[v.get('x',0),v.get('y',0),v.get('z',0)] for v in spec['polyline']]);self.lanes.append(dict(id=f['id'],xyz=p,line=LineString(p[:,:2]),length=LineString(p[:,:2]).length,spec=spec))
            elif 'road_edge' in f:
                p=np.array([[v.get('x',0),v.get('y',0),v.get('z',0)] for v in f['road_edge']['polyline']]);self.edges.append(LineString(p[:,:2]))
            elif 'crosswalk' in f:self.crossings.append(f)
        self.dimensions={tid:np.median([o['dimensions'] for f in self.frames for o in f['boxes'] if o['track_id']==tid],axis=0).tolist() for tid in self.data['track_indices']}
        self.tree_xy=cKDTree(self.xyz[:,:2]);lane_points=np.concatenate([l['xyz'] for l in self.lanes]);distance,idx=cKDTree(lane_points[:,:2]).query(self.xyz[:,:2]+self.origin[:2]);surface_z=lane_points[idx,2]
        # Measured local ground, with a loose map elevation check. Map polylines
        # alone are not an accurate contact surface.
        signature=hashlib.sha256(self.xyz.tobytes()).hexdigest();cache=path/'ground_cache.npz'
        if cache.exists() and str(np.load(cache)['signature'])==signature:self.ground_mask=np.load(cache)['mask']
        else:
            cells=np.floor(self.xyz[:,:2]/.5).astype('int32');_,group=np.unique(cells,axis=0,return_inverse=True);order=np.argsort(group,kind='stable');sorted_group=group[order];starts=np.r_[0,np.flatnonzero(np.diff(sorted_group))+1];ends=np.r_[starts[1:],len(order)];low=np.array([np.quantile(self.xyz[order[a:b],2],.1) for a,b in zip(starts,ends)])
            local_ground=low[group]+self.origin[2];self.ground_mask=(distance<8.)&(abs(self.xyz[:,2]+self.origin[2]-local_ground)<.12)&(abs(local_ground-surface_z)<1.);np.savez_compressed(cache,signature=np.array(signature),mask=self.ground_mask)
        self.ground_xyz=self.xyz[self.ground_mask];self.ground_tree_xy=cKDTree(self.ground_xyz[:,:2]);self.obstacles=self.xyz[~self.ground_mask];self.obstacle_tree=cKDTree(self.obstacles)
        from road_map import corridors
        from shapely import wkb
        known_path=path/'known_road.wkb';candidate_path=path/'candidate_road.wkb'
        if known_path.exists() and candidate_path.exists():self.known_corridor=wkb.loads(known_path.read_bytes());self.candidate_corridor=wkb.loads(candidate_path.read_bytes())
        else:
            self.known_corridor,self.candidate_corridor=corridors(self.data['features'],self.lanes);known_path.write_bytes(wkb.dumps(self.known_corridor));candidate_path.write_bytes(wkb.dumps(self.candidate_corridor))
        self.deleted=set();self.override={};self.pose_delta={}
    def offset(self,t):
        return np.array([np.interp(t,self.times,[f['map_offset'][j] for f in self.frames]) for j in range(3)])
    def ego_pose(self,t):
        i=min(len(self.times)-2,max(0,int(np.searchsorted(self.times,t)-1)));q=float(np.clip((t-self.times[i])/(self.times[i+1]-self.times[i]),0,1));a,b=[np.array(self.frames[k]['ego']) for k in [i,i+1]]
        from scipy.spatial.transform import Rotation,Slerp
        T=np.eye(4);T[:3,3]=a[:3,3]*(1-q)+b[:3,3]*q+self.offset(t);T[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([a[:3,:3],b[:3,:3]])))([q]).as_matrix()[0];return T
    def objects(self,t):
        i=min(len(self.times)-1,max(0,int(np.searchsorted(self.times,t,side='right')-1)));j=min(i+1,len(self.times)-1);q=0. if i==j else float(np.clip((t-self.times[i])/(self.times[j]-self.times[i]),0,1));left={x['track_id']:x for x in self.frames[i]['boxes']};right={x['track_id']:x for x in self.frames[j]['boxes']};objects=[]
        for tid,a in left.items():
            if tid in self.deleted:continue
            b=right.get(tid,a);pos=(1-q)*np.array(a['xyz'])+q*np.array(b['xyz'])+self.offset(t);yaw=a['yaw']+q*angle(b['yaw']-a['yaw']);T=rigid(*pos,yaw=yaw)
            obj=dict(track_id=tid,type=a['type'],pose=T,dimensions=self.dimensions[tid],source='replay')
            if tid in self.override:obj.update(self.override[tid]);obj['source']='reactive_or_edited'
            if tid in self.pose_delta:obj['pose']=np.array(obj['pose']).copy();obj['pose'][:3,3]+=self.pose_delta[tid];obj['source']='edited_replay_trajectory'
            objects.append(obj)
        return objects
    def occupancy(self,world_points,time_s=None,objects=None):
        p=np.atleast_2d(world_points)-self.origin;d,idx=self.tree.query(p);occupied=d<=.1;free=np.array([tuple(k) in self.free for k in np.floor(p/self.free_voxel).astype('int32')]);status=np.where(occupied,'occupied',np.where(free,'free','unknown'))
        owners=np.full(len(p),'static_or_unknown',dtype=object)
        if time_s is not None:
            for obj in self.objects(time_s) if objects is None else objects:
                T=np.asarray(obj['pose']);local=(p+self.origin-T[:3,3])@T[:3,:3];inside=(abs(local)<=np.array(obj['dimensions'])/2).all(1);status[inside]='occupied';owners[inside]=obj['track_id']
        return dict(status=status,nearest_surface_m=d,observations=self.votes[idx],owner=owners)
    def road(self,box,t):
        p=np.asarray(box['pose'])[:3,3];point=Point(p[:2]);dist=[l['line'].distance(point) for l in self.lanes];j=int(np.argmin(dist));lane=self.lanes[j];s=lane['line'].project(point);fp=footprint(box);off=np.zeros(3)
        from shapely.affinity import translate
        mapped=translate(fp,xoff=off[0],yoff=off[1]);edge_distance=min((mapped.distance(e) for e in self.edges),default=float('inf'))
        # Surface/road evidence is reported separately from map nearest-lane distance.
        samples=np.array([[a,b,0] for a in np.linspace(-.5,.5,5)*box['dimensions'][0] for b in np.linspace(-.5,.5,3)*box['dimensions'][1]])
        T=np.asarray(box['pose']);samples=samples@T[:3,:3].T+T[:3,3];_,idx=self.ground_tree_xy.query((samples-self.origin)[:,:2],k=24);near=self.ground_xyz[idx]+self.origin
        z=np.quantile(near[:,:,2],.2,axis=1);known=np.min(np.linalg.norm(near[:,:,:2]-samples[:,None,:2],axis=2),axis=1)<.5
        area=max(fp.area,1e-9);known_area=fp.intersection(self.known_corridor).area/area;candidate_area=fp.intersection(self.candidate_corridor).area/area
        plane_points=near.reshape(-1,3);center=plane_points.mean(0);_,_,vectors=np.linalg.svd(plane_points-center,full_matrices=False);normal=vectors[-1];normal*=1 if normal[2]>0 else -1;rmse=float(np.sqrt(np.mean(((plane_points-center)@normal)**2)))
        return dict(lane_id=lane['id'],lane_center_distance_m=dist[j],lane_s_m=s,road_edge_clearance_m=edge_distance,road_edge_contact=any(mapped.intersects(e) for e in self.edges),measured_surface_known_ratio=float(known.mean()),measured_height_m=float(np.median(z)),measured_normal_world=normal.tolist(),measured_ground_rmse_m=rmse,known_drivable_footprint_ratio=known_area,unknown_road_footprint_ratio=max(0.,candidate_area-known_area),outside_lane_corridor_ratio=max(0.,1-candidate_area),drivable=bool(known_area>.99 and known.mean()>.95),map_offset_xyz=off.tolist())
    def collision(self,box,t,objects=None):
        T=np.asarray(box['pose']);l,w,h=box['dimensions'];tree=getattr(self,'obstacle_tree',self.tree);xyz=getattr(self,'obstacles',self.xyz);ids=tree.query_ball_point(T[:3,3]-self.origin,float(np.linalg.norm([l,w,h])/2+.2));p=xyz[ids]+self.origin;local=(p-T[:3,3])@T[:3,:3]
        # Ego pose supplied at geometric box centre; bottom clearance excludes road.
        inside=(abs(local[:,0])<l/2)&(abs(local[:,1])<w/2)&(local[:,2]>-h/2+.15)&(local[:,2]<h/2)
        static=int(inside.sum());dynamic=[o['track_id'] for o in (self.objects(t) if objects is None else objects) if o['type'] in [1,2,4] and np.linalg.norm(np.asarray(o['pose'])[:3,3]-T[:3,3])<np.linalg.norm(box['dimensions'])/2+np.linalg.norm(o['dimensions'])/2+.01 and obb_overlap(box,o)]
        return dict(static_occupied_voxels=static,static_collision=static>0,dynamic_contacts=dynamic,collision=bool(static or dynamic),time_s=float(t))
    def swept_collision(self,a,b,t0,t1,objects_at):
        A,B=np.asarray(a['pose']),np.asarray(b['pose']);dy=angle(np.arctan2(B[1,0],B[0,0])-np.arctan2(A[1,0],A[0,0]));dist=np.linalg.norm(B[:3,3]-A[:3,3]);steps=max(1,int(np.ceil(max(dist/.05,abs(dy)/.02,(t1-t0)/.02))))
        first={o['track_id']:o for o in objects_at(t0)};last={o['track_id']:o for o in objects_at(t1)}
        for tid,o in first.items():
            if tid not in last:continue
            P,Q=np.array(o['pose']),np.array(last[tid]['pose']);motion=np.linalg.norm(Q[:3,3]-P[:3,3]);turn=abs(angle(np.arctan2(Q[1,0],Q[0,0])-np.arctan2(P[1,0],P[0,0])));steps=max(steps,int(np.ceil(motion/.05)),int(np.ceil(turn/.02)))
        from scipy.spatial.transform import Rotation,Slerp
        rotation=Slerp([0,1],Rotation.from_matrix(np.stack((A[:3,:3],B[:3,:3]))))
        for q in np.linspace(0,1,steps+1):
            t=t0+(t1-t0)*q;T=np.eye(4);T[:3,:3]=rotation([q]).as_matrix()[0];T[:3,3]=(1-q)*A[:3,3]+q*B[:3,3];hit=self.collision(dict(a,pose=T),t,objects_at(t))
            if hit['collision']:return hit
        return dict(collision=False,time_s=None,substeps=steps)

