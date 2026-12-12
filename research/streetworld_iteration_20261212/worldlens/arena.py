"""Adapt Waymo observations to unmodified DriveArena score calculator."""
from inputs import *
from shapely.wkb import loads
from shapely.geometry import LineString,Point
from shapely import vectorized
import contextlib,io,gzip
from score_calculator import ScoreCalculator
blob=(W/'score_calculator.py').read_bytes()
assert hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()=='4d0f599a2d64838a9501ad2b2b8b294e92075ec6'
ROAD=J/'hugsim_alignment_20261206/data/physics/known_road.wkb'
road=loads(ROAD.read_bytes())
X,Y=np.meshgrid((np.arange(200)-100)/2,(100-np.arange(200))/2)
L=J/'streetworld_recam_20261212/loop'
def mask(x,y,h):
    c,s=np.cos(h),np.sin(h)
    return vectorized.contains(road,x+c*X-s*Y,y+s*X+c*Y).astype('uint8')
def box(v):return [v[k] for k in ['x','y','z','width','length','height','yaw']]
def xyt(v):return [v[k] for k in ['x','y','yaw']]
def score(frames,distance=None,length=None):
    kwargs={'type':'closed-loop' if distance is not None else 'open-loop','frames':frames,'drive_length':distance,'route_length':length}
    # reduce only console noise; do not edit upstream source
    with contextlib.redirect_stdout(io.StringIO()):
        pdms,rc,ads,subs=ScoreCalculator(kwargs).calculate()
    assert np.isfinite(pdms)
    if distance is not None:assert abs(pdms*distance/length-ads)<1e-9
    return dict(scores=subs,rc=rc,ads=ads if rc is not None else None)
def closed(path,n=20):
    d=read(path);states=d['states'];frames=[]
    route=np.array(d['route_xy']);ref=LineString(route)
    for k,s in enumerate(states):
        ego=s['ego'];objs=[a for a in s['agents'] if a['type']==1]
        frame=dict(is_key_frame=k+n<len(states),time_stamp=s['t_s'],ego_box=box(ego),obj_boxes=[box(a) for a in objs],obj_names=['car']*len(objs))
        if frame['is_key_frame']:
            frame.update(drivable_mask=mask(*xyt(ego)),planned_traj=dict(timestep=.1,traj=[xyt(t['ego']) for t in states[k+1:k+n+1]]),ref_traj=dict(timestep=.1,traj=[[x,y,0.] for x,y in route[k+1:k+n+1]]))
        frames.append(frame)
    progress=ref.project(Point(*xyt(states[-1]['ego'])[:2]))
    out=score(frames,progress,ref.length)
    out.update(anchors=len(states)-n,states=len(states),planned='executed forward segment',step_s=.1,window_s=n/10,projected_end_m=progress,route_m=ref.length,episode_collision_s=states[-1]['contact']['time_s'] if states[-1]['collision'] else None,input_sha=sha(path))
    return out
def log_dataset():
    meta=json.loads(gzip.open(J/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz').read())
    frames=[]
    for k,s in enumerate(meta['frames']):
        E=np.array(s['ego']);xyz=E[:3,3]+E[:3,:3]@np.array([1.458,0.,.9])+s['map_offset']
        yaw=math.atan2(E[1,0],E[0,0])
        boxes=[]
        for v in s['boxes']:
            if v['type']!=1:continue
            l,w,h=v['dimensions']
            boxes.append([*(np.array(v['xyz'])+s['map_offset']),w,l,h,v['yaw']])
        frames.append(dict(ego_box=[*xyz,2.05,5.224,1.8,yaw],obj_names=['car']*len(boxes),obj_boxes=boxes,time_stamp=k*.1,is_key_frame=False,drivable_mask=mask(xyz[0],xyz[1],yaw)))
    return frames
def openloop(log,pred=None,first=0,end=199):
    # Future LiDAR point labels use ego origin at z=1.8. Move back to box centre via path tangent.
    frames=[]
    for i in range(first,end):
        f=dict(log[i]);frames.append(f)
        if i+30>=end:continue
        f['is_key_frame']=True
        ref=np.array([[log[i+j]['ego_box'][a] for a in [0,1,6]] for j in range(5,31,5)])
        if pred is None:plan=ref
        else:
            x,y,*_,yaw=f['ego_box']
            assert pred[i-first]['raw']==i
            right,forward=np.array(pred[i-first]['plan']).T
            theta=np.arctan2(-np.diff(np.r_[0,right]),np.diff(np.r_[0,forward]))
            dx=forward+1.458*(np.cos(theta)-1)
            dy=-right+1.458*np.sin(theta)
            plan=np.column_stack((x+dx*np.cos(yaw)-dy*np.sin(yaw),y+dx*np.sin(yaw)+dy*np.cos(yaw),yaw+theta))
        f.update(planned_traj=dict(timestep=.5,traj=plan),ref_traj=dict(timestep=.5,traj=ref))
    out=score(frames)
    out.update(anchors=end-first-30,window_s=3,step_s=.5)
    return out
def main():
    import sys
    mode=sys.argv[1]
    result=dict(origin='https://github.com/PJLab-ADG/DriveArena/blob/bab94c537c6fb2c136caf53604c4a0b9a99efac6/TrafficManager/score_calculator.py',code_sha=sha(W/'score_calculator.py'),mask_sha=sha(ROAD),runs={})
    if mode=='closed':
        for r in ['r2','r3']:
            for p in sorted((L/r/'cases').glob('*.json')):
                key=r+'_'+p.stem
                val=closed(p)
                result['runs'][key]=val
                print(key,val,flush=True)
                write(W/'arena_closed.json',result)
    else:
        log=log_dataset()
        for s in sys.argv[2:]:
            val=openloop(log,None if s=='logged' else read(W/mode/(s+'.json')))
            result['runs'][s]=val
            print(s,val,flush=True)
            write(W/f'arena_{mode}.json',result)
if __name__=='__main__':main()
