"""Scene-065 world authority. Perception never inserts or erases a track."""
from prepare import *
import sys, math
sys.path.insert(0,str(A/'code'))
import physics
from align_common import rigid
from bridge import TrajectoryFollower
from sensors import pose
from scipy.spatial import cKDTree
from math import sin,cos,tan,atan2,hypot
REAR='09WpZ3p-KpMBXDnhMFEY4w'
DT=.1
def car(tid,tag,T,dims,v,kind=1):
    return dict(id=tid,tag=tag,x=float(T[0,3]),y=float(T[1,3]),z=float(T[2,3]),yaw=atan2(T[1,0],T[0,0]),v=float(v),
                length=float(dims[0]),width=float(dims[1]),height=float(dims[2]),type=kind)
def box(v):
    return dict(track_id=v['id'],dimensions=[v['length'],v['width'],v['height']],pose=pose(v),type=v['type'])
def advance(v,steer,a,dt=DT):
    # Exact constant curvature bicycle integration in rear axle coordinates.
    r=1.458 if v['id']=='ego' else .27*v['length']
    k=tan(steer)/(2.8 if v['id']=='ego' else .6*v['length'])
    speed=v['v'];vn=max(0.,speed+a*dt)
    dist=.5*(speed+vn)*(dt if speed+a*dt>=0 else -speed/a)
    h=v['yaw']; end=h+dist*k
    return dict(v,x=v['x']+(dist*cos(h) if abs(k)<1e-8 else (sin(end)-sin(h))/k)+r*(cos(end)-cos(h)),
                y=v['y']+(dist*sin(h) if abs(k)<1e-8 else (cos(h)-cos(end))/k)+r*(sin(end)-sin(h)),yaw=end,v=vn)
def xy(v):return np.array([v['x'],v['y']])
def gap(a,b):
    return float((xy(b)-xy(a))@[cos(a['yaw']),sin(a['yaw'])]-(a['length']+b['length'])/2)
def local_route(x,y,m=.004):
    return [[x+i,y+i*m] for i in range(-90,121)]
class World:
    def __init__(self):
        self.P=physics.PhysicalWorld()
        self.mapping=read(A/'data/actor_mapping.json')['track_to_owner']
        self.log={};self.refs={}
        for i in range(65,151):
            t=self.P.times[i];prev=self.P.times[i-1]
            E=self.P.ego_pose(t); Ep=self.P.ego_pose(prev)
            vel=np.linalg.norm((E-Ep)[:2,3])/(t-prev)
            E[:3,3]+=E[:3,:3]@np.array([1.458,0,.9])
            self.refs[i]=car('ego',None,E,[5.224,2.05,1.8],vel)
            cur={}
            for o in self.P.objects(t):
                tid=o['track_id'];tag=self.mapping.get(tid)
                if o['type'] not in [1,2,4]: continue
                name='rear' if tid==REAR else ('A'+str(tag-1) if tag else 'T'+str(self.P.data['track_indices'][tid]))
                v=car(name,tag,o['pose'],o['dimensions'],0,o['type'])
                old=self.log.get(i-1,{}).get(name)
                if old:
                    v['v']=max(0.,float((xy(v)-xy(old))@[cos(v['yaw']),sin(v['yaw'])]/(t-prev)))
                assert name not in cur
                cur[name]=v
            self.log[i]=cur
        self.roles=('rear','A9','A3')
        self.ego_route=local_route(*xy(self.refs[70]))
        self.obstacles=cKDTree(self.P.obstacles[:,:2])
    def reset(self):
        self.ctrl={k:self.log[70][k].copy() for k in self.roles}
        self.ego=self.refs[70].copy()
        self.policies={}
        for tid,v in [('ego',self.ego),*self.ctrl.items()]:
            route=self.ego_route if tid in ['ego','rear'] else local_route(*xy(v))
            assert route[0][0]+5<v['x']<route[-1][0]-5
            self.policies[tid]=TrajectoryFollower(route,v,target_kmh=52. if tid=='rear' else 28.,front_distance=2.4,react_time=1.25)
        self.last={k:0 for k in self.policies}
        self.raw=70;self.history=[]
        return self.state()
    def state(self):
        roster=dict(self.log[self.raw],**self.ctrl)
        assert set(roster)==set(self.log[self.raw])
        return dict(t_s=round((self.raw-70)*DT,3),raw=self.raw,ego=self.ego.copy(),ref_ego=self.refs[self.raw],
                    agents=list(roster.values()),roster=sorted(roster),controlled=list(self.ctrl))
    def measure(self,v):
        b=box(v);road=self.P.road(b,0.)
        return {k:road[k] for k in ['lane_center_distance_m','measured_height_m','measured_surface_known_ratio','known_drivable_footprint_ratio','outside_lane_corridor_ratio','measured_ground_rmse_m','road_edge_contact','drivable']}
    def ground(self,v):
        r=self.measure(v)
        if r['measured_surface_known_ratio']>=.8:
            v['z']=r['measured_height_m']+.5*v['height']
        return r
    def label(self,s,hit=None):
        ego=s['ego']; agents=s['agents']
        road=self.measure(ego)
        hit=hit if hit and hit['collision'] else self.P.collision(box(ego),s['t_s'],[box(v) for v in agents])
        # Occupancy probes at each vehicle centre query actual occupancy, with explicit unknowns.
        pts=np.array([[v['x'],v['y'],v['z']] for v in agents])
        occ=self.P.occupancy(pts,s['t_s'],[box(v) for v in agents])
        assert all(occ['status']=='occupied')
        zerr=ego['z']-ego['height']/2-road['measured_height_m']
        s.update(road=road,on_lane=bool(road['lane_center_distance_m']<=2.25),collision=bool(hit['collision']),contact=hit,
                 clearance_m=zerr,occupied_centres=len(pts),lead_gap_m=gap(ego,self.ctrl['A9']),rear_gap_m=gap(self.ctrl['rear'],ego))
        s['feasible']=bool(not s['collision'] and road['drivable'] and abs(zerr)<.1 and not road['road_edge_contact'])
        s['reward']=float((ego['x']-self.history[-1]['ego']['x'] if self.history else 0.)-10*int(s['collision'])-int(not road['drivable']))
        self.history.append(s)
    def decision(self,s,matches,case):
        # Only the pseudo-expert may read privileged boxes. Vision gates perceived tracks and corrects their range.
        cars={a['id']:a for a in s['agents']}; ego=s['ego'];allcars=dict(cars,ego=ego);cmd={}
        for tid,pol in self.policies.items():
            v=allcars[tid]
            if tid=='ego':
                inputs=[]
                for name,(quality,ratio,cam) in matches.items():
                    if name not in cars:continue
                    o=cars[name]
                    dx,dy=(xy(o)-xy(v))*(.3*(ratio-1))
                    inputs.append(dict(o,x=o['x']+dx,y=o['y']+dy))
                if case=='oracle': inputs=[o for o in cars.values() if o['type']==1]
                if case=='blind':inputs=[]
            else:
                inputs=[o for name,o in allcars.items() if name!=tid and o['type']==1]
            steer,throttle=pol.act(v,inputs)
            a=float(throttle*(pol.accel_limit if throttle>=0 else 4.5))
            steering=float(np.clip(steer*pol.steer_limit,self.last[tid]-.045,self.last[tid]+.045))
            reason='idm'
            if tid=='ego' and case=='brake' and 1.5<=s['t_s']<3.:
                a=-3.; reason='intervention'
            if case=='yield' and tid=='ego' and 1.5<=s['t_s']<5.5:
                # V2V merge request. Reserve the adjacent vehicle's projected slot until its expiry.
                req=cars['A3']
                longitudinal=gap(ego,req)
                if 0<longitudinal<15.:
                    a=min(a,-min(3.,ego['v']**2/(2*max(longitudinal-3.,.25))))
                    reason='yield_to_A3'
            cmd[tid]=dict(a=float(np.clip(a,-4.5,2.5)),steer=steering,reason=reason,
                          idm_norm=[float(steer),float(throttle)])
        if case=='yield' and 1.5<=s['t_s']<5.5:
            # Required front/rear clearances for a lateral move. Reject if the queue blocks the slot.
            front=gap(cars['A3'],cars['A9']); rear=gap(ego,cars['A3'])
            s['merge_request']=dict(front=front,rear=rear,permitted=bool(front>3. and rear>3.))
            assert not s['merge_request']['permitted'], 'Outside the tested blocked-slot scenario'
        return cmd
    def step(self,s,cmd):
        target={};ground={}
        for tid,v in dict(self.ctrl,ego=self.ego).items():
            c=cmd[tid];self.last[tid]=c['steer']
            target[tid]=advance(v,c['steer'],c['a'])
            ground[tid]=self.ground(target[tid])
        src={v['id']:v for v in s['agents']}
        dst=dict(self.log[self.raw+1],**{k:target[k] for k in self.roles})
        def at(t):
            q=max(0.,min(1.,(t-s['t_s'])/DT))
            if q>=1-1e-8:return [box(v) for v in dst.values()]
            rows=[]
            for k,v in src.items():
                n=dst.get(k,v)
                yaw=v['yaw']+q*math.remainder(n['yaw']-v['yaw'],2*math.pi)
                rows.append(box(dict(v,**{a:(1-q)*v[a]+q*n[a] for a in ['x','y','z']},yaw=yaw)))
            return rows
        hit=self.P.swept_collision(box(s['ego']),box(target['ego']),s['t_s'],s['t_s']+DT,at)
        self.ego=target.pop('ego');self.ctrl=target;self.raw+=1
        s['ground_next']={k:dict(support=g['measured_surface_known_ratio'],drivable=g['drivable']) for k,g in ground.items()}
        return self.state(),hit
