"""Current-state lane-following IDM; route is a fixed scenario input, not future motion."""
import copy,math
import numpy as np
from shapely.geometry import Point
from align_common import angle,rigid

class Traffic:
    def __init__(self,world,t0,mode='reactive'):
        self.world,self.t,self.mode=world,float(t0),mode;self.agents={};self.events=[];self.stop_dwell={};self.stop_served=set()
        for obj in world.objects(t0):
            if obj['type']!=1:continue
            T=np.array(obj['pose']);p=T[:3,3];point=Point(p[:2]);yaw=np.arctan2(T[1,0],T[0,0]);candidates=[]
            for lane in world.lanes:
                s=lane['line'].project(point);q0=lane['line'].interpolate(max(0,s-.5));q1=lane['line'].interpolate(min(lane['length'],s+.5));heading=math.atan2(q1.y-q0.y,q1.x-q0.x);d=lane['line'].distance(point)
                if d<2.2 and abs(angle(heading-yaw))<.6:candidates.append((d,lane,s))
            if not candidates:continue
            _,lane,s=min(candidates,key=lambda x:x[0]);next_obj=next((o for o in world.objects(min(t0+.1,world.times[-1])) if o['track_id']==obj['track_id']),None)
            speed=0. if next_obj is None else max(0.,float((np.array(next_obj['pose'])[:3,3]-T[:3,3])@T[:3,0])/.1)
            self.agents[obj['track_id']]=dict(obj=copy.deepcopy(obj),lane=lane,s=s,speed=speed,accel=0.,z=T[2,3],lateral=lane['line'].distance(point),lateral_sign=np.sign(np.cross(T[:2,0],p[:2]-np.array(lane['line'].interpolate(s).coords[0]))))
    def state(self):
        return dict(t=self.t,agents={k:dict(s=v['s'],speed=v['speed'],accel=v['accel'],pose=np.asarray(v['obj']['pose']).tolist(),lane_id=v['lane']['id'],lateral=v['lateral'],lateral_sign=float(v['lateral_sign']),z=float(v['z'])) for k,v in self.agents.items()},stop_dwell=copy.deepcopy(self.stop_dwell),stop_served=sorted(self.stop_served))
    def restore(self,state):
        self.t=state['t'];self.stop_dwell=copy.deepcopy(state.get('stop_dwell',{}));self.stop_served=set(state.get('stop_served',[]))
        for k,v in state['agents'].items():
            self.agents[k].update({a:v[a] for a in ['s','speed','accel']});self.agents[k]['obj']['pose']=np.array(v['pose'])
            self.agents[k]['lane']=next(l for l in self.world.lanes if l['id']==v.get('lane_id',self.agents[k]['lane']['id']))
            for field in ['lateral','lateral_sign','z']:
                if field in v:self.agents[k][field]=v[field]
    def objects(self,t=None):
        objects=self.world.objects(self.t if t is None else t)
        if self.mode=='reactive':
            objects=[o for o in objects if o['track_id'] not in self.agents]
            for tid,a in self.agents.items():
                if tid not in self.world.deleted:objects.append(dict(a['obj'],source='reactive_IDM'))
        return objects
    def step(self,dt,ego,virtual_stops=None):
        if self.mode=='replay':self.t+=dt;return
        if virtual_stops is None:virtual_stops=self.conflict_stops(ego,dt)
        objects=self.objects();neighbors=objects+[dict(ego,track_id='ego',type=1)];updates={}
        for tid,a in self.agents.items():
            if tid in self.world.deleted:continue
            lane=a['lane'];v=a['speed'];leader=None;gap=float('inf');lead_speed=v
            for o in neighbors:
                if o['track_id']==tid:continue
                p=np.asarray(o['pose'])[:3,3];pt=Point(p[:2]);s=lane['line'].project(pt);g=s-a['s']-(o['dimensions'][0]+a['obj']['dimensions'][0])/2
                if s>a['s'] and g<gap and lane['line'].distance(pt)<(o['dimensions'][1]+a['obj']['dimensions'][1])/2+.2:
                    gap=g;leader=o['track_id'];lead_speed=self.agents.get(leader,{}).get('speed',float(o.get('speed',0)))
            for stop in virtual_stops or []:
                if stop['lane_id']==lane['id'] and 0<stop['s']-a['s']-a['obj']['dimensions'][0]/2<gap:
                    gap=stop['s']-a['s']-a['obj']['dimensions'][0]/2;leader='virtual_stop';lead_speed=0.
            v0=min(13.9,float(lane['spec'].get('speed_limit_mph',22.37))*.44704);desired=2.+max(0.,v*1.5+v*(v-lead_speed)/(2*np.sqrt(1.5*2.)))
            acc=1.5*(1-(v/max(v0,.1))**4-(0. if not np.isfinite(gap) else (desired/max(gap,.1))**2));acc=float(np.clip(acc,-5.,2.))
            newv=max(0.,v+acc*dt);news=a['s']+(v+newv)*.5*dt;newlane=lane
            if news>lane['length']:
                successor=[l for l in self.world.lanes if str(l['id']) in [str(i) for i in lane['spec'].get('exit_lanes',[])]]
                if successor:newlane=successor[0];news-=lane['length']
                else:news=lane['length'];newv=0.
            q=newlane['line'].interpolate(news);q2=newlane['line'].interpolate(min(newlane['length'],news+.3));q0=newlane['line'].interpolate(max(0,news-.3));yaw=math.atan2(q2.y-q0.y,q2.x-q0.x);offset=np.zeros(3)
            lateral=a['lateral']*a['lateral_sign'];position=np.array([q.x-np.sin(yaw)*lateral,q.y+np.cos(yaw)*lateral,a['z']+offset[2]])-offset
            updates[tid]=dict(lane=newlane,s=news,speed=newv,accel=acc,pose=rigid(*position,yaw=yaw),leader=leader,gap=None if not np.isfinite(gap) else gap)
        for tid,u in updates.items():
            a=self.agents[tid];a.update({k:u[k] for k in ['lane','s','speed','accel']});a['obj']['pose']=u['pose'];a['obj']['speed']=u['speed'];self.events.append(dict(t=self.t,track_id=tid,accel=u['accel'],leader=u['leader'],gap=u['gap']))
        self.t+=dt
    def conflict_stops(self,ego,dt):
        """Current-state constant-velocity conflict prediction; ego has priority.

        Stop-sign service is scenario state. No future recorded motion is used.
        """
        from physics import footprint
        stops=[];T=np.asarray(ego['pose']);speed=float(ego.get('speed',0));offset=np.zeros(3)
        for tid,a in self.agents.items():
            lane=a['lane']
            if hasattr(self.world,'obstacle_tree'):
                # A conservative virtual leader is added only for measured static
                # returns ahead in this lane and at body height.
                p=np.asarray(a['obj']['pose'])[:3,3];ids=self.world.obstacle_tree.query_ball_point(p-self.world.origin,30.)
                pts=self.world.obstacles[ids]+self.world.origin;half=np.array(a['obj']['dimensions'])/2
                relevant=pts[(pts[:,2]>p[2]-half[2]+.2)&(pts[:,2]<p[2]+half[2])]
                import shapely
                pp=shapely.points(relevant[:,:2]);distance=shapely.distance(lane['line'],pp);ss=shapely.line_locate_point(lane['line'],pp[distance<half[1]+.2]);ahead=ss[(ss>a['s']+half[0])&(ss<a['s']+30.)].tolist()
                if ahead:stops.append(dict(lane_id=lane['id'],s=min(ahead)-.2,reason='measured_static_obstacle'))
            for horizon in [.5,1.,1.5,2.,2.5]:
                s=min(lane['length'],a['s']+a['speed']*horizon);q=lane['line'].interpolate(s);npc=dict(a['obj'],pose=rigid(q.x-offset[0],q.y-offset[1],a['z'],np.arctan2(T[1,0],T[0,0])));npc['pose'][:3,:3]=np.asarray(a['obj']['pose'])[:3,:3]
                future=dict(ego,pose=T.copy());future['pose'][:3,3]+=T[:3,0]*speed*horizon
                headingdiff=abs(angle(np.arctan2(T[1,0],T[0,0])-np.arctan2(npc['pose'][1,0],npc['pose'][0,0])))
                if headingdiff>.5 and footprint(future).intersects(footprint(npc)):
                    stops.append(dict(lane_id=lane['id'],s=max(a['s']+.1,s-2.),reason='ego_priority_conflict'));break
            for f in getattr(self.world,'data',{}).get('features',[]):
                if 'stop_sign' not in f:continue
                sign=f['stop_sign']
                if str(lane['id']) not in [str(k) for k in sign.get('lane',[])]:continue
                token=tid+':'+str(f['id'])
                if token in self.stop_served:continue
                p=sign['position'];stop_s=lane['line'].project(Point(p.get('x',0),p.get('y',0)));gap=stop_s-a['s']-a['obj']['dimensions'][0]/2
                if -1<gap<30:
                    if a['speed']<.1 and gap<3:self.stop_dwell[token]=self.stop_dwell.get(token,0)+dt
                    if self.stop_dwell.get(token,0)>=1.:self.stop_served.add(token)
                    else:stops.append(dict(lane_id=lane['id'],s=stop_s,reason='mapped_stop_sign'))
        return stops

