"""Analytic collision and causality fixtures plus original-scene physical checks."""
import copy,json,tempfile
import numpy as np
from scipy.spatial import cKDTree
from align_common import ROOT,write,rigid,angle
from physics import PhysicalWorld,obb_overlap
from traffic import Traffic

def main():
    rows=[]
    def check(name,condition,**details):
        if not bool(condition):raise AssertionError((name,details))
        rows.append(dict(name=name,passed=True,**details))
    a=dict(pose=rigid(),dimensions=[4.,2.,2.],track_id='ego',type=1);b=dict(a,pose=rigid(x=4.01),track_id='other')
    check('separated_boxes',not obb_overlap(a,b));b['pose']=rigid(x=4.);check('exact_contact',obb_overlap(a,b));b['pose']=rigid(z=3);check('vertical_separation',not obb_overlap(a,b))
    for yaw in [-3.14,-.5,0,.5,3.14]:
        T=rigid(100,-40,2,yaw);p=np.array([[2,1,3],[4,-2,0.]]);w=p@T[:3,:3].T+T[:3,3];q=(w-T[:3,3])@T[:3,:3];check('rigid_roundtrip_'+str(yaw),np.max(abs(p-q))<1e-6,max_error=float(np.max(abs(p-q))))
    check('wrap_pi',abs(angle(-np.pi+.01-(np.pi-.01))-.02)<1e-10)
    from trajectory_reference import lidar_to_rear
    yaw=np.linspace(.05,.3,6);rear=np.column_stack((10*np.sin(yaw),10*(1-np.cos(yaw))));offset=np.array([1.43,0]);front=rear+np.column_stack((np.cos(yaw),np.sin(yaw)))*1.43-offset;converted,_=lidar_to_rear(front,offset,yaw);check('planning_reference_known_circle',np.max(abs(rear-converted))<1e-6,max_error=float(np.max(abs(rear-converted))))
    fake=PhysicalWorld.__new__(PhysicalWorld);fake.origin=np.zeros(3);fake.xyz=np.array([[0,0,0.8],[0,0,1.],[0,.2,1.]]);fake.votes=np.ones(3)*2;fake.tree=cKDTree(fake.xyz);fake.free_voxel=.25;fake.free={(20,20,20)}
    aa=dict(a,pose=rigid(x=-5));bb=dict(a,pose=rigid(x=5));hit=fake.swept_collision(aa,bb,0,.1,lambda t:[]);check('thin_obstacle_sweep',hit['collision'] and 0<hit['time_s']<.1,first_contact_s=hit['time_s'])
    occ=fake.occupancy([[5.01,5.01,5.01],[100,100,100],[0,0,1]]);check('free_unknown_occupied',list(occ['status'])==['free','unknown','occupied'])
    empty=PhysicalWorld.__new__(PhysicalWorld);empty.origin=np.zeros(3);empty.xyz=np.empty((0,3));empty.tree=cKDTree(empty.xyz);small=dict(a,pose=rigid(z=1),dimensions=[.2,.2,.2]);moving=lambda t:[dict(small,track_id='crossing',pose=rigid(0,-5+100*t,1))];hit=empty.swept_collision(small,small,0,.1,moving);check('fast_moving_thin_actor_sweep',hit['collision'] and 0<hit['time_s']<.1,first_contact_s=hit['time_s'])
    world=PhysicalWorld();check('full_roster',len(world.data['track_indices'])==50);check('map_lane_topology',any(l['spec'].get('exit_lanes') for l in world.lanes))
    original=world.objects(10.);tid=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track']['10'];world.deleted.add(tid);check('delete_removes_physical_object',all(o['track_id']!=tid for o in world.objects(10.)));world.deleted.clear()
    expected={t:np.array(next(o for o in world.objects(t) if o['track_id']==tid)['pose']) for t in [10.,10.5]};world.pose_delta[tid]=np.array([0,.8,0.]);errors=[np.max(abs(np.array(next(o for o in world.objects(t) if o['track_id']==tid)['pose'])[:3,3]-expected[t][:3,3]-[0,.8,0.])) for t in expected];check('pose_edit_preserves_recorded_motion',max(errors)<1e-6,max_error_m=float(max(errors)));world.pose_delta.clear()
    traffic=Traffic(world,10.,'reactive');check('reactive_agents_exist',len(traffic.agents)>0,count=len(traffic.agents));state=traffic.state();ego=dict(a,pose=world.ego_pose(10.),speed=0)
    traffic.step(.05,ego);forward=traffic.state();traffic.restore(state);traffic.step(.05,ego);check('traffic_state_exact_restore',traffic.state()==forward)
    # Independent analytic lane with a stopped ego at 15m: same follower must brake.
    from shapely.geometry import LineString
    lane=dict(id='fixture',line=LineString([[0,0],[100,0]]),length=100.,spec={'speed_limit_mph':30})
    class W:
        lanes=[lane];deleted=set()
        def offset(self,t):return np.zeros(3)
        def objects(self,t):return [dict(a,track_id='follower',pose=rigid(x=5*t))]
        times=np.array([0,20.])
    w=W();f=Traffic(w,0);st=f.state();f.step(.1,dict(a,pose=rigid(x=80),speed=0));free_acc=f.agents['follower']['accel'];f.restore(st);f.step(.1,dict(a,pose=rigid(x=12),speed=0));blocked_acc=f.agents['follower']['accel'];check('ego_causes_idm_braking',blocked_acc<free_acc and blocked_acc<0,clear_accel=free_acc,blocked_accel=blocked_acc)
    samples=[]
    for raw in [4,39,104,119,170,194]:
        t=float(world.times[raw]);T=world.ego_pose(t);T[2,3]+=.75;box=dict(a,pose=T,dimensions=[4.8,2.,1.5]);samples.append(dict(raw=raw,road=world.road(box,t),collision=world.collision(box,t)))
    write(ROOT/'evidence/cpu_acceptance.json',dict(status='PASSED',checks=rows,scene_samples=samples,notes='Real-scene collision observations are diagnostic, not used to tune query thresholds.'))
    print('CPU_ACCEPTANCE_PASSED',len(rows),flush=True)
if __name__=='__main__':main()
