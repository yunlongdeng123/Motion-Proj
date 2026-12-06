"""Renderer-independent feedback simulation, explicit clocks, reactive traffic and scoring."""
import argparse,copy,hashlib,json,math,os,select,subprocess,sys,time
from pathlib import Path
import cv2,numpy as np
from align_common import ROOT,OLD,MV,CODE,write,rigid,angle
from physics import PhysicalWorld
from traffic import Traffic
from prepare_packets import make_info
from gpu_adapter_smoke import Client

class Renderer:
    def __init__(self,backend,out,service=None):
        self.service=None if service is None else json.loads(Path(service).read_text());self.out=out;out.mkdir(parents=True,exist_ok=False);self.err=(out/'stderr.log').open('w');env=OLD/'hugsim_env/bin/python' if backend=='hugsim' else ROOT/'env/bin/python'
        if self.service is not None:self.p=None;return
        self.p=subprocess.Popen([str(env),'-Bu',str(CODE/'renderer_worker.py'),backend,str(out/'worker')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
        try:self.read(600)
        except BaseException:self.close();raise
    def read(self,seconds=180):
        if not select.select([self.p.stdout],[],[],seconds)[0]:raise TimeoutError('renderer timeout')
        s=self.p.stdout.readline()
        if not s:raise RuntimeError('renderer failed: '+str(self.out/'stderr.log'))
        return json.loads(s)
    def render(self,t,cameras,objects,delete,out):
        request=dict(time_s=float(t),cameras=cameras,actor_poses={o['track_id']:np.asarray(o['pose']).tolist() for o in objects},deleted_track=delete,output=str(out))
        if self.service is not None:
            import socket
            request['token']=self.service['token']
            with socket.create_connection((self.service['host'],self.service['port']),timeout=180) as connection:
                channel=connection.makefile('rwb');channel.write((json.dumps(request)+'\n').encode());channel.flush();meta=json.loads(channel.readline())
        else:self.p.stdin.write(json.dumps(request)+'\n');self.p.stdin.flush();meta=self.read()
        with np.load(out) as f:images={k:f[k] for k in f.files}
        return images,meta
    def close(self):
        if self.p is None:self.err.close();return
        if self.p.poll() is None:
            try:self.p.stdin.write('{"op":"close"}\n');self.p.stdin.flush()
            except (BrokenPipeError,ValueError):pass
            try:self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:self.p.terminate();self.p.wait(timeout=10)
        self.err.close()

def boxes_plain(objects):return [{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in o.items()} for o in objects]
def ego_box(T):
    result=T.copy();result[:3,3]+=T[:3,:3]@np.array([1.458,0,.9]);return dict(pose=result,dimensions=[5.224,2.05,1.8],track_id='ego',type=1)
def interpolated_objects(left,right,q):
    right={o['track_id']:o for o in right};values=[]
    for o in left:
        b=right.get(o['track_id'],o);A,B=np.array(o['pose']),np.array(b['pose']);T=A.copy();T[:3,3]=(1-q)*A[:3,3]+q*B[:3,3];yaw0=np.arctan2(A[1,0],A[0,0]);yaw1=np.arctan2(B[1,0],B[0,0]);T[:3,:3]=rigid(yaw=yaw0+q*angle(yaw1-yaw0))[:3,:3];values.append(dict(o,pose=T))
    return values
def cameras_at(T,cams,actual):
    result={}
    for name in ['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT']:
        spec=cams[name]['intrinsic'];w,h=spec['W'],spec['H'];K=np.array([[w/(2*np.tan(spec['fovx']/2)),0,spec['cx']],[0,h/(2*np.tan(spec['fovy']/2)),spec['cy']],[0,0,1.]])
        result[name]=dict(T_world_camera=(T@np.array(actual[name]['T_ego_from_camera'])).tolist(),K=K.tolist(),width=w,height=h)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['s1','multiview','edited','hugsim','geometry'],required=True);p.add_argument('--model',choices=['ltf','vad','uniad'],required=True);p.add_argument('--traffic',choices=['replay','reactive'],default='replay');p.add_argument('--case',choices=['native','delete_a9','move_a9','pulse'],default='native');p.add_argument('--output',required=True);p.add_argument('--start',type=float,default=3.4);p.add_argument('--duration',type=float,default=6.);p.add_argument('--smoke',action='store_true');p.add_argument('--renderer-service');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(OLD));from hugsim_rig import calibration,CAMERAS
    sys.path.insert(0,str(OLD.parent/'closed_loop_20261202/publication_verified'));from trajectory_adapter import trajectory_to_control
    cams,_=calibration('actual');actual=json.loads((OLD/'real_cameras/calibration.json').read_text());ref=np.array(json.loads((OLD/'real_cameras/model_reference.json').read_text())['T_ego_from_model_lidar']);world=PhysicalWorld();traffic=Traffic(world,a.start,a.traffic);mapping=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track'];rendered=set(mapping.values());supported=set.intersection(*[set(o['track_id'] for o in world.objects(t)) for t in [a.start,a.start+a.duration]]);traffic.agents={k:v for k,v in traffic.agents.items() if k in rendered and k in supported};renderer=Renderer(a.backend,out/'render',a.renderer_service);policy=None;history=[];rows=[];scoreframes=[];calls=0;collision_events=[];startwall=time.time();deleted=None;end_reason='horizon';repeat_errors=[]
    episode_token='alignment-'+str(out.relative_to(ROOT)).replace('/','-');warmup=[]
    try:
        policy=Client(a.model,'physical_state',out/'policy')
        for tw in np.arange(a.start-2.,a.start-.01,.5):
            T=world.ego_pose(float(tw));objects=world.objects(tw);camera=cameras_at(T,cams,actual);images,_=renderer.render(tw,camera,objects,None,out/'render_input.npz');images.update({n:np.zeros((cams[n]['intrinsic']['H'],cams[n]['intrinsic']['W'],3),dtype='uint8') for n in CAMERAS if n.startswith('CAM_BACK')});info=make_info(world,tw,a.start,cams,ref,token=episode_token);np.savez(out/'input.npz',info=json.dumps(info),**images);response=policy.act(out/'input.npz');calls+=1;history.append((float(tw),(T@ref)[:3,3].copy()));warm_images={}
            for name in CAMERAS[:3]:
                digest=hashlib.sha256(images[name].tobytes()).hexdigest();path=ROOT/'raw_inputs/warmup'/f'{digest}_{name}.png';path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():cv2.imwrite(str(path),cv2.cvtColor(images[name],cv2.COLOR_RGB2BGR))
                warm_images[name]=str(path.relative_to(ROOT))
            warmup.append(dict(time_s=float(tw),scene_token=episode_token,policy=response,input_info=info,image_files=warm_images))
            if a.model!='ltf':assert response['adapter_inputs']['scene_token']==episode_token
        T=world.ego_pose(a.start);initial=T.copy();reference_T=world.ego_pose(a.start+.1);speed=max(0.,float((reference_T[:3,3]-T[:3,3])@T[:3,0])/.1);accel=steer=0.;elapsed=0.;route=np.array([world.ego_pose(t)[:2,3] for t in np.arange(a.start,min(world.times[-1],a.start+a.duration)+.01,.1)]);length=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum());progress=0.;first_contact=None
        while elapsed<a.duration-1e-8:
            t=a.start+elapsed;step=len(rows)
            if step==1:
                if a.case=='delete_a9':deleted=mapping['10'];world.deleted.add(deleted)
                elif a.case=='move_a9':
                    tid=mapping['10'];obj=next(o for o in traffic.objects() if o['track_id']==tid);obj['pose']=np.array(obj['pose']);delta_world=initial[:3,1]*.8;obj['pose'][:3,3]+=delta_world;world.pose_delta[tid]=delta_world
                    if tid in traffic.agents:
                        from shapely.geometry import Point
                        agent=traffic.agents[tid];lane=agent['lane'];position=obj['pose'][:2,3];agent['s']=lane['line'].project(Point(position));q=lane['line'].interpolate(agent['s']);heading=np.arctan2(obj['pose'][1,0],obj['pose'][0,0]);signed=float((position-np.array([q.x,q.y]))@np.array([-np.sin(heading),np.cos(heading)]));agent['obj']=copy.deepcopy(obj);agent['lateral']=abs(signed);agent['lateral_sign']=np.sign(signed)
            objects=traffic.objects();camera=cameras_at(T,cams,actual);images,render_meta=renderer.render(t,camera,objects,deleted,out/'render_input.npz');hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in images.items()}
            if a.smoke:
                repeated,_=renderer.render(t,camera,objects,deleted,out/'repeat.npz');repeat_errors.append(max(int(np.max(abs(images[k].astype('int16')-repeated[k].astype('int16')))) for k in images));assert repeat_errors[-1]==0
            images.update({n:np.zeros((cams[n]['intrinsic']['H'],cams[n]['intrinsic']['W'],3),dtype='uint8') for n in CAMERAS if n.startswith('CAM_BACK')});info=make_info(world,t,a.start,cams,ref,token=episode_token);rel=np.linalg.solve(initial,T);C=np.eye(4);C[:3,:3]=[[0,-1,0],[0,0,-1],[1,0,0]];pcv=C@rel@C.T;from scipy.spatial.transform import Rotation
            info.update(ego_pos=pcv[:3,3].tolist(),ego_rot=Rotation.from_matrix(pcv[:3,:3]).as_euler('XYZ').tolist(),ego_velo=speed,accelerate=accel,ego_steer=-steer,steer_rate=-speed/2.8*np.tan(steer),timestamp=elapsed)
            basis=np.eye(4);basis[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];info['model_lidar_to_global']=(basis@rel@ref).tolist();history.append((t,(T@ref)[:3,3].copy()));ht=np.array([h[0] for h in history]);hp=np.array([h[1] for h in history]);info['physical'].update(pose_world=T.tolist(),pose_relative_flu=rel.tolist(),yaw_relative_rad=float(np.arctan2(rel[1,0],rel[0,0])),yaw_rate_radps=float(speed/2.8*np.tan(steer)),velocity_body_mps=[speed,0.,0.],acceleration_body_mps2=[accel,float(speed**2/2.8*np.tan(steer)),0.],history_positions_world=[np.array([np.interp(t-d,ht,hp[:,j]) for j in range(3)]).tolist() for d in [1.,.5,0.]])
            packet=out/f'packet_{step:03}.npz';np.savez(packet,info=json.dumps(info),**images);response=policy.act(packet);calls+=1;points=np.array(response['trajectory_flu_m'])[:6];tracked=points.copy();tracked[tracked[:,0]<0]=0;command=trajectory_to_control(tracked.tolist(),.5,speed,wheelbase_m=2.8);accel=float(np.clip(command['acceleration_mps2'],-5,2));pulse_start=1;steer=float(np.clip(command['front_wheel_angle_rad']+(.12 if a.case=='pulse' and pulse_start<=step<pulse_start+3 else 0),-.5,.5))
            if a.model!='ltf':assert response['adapter_inputs']['scene_token']==episode_token
            if a.smoke and a.case=='pulse' and pulse_start<=step<pulse_start+3:accel=max(accel,1.)
            for cam in CAMERAS[:3]:cv2.imwrite(str(out/f'{step:03}_{cam}.png'),cv2.cvtColor(images[cam],cv2.COLOR_RGB2BGR))
            yaw=np.arctan2(T[1,0],T[0,0]);planworld=points@T[:2,:2].T+T[:2,3];delta=np.diff(np.vstack((np.zeros((1,2)),points)),axis=0);localyaw=np.array(response.get('estimated_future_heading_rad',response.get('predicted_future_heading_rad',np.arctan2(delta[:,1],delta[:,0]))))[:len(points)];planyaw=yaw+localyaw;planworld+=np.column_stack((np.cos(planyaw),np.sin(planyaw)))*1.458;planned=np.c_[planworld,planyaw]
            def sf(tt,pose,objs,key):
                pos=pose[:3,3];byaw=float(np.arctan2(pose[1,0],pose[0,0]));distance=np.linalg.norm(route-pos[:2],axis=1);rc=float(int(np.argmin(distance))/max(1,len(route)-1));center=ego_box(pose)['pose'][:3,3].copy();center[2]-=.9;scoreframes.append(dict(time_stamp=round(tt-a.start,6),is_key_frame=key,ego_box=[*center,2.05,5.224,1.8,byaw],obj_boxes=[[*np.asarray(o['pose'])[:3,3],o['dimensions'][1],o['dimensions'][0],o['dimensions'][2],float(np.arctan2(o['pose'][1,0],o['pose'][0,0]))] for o in objs if o['type']==1],obj_names=['car' for o in objs if o['type']==1],planned_traj=dict(traj=planned.tolist(),timestep=.5),collision=False,rc=rc));return rc
            progress=sf(t,T,objects,True);road=world.road(ego_box(T),t);row=dict(step=step,time_s=t,ego_pose_world=T.tolist(),speed_mps=speed,policy=response,control=dict(accel=accel,steer=steer),input_sha256=hashes,physical=info['physical'],objects=boxes_plain(objects),road=road,route_completion=progress,render=render_meta);rows.append(row)
            write(out/'resume_state.json',dict(elapsed=elapsed,pose=T.tolist(),speed=speed,accel=accel,steer=steer,traffic=traffic.state(),world_edits=dict(deleted=sorted(world.deleted),pose_delta={k:np.asarray(v).tolist() for k,v in world.pose_delta.items()}),history=[(x,p.tolist()) for x,p in history],policy_restore='replay saved same-history input packets in a fresh model process'))
            for sub in range(10):
                dt=min(.05,a.duration-elapsed);old=T.copy();vnew=max(0.,speed+accel*dt);ymid=yaw+.5*speed/2.8*np.tan(steer)*dt;T[:2,3]+=(speed+vnew)*.5*np.array([np.cos(ymid),np.sin(ymid)])*dt;dyaw=((speed+vnew)*.5)/2.8*np.tan(steer)*dt;yaw+=dyaw;T[:3,:3]=rigid(yaw=dyaw)[:3,:3]@T[:3,:3];speed=vnew
                previous_objects=traffic.objects();traffic.step(dt,dict(ego_box(T),speed=speed));current_objects=traffic.objects();elapsed+=dt;t0=a.start+elapsed-dt;hit=world.swept_collision(ego_box(old),ego_box(T),t0,a.start+elapsed,lambda tt:interpolated_objects(previous_objects,current_objects,float(np.clip((tt-t0)/dt,0,1))))
                if sub==4:sf(a.start+elapsed,T,traffic.objects(),False)
                if hit['collision']:
                    first_contact=hit;collision_events.append(hit);end_reason='smoke_contact_diagnostic' if a.smoke else 'physical_collision'
                    if not a.smoke:break
            write(out/'progress.json',dict(step=step,elapsed_s=elapsed,policy_forwards=calls,end_reason=end_reason))
            if first_contact and not a.smoke:break
            if not a.smoke and np.linalg.norm(route-T[:2,3],axis=1).min()>10:end_reason='route_deviation_over_10m';break
            if not a.smoke and progress>=1 and elapsed>=a.duration-.5:end_reason='route_complete';break
        # One final state provides current obstacle support to the official scorer.
        if scoreframes:sf(a.start+elapsed,T,traffic.objects(),False)
        result=dict(status='COMPLETE',backend=a.backend,model=a.model,case=a.case,traffic=a.traffic,protocol='physical_state',start_s=a.start,duration_s=elapsed,route_reference_length_m=length,route_completion_usable=length>=5.,policy_forwards=calls,warmup=warmup,history_scene_token_constant=True,history_scene_token=episode_token,smoke_actuation_probe='pulse includes positive1m/s2 floor to exercise stopped-ego feedback; formal steering probe unchanged' if a.smoke else None,rows=rows,score_data=dict(type='closeloop',frames=scoreframes),collision_events=collision_events,end_reason=end_reason,repeat_pixel_errors=repeat_errors,traffic_events=traffic.events,controlled_tracks=list(traffic.agents),unrendered_tracks=[tid for tid in world.data['track_indices'] if tid not in rendered],wall_s=time.time()-startwall,new_scene_training_updates=0,power_policy='KEEP_ON');write(out/'episode.json',result);print('EPISODE_DONE',a.backend,a.model,a.case,a.traffic,len(rows),calls,end_reason,flush=True)
    finally:
        if policy:policy.close()
        renderer.close()
if __name__=='__main__':main()
