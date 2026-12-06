"""Passive tracing around the pristine HUGSIM environment, controller and collisions."""
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ACTIVE=None
ENVS=[]
LAST_PLAN=None


def plain(x):
    if hasattr(x,'detach'):return x.detach().cpu().numpy().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,default=plain,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def capture_state(env,wrapper=None):
    import torch
    state={k:copy.deepcopy(getattr(env,k)) for k in ['vr','vab','velo','steer','timestamp','last_accel','last_steer_rate']}
    state['planner_stats']=copy.deepcopy(env.planner.stats)
    state['planner_controllers']={k:{name:copy.deepcopy(getattr(c,name)) for name in ['exec_traj','exec_pointer','t'] if hasattr(c,name)} for k,c in env.planner.controller.items()}
    state['planning']=copy.deepcopy(env.render_kwargs['planning'])
    state['gym_wrappers']=[]
    while wrapper is not None and wrapper is not env:
        state['gym_wrappers'].append(dict(kind=type(wrapper).__name__,fields={k:copy.deepcopy(wrapper.__dict__[k]) for k in ['_elapsed_steps','_has_reset','_checked_reset','_checked_step'] if k in wrapper.__dict__}))
        wrapper=getattr(wrapper,'env',None)
    state.update(python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
    return state


def restore_state(env,state,wrapper=None):
    import torch
    for k in ['vr','vab','velo','steer','timestamp','last_accel','last_steer_rate']:setattr(env,k,copy.deepcopy(state[k]))
    env.planner.stats=copy.deepcopy(state['planner_stats'])
    for k,d in state['planner_controllers'].items():
        for name,v in d.items():setattr(env.planner.controller[k],name,copy.deepcopy(v))
    env.render_kwargs['planning']=copy.deepcopy(state['planning'])
    for row in state.get('gym_wrappers',[]):
        assert wrapper is not None and type(wrapper).__name__==row['kind']
        for k,v in row['fields'].items():setattr(wrapper,k,copy.deepcopy(v))
        wrapper=getattr(wrapper,'env',None)
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])


def install():
    import gymnasium
    import torch
    import hugsim_env.envs.hug_sim as module
    import sim.utils.sim_utils as utils
    from sim.utils.score_calculator import create_rectangle
    original_make=gymnasium.make;original_control=utils.traj2control
    original_bg=module.bg_collision_det;original_fg=module.fg_collision_det

    def control(plan,info):
        global LAST_PLAN
        result=original_control(plan,info)
        LAST_PLAN=dict(raw_plan_lidar_right_forward_m=np.asarray(plan).copy(),input_info=copy.deepcopy(info),
                       action=dict(acc=float(result[0]),steer_rate=float(result[1])))
        return result
    utils.traj2control=control

    def background(points,box):
        result=original_bg(points,box)
        if ACTIVE is not None and ACTIVE.enabled:
            O,A,B,C=box[0],box[1],box[2],box[5];OA,OB,OC=A-O,B-O,C-O
            q=[(points@v[...,None])[:,0] for v in [OA,OB,OC]]
            mask=(torch.dot(O,OA)<q[0])&(q[0]<torch.dot(A,OA))&(torch.dot(O,OB)<q[1])&(q[1]<torch.dot(B,OB))&(torch.dot(O,OC)<q[2])&(q[2]<torch.dot(C,OC))
            ids=torch.where(mask)[0];xyz=points[ids].detach().cpu().numpy()
            ACTIVE.contacts['background']=dict(official_result=bool(result),inside_point_count=len(ids),threshold_strictly_greater_than=100,
                point_ids=ids.detach().cpu().numpy(),points_native=xyz,ego_vertices_native=box.detach().cpu().numpy())
        return result
    module.bg_collision_det=background

    def foreground(ego,objects):
        result=original_fg(ego,objects)
        if ACTIVE is not None and ACTIVE.enabled:
            E=create_rectangle(ego[0],ego[1],ego[3],ego[4],ego[6]);hits=[]
            ids=list(ACTIVE.env.render_kwargs['planning'][0])
            for i,obj in enumerate(objects):
                if E.intersects(create_rectangle(obj[0],obj[1],obj[3],obj[4],obj[6])):hits.append(dict(id=ids[i],box=obj))
            ACTIVE.contacts['foreground']=dict(official_result=bool(result),objects=hits,criterion='official planar rectangles intersect')
        return result
    module.fg_collision_det=foreground

    class Recorder(gymnasium.Wrapper):
        def __init__(self,env,out,cfg):
            super().__init__(env);self.env0=env;self.env=env.unwrapped;self.output=Path(out);self.enabled=True
            self.index=0;self.resets=0;self.contacts={};self.last=None;self.checkpoints=[]
            self.metadata_cfg=cfg
            ENVS.append(self)
        def reset(self,**kwargs):
            global ACTIVE
            ACTIVE=self
            result=self.env0.reset(**kwargs);self.last=result
            write(self.output/'trace'/f'reset_{self.resets}.json',dict(info=result[1],planner_ids=list(self.env.planner.stats)))
            self.resets+=1;return result
        def step(self,action):
            global ACTIVE
            ACTIVE=self;self.contacts={};pre=copy.deepcopy(self.last[1]);observation=self.last[0]
            before=capture_state(self.env,self.env0) if self.index in [0,1,8] else None
            result=self.env0.step(action)
            if self.enabled:
                import cv2
                images={}
                for name,im in observation['rgb'].items():
                    dest=self.output/'trace/images'/f'{self.index:04}_{name}.png';dest.parent.mkdir(parents=True,exist_ok=True)
                    cv2.imwrite(str(dest),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));images[name]=dict(path=str(dest.relative_to(self.output)),pixel_sha256=hashlib.sha256(im.tobytes()).hexdigest())
                ids=list(self.env.render_kwargs['planning'][0]);record=dict(step=self.index,input_info=pre,action=copy.deepcopy(action),
                    original_control=copy.deepcopy(LAST_PLAN),post_info=result[4],reward=result[1],terminated=result[2],truncated=result[3],
                    actor_ids=ids,actor_world_transforms=self.env.render_kwargs['planning'][0],contacts=copy.deepcopy(self.contacts),images=images,
                    input_reference='before env.step; official scorer is retained separately with its original post-step convention')
                write(self.output/'trace'/f'step_{self.index:04}.json',record)
                if before is not None:
                    torch.save(dict(state=before,action=copy.deepcopy(action),post_info=result[4],post_flags=[result[1],result[2],result[3]],post_rgb_hash={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in result[0]['rgb'].items()}),self.output/'trace'/f'state_before_{self.index:04}.pt')
                    self.checkpoints.append(self.index)
                write(self.output/'trace/progress.json',dict(steps=self.index+1,time_s=float(result[4]['timestamp']),checkpoint_indices=self.checkpoints))
                self.index+=1
            self.last=(result[0],result[4]);return result
    def make(name,**kwargs):
        import os
        capped=dict(kwargs)
        if os.environ.get('HUGSIM_NATIVE_SMOKE_STEP_CAP'):
            capped['max_episode_steps']=int(os.environ['HUGSIM_NATIVE_SMOKE_STEP_CAP'])
        return Recorder(original_make(name,**capped),kwargs['output'],kwargs['cfg'])
    gymnasium.make=make


def verify_restoration():
    import torch
    for recorder in ENVS:
        if not recorder.checkpoints:continue
        index=recorder.checkpoints[-1];data=torch.load(recorder.output/'trace'/f'state_before_{index:04}.pt',weights_only=False)
        recorder.enabled=False;restore_state(recorder.env,data['state'],recorder.env0);result=recorder.env0.step(data['action'])
        keys=['ego_pos','ego_rot','ego_velo','ego_steer','timestamp','obj_boxes']
        errors={k:float(np.max(abs(np.asarray(result[4][k])-np.asarray(data['post_info'][k])))) if np.asarray(result[4][k]).size else 0. for k in keys}
        pixels={k:hashlib.sha256(v.tobytes()).hexdigest()==data['post_rgb_hash'][k] for k,v in result[0]['rgb'].items()}
        assert max(errors.values())<=1e-7 and all(pixels.values()),(errors,pixels)
        assert list(result[1:4])==data['post_flags']
        write(recorder.output/'trace/state_restore_verification.json',dict(status='PASSED',checkpoint=index,errors=errors,identical_next_rgb=pixels,
            official_step_unchanged=True,policy_history_replay='separate GPU client acceptance'))
