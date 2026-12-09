import sys,math
from contextlib import contextmanager
from pathlib import Path
import numpy as np,torch
from torch import nn
from common import *
sys.path[:0]=[str(ROOT/'base_code'),str(ROOT/'engine')]
from pair_render import states,raster
from gaussian_renderer import merge_kwargs
from utils.sh_utils import eval_sh
from components import ReceiverShadow,rotation
from handoff import StagedHandoff
from road_support import RoadSupport
from shadow_objectives import ShadowEvidence,receiver_eligibility
from front3_data import CAMERAS, historical_front, observation_key

class SceneFacade:
    def __init__(self,scene):
        self.inner=scene
        observations=scene.getTrainCameras()+scene.getTestCameras(scale=4)
        self.views={observation_key(c):c for c in observations}
        if len(self.views)!=len(observations):
            raise ValueError('Duplicate (raw, camera) observation in scene')
        self.cameras={raw:c for (raw,name),c in self.views.items() if name==CAMERAS[0]}
        for raw,c in self.cameras.items():
            c.raw=raw
            with np.load(ROOT/f'cache/camera_{raw:03d}.npz') as z:c.joint_data={k:z[k] for k in ['accepted_labels','edge','labels']}
    def get(self,raw,camera_name=CAMERAS[0]):return self.views[raw,camera_name]
    def get_physical(self,raw,camera_name):
        return self.inner.physical_views.camera(raw,camera_name,supervision=False)
    def getTrainCameras(self):return self.inner.getTrainCameras()
    def getTestCameras(self,scale=4):return self.inner.getTestCameras(scale=scale)

class FullRenderer:
    def __init__(self,scene,static,dynamic,env,bank,args,method,out,shadow_geometry='RS'):
        self.scene=SceneFacade(scene);self.static=static;self.dynamic=dynamic;self.env=env;self.bank=bank;self.args=args;self.scale=bank.scale
        self.base='C';self.arm=method;self.method=method;self.out=Path(out);self.step=0;self.shadow_enabled=False;self.shadow_start=4000
        geometry=shadow_geometry if method=='SH' else method
        self.handoff=StagedHandoff(bank,'bind' if geometry=='RB' else 'split') if geometry in ['RB','RS'] else None
        self.static.surgery=self.handoff
        self.road_support=RoadSupport(self.scale);self.road=self.road_support.data
        self.shadow=ReceiverShadow(self.road['plane'],self.scale,ACTORS,'cuda');self.shadow_optimizer=torch.optim.Adam(self.shadow.parameters(),lr=.001,eps=1e-8)
        self.receivers=torch.zeros(0,device='cuda',dtype=torch.long)
        self.shadow_variant='legacy';self.shadow_evidence=ShadowEvidence(ROOT,'cuda')
        self.receiver_key=None;self.receiver_step=-1000
        with torch.no_grad():self.shadow.light.copy_(self.shadow_evidence.initial_light)
    @torch.no_grad()
    def refresh_shadow_receivers(self):
        key=self.topology_token()
        if self.receiver_key==key and self.step-self.receiver_step<200:return
        state=self.geometry_static();near,_=self.road_support.neighbors(state,self.step,key)
        rows=near.flatten().unique();rows=rows[rows<len(self.static.get_xyz)]
        x=state['means3D'][rows]
        distance,nearest=self.road_support.surface_tree.query(x.detach().cpu().numpy(),workers=2)
        nearest=torch.as_tensor(nearest,device=x.device);distance=torch.as_tensor(distance,device=x.device,dtype=x.dtype)
        good=receiver_eligibility(x,state['scales'][rows],state['rotations'][rows],self.road['xyz'][nearest],self.road['normal'][nearest],distance,self.scale)
        self.receivers=rows[good];self.receiver_key=key;self.receiver_step=self.step
    def set_step(self,step):
        self.step=step;self.shadow_enabled=self.method=='SH' and step>=self.shadow_start
        if self.shadow_enabled:self.refresh_shadow_receivers()
    def topology_token(self):return (len(self.static.get_xyz),self.static.research_generation,int(self.handoff.completed_stages.sum()) if self.handoff else 0)
    @contextmanager
    def muted_shadow_caster(self,actor):
        """Read-only evaluation: keep every Gaussian; disable only this actor's illumination."""
        j=self.bank.index[actor]
        with torch.no_grad():saved=self.shadow.strength[j].clone();self.shadow.strength[j]=0
        try:yield
        finally:
            with torch.no_grad():self.shadow.strength[j]=saved
    def static_state(self,cam):return self.states(cam)[0]
    @contextmanager
    def translated_actor(self,actor,delta_m):
        """Read-only edit probe: the same pose edit drives object Gaussians and its shadow caster."""
        original=self.bank.pose;index=self.bank.index[actor]
        def edited(timestamp):
            p,q,av=original(timestamp);delta=torch.zeros_like(p)
            delta[index]=p.new_tensor(delta_m)*self.scale
            return p+delta,q,av
        self.bank.pose=edited
        try:yield
        finally:self.bank.pose=original
    def _factor(self,x,cam,delete=None):
        timestamp=-1.98+.02*cam.raw if historical_front(cam) else cam.timestamp
        p,q,av=self.bank.pose(timestamp)
        return self.shadow.factor(x,p,q,self.bank.half_dims,av,delete)
    def _shade(self,state,indices,cam,delete):
        if not self.shadow_enabled or not len(indices):return state
        st=dict(state);color=st['colors_precomp'];factor=self._factor(st['means3D'][indices],cam,delete)
        st['colors_precomp']=color.index_copy(0,indices,color[indices]*factor[:,None]);return st
    def _child_state(self,cam,role,delete=None):
        h=self.handoff;h.current_degree=self.static.active_sh_degree;v=h.actor if role=='actor' else h.road;gate=h.effective_gate(self.step)
        if role=='actor':
            means,rot,colors,mask=h.actor_state(cam,self.args,self.bank);owners=h.actor_ids;mask=mask&(owners!=delete) if delete is not None else mask
            lo=max(-1.98,float(cam.timestamp)-.01);hi=min(1.98,float(cam.timestamp)+.01)
            pp,_,_=self.bank.pose(hi);pm,_,_=self.bank.pose(lo);velocity=((pp-pm)/max(hi-lo,1e-6))[h.dense_ids]
        else:
            means=v['xyz'];rot=torch.nn.functional.normalize(v['rotation'],dim=-1);direction=torch.nn.functional.normalize(means-cam.camera_center,dim=-1)
            colors=(eval_sh(self.static.active_sh_degree,torch.cat((v['f_dc'],v['f_rest']),1).transpose(1,2),direction)+.5).clamp_min(0)
            if self.shadow_enabled:colors=colors*self._factor(means,cam,delete)[:,None]
            owners=torch.zeros(len(means),device='cuda',dtype=torch.long);mask=h.active
            velocity=torch.zeros_like(means)
        tag=torch.stack([(owners==a).float() for a in [0]+ACTORS],1)
        z=torch.cat((means,torch.ones_like(means[:,:1])),1)@cam.world_view_transform[:,2:3]
        feature=torch.cat((torch.full_like(z,2),velocity,tag,z,torch.ones_like(z)),1)
        return dict(means3D=means,shs=None,colors_precomp=colors,features=feature,opacities=v['opacity'].sigmoid()*gate[:,None],
            scales=v['scaling'].exp(),rotations=rot,cov3D_precomp=None,mask=mask)
    def states(self,cam,delete=None,shadow_override=None,time_shift=None,training=False,env_rgb=None):
        s,d=states(cam,self.static,self.dynamic,self.args,time_shift=time_shift,delete=delete)
        if s.get('colors_precomp') is None:raise RuntimeError('Expected source mixed-SH Python color path.')
        enabled=self.shadow_enabled
        if shadow_override is not None:self.shadow_enabled=shadow_override
        s=self._shade(s,self.receivers,cam,delete)
        if self.handoff is not None:
            h=self.handoff;s=dict(s);o=s['opacities'];rows,slots=h.live_parents(self.static);s['opacities']=o.index_copy(0,rows,o[rows]*(1-h.effective_gate(self.step)[slots,None]))
            d=merge_kwargs(d,self._child_state(cam,'actor',delete))
            if h.mode=='split':s=merge_kwargs(s,self._child_state(cam,'road',delete))
        self.shadow_enabled=enabled
        return s,d
    def _pass(self,cam,state):
        state=dict(state);f=state['features'];z=f[:,-2:-1]
        state['features']=torch.cat((f,z.square()),1) # Exactly24 channels; original23-channel ABI plus second moment.
        rgb,feat,radii,screen=raster(cam,self.args,self.static.active_sh_degree,state)
        width=4+1+len(ACTORS);raw=feat[:width];dep=feat[width:width+1];alpha=feat[width+1:width+2]
        variance=(feat[width+2:width+3]/alpha.clamp_min(1e-6)-(dep/alpha.clamp_min(1e-6)).square()).clamp_min(0)
        return rgb,raw,dep,alpha,variance,radii,screen
    def render(self,cam,delete=None,aux=True,shadow_override=None,time_shift=None,training=False,env_rgb=None):
        s,d=self.states(cam,delete,shadow_override,time_shift);rgb,f,z,a,var,radii,screen=self._pass(cam,merge_kwargs(s,d))
        env=env_rgb if env_rgb is not None else self.env(cam.get_world_directions(training).permute(1,2,0)).permute(2,0,1)
        out=dict(render=rgb+(1-a)*env,raw_rgb=rgb,feature=f,depth=z,alpha=a,depth_variance=var,
            radii=radii,viewspace_points=screen,visibility_filter=radii>0,env_rgb=env)
        if aux:
            rs,fs,zs,aa,vs,_,_=self._pass(cam,s);rd,fd,zd,ad,vd,_,_=self._pass(cam,d)
            out.update(render_s=rs+(1-aa)*env,render_d=rd+(1-ad)*env,static_alpha=aa,static_feature=fs,static_depth=zs,
                static_raw_rgb=rs,static_depth_variance=vs,dynamic_alpha=ad,dynamic_feature=fd,dynamic_depth=zd)
        return out
    def independent(self,cam,owner,delete=None):
        s,d=self.states(cam,delete)
        if owner==0:st=s
        else:
            st=dict(d);tag=st['features'][:,4:4+1+len(ACTORS)];owners=tag.argmax(1)
            if owner==-2:select=owners!=ACTORS.index(10)+1
            elif owner==-1:select=(owners!=ACTORS.index(10)+1)&(owners!=ACTORS.index(21)+1)
            else:select=owners==ACTORS.index(owner)+1
            st['mask']=st['mask']&select
        rgb,_,z,a,var,_,_=self._pass(cam,st)
        return {'rgb':rgb,'alpha':a,'depth':z/a.clamp_min(1e-6),'depth_variance':var}
    def contributions(self,cam,delete=None):
        s,d=self.states(cam,delete);st=merge_kwargs(s,d);tag=st['features'][:,4:4+1+len(ACTORS)];owners=tag.argmax(1)
        full,_,_,alpha,_,_,_=self._pass(cam,st);parts={}
        for name,mask in [('static',owners==0),('a9',owners==ACTORS.index(10)+1),('a20',owners==ACTORS.index(21)+1),('other',(owners!=0)&(owners!=ACTORS.index(10)+1)&(owners!=ACTORS.index(21)+1))]:
            sub=dict(st);sub['colors_precomp']=st['colors_precomp']*mask[:,None];parts[name]=self._pass(cam,sub)[0]
        parts['environment']=(1-alpha)*self.env(cam.get_world_directions(False).permute(1,2,0)).permute(2,0,1)
        return parts,full+parts['environment']
    def static_occupancy_view(self,cam):
        s,_=self.states(cam)
        return type('StaticField',(),{'get_xyz':s['means3D'],'_xyz':s['means3D'],'get_scaling':s['scales'],
            '_rotation':s['rotations'],'get_opacity':s['opacities'],'_opacity':torch.logit(s['opacities'].clamp(1e-8,1-1e-8))})()



    def geometry_static(self):
        s={'means3D':self.static.get_xyz,'scales':self.static.get_scaling,'rotations':self.static.get_rotation,'opacities':self.static.get_opacity}
        h=self.handoff
        if h is not None:
            rows,slots=h.live_parents(self.static);o=s['opacities'];s['opacities']=o.index_copy(0,rows,o[rows]*(1-h.effective_gate(self.step)[slots,None]))
            if h.mode=='split' and h.active.any():
                a=h.active;v=h.road
                child={'means3D':v['xyz'][a],'scales':v['scaling'][a].exp(),'rotations':torch.nn.functional.normalize(v['rotation'][a],dim=-1),'opacities':v['opacity'][a].sigmoid()*h.effective_gate(self.step)[a,None]}
                s={k:torch.cat((s[k],child[k]),0) for k in s}
        return s
    def static_state(self,cam):return self.geometry_static()
    def static_occupancy_view(self,cam):
        s=self.geometry_static()
        return type('StaticField',(),{'get_xyz':s['means3D'],'_xyz':s['means3D'],'get_scaling':s['scales'],'_rotation':s['rotations'],'get_opacity':s['opacities'],'_opacity':torch.logit(s['opacities'].clamp(1e-8,1-1e-8))})()
