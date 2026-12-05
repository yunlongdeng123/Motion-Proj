"""Trainable local S1 geometry rows plus surface seeds and boundary Gaussian splits."""
import json,math
import cv2,numpy as np,torch
from torch import nn
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from align_common import ROOT

class GeometryModel(nn.Module):
    def __init__(self,r,data_root=None,state=None):
        super().__init__();self.r=r;self.data_root=data_root or ROOT/'data/geometry';b=r.bundle;self.scale=r.scale;M=np.loadtxt('/root/autodl-tmp/_wsjob/shadow_takeover_20261201/inputs/transform_matrix.txt');self.M=M;inv=np.linalg.inv(M)
        from components import LocalRows
        tracks=json.loads(__import__('gzip').open(ROOT/'data/physics/map_tracks.json.gz','rt').read())['frames'];self.clock=(np.array([f['timestamp_us'] for f in tracks])-tracks[0]['timestamp_us'])*1e-6;self.offsets=np.array([f['map_offset'] for f in tracks]);fit=json.loads((self.data_root/'split.json').read_text())['fit_raw'];reference_offset=np.median(self.offsets[fit],axis=0);self.reference_offset=reference_offset
        road=np.load(self.data_root/'road.npz');xyz=road['xyz_world'].astype('float64');normal=road['normal_world'];tree=cKDTree(xyz[:,:2]);static=b.static.get_xyz.detach().cpu().numpy();world=static@inv[:3,:3].T+inv[:3,3]+reference_offset;distance,near=tree.query(world[:,:2]);height=world[:,2]-xyz[near,2];scales=b.static.get_scaling.detach().cpu().numpy()/r.scale
        free=np.load(self.data_root/'free.npz');free_set={tuple(k) for k in free['keys']};known_free=np.array([tuple(k) in free_set for k in np.floor((world-free['origin_world'])/.25).astype('int32')]);close=(distance<.4)&(abs(height)<.25);floating=(distance<1.+3*np.max(scales[:,:2],axis=1).clip(0,.5))&(abs(height)<2.)&known_free;eligible=close|floating
        attribution=self.data_root/'attribution.npz'
        if state is None and not attribution.exists():
            from gaussian_renderer import merge_kwargs
            for source_model in [b.static,b.dynamic]:
                for group in source_model.optimizer.param_groups:group['params'][0].requires_grad_(False)
            b.bank.residual.requires_grad_(False)
            for module in [b.env,b.shadow]:
                for p in module.parameters():p.requires_grad_(False)
            scores=np.zeros(len(static),'float64');used=[]
            for v in json.loads((self.data_root/'views.json').read_text()):
                if v['raw'] not in [18,38,103,118]:continue
                cam=r.camera(v['raw'],np.array(v['K']),np.array(v['T_source_world_from_camera']),v['W'],v['H'],v['model_timestamp']);depth=np.load(self.data_root/'depth'/f'{v["raw"]:03}_{v["camera"]}.npz')['depth'];mask=torch.tensor((depth>.2)&(depth<30),device='cuda')
                s,d=b.states(cam,delete=10);color=torch.ones((len(s['means3D']),3),device='cuda',requires_grad=True);s=dict(s,colors_precomp=color);d=dict(d,colors_precomp=torch.zeros_like(d['means3D']));image,*_=b._pass(cam,merge_kwargs(s,d));gradient=torch.autograd.grad((image*mask[None]).sum()/3,color)[0];scores+=gradient[:len(static)].sum(1).detach().cpu().numpy();used.append(dict(raw=v['raw'],camera=v['camera'],support_pixels=int(mask.sum())))
            np.savez_compressed(attribution,mass=scores);(self.data_root/'attribution_receipt.json').write_text(json.dumps(dict(source='actual native alpha*T color derivative, A9 deleted, fitting-time real-road support only',views=used,parent_sha256=r.checkpoint_sha256,optimizer_updates=0),indent=2));torch.cuda.empty_cache()
        mass=np.load(attribution)['mass'] if attribution.exists() else np.zeros(len(static));ids=np.flatnonzero(eligible&(mass>.001));ids=ids[np.argsort(-mass[ids],kind='stable')[:100000]]
        if state is not None:ids=np.array(state['road']['indices'])
        self.road=LocalRows(b.static,b.static.capture(),ids,'cuda');self.road.values['xyz'].data+=torch.tensor(M[:3,:3]@reference_offset,device='cuda',dtype=torch.float32);self.road_target=torch.tensor(xyz[near[ids]]@M[:3,:3].T+M[:3,3],dtype=torch.float32,device='cuda');self.road_normal=torch.tensor(normal[near[ids]]@(M[:3,:3]/self.scale).T,dtype=torch.float32,device='cuda')
        dyn_ids=[];dyn_targets=[]
        for aid in [10,21,4,8]:
            cloud=np.load(self.data_root/f'actor_{aid}.npz')['xyz_body_m'];idsa=np.flatnonzero(b.dynamic._actor_id.detach().cpu().numpy()==aid);p=b.dynamic._xyz[idsa].detach().cpu().numpy()/self.scale;dist,idx=cKDTree(cloud).query(p);good=dist<.25;dyn_ids.extend(idsa[good].tolist());dyn_targets.extend((cloud[idx[good]]*self.scale).tolist())
        if state is not None:dyn_ids=np.array(state['dynamic']['indices']);dyn_targets=state['dynamic_targets'].numpy()
        self.dynamic=LocalRows(b.dynamic,b.dynamic.capture(),dyn_ids,'cuda');self.dynamic_target=torch.as_tensor(np.array(dyn_targets),dtype=torch.float32,device='cuda');dense=torch.tensor([b.bank.index[int(a)] for a in b.dynamic._actor_id[self.dynamic.indices].detach().cpu().tolist()],device='cuda',dtype=torch.long);self.dynamic_half=b.bank.half_dims[dense].detach()
        # Boundary split topology is fixed before optimization; child Adam state
        # starts at zero, parent state is retained. No mid-run state is discarded.
        mapping=json.loads((ROOT/'data/actor_mapping.json').read_text())['owner_to_track'];tracks=json.loads(__import__('gzip').open(ROOT/'data/physics/map_tracks.json.gz','rt').read())['frames'];centers=np.array([np.array(o['xyz'][:2])+np.array(f['map_offset'][:2]) for f in tracks for o in f['boxes'] if o['track_id']==mapping['10']]);dcenter,_=cKDTree(centers).query(world[:,:2]);boundary=((abs(dcenter-4.)<np.max(scales[:,:2],axis=1)*3)|(distance>.2))&floating&(np.max(scales,axis=1)>.15)&(mass>.001);parents=np.flatnonzero(boundary);parents=parents[np.argsort(-mass[parents],kind='stable')[:2048]]
        if state is not None:parents=np.array(state['split_parents'])
        self.register_buffer('split_parents',torch.tensor(parents,device='cuda',dtype=torch.long))
        count=min(30000,len(xyz));take=np.linspace(0,len(xyz)-1,count).astype(int);px=xyz[take]@M[:3,:3].T+M[:3,3];n=normal[take];axis=np.tile([1.,0,0],(len(n),1));axis-=n*(axis*n).sum(1)[:,None];axis/=np.linalg.norm(axis,axis=1,keepdims=True);basis=np.stack((axis,np.cross(n,axis),n),-1);q=Rotation.from_matrix(np.einsum('ij,njk->nik',M[:3,:3]/self.scale,basis)).as_quat()[:,[3,0,1,2]]
        fdc=(road['rgb'][take]-.5)/.28209479177387814;values=dict(xyz=torch.tensor(px,device='cuda',dtype=torch.float32),scaling=torch.tensor(np.tile(np.log(np.array([.12,.12,.015])*self.scale),(len(px),1)),device='cuda',dtype=torch.float32),rotation=torch.tensor(q,device='cuda',dtype=torch.float32),opacity=torch.full((len(px),1),-2.,device='cuda'),f_dc=torch.tensor(fdc[:,None],device='cuda',dtype=torch.float32),f_rest=torch.zeros((len(px),15,3),device='cuda'))
        if len(parents):
            from components import rotation
            ids4=np.repeat(parents,4);R=rotation(b.static.get_rotation[self.split_parents]);sigma=b.static.get_scaling[self.split_parents];signs=torch.tensor([[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]],device='cuda',dtype=torch.float32);delta=torch.einsum('nij,nkj->nki',R,sigma[:,None]*signs[None]*.70710678).reshape(-1,3)
            child={name:getattr(b.static,{'xyz':'_xyz','scaling':'_scaling','rotation':'_rotation','opacity':'_opacity','f_dc':'_features_dc','f_rest':'_features_rest'}[name])[ids4].detach().clone() for name in values};child['xyz']+=delta+torch.tensor(M[:3,:3]@reference_offset,device='cuda',dtype=torch.float32);child['scaling'][:,:2]+=math.log(.70710678);child['opacity']=torch.logit(1-(1-child['opacity'].sigmoid()).pow(.25))
            values={k:torch.cat((v,child[k]),0) for k,v in values.items()}
        self.seed_count=count;self.extra=nn.ParameterDict({k:nn.Parameter(v) for k,v in values.items()});self.register_buffer('initial_extra_xyz',self.extra['xyz'].detach().clone());self.register_buffer('active_extra',torch.ones(len(self.extra['xyz']),device='cuda',dtype=torch.bool))
        child_world=self.extra['xyz'].detach().cpu().numpy()@inv[:3,:3].T+inv[:3,3];_,idx=tree.query(child_world[:,:2]);self.extra_target=torch.tensor(xyz[idx]@M[:3,:3].T+M[:3,3],device='cuda',dtype=torch.float32);self.extra_normal=torch.tensor(normal[idx]@(M[:3,:3]/self.scale).T,device='cuda',dtype=torch.float32)
        rates={'xyz':.0005*self.scale,'scaling':.001,'rotation':.0005,'opacity':.003,'f_dc':.001,'f_rest':.00005}
        for module in [self.road,self.dynamic]:
            for group in module.optimizer.param_groups:group['lr']=rates[group['name']]
        self.optimizer=torch.optim.Adam([dict(params=[v],name=k,lr=rates[k]) for k,v in self.extra.items()],eps=1e-15)
        self.phase='road';self.original_states=b.states;self.active_camera=None
        for model in [b.static,b.dynamic]:
            for g in model.optimizer.param_groups:g['params'][0].requires_grad_(False)
            model.optimizer.state.clear()
        for p in list(b.env.parameters())+list(b.shadow.parameters()):p.requires_grad_(False)
        b.bank.residual.requires_grad_(False);b.bank.optimizer.state.clear();b.env.optimizer.state.clear();b.shadow_optimizer.state.clear();torch.cuda.empty_cache()
        if state is not None:self.load_payload(state,optimizers=False)
    def bind(self):
        b=self.r.bundle;from gaussian_renderer import merge_kwargs
        from components import rotation
        from utils.sh_utils import eval_sh
        def factor(x,raw,delete=None):
            t=self.active_camera.timestamp if self.active_camera is not None else -1.98+.02*float(raw)
            p,q,av=b.bank.pose(float(t));return b.shadow.factor(x,p,q,b.bank.half_dims,av,delete)
        b._factor=factor
        def states(cam,delete=None,shadow_override=None,time_shift=None,training=False,env_rgb=None):
            self.active_camera=cam;self.road.inject();self.dynamic.inject();t=float((cam.timestamp+1.98)/.2);offset=np.array([np.interp(t,self.clock,self.offsets[:,i]) for i in range(3)]);shift=torch.tensor(self.M[:3,:3]@offset,device='cuda',dtype=torch.float32);b.static._xyz=b.static._xyz.index_copy(0,self.road.indices,self.road.values['xyz']-shift);s,d=self.original_states(cam,delete,shadow_override,time_shift,training,env_rgb)
            if len(self.split_parents):s=dict(s);s['opacities']=s['opacities'].index_fill(0,self.split_parents,0.)
            x=self.extra['xyz']-shift;direction=torch.nn.functional.normalize(x-cam.camera_center,dim=-1);rgb=(eval_sh(3,torch.cat((self.extra['f_dc'],self.extra['f_rest']),1).transpose(1,2),direction)+.5).clamp_min(0)
            if b.shadow_enabled:rgb=rgb*b._factor(x,cam.raw,delete)[:,None]
            z=torch.cat((x,torch.ones_like(x[:,:1])),1)@cam.world_view_transform[:,2:3];feature=x.new_zeros((len(x),23));feature[:,0]=2;feature[:,4]=1;feature[:,-2:]=torch.cat((z,torch.ones_like(z)),1)
            extra=dict(means3D=x,shs=None,colors_precomp=rgb,features=feature,opacities=self.extra['opacity'].sigmoid(),scales=self.extra['scaling'].exp(),rotations=torch.nn.functional.normalize(self.extra['rotation'],dim=-1),cov3D_precomp=None,mask=self.active_extra)
            return merge_kwargs(s,extra),d
        b.states=states
    def set_phase(self,phase):
        previous=self.phase;self.phase=phase
        for p in self.road.values.parameters():p.requires_grad_(phase in ['road','joint'])
        for p in self.dynamic.values.parameters():p.requires_grad_(phase in ['actors','joint'])
        for p in self.extra.parameters():p.requires_grad_(phase in ['road','joint'])
        if phase=='joint' and previous!='joint':
            for opt in [self.road.optimizer,self.dynamic.optimizer,self.optimizer]:
                for group in opt.param_groups:group['lr']*=.25
    def regularizer(self):
        from components import rotation
        loss=self.extra['xyz'].sum()*0
        if self.phase in ['road','joint']:
            x=self.road.values['xyz'];height=((x-self.road_target)*self.road_normal).sum(1)/self.scale;normal_sigma=torch.sqrt(((torch.einsum('ni,nij->nj',self.road_normal,rotation(self.road.values['rotation']))*self.road.values['scaling'].exp()/self.scale)**2).sum(1).clamp_min(1e-8));loss=loss+.05*height.abs().clamp_max(2).mean()+.1*normal_sigma.clamp_max(2).mean()
            eh=((self.extra['xyz']-self.extra_target)*self.extra_normal).sum(1)/self.scale;loss+=.1*eh.abs().mean()+.01*((self.extra['xyz']-self.initial_extra_xyz)/self.scale).square().mean()
        if self.phase in ['actors','joint']:loss+=.05*((self.dynamic.values['xyz']-self.dynamic_target)/self.scale).square().mean()
        return loss
    def good_road_mass(self,cam):
        from components import rotation
        from gaussian_renderer import merge_kwargs
        def soft(values,target,normal):
            height=((values['xyz']-target)*normal).sum(1)/self.scale;sigma=torch.sqrt(((torch.einsum('ni,nij->nj',normal,rotation(values['rotation']))*values['scaling'].exp()/self.scale)**2).sum(1).clamp_min(1e-10));return torch.exp(-(height/.15).square())*torch.sigmoid((.1-sigma)/.02)
        s,d=self.r.bundle.states(cam,delete=10);good=s['means3D'].new_zeros(len(s['means3D']));good=good.index_copy(0,self.road.indices,soft(self.road.values,self.road_target,self.road_normal));good[-len(self.extra['xyz']):]=soft(self.extra,self.extra_target,self.extra_normal);s=dict(s,colors_precomp=good[:,None].expand(-1,3));d=dict(d,colors_precomp=torch.zeros_like(d['means3D']));rgb,*_=self.r.bundle._pass(cam,merge_kwargs(s,d));return rgb.mean(0)
    @torch.no_grad()
    def step(self):
        for opt in [self.road.optimizer,self.dynamic.optimizer,self.optimizer]:opt.step();opt.zero_grad(set_to_none=True)
        active=[self.dynamic.values] if self.phase=='actors' else ([self.road.values,self.extra] if self.phase=='road' else [self.road.values,self.dynamic.values,self.extra])
        for values in active:
            values['scaling'].clamp_(math.log(.001*self.scale),math.log(1.*self.scale));values['opacity'].clamp_(-15,10);values['rotation'].copy_(torch.nn.functional.normalize(values['rotation'],dim=-1))
        from components import bound_actor_support
        if self.phase in ['actors','joint']:bound_actor_support(self.dynamic.values,self.dynamic_half,self.scale)
    def payload(self):
        import checkpoint
        return dict(road=checkpoint.cpu(self.road.payload()),dynamic=checkpoint.cpu(self.dynamic.payload()),dynamic_targets=self.dynamic_target.detach().cpu(),split_parents=self.split_parents.detach().cpu(),extra={k:v.detach().cpu() for k,v in self.extra.items()},extra_optimizer=checkpoint.cpu(self.optimizer.state_dict()),active_extra=self.active_extra.detach().cpu(),phase=self.phase,seed_count=self.seed_count)
    def load_payload(self,state,optimizers=True):
        if optimizers:self.road.load(state['road']);self.dynamic.load(state['dynamic']);self.optimizer.load_state_dict(state['extra_optimizer'])
        else:
            for module,name in [(self.road,'road'),(self.dynamic,'dynamic')]:
                for k,v in module.values.items():v.data.copy_(state[name]['parameters'][k].to(v.device))
        for k,v in self.extra.items():v.data.copy_(state['extra'][k].to(v.device))
        self.active_extra.copy_(state['active_extra']);self.phase=state['phase']
