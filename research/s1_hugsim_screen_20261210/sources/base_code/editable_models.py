"""Canonical rigid actors and a truly time-independent world background.

Coordinates and scales use the native model's isotropic world normalization.
Tracked poses remain exogenous; only bounded training-time residuals are learned.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch import nn
import torch.nn.functional as F
from scene.gaussian_model import GaussianModel, Dynamic_GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import build_rotation
from utils.sh_utils import eval_sh

ATTRS=['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation','_t','_scaling_t','_velocity']
def qmul(a,b):
    aw,ax,ay,az=a.unbind(-1);bw,bx,by,bz=b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
        aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),-1)
def raw_of(cam):
    if hasattr(cam, 'raw'):
        return int(cam.raw)
    return int(round((float(cam.timestamp)+1.98)/.02))

class TrackBank(nn.Module):
    def __init__(self,args):
        super().__init__();self.args=args
        self.actor_ids=list(map(int,args.dynamic_actor_ids));self.index={a:i for i,a in enumerate(self.actor_ids)}
        roster=json.loads((Path(args.editable_root)/'actor_roster.json').read_text())
        self.transform=np.loadtxt(Path(args.source_path)/'transform_matrix.txt')
        self.scale=float(np.linalg.norm(self.transform[:3,0]))
        pos=np.zeros((199,len(self.actor_ids),3));qs=np.zeros((199,len(self.actor_ids),4));qs[:,:,0]=1
        dims=np.zeros((199,len(self.actor_ids),3));av=np.zeros((199,len(self.actor_ids)),bool);conf=av.copy()
        self.body_boxes=[];self.body_by_raw={}
        for raw in range(199):
            obs=json.loads((Path(args.editable_observations)/f'observations/{raw:03d}.json').read_text())
            boxes={b['track']:b for b in obs['boxes']};self.body_by_raw[raw]=[]
            for j,a in enumerate(self.actor_ids):
                b=boxes.get(roster[str(a)])
                if b is None:continue
                m=self.transform@np.array(b['world_from_actor']).reshape(4,4)
                rot=m[:3,:3]/self.scale
                # Small decimal roundoff in annotation poses is projected to SO(3).
                rot=Rotation.from_matrix(rot).as_matrix()
                pos[raw,j]=m[:3,3];q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
                if raw and np.dot(q,qs[raw-1,j])<0:q=-q
                qs[raw,j]=q;dims[raw,j]=np.asarray(b['dimensions'])*self.scale;av[raw,j]=True
                conf[raw,j]=b.get('measured_lidar_points',0)>=5
                if conf[raw,j]:
                    half=dims[raw,j]/2
                    lo=-half+np.array([.05,.05,args.editable_contact_band_m])*self.scale
                    hi=half-np.array([.05,.05,.05])*self.scale
                    if np.all(hi>lo):
                        entry=(pos[raw,j].copy(),rot.copy(),lo.copy(),hi.copy(),a)
                        self.body_by_raw[raw].append(entry)
                        if raw%5!=4:self.body_boxes.append(entry)
        for j in range(len(self.actor_ids)):
            valid=np.flatnonzero(av[:,j]);assert len(valid)
            for raw in np.flatnonzero(~av[:,j]):
                near=valid[np.argmin(abs(valid-raw))]
                pos[raw,j]=pos[near,j];qs[raw,j]=qs[near,j];dims[raw,j]=dims[near,j]
        median=np.stack([np.median(dims[av[:,j],j],axis=0) for j in range(len(self.actor_ids))])
        self.register_buffer('base_positions',torch.tensor(pos,dtype=torch.float32,device='cuda'))
        self.register_buffer('base_quaternions',torch.tensor(qs,dtype=torch.float32,device='cuda'))
        self.register_buffer('available',torch.tensor(av,device='cuda'))
        self.register_buffer('reliable_body',torch.tensor(conf,device='cuda'))
        self.register_buffer('half_dims',torch.tensor(median/2,dtype=torch.float32,device='cuda'))
        self.train_raws=[r for r in range(199) if r%5!=4];self.train_lookup={r:i for i,r in enumerate(self.train_raws)}
        self.residual=nn.Parameter(torch.zeros(160,len(self.actor_ids),6,device='cuda'))
        self.optimizer=torch.optim.Adam([self.residual],lr=.001,eps=1e-15)
        self.enabled_residual=False
        rng=np.random.RandomState(17065);self.fixed_body_samples={}
        for raw,boxes in self.body_by_raw.items():
            points=[]
            for p,r,lo,hi,a in boxes:
                # Fixed body support; never selected from the learned opacity.
                u=rng.uniform(.05,.95,(int(args.editable_body_samples_per_actor),3))
                x=lo[None]+u*(hi-lo)[None];points.append(x@r.T+p)
            self.fixed_body_samples[raw]=np.concatenate(points).astype(np.float32) if points else np.zeros((0,3),np.float32)
        self.body_centers=np.array([b[0] for b in self.body_boxes]);self.body_diag=max(np.linalg.norm(b[3]-b[2])/2 for b in self.body_boxes)

    def residual_at(self,raw):
        if raw in self.train_lookup:return self.residual[self.train_lookup[raw]]
        lower=max(r for r in self.train_raws if r<raw);upper=min(r for r in self.train_raws if r>raw)
        w=(raw-lower)/(upper-lower)
        return self.residual[self.train_lookup[lower]]*(1-w)+self.residual[self.train_lookup[upper]]*w

    def pose(self,timestamp):
        f=max(0.,min(198.,(float(timestamp)+1.98)/.02));lo=int(math.floor(f));hi=min(198,lo+1);w=f-lo
        p,q=self.interpolate_base(lo,hi,w)
        if self.enabled_residual:
            z=(self.residual_at(lo)*(1-w)+self.residual_at(hi)*w).tanh()
            p=p+z[:,:3]*self.args.editable_pose_translation_bound_m*self.scale
            qr=F.normalize(torch.cat((torch.ones_like(z[:,:1]),z[:,3:]*(math.radians(self.args.editable_pose_rotation_bound_deg)/2)),1),dim=1)
            q=qmul(q,qr)
        return p,q,self.available[int(round(f))]

    def interpolate_base(self,lo,hi,weight):
        p=self.base_positions[lo]*(1-weight)+self.base_positions[hi]*weight
        q=F.normalize(self.base_quaternions[lo]*(1-weight)+self.base_quaternions[hi]*weight,dim=-1)
        return p,q

    def base_pose(self,timestamp):
        frame=max(0.,min(198.,(float(timestamp)+1.98)/.02))
        lower=int(math.floor(frame))
        return self.interpolate_base(lower,min(198,lower+1),frame-lower)

    def reject_static(self,points,scales=None,rotations=None):
        """Conservative body OBB / 2-sigma Gaussian footprint intersection.

        Uses all reliable TRAINING body boxes, excludes the road/contact band.
        No image-ray exclusion and no held-out masks/RGB/depth are used.
        """
        points=np.asarray(points);bad=np.zeros(len(points),bool)
        if not len(points):return bad
        tree=cKDTree(points);sigma=np.asarray(scales) if scales is not None else None
        pad=0 if sigma is None else float(sigma.max())*self.args.editable_birth_sigma
        if rotations is not None:
            q=np.asarray(rotations);q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
            rg=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
        else:rg=None
        # Quantized identical parked-car boxes need only one conservative test.
        seen=set()
        for center,r,lo,hi,a in self.body_boxes:
            key=tuple(np.round(np.r_[center,lo,hi,r.ravel()]/(self.scale*.002)).astype(np.int64))
            if key in seen:continue
            seen.add(key)
            ids=np.asarray(tree.query_ball_point(center,self.body_diag+pad),dtype=int)
            ids=ids[~bad[ids]]
            if not len(ids):continue
            x=(points[ids]-center)@r
            if sigma is None:extent=0
            elif rg is None:extent=sigma[ids].max(1,keepdims=True)*self.args.editable_birth_sigma
            else:
                axes=np.einsum('nji,jk->nik',rg[ids],r)
                extent=np.sqrt(np.sum((axes*sigma[ids,:,None])**2,axis=1))*self.args.editable_birth_sigma
            hit=np.all((x+extent>lo)&(x-extent<hi),axis=1);bad[ids[hit]]=True
        return bad

    def regularization(self):
        z=self.residual.tanh()
        return z.square().mean()+.1*(z[1:]-z[:-1]).square().mean()

class WorldStatic(GaussianModel):
    is_world_static=True
    def __init__(self,args,bank):
        super().__init__(args)
        self.bank=bank
        self.birth_rejected=0
        self.init_rejected=0
        self.vetted_static_seed_only=getattr(args,'hugsim_static_seed_only',False)
    def create_from_pcd(self,pcd,spatial_lr_scale):
        if not self.vetted_static_seed_only:
            bad=self.bank.reject_static(pcd.points);self.init_rejected=int(bad.sum())
            good=~bad
            pcd=BasicPointCloud(np.asarray(pcd.points)[good],np.asarray(pcd.colors)[good],None,np.asarray(pcd.time)[good])
        super().create_from_pcd(pcd,spatial_lr_scale)
    def get_xyz_SHM(self,t,times=1):return self._xyz+self._t*0+self._velocity*0
    @property
    def get_inst_velocity(self):return self._velocity*0
    @property
    def get_scaling_t(self):return self._scaling_t*0+2
    def get_marginal_t(self,t):return self._t*0+self._scaling_t*0+1
    def training_setup(self,args):
        super().training_setup(args);self.t_grad=False;self.no_time_split=True
        for g in self.optimizer.param_groups:
            if g['name'] in ['t','scaling_t','velocity']:g['lr']=0.
    def update_learning_rate(self,iteration):
        for g in self.optimizer.param_groups:
            if g['name']=='xyz':g['lr']=self.xyz_scheduler_args(iteration)
    def densification_postfix(self,*args,**kwargs):
        vals=list(args)
        xyz=vals[0].detach().cpu().numpy();scale=vals[4].detach().exp().cpu().numpy();rot=vals[5].detach().cpu().numpy()
        bad=self.bank.reject_static(xyz,scale,rot)
        if np.any(bad):
            vals[3]=vals[3].clone();vals[3][torch.as_tensor(bad,device=vals[3].device)]=-30
            self.birth_rejected+=int(bad.sum())
        super().densification_postfix(*vals,**kwargs)

class CanonicalActors(Dynamic_GaussianModel):
    def __init__(self,args,bank):super().__init__(args);self.bank=bank
    def canonicalize(self):
        # Called after immutable source identities are attached.
        with torch.no_grad():
            raws=((self._t[:,0]+1.98)/.02).round().long().clamp(0,198)
            dense=torch.zeros_like(self._actor_id)
            for a,j in self.bank.index.items():dense[self._actor_id==a]=j
            p=self.bank.base_positions[raws,dense];q=self.bank.base_quaternions[raws,dense]
            r=build_rotation(q)
            self._xyz.copy_(torch.bmm(r.transpose(1,2),(self._xyz-p)[:,:,None])[:,:,0])
            # Native seed Gaussians are isotropic, so canonical identity rotation is exact.
            half=self.bank.half_dims[dense];margin=self.bank.args.editable_init_box_margin_m*self.bank.scale
            self._xyz.copy_(torch.maximum(-half-margin,torch.minimum(half+margin,self._xyz)))
    @property
    def get_inst_velocity(self):return self._velocity*0
    @property
    def get_scaling_t(self):return self._scaling_t*0+2
    def get_marginal_t(self,t):return self._t*0+self._scaling_t*0+1
    def training_setup(self,args):
        super().training_setup(args);self.t_grad=False;self.no_time_split=True
        for g in self.optimizer.param_groups:
            if g['name'] in ['t','scaling_t','velocity']:g['lr']=0.
    def update_learning_rate(self,iteration):
        for g in self.optimizer.param_groups:
            if g['name']=='xyz':g['lr']=self.xyz_scheduler_args(iteration)
    def editable_raster_state(self,cam,pipe,other,mask,time_shift):
        p,q,av=self.bank.pose(cam.timestamp)
        dense=torch.zeros_like(self._actor_id)
        for a,j in self.bank.index.items():dense[self._actor_id==a]=j
        r=build_rotation(q)[dense]
        means=torch.bmm(r,self._xyz[:,:,None])[:,:,0]+p[dense]+self._t*0+self._velocity*0
        rotation=qmul(q[dense],self.get_rotation)
        direction=F.normalize(means-cam.camera_center,dim=1)
        local_direction=torch.bmm(r.transpose(1,2),direction[:,:,None])[:,:,0]
        colors=(eval_sh(self.active_sh_degree,self.get_features.transpose(1,2),local_direction)+.5).clamp_min(0)
        features=torch.cat(other,1) if other else means[:,:0]
        # A single native raster ABI: duration(1), velocity(3), then fixed owners.
        if features.shape[1]>=4:
            dt=.01
            pp,_,_=self.bank.pose(min(1.98,float(cam.timestamp)+dt));pm,_,_=self.bank.pose(max(-1.98,float(cam.timestamp)-dt))
            den=min(1.98,float(cam.timestamp)+dt)-max(-1.98,float(cam.timestamp)-dt)
            velocity=(pp-pm)/max(den,1e-6)
            features=torch.cat((features[:,:1],velocity[dense],features[:,4:]),1)
        depth=torch.cat((means,torch.ones_like(means[:,:1])),1)@cam.world_view_transform[:,2:3]
        features=torch.cat((features,depth,torch.ones_like(depth)),1)
        available=av[dense]
        if mask is not None:available=available&mask
        return dict(means3D=means,shs=None,colors_precomp=colors,features=features,
            opacities=self.get_opacity*(self._scaling_t*0+1),scales=self.get_scaling,
            rotations=rotation,cov3D_precomp=None,mask=available)
    def shape_regularizers(self):
        dense=torch.zeros_like(self._actor_id)
        for a,j in self.bank.index.items():dense[self._actor_id==a]=j
        half=self.bank.half_dims[dense];xyz=self._xyz/self.bank.scale
        bounds=(F.relu(self._xyz.abs()-half)/self.bank.scale).square().mean()
        scale=(F.relu(self.get_scaling/self.bank.scale-self.bank.args.editable_vehicle_scale_max_m)).square().mean()
        return bounds,scale
    def constrain(self):
        with torch.no_grad():
            dense=torch.zeros_like(self._actor_id)
            for a,j in self.bank.index.items():dense[self._actor_id==a]=j
            half=self.bank.half_dims[dense]+self.bank.args.editable_init_box_margin_m*self.bank.scale
            self._xyz.copy_(torch.maximum(-half,torch.minimum(half,self._xyz)))

class BodyOccupancy:
    def __init__(self,bank):self.bank=bank;self.tree=None;self.last_step=-1000;self.n=-1
    def __call__(self,model,raw,step):
        samples=self.bank.fixed_body_samples[raw]
        if not len(samples):return model._opacity.sum()*0,0
        # Candidate selection is a deterministic function of CURRENT geometry.
        # A stale spatial tree would be hidden state across checkpoint resume.
        self.tree=cKDTree(model.get_xyz.detach().cpu().numpy());self.n=len(model.get_xyz);self.last_step=step
        k=min(self.n,self.bank.args.editable_body_neighbors)
        _,indices=self.tree.query(samples,k=k,workers=2)
        indices=np.asarray(indices).reshape(len(samples),k)
        # Include the largest spatial footprints to catch large, off-center kernels.
        big=model.get_scaling.detach().max(1).values.topk(min(32,self.n)).indices
        idx=torch.as_tensor(indices,device='cuda',dtype=torch.long)
        idx=torch.cat((idx,big[None].expand(len(samples),-1)),1)
        # Duplicate indices must not count twice in the product.
        idx=idx.sort(1).values;valid=torch.ones_like(idx,dtype=torch.bool);valid[:,1:]=idx[:,1:]!=idx[:,:-1]
        x=torch.as_tensor(samples,device='cuda');delta=x[:,None]-model._xyz[idx]
        r=build_rotation(model._rotation[idx].reshape(-1,4)).reshape(*idx.shape,3,3)
        local=torch.matmul(r.transpose(-1,-2),delta[:,:,:,None])[:,:,:,0]
        exponent=-.5*(local/model.get_scaling[idx].clamp_min(1e-7)).square().sum(-1)
        a=model.get_opacity[idx,:,].squeeze(-1)*torch.exp(exponent)*valid
        occ=-torch.expm1(torch.log1p(-a.clamp(max=1-1e-6)).sum(1))
        return occ.mean(),len(samples)
