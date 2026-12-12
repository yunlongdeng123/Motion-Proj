from prune import *
import sys,math,ast
import numpy as np,torch
from torch.nn import functional as F
from types import SimpleNamespace
from sky import lookup
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(2)
sys.path[:0]=[str(S/'code'),str(S/'engine')]
from components import ReceiverShadow,qmul,rotation
from utils.sh_utils import eval_sh
cfg=json.loads((S/'config_C.json').read_bytes())
cams=('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')
views={r['camera']:r for r in json.loads(Path(cfg['front3_views']).read_bytes()) if r['raw']==70}
A=cfg['dynamic_actor_ids']
norm=np.loadtxt(S/'inputs/transform_matrix.txt')
scale=np.linalg.norm(norm[:3,0]);O=norm[:3,:3]/scale
U=cfg['editable_raster_unit_scale']
assert abs(U*scale-1)<1e-10 and cfg['neg_fov']
offset=np.array([-.07320941034027466,-.052908530124498504,.5287864887962024])
origin=-np.linalg.solve(norm[:3,:3],norm[:3,3])+offset
# Execute the pinned native camera-time pose interpolation without invoking CUDA setup.
src=ast.parse((S/'base_code/editable_models.py').read_text())
cls=next(c for c in src.body if isinstance(c,ast.ClassDef) and c.name=='TrackBank')
for m in cls.body:
    if isinstance(m,ast.FunctionDef) and m.name in ['residual_at','pose','interpolate_base']:
        exec(compile(ast.Module(body=[m],type_ignores=[]),'TrackBank.cpu','exec'))
class Bank:
    pose=pose
    residual_at=residual_at
    interpolate_base=interpolate_base
    def __init__(self,obj):
        self.__dict__.update(obj['bank'])
        self.train_raws=[i for i in range(199) if i%5!=4]
        self.train_lookup={i:j for j,i in enumerate(self.train_raws)}
        self.enabled_residual=35000>cfg['editable_freeze_pose_until']
        self.args=SimpleNamespace(**cfg);self.scale=scale
def mat(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(-1,3,3)
def camera(k,env):
    v=views[cams[k]];M=np.array(v['T_source_world_from_camera']);K=np.array(v['K'])
    C=norm@M;C[:3,:3]/=scale
    c2w=torch.from_numpy(np.linalg.inv(C).astype('f')).inverse()
    M[:3,3]+=offset
    y,x=torch.meshgrid(torch.arange(320,dtype=torch.float32),torch.arange(480,dtype=torch.float32),indexing='ij')
    d=torch.stack(((x-K[0,2]+.5)/K[0,0],(y-K[1,2]+.5)/K[1,1],torch.ones_like(x)))
    ray=(c2w[:3,:3]@F.normalize(d,dim=0).reshape(3,-1)).T.reshape(320,480,3)
    return dict(T=M.astype('f'),K=K.astype('f'),sky=lookup(env.numpy(),ray.numpy())),c2w,float(v['model_timestamp'])
def put(name,d):
    path=W/name
    for key,x in d.items():
        if not np.isfinite(x).all():raise ValueError((name,key))
    assert not path.exists()
    np.savez(W/'tmp'/name,**d)
    (W/'tmp'/name).rename(path)
@torch.inference_mode()
def run(k,obj):
    d,cam,t=camera(k,obj['env']);bank=Bank(obj)
    p,q,available=bank.pose(t)
    AR=rotation(q)
    dense=torch.full((256,),-1,dtype=torch.long);dense[A]=torch.arange(len(A))
    tags=obj['owner'].long()
    assert (dense[tags]>=0).all()
    keep=available[dense[tags]]
    nstatic=len(obj['static'][1]);n=nstatic+int(keep.sum())
    print('start',k,'time',t,nstatic,n,time.ctime(),flush=True)
    d.update(xyz=np.empty((n,3),'f'),cov=np.empty((n,6),'f'),sh=np.empty((n,16,3),'f'),opacity=np.empty(n,'f'),tag=np.zeros(n,'i'),color=np.empty((n,3),'f'),shadow=np.ones(n,'f'),direction=np.tile(np.eye(3,dtype='f'),(256,1,1)))
    d['tag'][nstatic:]=tags[keep].numpy()
    d['direction'][0]=O;d['direction'][A]=AR.transpose(1,2).numpy()@O
    shadow=ReceiverShadow(obj['shadow']['plane'],scale,A);shadow.load_state_dict(obj['shadow'])
    idx=obj['receiver_cache']['indices'].long()
    assert 0<=35000-obj['receiver_cache']['step']<200
    factor=shadow.factor(obj['static'][1][idx],p,q,bank.half_dims,available)
    d['shadow'][idx.numpy()]=factor.numpy()
    pos=np.empty((n,3),'f')
    i=0;Ou=torch.from_numpy(O.astype('f'))
    for name in ['static','dynamic']:
        dyn=name=='dynamic';deg,x,dc,rest,s,r,opacity=obj[name]
        for j in range(0,len(x),65536):
            sel=slice(j,j+65536)
            if dyn:sel=j+torch.nonzero(keep[sel]).flatten()
            X=x[sel];R=F.normalize(r[sel],dim=-1)
            if len(X)==0:continue
            if dyn:
                a=dense[tags[sel]]
                rot=AR[a]
                X=torch.bmm(rot,X[:,:,None])[:,:,0]+p[a]
                R=qmul(q[a],R)
            dst=slice(i,i+len(X))
            # Project covariance ellipsoid axes from the normalized S1 frame into map axes in metres.
            L=(Ou.T@mat(R))*(s[sel].exp()*U)[:,None,:]
            cov=torch.bmm(L,L.transpose(1,2))
            d['cov'][dst]=cov[:,[0,0,0,1,1,2],[0,1,2,1,2,2]].numpy()
            pos[dst]=(X*U).numpy()
            d['xyz'][dst]=(X.double().numpy()@O)*U+origin
            d['opacity'][dst]=opacity[sel,0].sigmoid().numpy()
            sh=torch.cat((dc[sel],rest[sel]),1)
            d['sh'][dst]=sh.numpy()
            ray=F.normalize(X-cam[:3,3],dim=1)
            if dyn:ray=torch.bmm(rot.transpose(1,2),ray[:,:,None])[:,:,0]
            rgb=(eval_sh(deg,sh.transpose(1,2),ray)+.5).clamp_min(0)
            d['color'][dst]=rgb.numpy()*d['shadow'][dst,None]
            i+=len(X)
    assert i==n
    assert (d['opacity']>0).all() and (d['cov'][:,[0,3,5]]>0).all()
    d={key:np.ascontiguousarray(v) for key,v in d.items()}
    assert all(a.dtype==('i' if key=='tag' else 'f') for key,a in d.items())
    T=cam.numpy().copy();T[:3,3]*=U
    # Auxiliary native metric frame positions avoid large-origin FP32 cancellation.
    aux=dict(local_xyz=pos,local_T=T,origin=origin,O=O,offset=offset,model_time=t,static_count=nstatic,
        actors=np.array(A),model_scale=scale,receiver=idx.numpy(),available=available.numpy(),
        centers=p.numpy()*U,actor_rot=AR.numpy(),half_dim=bank.half_dims.numpy()*U,
        strength=shadow.strength.numpy(),light=shadow.light_direction().numpy(),softness=(.03+.17*shadow.softness.sigmoid()).item())
    put(f'aux070_{k}.npz',aux)
    put(f'raw070_{k}.npz',d)
    print('done',k,'shadow',np.min(d['shadow']),'sky',d['sky'].min(),d['sky'].max(),time.ctime(),flush=True)
if __name__=='__main__':
    obj=torch.load(str(W/'inference.pt'),weights_only=False,map_location='cpu',mmap=True)
    for k in map(int,sys.argv[1:]):run(k,obj)
    assert not torch.cuda.is_initialized()
