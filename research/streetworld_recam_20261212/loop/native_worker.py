"""GPU renderer. The only mutable input is the current physical scene, never detector output."""
from prepare import *
import json, sys, copy, tempfile, contextlib
from types import SimpleNamespace
import torch
from scipy.spatial.transform import Rotation
S=J/'S1_front3_vehicle_box_only_20261210'
class Renderer:
    def __init__(self,tmp):
        sys.path.insert(0,str(S/'review'))
        import screen_geometry as screen
        audit=screen.load_pinned('attr_render',screen.DIAG)
        standard=screen.load_pinned('standard_render',screen.STANDARD)
        chk=Path(read(S/'extension40/selected.json')['checkpoint'])
        assert standard.sha(chk)==SHA
        train,isolated,self.N=audit.frozen_runtime(S,tmp)
        setup=tmp/'setup';setup.mkdir()
        cli=SimpleNamespace(method='SH',phase='formal',output=str(setup),until=35000,resume=str(chk),shared=False,
           min_seconds=0,shadow_geometry='R',shadow_objective='domain',evaluate_only=True,full_interface=False,checkpoint_only=True)
        with isolated:_,b,_,counters,_,step,_=train.setup(cli,setup,write_restore_probe=False)
        assert step==35000==counters['optimizer_updates'] and not counters['smoke']
        b.set_step(35000)
        for m in (b.static,b.dynamic):m.optimizer.state.clear()
        self.b=b;self.tags=np.array([0]+list(train.ACTORS),'uint8')
        self.O=self.N[:3,:3]/b.scale
        from components import qmul
        bank=b.bank; native=bank.pose
        self.changes={}
        self.allowed=None
        def poses(t):
            p,q,vis=native(t)
            if self.allowed is None:return p,q,vis
            p,q,vis=p.clone(),q.clone(),vis.clone()
            for k in train.ACTORS:
                j=bank.index[k]
                if k not in self.allowed: vis[j]=False;continue
                if k not in self.changes:continue
                R,u=self.changes[k]
                p[j]=p.new_tensor(R)@p[j]+p.new_tensor(u)
                dq=q.new_tensor(Rotation.from_matrix(R).as_quat()[[3,0,1,2]])
                q[j]=qmul(dq[None],q[j:j+1])[0]
            return p,q,vis
        bank.pose=poses
        self.src={};self.calls=0;self.standard=standard
        self.y,self.x=np.meshgrid(np.arange(H),np.arange(W),indexing='ij')
        torch.cuda.empty_cache()
    def change(self,T,offset):
        # Map transforms on states to the source world (undo per-frame translation) then to S1 normalization.
        D=np.eye(4); D[:3,3]=offset
        return self.N@np.linalg.inv(D)@T@D@np.linalg.inv(self.N)
    def render(self,cam):
        p=self.b.render(cam,aux=False)
        self.calls+=1
        def a(t):return t.detach().cpu().numpy()
        z=a(p['depth'][0]/p['alpha'][0].clamp_min(1e-6)/self.b.scale)
        tag=self.tags[a(p['feature'][4:].argmax(0))]
        raw=self.standard.rgb(p['render'])[:,:,::-1].copy()
        if not (np.isfinite(z).all() and torch.isfinite(p['render']).all()):raise ValueError('nonfinite native render')
        # Closest crop pixel in the display-sized cache. Native features follow the original training canvas.
        xx=((self.x+.5)*480/W-.5).astype('float32'); yy=(((self.y+.5)*2+38)*320/555-.5).astype('float32')
        rgb=cv2.remap(raw,xx,yy,cv2.INTER_LINEAR)
        depth=cv2.remap(z,xx,yy,cv2.INTER_NEAREST)
        owners=cv2.remap(tag,xx,yy,cv2.INTER_NEAREST)
        alpha=cv2.remap(a(p['alpha'][0]),xx,yy,cv2.INTER_NEAREST)
        depth=np.where((alpha<.15)|(depth<.2),150.,depth)
        return rgb,depth,owners,raw
    def apply(self,req):
        raw=req['raw']; offset=np.array(req['offset']);delta=np.array(req['delta'])
        motions={int(k):np.array(m) for k,m in req['motions'].items()}
        self.changes={}
        for k,m in motions.items():
            U=self.change(m,offset)
            self.changes[k]=(U[:3,:3],U[:3,3])
        camchange=self.change(delta,offset)
        with np.load(HERE/f'cache/{raw:03d}.npz') as data:
            images=[];info=[]
            for k,name in enumerate(CAMS):
                cam=self.b.scene.get_physical(raw,name)
                key=(raw,k)
                if key not in self.src:
                    self.allowed=None
                    sr,sz,so,rgb=self.render(cam)
                    gold=cv2.imread(str(S/f'extension40/media/step_035000/raw{raw:03d}.png'))[:,480*k:480*k+480]
                    assert np.array_equal(rgb,gold),(key,cv2.absdiff(rgb,gold).max())
                    self.src[key]=(sr,sz,so)
                sr,sz,so=self.src[key]
                self.allowed=set(req['allowed'])
                cp=copy.copy(cam)
                new=camchange@cam.c2w.detach().cpu().numpy()
                view=np.linalg.inv(new)
                cp.R,cp.T=view[:3,:3].T.copy(),view[:3,3].copy()
                cp.c2w=cam.c2w.new_tensor(new)
                cp.world_view_transform=cp.c2w.inverse().T.contiguous()
                cp.camera_center=cp.c2w[:3,3].contiguous()
                cp.full_proj_transform=cp.world_view_transform@cp.projection_matrix
                target,z,o,_=self.render(cp)
                ref=data[f'rgb{k}']; K=data[f'K{k}']; T=data[f'T{k}']
                # Backproject target surfaces, undo each controlled body's rigid displacement.
                rays=np.stack([self.x,self.y,np.ones_like(self.x)],-1)@np.linalg.inv(K).T
                xyz=rays*z[...,None]
                def project(M,p):return p@M[:3,:3].T+M[:3,3]
                p0=project(np.linalg.inv(T)@delta@T,xyz)
                for tag,motion in motions.items():
                    mask=o==tag
                    if mask.any():
                        p0[mask]=project(np.linalg.inv(T)@np.linalg.inv(motion)@delta@T,xyz[mask])
                uv=p0@K.T;d=uv[:,:,2]
                u,v=np.moveaxis((uv[:,:,:2]/np.maximum(d[:,:,None],.1)).astype('float32'),2,0)
                def get(q,mode=cv2.INTER_NEAREST):return cv2.remap(q,u,v,mode,borderMode=cv2.BORDER_CONSTANT)
                mask=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)&(d>.2)&(get(so)==o)&(np.abs(d-get(sz))<.28+.06*d)
                # Native RGB owns disocclusions. The prior only contributes at consistent visible surfaces.
                w=cv2.GaussianBlur(mask.astype('float32'),(5,5),.9)*mask
                if req['kind']=='native': w[:]=0
                out=np.rint((1-w[...,None])*target+w[...,None]*get(ref,cv2.INTER_LINEAR)).astype('uint8')
                assert np.array_equal(out[~mask],target[~mask])
                images.append(out)
                info.append(dict(native_fraction=float(1.-w.mean()),valid=int(mask.sum()),native_rgb_sha=hashlib.sha256(target.tobytes()).hexdigest(),
                                 changed_mae=float(cv2.absdiff(out,ref).mean()),controlled_pixels={str(tag):int((o==tag).sum()) for tag in (4,10)}))
        dest=Path(req['output']).resolve()
        assert HERE in dest.parents and dest.suffix=='.npy'
        np.save(dest,np.concatenate(images,axis=1))
        return dict(views=info,source_checks=len(self.src),calls=self.calls,reserved=int(torch.cuda.max_memory_reserved()))
def main():
    channel=sys.stdout
    def emit(obj): print(json.dumps(obj),file=channel,flush=True)
    cv2.setNumThreads(1); torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp,contextlib.redirect_stdout(sys.stderr):
        service=Renderer(Path(tmp))
        emit(dict(ready=True,checkpoint=SHA))
        with torch.no_grad():
            for line in sys.stdin:
                req=json.loads(line)
                if 'close' in req:break
                emit(service.apply(req))
if __name__=='__main__':main()
