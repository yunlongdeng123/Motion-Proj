"""Closed-loop CPU experiment. No display path or future pose is used as dynamics."""
from live_joint import *
import live_joint as live
import splat
from splat import lib,vp,P,S,c
from shadows import factors
from functools import lru_cache
lib.sample.argtypes=[c.c_int]+[c.c_void_p]*6
lib.sky_image.argtypes=[c.c_int]+[c.c_void_p]*3
lib.sky_image.restype=lib.sample.restype=None
original_code=codebase
def identities():
    items=[ROOT/q for q in ['splat.cpp','splat.py','cpu_live.py','observation.cpp','libsplat.so','cpu_live.sh']]
    items.extend(P/q for q in ['audit.json','env.json','shadows.py','payload.py','receiver.so','receiver.cpp','sky.py','extract.py'])
    return {**original_code(),**{str(x.relative_to(ROOT.parent)):sha(x) for x in items}}
live.codebase=identities
def verify():
    assets=read(P/'audit.json')['files']
    assets['env.npy']=read(P/'env.json')['sha256']
    for name,h in assets.items():assert sha(P/name)==h,name
    return assets
class Sensor(Camera):
    def __init__(self):
        Sensors.__init__(self)
        torch.set_num_threads(1)
        self.checks={};self.peak=0;self.calls=0;self.rig=[];self.source=[];self.cal=[]
        self.env=np.load(P/'env.npy')
        self.cache=dict(np.load(HERE/'cache/070.npz'))
        y,x=np.indices((H,W))
        self.xx=((x+.5)*480/W-.5).astype('f')
        self.yy=(((y+.5)*2+38)*320/555-.5).astype('f')
        self.uvd=np.empty((3,H,W),'f')
        gold=cv2.imread(str(S/'extension40/media/step_035000/raw070.png'))
        for k in range(3):
            f=splat.Frame(k)
            self.rig.append(f);f.reference=f.sky.copy()
            f.intrinsic=np.linalg.inv(f.K.astype('d'))
            f.intrinsic[:2,2]+=.5*np.diag(f.intrinsic)[:2]
            key=str(k);f.ref=self.cache['rgb'+key]
            f.A=self.cache['K'+key];f.T=self.cache['T'+key]
            assert np.max(abs(f.T-f.origin@f.cam))<.001
            src=self.draw(f,np.eye(4),{},())
            self.source.append(src)
            d=cv2.absdiff(f.rgb,gold[:,k*480:k*480+480])
            z0=self.cache['z'+key];owner=self.cache['tag'+key]
            depth=abs(src[1]-z0);same=src[2]==owner
            report=dict(k=k,gaussians=len(f.raw),mae=float(d.mean()),maximum=int(d.max()),p999=float(np.percentile(d,99.9)),
                sky_mae=float(abs(f.reference-f.sky).mean()),depth_delta_median_m=float(np.median(depth)),
                owner_equal=float(same.mean()),native_sha=digest(src[0]),reference_sha=digest(gold[:,k*480:k*480+480].copy()))
            print('calibration',report,time.ctime(),flush=True)
            assert report['mae']<.01 and report['p999']<=1 and report['owner_equal']>.95
            self.cal.append(report)
    def draw(self,f,D,motions,remove):
        R=np.ascontiguousarray(f.O@D[:3,:3]@f.cam[:3,:3]@f.intrinsic,'f')
        lib.sky_image(f.threads,vp(R),vp(self.env),vp(f.sky))
        raw,z,alpha,tag=f.render(D,motions,remove,factors(f.k,motions,set(TAGS)-set(remove)))
        assert np.isfinite(z).all() and np.isfinite(alpha).all()
        def remap(q,alg=cv2.INTER_NEAREST):return cv2.remap(q,self.xx,self.yy,alg)
        depth=remap(z)
        depth[(remap(alpha)<.15)|(depth<.2)]=150.
        return remap(raw,cv2.INTER_LINEAR),depth,remap(tag)
    def shoot(self,x,kind,remove=()):
        self.calls+=1
        initial=np.array_equal(x[:,:4],self.original[:,:4])
        D=np.eye(4) if initial else matrix(x[0])@self.inverse[0]
        motions={} if initial else {t:matrix(x[j])@self.inverse[j] for t,j in self.slot.items() if t not in remove}
        views=[];imgs=[]
        for f,(_,z0,o0) in zip(self.rig,self.source):
            target,z,o=self.draw(f,D,motions,remove)
            assert all(not (o==tag).any() for tag in remove)
            if kind=='native':im=target;fraction=1.
            else:
                # Resample the ReCam prior from the single frozen exposure, with a strict owner and depth test.
                B=np.eye(4);B[:3,:3]=f.A
                L=B@np.linalg.inv(f.T);R=D@np.linalg.inv(L)
                mats=np.repeat((L@R)[None,:3,:],32,axis=0)
                for tag,q in motions.items():mats[tag]=(L@np.linalg.inv(q)@R)[:3]
                u,v,d=self.uvd
                lib.sample(W*H,*map(vp,(mats,z,o,u,v,d)))
                def get(q,alg=cv2.INTER_NEAREST):return cv2.remap(q,u,v,alg)
                mask=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)&(d>.2)&(get(o0)==o)&(np.abs(d-get(z0))<.28+.06*d)
                w=cv2.GaussianBlur(mask.astype('f'),(5,5),.9)*mask
                im=np.rint((1-w[...,None])*target+w[...,None]*get(f.ref,cv2.INTER_LINEAR)).astype('uint8')
                assert np.array_equal(im[~mask],target[~mask])
                fraction=float(1-w.mean())
            imgs.append(im)
            views.append(dict(native_fraction=fraction,controlled_pixels={str(t):int((o==t).sum()) for t in (4,10)},native_rgb_sha=digest(target)))
        out=np.hstack(imgs)
        if initial and not remove:
            key=rgbsha(out);assert self.checks.setdefault(kind,key)==key
            assert sum(v['controlled_pixels']['10'] for v in views)>100
        return out,views
def main():
    assert not torch.cuda.is_available() and os.getenv('CUDA_VISIBLE_DEVICES')==''
    inp=WOS/'inputs/local065.json'
    assets=verify();sensor=Sensor()
    m=Adaptive(read(inp),113,int(sha(inp)[:8],16))
    result=sensor.smoke(m)
    print('anchor',result,time.ctime(),flush=True)
    cfg=dict(engine='cpu_avx512_s1_35k',calibration=sensor.cal,code=identities(),history=sha(inp),assets=assets,probe=result)
    write(ROOT/'host_check.json',cfg)
    proof=ROOT/'online_gate.json'
    methods={'eng_rgb113':(113,'rgb',False),'live_rgb17':(17,'rgb',False),'live_rgb_guard17':(17,'rgb',True),
        'live_native17':(17,'native',False),'live_native_guard17':(17,'native',True)}
    for name in sys.argv[1:]:
        smoke=name=='eng_rgb113'
        if not smoke:
            gate=read(proof);assert gate['config']==cfg and gate['seconds']>=600 and gate['validator']
        assert identities()==cfg['code']
        batch=Batch(sensor,*methods[name],ROOT/name)
        if smoke:print('smoke starts',time.ctime(),flush=True)
        receipt=batch.run()
        if smoke:
            assert receipt['elapsed_s']>=600
            subprocess.run(['bash','vision.sh','cases_live',name],cwd=WOS,check=True)
            score=read(WOS/f'cases_live/vision/{name}/score.json')
            assert score['validator_pass'] and score['n_joint']==32 and score['vision_audit']['equal_float32']
            # Verify the next sensor arm and worker scheduling prior to formal execution.
            for f in sensor.rig:f.threads=13
            assert sensor.smoke(m)==result
            write(proof,dict(config=cfg,seconds=receipt['elapsed_s'],score_sha=sha(WOS/f'cases_live/vision/{name}/score.json'),
                validator=True,replay=40,peak_reserved=0,training_updates=0,repeat_threads=[6,13]))
        if not any(Path('/proc/'+str(i)).exists() for i in range(357011,357019)):
            for f in sensor.rig:f.threads=13
        else:
            for f in sensor.rig:f.threads=6
        print('done',name,'new_threads',sensor.rig[0].threads,sensor.calls,time.ctime(),flush=True)
if __name__=='__main__':main()
