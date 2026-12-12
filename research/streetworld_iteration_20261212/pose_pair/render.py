"""Offline camera queries from one immutable anchor, without loading target images."""
from pair_data import *
import cpu_live as live
import sys
class Sensor(live.Sensor):
    def draw(self,f,D,motions,remove):
        f.threads=2
        return super().draw(f,D,motions,remove)
def merge(f,s,src,D,moves,target,z,o):
    _,z0,o0=src
    B=np.eye(4);B[:3,:3]=f.A
    L=B@np.linalg.inv(f.T);R=D@np.linalg.inv(L)
    mats=np.repeat((L@R)[None,:3,:],32,axis=0)
    for tag,q in moves.items():mats[tag]=(L@np.linalg.inv(q)@R)[:3]
    u,v,d=s.uvd
    live.lib.sample(416*240,*map(live.vp,(mats,z,o,u,v,d)))
    def get(q,alg=cv2.INTER_NEAREST):return cv2.remap(q,u,v,alg)
    inside=(u>=0)&(u<415)&(v>=0)&(v<239)&(d>.2)
    owner=get(o0);old=get(z0);tol=.28+.06*d
    test=np.abs(d-old)<tol
    valid=inside&(owner==o)&test
    wt=cv2.GaussianBlur(valid.astype('f'),(5,5),.9)*valid
    ref=get(f.ref,cv2.INTER_LINEAR)
    im=np.rint((1-wt[...,None])*target+wt[...,None]*ref).astype('uint8')
    assert np.array_equal(im[~valid],target[~valid])
    # disjoint categories: accepted, source sees nearer surface, owner mismatch, depth mismatch, outside
    classes=np.full(valid.shape,4,'u1')
    classes[inside]=3;classes[inside&(owner!=o)]=2
    classes[inside&(d>old+tol)]=1;classes[valid]=0
    assert np.array_equal(classes==0,valid)
    return dict(recam=im,native=target,tag=o,group=classes,depth=z,weight=wt,normalized_z=(d-old)/np.maximum(tol,.01))
def render(query,s):
    imgs=[]
    for k,(f,src) in enumerate(zip(s.rig,s.source)):
        D=query['cams'][k]['D'];moves=query['motions']
        assert np.max(abs(D@f.T-query['cams'][k]['T']))<1e-7
        target,z,tag=s.draw(f,D,moves,query['remove'])
        assert not np.isin(tag,query['remove']).any()
        imgs.append(merge(f,s,src,D,moves,target,z,tag))
    return {key:np.stack([im[key] for im in imgs]) for key in imgs[0]}
def main():
    assert not live.torch.cuda.is_available()
    geo,summary=setup()
    assert live.TAGS=={k:v+1 for k,v in summary['tag_to_log_index'].items()}
    # Block scoring images, any reference after raw070, and time-indexed renderer-cache reuse.
    def protect(event,args):
        if event!='open' or isinstance(args[0],int):return
        p=Path(args[0]).resolve()
        if 'recam/prepared' in str(p) or 'recam/merged' in str(p):raise PermissionError(p)
        if p.parent==L/'cache' and p.name not in ['070.npz','index.json']:raise PermissionError(p)
        if p.suffix in ('.jpg','.png','.jpeg','.webp') and p.name!='raw070.png':raise PermissionError(p)
    sys.addaudithook(protect)
    s=Sensor();t=time.monotonic();path=W/'frames';path.mkdir(exist_ok=True)
    log=read(W/'render.json') if (W/'render.json').exists() else dict(threads=2,anchor=70,detector=s.model_hash,source_sha=sha(W/'render.py'),query_sha=sha(W/'pair_data.py'),calibration=s.cal,rows={})
    assert log['source_sha']==sha(W/'render.py') and log['query_sha']==sha(W/'pair_data.py')
    host=read(V/'host_check.json')['probe']
    for i in Q:
        f=path/f'{i:03}.npz'
        if str(i) in log['rows']:
            assert log['rows'][str(i)]['sha']==sha(f);continue
        r=render(geo[i],s)
        if i==70:
            for name,ref in [('recam','rgb'),('native','native')]:
                assert live.rgbsha(np.hstack(r[name]))==host[ref],name
        if i in (70,85,150):
            replay=render(geo[i],s)
            assert all(np.array_equal(r[k],replay[k]) for k in r)
        np.savez(W/'tmp/frame.npz',**r)
        (W/'tmp/frame.npz').replace(f)
        log['rows'][str(i)]=dict(sha=sha(f),coverage=np.mean(r['group']==0),elapsed=time.monotonic()-t)
        write(W/'render.json',log)
        if i%10==0:print(i,log['rows'][str(i)],time.ctime(),flush=True)
    assert not live.torch.cuda.is_initialized();print('END',time.ctime(),flush=True)
if __name__=='__main__':main()
