"""Metric Gaussian rendering on the same host, without a CUDA context."""
import os, ctypes as c,time,sys,json
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent/'cpuanchor';sys.path.insert(0,str(P))
import payload
S=ROOT.parents[1]/'S1_front3_vehicle_box_only_20261210'
lib=c.CDLL(str(ROOT/'libsplat.so'))
lib.render.argtypes=[c.c_int,c.c_int,c.c_float]+[c.c_void_p]*11
lib.render.restype=None
def vp(x):
    assert x.flags.c_contiguous
    return x.ctypes.data
class Frame:
    def __init__(self,k,threads=6):
        d=payload.load(k);aux=payload.load_aux(k)
        self.k=k;self.threads=threads
        self.origin=np.eye(4);self.origin[:3,3]=aux['origin']
        self.O=aux['O']
        C=aux['local_T'].astype('d')
        C[:3]=self.O.T@C[:3]
        self.cam=C;self.K=d['K']
        assert np.max(np.abs(self.origin@C-d['T']))<.001
        a=np.empty((len(d['tag']),11),'f')
        a[:,:3]=aux['local_xyz']@self.O
        a[:,3]=d['opacity'];a[:,4:10]=d['cov'];a[:,10].view('i')[:]=d['tag']
        assert np.max(d['tag'])<32
        self.dir=d['direction']
        # Improve locality while keeping all Gaussians. A stable order makes ties repeatable.
        Q=(a[:,:3]-C[:3,3].astype('f'))@C[:3,:3].astype('f')
        depth=Q[:,2]
        u=(Q[:,0]*self.K[0,0]/np.maximum(depth,.01)+self.K[0,2])//16
        v=(Q[:,1]*self.K[1,1]/np.maximum(depth,.01)+self.K[1,2])//16
        tile=64*np.clip(v,-1,21)+np.clip(u,-1,31)
        tile[(depth<=0)]=2000
        self.order=np.lexsort((depth,tile))
        self.indices=np.empty(len(a),dtype=np.int32);self.indices[self.order]=np.arange(len(a),dtype=np.int32)
        self.raw=a[self.order]
        self.co=d['sh'][self.order];self.sky=d['sky'];self.shadow=d['shadow'][self.order]
        self.stats=np.zeros(5)
        self.rgb=np.empty((320,480,3),'uint8')
        self.z=np.empty((320,480),'f')
        self.alpha=np.empty_like(self.z)
        self.tag=np.empty_like(self.z,dtype='uint8')
        self.tags=np.unique(d['tag'])
    def render(self,D=np.eye(4),motions={},remove=(),change_shadow=None):
        C=self.origin@self.cam
        vis=np.zeros((32,34),'f')
        fixed=np.linalg.inv(D@C)
        for t in self.tags:
            if t in remove:continue
            mat=fixed@motions[t]@self.origin if t in motions else fixed@self.origin
            vis[t,:16]=mat.ravel();vis[t,16:25]=self.dir[t].ravel()
            vis[t,25:28]=np.linalg.inv(mat)[:3,3]
            tan=np.tan(-.5)
            vis[t,28:]=(((mat[:2,:3]-1.3*tan*mat[2,:3])/tan)*np.array([[240],[160]])).ravel()
        if change_shadow is not None:
            idx,value=change_shadow;self.shadow[self.indices[idx]]=value
        lib.render(self.threads,len(self.raw),.2,*map(vp,(self.raw,self.co,self.shadow,vis,self.K,self.sky,self.rgb,self.z,self.alpha,self.tag,self.stats)))
        return self.rgb,self.z,self.alpha,self.tag
def test(threads,k):
    f=Frame(k,threads)
    im=cv2.imread(str(S/'extension40/media/step_035000/raw070.png'))[:,480*k:480*(k+1)]
    for step in range(3):
        D=np.eye(4);D[0,3]=step*2.
        t=time.perf_counter();raw,z,a,tag=f.render(D);cost=time.perf_counter()-t
        d=cv2.absdiff(raw,im)
        print(k,step,round(cost,4),'projection raster n hits draw',f.stats.round(4).tolist(),'mae',round(d.mean(),4),'P99.9',np.percentile(d,99.9),int(d.max()),'tag',dict(zip(*np.unique(tag,return_counts=True))),flush=True)
        if step==0:
            cv2.imwrite(str(ROOT/f'cal_{k}.png'),np.vstack((im,raw,cv2.multiply(d, (5,5,5,5)))))
if __name__=='__main__':
    cv2.setNumThreads(1)
    for k in map(int,sys.argv[2:]):test(int(sys.argv[1]),k)
