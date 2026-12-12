"""CPU receiver factors in the raw070 scene. Build with bash build.sh first.
Use new multiplier in place of, not on top of, the cached shadow multiplier.
Motions are map-world column transforms indexed by actor tag.
"""
from pathlib import Path
import ctypes as c
import functools
import numpy as np
W=Path(__file__).resolve().parent
_fn=c.CDLL(str(W/'receiver.so')).factors_cpu
_fn.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*9+[c.c_float,c.c_void_p]
_fn.restype=None
@functools.lru_cache(3)
def _constants(k):
    assert k in (0,1,2)
    with np.load(W/f'aux070_{k}.npz',allow_pickle=False) as f:
        idx=f['receiver']
        pts=f['local_xyz'][idx]
        z=f['light'];x=np.cross(z,np.float32([1,0,0]));x/=np.linalg.norm(x);y=np.cross(z,x)
        axis=np.stack([x,y,z]).astype('f')
        uv=pts@axis[:2].T
        order=np.argsort(uv[:,0]).astype('i')
        spatial=pts[order],uv[order,0],uv[order,1],order,axis
        state={key:f[key] for key in ['actors','available','O','origin','actor_rot','centers','half_dim','strength','softness']}
    idx.flags.writeable=False
    return idx,spatial,state
def factors(k,motions,allowed):
    idx,basis,s=_constants(k)
    p=s['centers'].copy();R=s['actor_rot'].copy()
    O=s['O'];org=s['origin']
    strength=s['strength'].clip(0,.85)
    for j,tag in enumerate(s['actors']):
        if not s['available'][j] or tag not in allowed:strength[j]=0;continue
        if tag not in motions:continue
        M=np.asarray(motions[tag],dtype=np.float64)
        assert M.shape==(4,4) and np.isfinite(M).all()
        A=O@M[:3,:3]@O.T
        p[j]=A@p[j]+O@(M[:3,:3]@org+M[:3,3]-org)
        R[j]=A@R[j]
    out=np.empty(len(idx),'f')
    fields=(*basis,p,R,s['half_dim'],strength)
    assert all(x.flags.c_contiguous and x.itemsize==4 for x in fields)
    _fn(len(idx),len(p),*(v.ctypes.data for v in fields),s['softness'].item(),out.ctypes.data)
    return idx,out
