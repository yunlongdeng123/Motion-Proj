"""CPU float32 nvdiffrast cube lookup for the pinned environment map."""
import numpy as np
def index(r):
    x,y,z=r.T
    axis=np.argmax(abs(r),1)
    d=r[np.arange(len(r)),axis]
    f=axis*2+(d<0)
    m=(np.float32(.5)/abs(d))
    u=np.where(axis==0,z,x)*np.where((f==0)|(f==5),-m,m)+.5
    v=np.where(axis==1,z,y)*np.where(f==2,m,-m)+.5
    return f,np.clip(u,0,1),np.clip(v,0,1)
def lookup(env,rays):
    w=env.shape[1]
    x,y,z=rays.reshape(-1,3).T
    f,u,v=index(np.stack([x,z,-y],1))
    u=u*w-.5;v=v*w-.5
    left=np.floor(u).astype(int);top=np.floor(v).astype(int)
    du=(u-np.floor(u))[:,None];dv=(v-np.floor(v))[:,None]
    def gather(ix,iy):
        a=env[f,iy.clip(0,w-1),ix.clip(0,w-1)].copy()
        p=(ix<0)|(ix>=w);q=(iy<0)|(iy>=w)
        i=np.flatnonzero(p^q)
        if len(i):
            t=f[i]
            X=(ix[i]+.5)*2/w-1;Y=(iy[i]+.5)*2/w-1;one=np.ones_like(X)
            options=np.stack([np.stack(g,1) for g in [(one,-Y,-X),(-one,-Y,X),(X,one,Y),(X,-one,-Y),(X,-Y,one),(-X,-Y,-one)]])
            F,U,V=index(options[t,np.arange(len(t))])
            a[i]=env[F,(V*w).astype(int).clip(0,w-1),(U*w).astype(int).clip(0,w-1)]
        return a,p&q
    C=[gather(left+i,top+j) for j in range(2) for i in range(2)]
    for i,(a,corner) in enumerate(C):
        if corner.any():a[corner]=sum(x[corner] for j,(x,_) in enumerate(C) if i!=j)/3
    a,b,c,d=[v[0] for v in C]
    upper=a+(b-a)*du;lower=c+(d-c)*du
    return (upper+dv*(lower-upper)).reshape(rays.shape)
