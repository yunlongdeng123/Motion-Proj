"""Visibility recheck for a clipped RGB track. This module never sees scene state or filenames."""
import cv2
import numpy as np
from confirm import Confirm,edge,ov,motion


def strip_change(old,new,box,shift):
    x,y,r,b=map(int,box)
    dx,dy=shift
    u,v=np.meshgrid(np.arange(x+4,r-4,2,dtype="float32"),
                    np.arange(max(y+3,b-35),b-2,2,dtype="float32"))
    valid=(u+dx>=0)&(u+dx<new.shape[1]-1)&(v+dy>=0)&(v+dy<new.shape[0]-1)
    if valid.sum()<80:return None
    lhs=cv2.remap(old,u,v,cv2.INTER_LINEAR)[valid].astype("float32")
    rhs=cv2.remap(new,u+dx,v+dy,cv2.INTER_LINEAR)[valid].astype("float32")
    e=np.abs(lhs-rhs)
    return dict(mean=float(e.mean()),large=float(np.mean(e>30)))


def changes(old,new,box,shift):
    """Block matching near the boundary where the truncated target last had support.

    Match in the vicinity of median LK flow, so a small independent motion is not
    mistaken for disappearance. A robust RGB cost is evaluated per 12-pixel tile.
    """
    x,y,r,b=map(int,box)
    nx=(r-x-6)//12
    ny=min(3,(b-y-3)//12)
    if min(nx,ny)<=0:return None
    dx,dy=shift
    # Stride two within each tile. Leave one pixel at the image border.
    u,v=np.meshgrid(np.arange(nx*6,dtype="float32")*2+x+3,
                    np.arange(ny*6,dtype="float32")*2+b-ny*12)
    lhs=cv2.remap(old,u,v,cv2.INTER_LINEAR).astype("float32")
    residuals=[]
    for yy in (-3,0,3):
        for xx in (-3,0,3):
            a=u+dx+xx
            c=v+dy+yy
            valid=(a>=0)&(a<new.shape[1]-1)&(c>=0)&(c<new.shape[0]-1)
            rhs=cv2.remap(new,a,c,cv2.INTER_LINEAR).astype("float32")
            err=np.minimum(np.abs(lhs-rhs),60).mean(axis=2)
            cost=(err*valid).reshape(ny,6,nx,6).sum((1,3))
            n=valid.reshape(ny,6,nx,6).sum((1,3))
            residuals.append(np.where(n>=24,cost/np.maximum(n,1),np.inf))
    best=np.min(residuals,axis=0)
    supported=np.isfinite(best)
    if supported.sum()<8:return None
    bad=(best>=18)&supported
    longest=0
    for row in bad:
        n=0
        for item in row:
            n=(n+1) if item else 0
            longest=max(longest,n)
    return dict(count=int(supported.sum()),changed=float(np.mean(bad[supported])),
                longest=longest,q80=float(np.quantile(best[supported],.80)),
                median=float(np.median(best[supported])))


class RGBGuard(Confirm):
    """State is entirely previous-camera appearance and previously accepted detections."""
    def __init__(self,mode="patch"):
        super().__init__()
        self.mode=mode

    def reset(self):
        super().reset()
        self.prev_rgb=None
        self.audit=[]

    def accept(self,old,new,p,d,flow):
        if flow is None:return False,dict(reason="no_flow")
        if self.mode=="strip":
            s=strip_change(old,new,p["xyxy"],flow["shift"])
            return bool(s and s["mean"]<15 and s["large"]<.16),dict(strip=s)
        m=changes(old,new,p["xyxy"],flow["shift"])
        if not m:return False,dict(reason="insufficient")
        return not ((m["changed"]>=.15 and m["longest"]>=3) or m["changed"]>=.30),m

    def update(self,imgs,pool):
        last=self.hist
        gray=self.images
        old=self.prev_rgb
        proposals=super().update(imgs,pool)
        self.audit=[]
        kept=[]
        for d in proposals:
            k=d["cam"]
            candidates=[o for o in last if o["cam"]==k and ov(o,d)>.35]
            if edge(d) and candidates:
                p=max(candidates,key=lambda o:ov(o,d))
                flow=motion(gray[k],self.images[k],p)
                ok,note=self.accept(old[k],imgs[k],p,d,flow)
                self.audit.append(dict(cam=int(k),predicted=d["xyxy"],previous=p["xyxy"],accepted=ok,
                                       via=d["via"],confidence=d["score"],data=note))
                if not ok:continue
            kept.append(d)
        self.hist=kept
        self.prev_rgb=[np.ascontiguousarray(im).copy() for im in imgs]
        return kept
