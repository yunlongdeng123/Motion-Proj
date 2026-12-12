"""One camera's BGR appearance candidate. No filesystem access or future data.
Call after forming the usual local ReCam uint8 BGR image in Sensor.shoot:
    im = surface.sample(f.k, target, im, z, o, u, v, d, mask, z0)
"""
import cv2
import numpy as np

_NEIGHBOR=np.ones((9,9),np.uint8)
_INTERIOR=np.ones((5,5),np.uint8)

def blend(native,recam,owner,mask,normalized_z):
    """Apply the tested residual weights to already locally composited ReCam."""
    safe=mask&(~(cv2.morphologyEx(owner,cv2.MORPH_GRADIENT,_NEIGHBOR)>0))
    safe=cv2.erode(safe.astype('f'),_INTERIOR,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    quality=1-np.square(np.clip(normalized_z,-1,1))
    w=safe*quality*np.where(owner>.5,.75,.25).astype('f')
    w=np.minimum(1.,cv2.GaussianBlur(w,(5,5),.9))*safe
    return np.rint(native.astype('f')+(recam.astype('f')-native)*w[:,:,None]).astype('uint8')

def sample(k,native,recam,z,owner,u,v,d,mask,src_z):
    """Return uint8 BGR HxWx3. src_z is the source depth BEFORE reprojection."""
    assert k in (0,1,2) and native.shape==recam.shape==(*owner.shape,3)
    assert native.dtype==recam.dtype==np.uint8 and z.shape==owner.shape==u.shape==v.shape==d.shape==mask.shape
    old=cv2.remap(src_z,u,v,cv2.INTER_NEAREST)
    normalized_z=(d-old)/np.maximum(.28+.06*d,.01)
    return blend(native,recam,owner,mask,normalized_z)
