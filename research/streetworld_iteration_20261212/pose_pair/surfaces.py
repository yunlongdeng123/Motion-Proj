"""Fixed appearance policies, no measured photos or future state used. BGR uint8."""
import numpy as np,cv2
def adjust(d,name):
    native,recam=d['native'],d['recam']
    result=[]
    for k in range(3):
        a,b=native[k],recam[k]
        tag=d['tag'][k]
        # A safe interior is a homogeneous ownership neighborhood, including background,
        # supported by the raw070 depth gate. Smooth only after binary erosion.
        ok=d['group'][k]==0
        safe=ok&(~(cv2.morphologyEx(tag,cv2.MORPH_GRADIENT,np.ones((9,9),'u1'))>0))
        safe=cv2.erode(safe.astype('f'),np.ones((5,5),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        if name=='surface':
            # Favor material on moving objects, where S1 is blurry; suppress oblique or off-depth transfer.
            quality=(1-np.square(np.clip(d['normalized_z'][k],-1,1)))
            w=safe*quality*np.where(tag>.5,.75,.25).astype('f')
        elif name=='interior':
            # Keep native static content and the full boundary band around each rigid body.
            w=safe*(tag>0)
        else:raise ValueError(name)
        w=np.minimum(1.,cv2.GaussianBlur(w,(5,5),.9))*safe
        im=np.rint(a.astype('f')+(b.astype('f')-a)*w[:,:,None]).astype('uint8')
        assert np.array_equal(im[~ok],a[~ok])
        result.append(im)
    return np.stack(result)
