"""Reconstruct every sample() input independently from the retained depth/owner buffers."""
from images import *
import cpu_live as live
import surface
from time import perf_counter
def main():
    geo,constants=setup();anchor=frozen(70)
    with np.load(L/'cache/070.npz') as z:refs=[z[f'rgb{k}'] for k in range(3)]
    test=read(W/'observations/surface.json')['data']
    costs=[];moved=0;count=0
    for j,i in enumerate(Q):
        seq=frozen(i);ours=[]
        for k in range(3):
            z=seq['depth'][k];owner=seq['tag'][k];z0=anchor['depth'][k];o0=anchor['tag'][k]
            aa=geo[70]['cams'][k];vv=geo[i]['cams'][k]
            K=np.eye(4);K[:3,:3]=aa['K'];left=K@np.linalg.inv(aa['T']);right=vv['D']@np.linalg.inv(left)
            matrices=np.repeat((left@right)[None,:3,:],32,axis=0)
            for tag,motion in geo[i]['motions'].items():matrices[tag]=(left@np.linalg.inv(motion)@right)[:3]
            u,v,d=np.empty((3,240,416),dtype='f')
            live.lib.sample(416*240,*map(live.vp,(matrices,z,owner,u,v,d)))
            def get(x,method=cv2.INTER_NEAREST):return cv2.remap(x,u,v,method)
            mask=(u>=0)&(u<415)&(v>=0)&(v<239)&(d>.2)&(get(o0)==owner)&(np.abs(d-get(z0))<.28+.06*d)
            assert np.array_equal(mask,seq['group'][k]==0)
            wt=cv2.GaussianBlur(mask.astype('f'),(5,5),.9)*mask
            native=seq['native'][k]
            recam=np.rint((1-wt[...,None])*native+wt[...,None]*get(refs[k],cv2.INTER_LINEAR)).astype('uint8')
            assert np.array_equal(recam,seq['recam'][k])
            before=perf_counter()
            im=surface.sample(k,native,recam,z,owner,u,v,d,mask,z0)
            costs.append((perf_counter()-before)*1000)
            assert np.array_equal(im[~mask],native[~mask])
            moved+=int(np.count_nonzero(np.any(im!=native,axis=2)))
            ours.append(im);count+=1
        assert np.array_equal(images(i,'surface',seq),np.stack(ours))
        assert live.rgbsha(np.hstack(ours))==test[j]['sha']
    info=dict(samples=count,states=len(test),pixel_identical=True,changed_pixels=moved,
              milliseconds_per_view=dict(median=float(np.median(costs)),p90=float(np.percentile(costs,90))),
              code_sha=sha(W/'surface.py'),sample_lib_sha=sha(V/'libsplat.so'))
    print(info);write(W/'sample_check.json',info)
if __name__=='__main__':main()
