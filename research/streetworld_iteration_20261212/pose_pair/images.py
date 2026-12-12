"""Only scoring code can open the target real photos."""
from pair_data import *
from functools import lru_cache
@lru_cache(1)
def photo_manifest():
    return {(r['raw'],r['camera']):r for r in read(M)['rows']}
def real(raw):
    images=[]
    for c in CAMS:
        r=photo_manifest()[raw,c];v=r['source']
        assert sha(v['path'])==v['sha256'] and r['source_target_pose_max_error']==0 and r['lateral_offset_m']==0
        im=cv2.imread(v['path']);assert im.shape==(480,832,3)
        images.append(cv2.resize(im,(416,240),interpolation=cv2.INTER_AREA))
    return np.stack(images)
def frozen(raw):
    with np.load(W/'frames'/f'{raw:03}.npz',allow_pickle=False) as f:return {k:f[k] for k in f.files}
def images(raw,name,data=None):
    if name=='actual':return real(raw)
    if name=='black':return np.zeros((3,240,416,3),'u1')
    d=frozen(raw) if data is None else data
    if name in ['native','recam']:return d[name]
    a=d['native'];b=d['recam']
    if name=='mix':return np.rint(a.astype('f')*.5+b.astype('f')*.5).astype('u1')
    if name=='guard':
        frames=[]
        for k in range(3):
            residual=cv2.absdiff(a[k],b[k]).mean(2).astype('f')
            x=np.clip((cv2.blur(residual,(7,7))-14)/22,0,1)
            edge=cv2.morphologyEx(cv2.cvtColor(a[k],cv2.COLOR_BGR2GRAY),cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
            y=np.clip((edge.astype('f')-24)/45,0,1)
            keep=1-.9*cv2.GaussianBlur(np.maximum(x,y),(7,7),1.)
            frames.append(np.rint(a[k].astype('f')+keep[:,:,None]*(b[k].astype('f')-a[k])).astype('u1'))
        return np.stack(frames)
    from surfaces import adjust
    return adjust(d,name)
def match_error(x,y):
    v=x.astype('f')-y
    return float(np.abs(v).mean()),float((v*v).mean())
def distance_group(dis):
    return 'anchor' if dis<1e-6 else ('0-3' if dis<3 else ('3-6' if dis<6 else ('6-8' if dis<8 else '8+')))
