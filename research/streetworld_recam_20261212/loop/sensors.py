"""Causal observation adapter. Input ReCam was synthesized offline with noncausal context."""
from prepare import *
import ctypes as ct
from itertools import product
import torch, torchvision
import math
lib=ct.CDLL(str(HERE/'project.so')); project=lib.project
project.argtypes=[ct.c_void_p]*5+[ct.c_int]*2+[ct.c_void_p]*2;project.restype=None
def pose(o):
    c,s=math.cos(o['yaw']),math.sin(o['yaw'])
    return np.array([[c,-s,0,o['x']],[s,c,0,o['y']],[0,0,1,o['z']],[0,0,0,1]])
def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data
def synth(rgb,z,tag,mat,K):
    out=np.zeros_like(rgb); weights=np.zeros((H,W),'float32')
    assert rgb.shape==(H,W,3) and z.shape==tag.shape==(H,W)
    assert mat.shape==(256,4,4) and K.shape==(3,3)
    assert z.dtype==np.float32 and mat.dtype==K.dtype==np.float64 and tag.dtype==rgb.dtype==np.uint8
    project(*map(ptr,[rgb,z,tag,mat,K]),W,H,ptr(out),ptr(weights))
    fill=weights==0
    if fill.any():
        _,j=cv2.distanceTransformWithLabels(np.uint8(fill),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        assert not fill.all()
        out[fill]=out[~fill][j[fill]-1]
    return out, float(fill.mean())
corners=np.array(list(product([-.5,.5],repeat=3)))
def project_box(v,M):
    scale=np.array([v['length'],v['width'],v['height']])
    mt=M@pose(v)
    p=corners*scale@mt[:,:3].T+mt[:,3]
    p=p[p[:,2]>.5]
    if len(p)<3:return
    uv=p[:,:2]/p[:,2:]
    a=np.maximum(uv.min(0),0); b=np.minimum(uv.max(0),[W,H])
    if np.min(b-a)<5:return
    return np.r_[a,b]
def iou(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter+1.e-8))
def rgbsha(rgb):return hashlib.sha256(np.ascontiguousarray(rgb[:,:,::-1]).tobytes()).hexdigest()
class Sensors:
    def __init__(self):
        torch.set_num_threads(2);cv2.setNumThreads(1)
        self.file=Path(torch.hub.get_dir())/'checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
        self.model_hash=sha(self.file); assert self.model_hash.startswith('a79551df')
        self.net=torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights='DEFAULT').eval()
        self.cache=read('cache/index.json')['rows']
    @torch.inference_mode()
    def observe(self,raw,ego,ref,controlled,log,kind='rgb'):
        # Preserve the measured, per-camera ego exposure offset. Use the simulated
        # change in rigid pose relative to the synchronized frame in map coordinates.
        path=HERE/f'cache/{raw:03d}.npz'
        assert sha(path)==self.cache[raw]['sha']
        delta=pose(ego)@np.linalg.inv(pose(ref))
        imgs=[]; cams=[]; diag=[]
        with np.load(path) as data:
            for k in range(3):
                key=str(k)
                T,K,im,z,tag=[data[n+key] for n in ('T','K',kind,'z','tag')]
                target=delta@T
                Ti=np.linalg.inv(target); transfers=np.repeat((Ti@T)[None],256,axis=0)
                count={}
                for t,v in controlled.items():
                    if v['tag'] is None:continue
                    tag_id=v['tag']
                    count[t]=int((tag==tag_id).sum())
                    transfers[tag_id]=Ti@pose(v)@np.linalg.inv(pose(log[t]))@T
                out,fill=synth(im,z,tag,transfers,K)
                imgs.append(out);cams.append(K@Ti[:3])
                diag.append(dict(fill=fill,src_actor_pixels=count,rgb_sha=rgbsha(out),change=float(cv2.absdiff(out,im).mean())))
        tensors=[torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255 for im in imgs]
        results=self.net(tensors)
        matches={}; detections=[]
        for k,(det,M) in enumerate(zip(results,cams)):
            # One-to-one 2D association. Position prior supplied by simulator, vision supplies visibility and width.
            boxes={tid:project_box(v,M) for tid,v in controlled.items() if v['tag'] is not None}
            options=[]
            for t,s,b in zip(det['labels'].numpy(),det['scores'].numpy(),det['boxes'].numpy()):
                if s<.30 or t not in (3,6,8):continue
                d=dict(cam=k,score=float(s),xyxy=b.tolist(),class_id=int(t),track=None)
                detections.append(d)
                for tid,bb in boxes.items():
                    if bb is None:continue
                    overlap=iou(b,bb)
                    if overlap>.18:options.append((overlap,tid,len(detections)-1,bb))
            used=set()
            for ov,tid,j,bb in sorted(options,reverse=True,key=lambda x:x[0]):
                d=detections[j]
                if d['track'] or tid in used:continue
                used.add(tid);d.update(track=tid,iou=ov)
                width=d['xyxy'][2]-d['xyxy'][0]
                ratio=float(np.clip((bb[2]-bb[0])/width,.8,1.2)) if bb[0]>0 and bb[2]<W else 1.
                priority=ov*d['score']
                if tid not in matches or priority>matches[tid][0]:matches[tid]=(priority,ratio,k)
        return np.concatenate(imgs,axis=1),dict(views=diag,detections=detections,matches=matches)
if __name__=='__main__':
    s=Sensors()
    for i in [0,70,99,119,150,198]:
        with np.load(f'cache/{i:03}.npz') as a:
            for k in range(3):
                im,z,tag,K=[a[x+str(k)] for x in ('rgb','z','tag','K')]
                out,fill=synth(im,z,tag,np.repeat(np.eye(4)[None],256,axis=0),K)
                assert np.array_equal(out,im) and fill==0
    print('18 identity projections exact. SSD',s.model_hash)
