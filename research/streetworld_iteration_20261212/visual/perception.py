"""Test-time RGB recovery with frozen SSDLite. A projection is used *only* to score or join returned boxes."""
from sensors import *
import os,sys
ROOT=Path(__file__).resolve().parent
os.chdir(HERE)
def candidates(im,variant):
    if variant=='plain':return im,[0,0],False
    if variant=='flip':return im[:,::-1],[0,0],True
    if variant=='lower':return im[H//3:],[0,H//3],False
    if variant=='left':return im[:,:int(.8*W)],[0,0],False
    if variant=='right':return im[:,int(.2*W):],[int(.2*W),0],False
    raise ValueError(variant)

@torch.inference_mode()
def inference(net,imgs,variant):
    views=[candidates(im,variant) for im in imgs]
    outputs=net([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255 for im,_,_ in views])
    detections=[]
    for k,(d,(im,off,flip)) in enumerate(zip(outputs,views)):
        for t,s,b in zip(d['labels'].numpy(),d['scores'].numpy(),d['boxes'].numpy()):
            if s<.3 or t not in (3,6,8):continue
            b=b.copy()
            if flip:b[[0,2]]=im.shape[1]-b[[2,0]]
            b+=[*off,*off]
            detections.append(dict(cam=k,score=float(s),xyxy=b.tolist(),class_id=int(t),via=variant))
    return detections

def mats(s):
    with np.load(HERE/f"cache/{s['raw']:03}.npz") as z:
        D=pose(s['ego'])@np.linalg.inv(pose(s['ref_ego']))
        return [z[f'K{k}']@np.linalg.inv(D@z[f'T{k}'])[:3] for k in range(3)]
def boxes_for(cars,cams):
    return [{v['id']:b for v in cars if v['type']==1 for b in [project_box(v,M)] if b is not None} for M in cams]
def assess(dets,boxes):
    rows=[]
    for d in dets:
        b=np.array(d['xyxy'])
        scores=sorted(((iou(b,box),k) for k,box in boxes[d['cam']].items()),reverse=True)
        ov,key=scores[0] if scores else (0,None)
        alt=scores[1][0] if len(scores)>1 else 0.
        rows.append(dict(d,track=key if ov>.18 else None,iou=ov,margin=ov-alt))
    return rows
def join(base,extras):
    out=list(base)
    for d in sorted(extras,key=lambda x:-x['score']):
        if not any(o['cam']==d['cam'] and iou(np.array(d['xyxy']),np.array(o['xyxy']))>.4 for o in out):out.append(d)
    return out
def summarize(rows):
    tracks=[[d['track'] for d in r] for r in rows]
    return dict(n=len(rows),A9=sum('A9' in l for l in tracks),A3=sum('A3' in l for l in tracks),
          unpaired=sum(l.count(None) for l in tracks),boxes=sum(map(len,tracks)),ambiguous_A3=sum(any(d['track']=='A3' and d['margin']<.1 for d in r) for r in rows))
def screen(case,variants):
    sensor=Sensors();torch.set_num_threads(2)
    seq=read(f'r2/cases/{case}.json')['states'];out={}
    dets=[];scores={}
    for j,s in enumerate(seq):
        raw=s['raw'];im=cv2.imread(f'r2/frames/{case}/raw{raw:03}.png')
        assert rgbsha(im)==s['rgb_sha']
        boxes=boxes_for(s['agents'],mats(s))
        ds={name:inference(sensor.net,np.hsplit(im,3),name) for name in variants}
        old=s['vision']['detections']
        assert len(ds['plain'])==len(old) and all(all(d[k]==v[k] for k in ['score','xyxy','class_id','cam']) for d,v in zip(ds['plain'],old)),raw
        for key in variants[1:]:
            ds['plus_'+key]=join(ds['plain'],ds[key])
        for name,dd in ds.items():scores.setdefault(name,[]).append(assess(dd,boxes))
        if j%20==0:print(raw,flush=True)
    stats={k:summarize(rows) for k,rows in scores.items()}
    print(case,stats,flush=True)
    write(ROOT/f'screen_{case}.json',dict(source=sha(f'r2/cases/{case}.json'),model=sensor.model_hash,score=.3,iou=.18,stats=stats))
    write(ROOT/f'dets_{case}.json',scores)
if __name__=='__main__':screen(sys.argv[1],sys.argv[2:])
