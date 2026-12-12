"""Causal single-camera track confirmation. Only images may enter this module."""
from perception import *
def ov(a,b):return iou(np.asarray(a['xyxy']),np.asarray(b['xyxy']))
def edge(d):
    a,b,c,e=d['xyxy']
    return c-a>=W*.35 and e>=H-5 and b>=.5*H

def motion(last,now,d):
    mask=np.zeros_like(last)
    a,b,c,e=map(int,d['xyxy'])
    mask[b+2:e-2,a+3:c-3]=255
    p=cv2.goodFeaturesToTrack(last,120,.005,4,mask=mask,blockSize=5)
    if p is None or len(p)<6:return None
    opts=dict(winSize=(17,17),maxLevel=2)
    q,f,err=cv2.calcOpticalFlowPyrLK(last,now,p,None,**opts)
    back,bk,_=cv2.calcOpticalFlowPyrLK(now,last,q,None,**opts)
    ok=((f+bk)==2).ravel() & (err.ravel()<14.) & (np.linalg.norm(p-back,axis=2).ravel()<1.5)
    if ok.sum()<max(6,.45*len(p)):return None
    diff=(q-p)[ok,0,:]
    median=np.median(diff,axis=0)
    if np.linalg.norm(median)>32:return None
    support=np.linalg.norm(diff-median,axis=1)<5
    if support.sum()<max(6,.4*len(p)):return None
    xyxy=np.clip(np.array(d['xyxy'])+np.tile(median,2),0,[W,H,W,H])
    return dict(xyxy=xyxy.tolist(),features=len(p),good=int(support.sum()),shift=median.tolist())

class Track:
    def __init__(self):self.reset()
    def reset(self):self.hist=[];self.images=None
    def update(self,imgs,pool):
        gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in imgs]
        dets=[dict(d,age=0,via='detect') for d in pool if d['score']>=.30]
        for d in self.hist:
            k=d['cam']
            if d['age']>=15 or not edge(d):continue
            if any(o['cam']==k and ov(d,o)>.30 for o in dets):continue
            cand=[o for o in pool if o['cam']==k and o['score']<.30 and edge(o) and ov(o,d)>.40]
            if not cand:continue
            flow=motion(self.images[k],gray[k],d)
            if flow is None:continue
            best=max(cand,key=lambda o:ov(flow,o))
            if ov(flow,best)<.48:continue
            dets.append(dict(best,age=d['age']+1,via='track',flow=flow))
        self.hist=dets;self.images=gray
        return dets

@torch.inference_mode()
def predictions(net,imgs):
    outputs=net([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255 for im in imgs])
    return [dict(cam=k,score=float(s),xyxy=b.tolist(),class_id=int(t))
        for k,r in enumerate(outputs) for t,s,b in zip(r['labels'].numpy(),r['scores'].numpy(),r['boxes'].numpy()) if s>=.15 and t in (3,6,8)]

def validate(sensor,batch,name):
    path=HERE/batch/'cases'/f'{name}.json'
    track=Track();raw_rows=[];rows=[];full=[]
    for s in read(path)['states']:
        img=cv2.imread(str(HERE/batch/f"frames/{name}/raw{s['raw']:03}.png"))
        assert rgbsha(img)==s['rgb_sha']
        imgs=np.hsplit(img,3);pool=predictions(sensor.net,imgs)
        hi=[d for d in pool if d['score']>=.30]
        old=s['vision']['detections']
        assert len(hi)==len(old) and all(all(d[k]==v[k] for k in ['score','xyxy','class_id','cam']) for d,v in zip(hi,old))
        ds=track.update(imgs,pool)
        boxes=boxes_for(s['agents'],mats(s))
        raw_rows.append(assess(hi,boxes));rows.append(assess(ds,boxes));full.append(pool)
    stem=f'{batch}_{name}'
    write(ROOT/f'pool_{stem}.json',full)
    write(ROOT/f'boxes_{stem}.json',rows)
    ext=[(i+70,d['track'],d['age'],d['flow']['good']) for i,r in enumerate(rows) for d in r if d['age']]
    a=dict(sha=sha(path),raw=summarize(raw_rows),track=summarize(rows),extensions=ext)
    print(stem,a['raw'],a['track'],flush=True)
    write(ROOT/f'stats_{stem}.json',a)
if __name__=='__main__':
    s=Sensors()
    for query in sys.argv[1:]:validate(s,*query.split('/'))
