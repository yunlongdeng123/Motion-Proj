"""Separate confidence, overlap and assignment losses for a fixed physical A3 box."""
from sensors import *
from collections import Counter
s=Sensors()
rows=read('r2/cases/recam.json')['states']
m=read('matched/matched.json')
assert m['source']==sha('r2/cases/recam.json')
causes=Counter();counts=Counter();detail=[]
with torch.inference_mode():
    for frame,item in zip(rows,m['frames']):
        r=frame['raw']; assert r==item['raw']
        if r not in m['matches']['A3']['lost']:continue
        d=np.load(f'cache/{r:03}.npz')
        delta=pose(frame['ego'])@np.linalg.inv(pose(frame['ref_ego']))
        obs={v['id']:v for v in frame['agents'] if v['id'] in frame['controlled']}
        strip=cv2.imread(f'r2/frames/recam/raw{r:03}.png')
        assert rgbsha(strip)==frame['rgb_sha']
        ims=np.hsplit(strip,3)
        cams=[d[f'K{k}']@np.linalg.inv(delta@d[f'T{k}'])[:3] for k in range(3)]
        pred=s.net([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255 for im in ims])
        options=[];visible=[]
        for i,det in enumerate(pred):
            bb=project_box(obs['A3'],cams[i])
            if bb is None:continue
            visible.append(i)
            for cl,sc,b in zip(det['labels'].numpy(),det['scores'].numpy(),det['boxes'].numpy()):
                if cl not in [3,6,8]:continue
                options.append((float(sc),iou(b,bb),i))
        good=[(sc,ov,k) for sc,ov,k in options if ov>.18]
        kept=[(sc,ov,k) for sc,ov,k in options if sc>=.3]
        if not visible:why='not_projected'
        elif any(sc>=.3 for sc,ov,k in good):why='assignment'
        elif good:why='below_confidence'
        else:why='no_candidate_over_iou'
        causes[why]+=1
        for threshold in [.1,.15,.2,.25,.3]:
            counts[str(threshold)]+=int(any(sc>=threshold for sc,ov,k in good))
        detail.append(dict(raw=r,code=why,cams=visible,max_conf_at_iou=max([v[0] for v in good],default=0),max_iou_at_conf=max([v[1] for v in kept],default=0)))
write('matched/gates.json',dict(original_conf=.30,iou_strict=.18,script=sha(__file__),model=s.model_hash,causes=dict(causes),candidates_if_lower_confidence=dict(counts),rows=detail))
print(dict(causes),dict(counts))
