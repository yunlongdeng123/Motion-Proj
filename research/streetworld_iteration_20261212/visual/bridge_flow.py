"""Short optical bridging through candidate gaps. Bounded evidence and no access to world labels."""
from continuity import *
def verify_texture(a,b,box,flow):
    # A global static background can dominate the corners. Require photometric agreement in a central patch, too.
    l,t,r,e=map(int,box['xyxy']);dx,dy=flow['shift']
    x,y=np.meshgrid(np.arange(l+5,r-5,2,dtype='float32'),np.arange(t+3,e-4,2,dtype='float32'))
    if x.size<80 or flow['good']<10 or flow['good']<.65*flow['features']:return False
    prev=cv2.remap(a,x,y,cv2.INTER_LINEAR)
    now=cv2.remap(b,x+dx,y+dy,cv2.INTER_LINEAR)
    err=cv2.absdiff(prev,now)
    return bool(np.std(prev)>10 and np.mean(err)<10 and np.mean(err>25)<.1)
class Bridge(Track):
    def update(self,imgs,pool):
        prior,gray=self.hist,self.images
        out=super().update(imgs,pool)
        for d in prior:
            k=d['cam']
            if not edge(d) or d['age']>=15 or d.get('gap',0)>=3:continue
            if any(o['cam']==k and ov(d,o)>.30 for o in out):continue
            flow=motion(gray[k],self.images[k],d)
            if flow is None or not verify_texture(gray[k],self.images[k],d,flow):continue
            out.append(dict(d,xyxy=flow['xyxy'],score=None,via='flow',age=d['age']+1,gap=d.get('gap',0)+1,flow=flow))
        return out
def check(batch,name):
    base=HERE/batch if batch in ('r2','r3') else ROOT/batch
    t=Bridge();rows=[];raw=[];extra=[]
    pool=read(ROOT/f'pool_{batch}_{name}.json')
    for i,s in enumerate(read(base/f'cases/{name}.json')['states']):
        img=cv2.imread(str(base/f"frames/{name}/raw{s['raw']:03}.png"))
        assert rgbsha(img)==s['rgb_sha']
        ds=t.update(np.hsplit(img,3),pool[i])
        boxes=boxes_for(s['agents'],mats(s))
        rows.append(assess(ds,boxes))
        extra.extend((i+70,d['track']) for d in rows[-1] if d['via']=='flow')
    stats=summarize(rows);print(batch,name,stats,extra,flush=True)
    return dict(stats=stats,extra=extra)
if __name__=='__main__':write(ROOT/'bridge_check.json',{a+'_'+b:check(a,b) for a in ['r2','r3'] for b in ['recam','brake','yield','native']})
