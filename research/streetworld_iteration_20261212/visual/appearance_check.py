"""After observing the deletion failure, test a visual continuity veto on the existing development recordings."""
from holdout import *
class Texture(Confirm):
    def update(self,imgs,pool):
        last=self.hist;old=self.images
        ds=super().update(imgs,pool)
        keep=[]
        for d in ds:
            # Check appearance only when extending a truncated box, using the previous rectangular footprint.
            prev=[p for p in last if d['cam']==p['cam'] and ov(p,d)>.35]
            if edge(d) and prev:
                p=max(prev,key=lambda v:ov(v,d));k=d['cam']
                flow=motion(old[k],self.images[k],p)
                if flow is None or not self.agrees(old[k],self.images[k],p,flow):continue
            keep.append(d)
        self.hist=keep
        return keep
    def agrees(self,old,new,d,flow):
        x,y,r,b=map(int,d['xyxy']);dx,dy=flow['shift']
        u,v=np.meshgrid(np.arange(x+4,r-4,2,dtype=np.float32),np.arange(y+3,b-3,2,dtype=np.float32))
        valid=(u+dx>=0)&(u+dx<=W-1)&(v+dy>=0)&(v+dy<=H-1)
        if valid.sum()<80:return False
        p=cv2.remap(old,u,v,cv2.INTER_LINEAR)[valid].astype('float32')
        q=cv2.remap(new,u+dx,v+dy,cv2.INTER_LINEAR)[valid].astype('float32')
        err=np.abs(p-q)
        return bool(err.mean()<15 and (err>30).mean()<.16)
def evaluate(sens,batch,name,folder,corrected):
    seq=read(HERE/f'{batch}/cases/{name}.json')['states'];pool=read(ROOT/f'pool_{batch}_{name}.json')
    src=ROOT.parent/'negative_render'
    if corrected:off=src/'corrected'/name
    else:off=folder/'recam' if name=='recam' else src/'holdout'/name
    tr=Texture();neg=Texture();out=[];episodes=[];seen=[];once=[];sustained=[]
    for i,s in enumerate(seq):
        orig=cv2.imread(str(HERE/f"{batch}/frames/{name}/raw{s['raw']:03}.png"))
        assert rgbsha(orig)==s['rgb_sha']
        imgs=np.hsplit(orig,3);boxes=boxes_for(s['agents'],mats(s))
        if batch=='r2' and name!='native':
            if i<31:neg.update(imgs,pool[i])
            else:
                altered=cv2.imread(str(off/f"{s['raw']:03}_absent.png"))
                view=np.hsplit(altered,3);dd=predictions(sens.net,view)
                remaining=[{a:b for a,b in bb.items() if a!='A3'} for bb in boxes]
                for obj,r in [(deepcopy(tr),once),(neg,sustained)]:
                    dets=assess(obj.update(view,dd),remaining)
                    if any(side_box(t) and t['track'] is None for t in dets):r.append(s['raw'])
        d=tr.update(imgs,pool[i])
        out.append(assess(d,boxes))
    r=dict(**summarize(out),unpaired_once=once,unpaired_continuous=sustained)
    print(batch,name,r,flush=True)
    return r
if __name__=='__main__':
    s=Sensors();patched='patched' in sys.argv
    res={f'{a}_{b}':evaluate(s,a,b,ROOT/'live01',patched) for a in ('r2','r3') for b in ['recam','brake','yield','native']}
    write(ROOT/('veto_patched.json' if patched else 'veto.json'),dict(results=res,code=sha(__file__),version='posthoc'))
