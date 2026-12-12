"""Admission control for truncated boxes. Distinguish track initiation from continuation.
All inputs are detector candidates, current RGB and the previous camera track memory.
"""
from bridge_flow import *
from driver import side_box
from copy import deepcopy
class Confirm(Bridge):
    def update(self,imgs,pool):
        prior=self.hist
        previous=self.images
        proposals=super().update(imgs,pool)
        final=[]
        for d in proposals:
            if edge(d) and d['via']=='detect' and d['score']<.50:
                # Weak detections on a clipped vehicle are insufficient to initiate a track.
                # A previous accepted box must also have scene-consistent motion.
                candidates=[o for o in prior if o['cam']==d['cam'] and ov(o,d)>.35]
                ok=False
                for prev in candidates:
                    k=d['cam']
                    flow=motion(previous[k],self.images[k],prev)
                    if flow and ov(flow,d)>.40:
                        ok=True;break
                if not ok:continue
            final.append(d)
        self.hist=final
        return final

def evaluate(batch,name,trial):
    folder=HERE/batch if batch in ['r2','r3'] else ROOT/batch
    rows=read(folder/f'cases/{name}.json')['states']
    pool=read(ROOT/f'pool_{batch}_{name}.json')
    negative=batch=='r2' and name=='recam'
    ab=read(ROOT/'negative_pool.json') if negative else []
    tr=Confirm();persistent=Confirm();test=[];once=[];remain=[];potential=[]
    for i,s in enumerate(rows):
        j=s['raw'];orig=cv2.imread(str(folder/f'frames/{name}/raw{j:03}.png'))
        assert rgbsha(orig)==s['rgb_sha']
        imgs=np.hsplit(orig,3)
        bb=boxes_for(s['agents'],mats(s))
        if negative:
            if j<101:persistent.update(imgs,ab[i])
            else:
                off=np.hsplit(cv2.imread(str(trial/f'recam/{j:03}_absent.png')),3)
                for obj,stats in [(deepcopy(tr),once),(persistent,remain)]:
                    out=obj.update(off,ab[i])
                    if any(side_box(o) for o in out):stats.append(j)
        ds=tr.update(imgs,pool[i])
        test.append(assess(ds,bb))
        if any(side_box(o) for o in ds):potential.append(j)
    stats=summarize(test)
    print(batch,name,stats,once,remain,flush=True)
    return dict(**stats,one_step=once,persistent=remain,near_right=potential)
if __name__=='__main__':
    write(ROOT/'confirm.json',{a+'_'+b:evaluate(a,b,ROOT/sys.argv[1]) for a in ['r2','r3'] for b in ['recam','brake','yield','native']})
