"""At identical camera poses remove A3 in the renderer; no label or render tag is used for tracking."""
from bridge_flow import *
from copy import deepcopy
def contains(dets,boxes):
    return [d for d in assess(dets,boxes) if d['track']=='A3']
def check(dest):
    sensor=Sensors()
    active=Bridge();track=Track();ongoing=Bridge()
    rawpool=read(ROOT/'pool_r2_recam.json')
    seq=read(HERE/'r2/cases/recam.json')['states']
    counts=[];owner=[]
    for i,s in enumerate(seq):
        j=s['raw'];p=dest/'recam'
        img=cv2.imread(str(HERE/f'r2/frames/recam/raw{j:03}.png'))
        assert s['rgb_sha']==rgbsha(img)
        boxes=boxes_for(s['agents'],mats(s))
        orig=np.hsplit(img,3)
        masks=np.hsplit(cv2.imread(str(p/f'{j:03}_id.png'),0),3)
        if j>=101:
            neg=cv2.imread(str(p/f'{j:03}_absent.png'))
            assert not np.array_equal(img,neg)
            imgs=np.hsplit(neg,3);pool=predictions(sensor.net,imgs)
            known=[d for d in pool if d['score']>=.30]
            tbr=contains(deepcopy(active).update(imgs,pool),boxes)
            ttr=contains(deepcopy(track).update(imgs,pool),boxes)
            cont=contains(ongoing.update(imgs,pool),boxes)
            counts.append(dict(raw=j,independent=len(contains(known,boxes)),one_step_track=len(ttr),
                one_step_bridge=len(tbr),sustained=len(cont),visible_change_pixels=int(np.any(img!=neg,axis=-1).sum())))
        else:ongoing.update(orig,rawpool[i])
        track.update(orig,rawpool[i])
        ds=active.update(orig,rawpool[i])
        for d in contains(ds,boxes):
            cam=d['cam']
            a,b,c,e=np.rint(d['xyxy']).astype(int)
            roi=masks[cam][b:e,a:c]
            area=int((roi==4).sum())
            owner.append(dict(raw=j,cam=cam,pixels=area,ratio=area/roi.size,of_actor=area/max(1,(masks[cam]==4).sum()),via=d['via'],other=int((roi==8).sum())))
    extended=[r for r in owner if r['via']!='detect']
    assert len(counts)==50 and len(extended)==29
    result=dict(removed=len(counts),tested=len(extended),minimum_support=min(r['pixels'] for r in extended),
            purity=np.percentile([r['ratio'] for r in extended],[0,50,100]),actor_coverage=np.percentile([r['of_actor'] for r in extended],[0,50,100]),
            stronger_than_A7=sum(r['pixels']>r['other'] for r in extended),
            ghost_frames={k:[v['raw'] for v in counts if v[k]] for k in ['independent','one_step_track','one_step_bridge','sustained']})
    print(result,flush=True)
    write(ROOT/'removed.json',dict(metrics=result,removals=counts,extensions=extended,code=sha(__file__)))
if __name__=='__main__':check(ROOT/sys.argv[1])
