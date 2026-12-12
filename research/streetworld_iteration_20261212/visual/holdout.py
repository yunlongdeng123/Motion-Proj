"""Frozen post-selection validation on braking and yielding poses. Negative images never change the world."""
from confirm import *
def evaluate_deletion(sensor,name,active_path):
    seq=read(HERE/f'r2/cases/{name}.json')['states'];pool=read(ROOT/f'pool_r2_{name}.json')
    a=Confirm();b=Bridge();neg_b=Bridge();neg_a=Confirm()
    fov={'mono':[],'bridge':[],'admit':[]};stats=[]
    for i,s in enumerate(seq):
        j=i+70
        orig=cv2.imread(str(HERE/f'r2/frames/{name}/raw{j:03}.png'));assert rgbsha(orig)==s['rgb_sha']
        imgs=np.hsplit(orig,3)
        bb=boxes_for(s['agents'],mats(s))
        actual=[{k:b for k,b in plane.items() if k!='A3'} for plane in bb]
        if j<101:
            neg_b.update(imgs,pool[i]);neg_a.update(imgs,pool[i])
        else:
            path=active_path/f'{j:03}_absent.png'
            im=cv2.imread(str(path))
            assert im.shape==orig.shape and not np.array_equal(orig,im)
            neg=np.hsplit(im,3);n=predictions(sensor.net,neg)
            tests={'mono':[d for d in n if d['score']>=.30],'once_old':deepcopy(b).update(neg,n),'once':deepcopy(a).update(neg,n),
                    'bridge':neg_b.update(neg,n),'admit':neg_a.update(neg,n)}
            row=dict(raw=j,sha=sha(path))
            for key,out in tests.items():
                seen=[r for r in assess(out,actual) if side_box(r)]
                row[key]=dict(right=len(seen),unpaired=sum(r['track'] is None for r in seen),tracks=[r['track'] for r in seen])
            stats.append(row)
        for key,ds in [('mono',[d for d in pool[i] if d['score']>=.3]),('bridge',b.update(imgs,pool[i])),('admit',a.update(imgs,pool[i]))]:
            fov[key].append(assess(ds,bb))
    assert len(stats)==50
    nstat={k:{q:sum(r[k][q]>0 for r in stats) for q in ['right','unpaired']} for k in tests}
    info=dict(positive={k:summarize(v) for k,v in fov.items()},negative=nstat,
            negative_series={k:[r['raw'] for r in stats if r[k]['unpaired']] for k in tests},rows=stats)
    print(name,nstat,flush=True)
    return info
def main():
    s=Sensors()
    paths=dict(recam=ROOT/'live01/recam',**{k:ROOT.parent/f'negative_render/holdout/{k}' for k in ('brake','yield')})
    cfg=read(ROOT/'admission_lock.json')
    assert cfg['sha']=={p:sha(ROOT/p) for p in cfg['sha']}
    write(ROOT/'holdout.json',dict(lock=sha(ROOT/'admission_lock.json'),cases={k:evaluate_deletion(s,k,paths[k]) for k in ['recam','brake','yield']}))
if __name__=='__main__':main()
