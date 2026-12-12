"""Distinguish an actual false positive from a 2-D box on the formerly occluded car behind A3."""
from removals import *
from driver import side_box
def collect(dest):
    sensor=Sensors();track=Track();active=Bridge();samples=[];all_pool=[];digrams=[]
    data=read(HERE/'r2/cases/recam.json')['states']
    old=read(ROOT/'pool_r2_recam.json')
    for i,s in enumerate(data):
        j=s['raw'];remove=j>=101
        img=cv2.imread(str(dest/f'recam/{j:03}_absent.png' if remove else HERE/f'r2/frames/recam/raw{j:03}.png'))
        imgs=np.hsplit(img,3);pool=predictions(sensor.net,imgs) if remove else old[i]
        all_pool.append(pool)
        boxes=boxes_for(s['agents'],mats(s))
        actual=[{k:b for k,b in plane.items() if k!='A3'} for plane in boxes]
        extended=active.update(imgs,pool)
        mid=track.update(imgs,pool)
        if not remove:continue
        row=dict(frame=j)
        for key,ds in [('raw',[v for v in pool if v['score']>=.3]),('track',mid),('bridge',extended)]:
            identified=assess(ds,actual)
            risk=[]
            for a,b in zip(assess(ds,boxes),identified):
                if a['track']!='A3' and not side_box(a):continue
                risk.append(dict(cam=a['cam'],box=[round(f) for f in a['xyxy']],side=side_box(a),score=a['score'],via=a.get('via','detect'),old=a['track'],new=b['track'],iou=b['iou']))
            row[key]=risk
        if j in (102,108,114,122,133):
            digrams.append(np.vstack([imgs[k] for k in (1,2)]))
        samples.append(row)
    write(ROOT/'negative_pool.json',all_pool)
    print({a:sum(any(r['side'] for r in v[a])for v in samples) for a in ['raw','track','bridge']})
    for v in samples[:29:3]:print(v['frame'],v['bridge'])
    write(ROOT/'negative_boxes.json',samples)
    cv2.imwrite(str(ROOT/'neg_preview.jpg'),cv2.resize(np.hstack(digrams),(1248,288)))
if __name__=='__main__':collect(ROOT/sys.argv[1])
