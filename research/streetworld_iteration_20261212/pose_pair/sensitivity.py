"""Matched histories, controller reset ablation, and side-trigger diagnosis."""
from actions import *
from driver import side_box
from collections import Counter
METHODS=['actual','native','recam','mix','guard','surface','interior','black']
def run(rows,geo,style=0.,restart=81,policy=live.QueueDriver,arm='all'):
    out=[]
    for i,record in enumerate(rows):
        if i%restart==0:driver=policy()
        q=geo[record['raw']];v=q['speed'];h=q['yaw'];old=driver.a
        detections=record['det'] if arm=='all' else [d for d in record['det'] if d['cam']==1]
        a=driver.act(v,h,detections)
        if a['reason']!='degraded_stop':
            target=a['v_target']
            if a['estimated_m'] is not None:target=np.clip(.56*(a['estimated_m']-a['target']-style),0.,5.)
            driver.a=a['a']=np.clip(1.4*(target-v),max(-4.5,old-.3),min(2.5,old+.3))
        out.append([a['a'],a['estimated_m'] or 0.,a['near_right']])
    return np.asarray(out)
def diagnose(records,geo):
    ref=records['actual']
    flags={m:[any(side_box(d) for d in row['det']) for row in seq] for m,seq in records.items()}
    out={}
    for m,seq in records.items():
        if m in ('actual','black'):continue
        count=Counter();extra=0;miss=0;scored=0
        for i,row in enumerate(seq[1:],1):
            if flags[m][i]==flags['actual'][i]:continue
            if flags[m][i]:extra+=1;continue
            miss+=1
            q=geo[row['raw']];cams=[c['K']@np.linalg.inv(c['T'])[:3] for c in q['cams']]
            bs=live.boxes_for(q['actors'].values(),cams)
            d=live.assess(row['det'],bs)
            cand=sorted([x for x in d if x['cam']==2 and x['track']=='A3'],key=lambda z:z['iou'],reverse=True)
            if not cand:count['no_A3']+=1;continue
            x,y,r,b=cand[0]['xyxy'];scored+=1
            fails=[]
            if r-x<.4*416:fails.append('width')
            if b<235:fails.append('bottom')
            if y<=120:fails.append('top')
            assert fails
            count['+'.join(fails)]+=1
        out[m]=dict(extra=extra,miss=miss,matched_A3_on_missing_side=scored,miss_conditions=dict(count))
    return out
def main():
    geo,_=setup()
    rows={m:read(W/'observations'/(m+'.json'))['data'] for m in METHODS}
    report={'side':diagnose(rows,geo)}
    history=W.parent/'wosac/inputs/local065.json'
    planner=live.Adaptive(read(history),17,int(sha(history)[:8],16))
    styles=np.clip(.32*planner.r[:,planner.ego,0],-.65,.65)
    assert len(styles)==32
    for tag,policy in [('guarded',live.QueueDriver),('base',live.Driver)]:
        vals={}
        primary=read(W/'actions.json')['actions'][tag]
        primary.update(read(W/'actions2.json')['actions'][tag])
        for m in METHODS:
            vals[m]={}
        for restart,arm in [(81,'all'),(81,'front'),(10,'all'),(20,'all'),(40,'all')]:
            raw={m:run(d,geo,restart=restart,policy=policy,arm=arm) for m,d in rows.items()}
            for m in METHODS:
                diff=np.abs(raw[m][1:]-raw['actual'][1:])
                if restart==81 and arm=='all':assert abs(diff[:,0].mean()-primary[m]['nonanchor']['a'])<1e-10
                vals[m][arm+'_'+str(restart)]=dict(a_mae=diff[:,0].mean(),active30=diff[:30,0].mean(),stopping50=diff[30:,0].mean(),
                   agree_a_1e6=int((diff[:,0]<1e-6).sum()),disagree_side=int(diff[:,2].sum()),gap_mae=diff[:,1].mean() if m!='black' else None)
        raw={m:np.stack([run(d,geo,style=style,policy=policy) for style in styles]) for m,d in rows.items()}
        diff={m:np.abs(data[:,1:,0]-raw['actual'][:,1:,0]).mean(1) for m,data in raw.items()}
        for m in METHODS:
            vals[m]['style_17']=dict(n=32,mean=diff[m].mean(),minimum=diff[m].min(),maximum=diff[m].max(),better_native=int(np.sum(diff[m]<diff['native']-1e-9)),better_recam=int(np.sum(diff[m]<diff['recam']-1e-9)))
            print(tag,m,round(diff[m].mean(),5),vals[m]['style_17']['better_native'],*(round(vals[m][k]['a_mae'],5) for k in ('all_81','front_81','all_10','all_20','all_40')),flush=True)
        report[tag]=vals
    write(W/'sensitivity.json',report)
if __name__=='__main__':main()
