"""Score paired responses at the same observed histories; camera detections precede any label join."""
from images import *
import cpu_live as live
import sys
def replay(policy,rows,geo,style):
    driver=policy();out=[]
    for h,row in zip(Q,rows):
        assert row['raw']==h
        speed=geo[h]['speed'];heading=geo[h]['yaw']
        old=driver.a
        act=driver.act(speed,heading,row['det'])
        if act['reason']!='degraded_stop':
            target=act['v_target']
            if act['estimated_m'] is not None:
                target=float(np.clip(.56*(act['estimated_m']-act['target']-style),0.,5.))
            driver.a=act['a']=float(np.clip(1.4*(target-speed),max(-4.5,old-.3),min(2.5,old+.3)))
            act['v_target']=target
        state=np.array([0.,0.,0.,heading,speed,0.,0.,0.])
        plan=[]
        for j in range(10):
            state=live.visual_step(state,act)
            if j==0:act['v_next']=state[4]
            if j in (4,9):plan.append(state[:2].copy())
        act['held']=np.stack(plan)
        out.append(act)
    return out
def scoring_labels(rows,geo):
    records=[]
    for i,row in zip(Q,rows):
        cams=[c['K']@np.linalg.inv(c['T'])[:3] for c in geo[i]['cams']]
        labels=live.boxes_for(geo[i]['actors'].values(),cams)
        tracked=live.assess(row['det'],labels)
        ids={d['track'] for d in tracked}
        ans={}
        for key in ('A9','A3'):
            subset=[d for d in tracked if d['track']==key]
            ans[key]=dict(projected=any(key in b for b in labels),matched=key in ids,
                          detected=any(d['via']=='detect' for d in subset),best_iou=max([d['iou'] for d in subset]+[0]),
                          ambiguous=any(d['margin']<.10 for d in subset))
        unsupported={f'A{idx}' for idx in geo[i]['unsupported']}
        ans.update(unmapped_boxes=sum(len(set(b)&unsupported) for b in labels),
                   unmatched=sum(d['track'] is None for d in tracked),outputs=len(tracked),
                   extra_vehicles=len(ids&unsupported))
        records.append(ans)
    return records
def compare(a,b,l,r):
    values={k:abs(a[k]-b[k]) for k in ['a','v_target','v_next','steer']}
    values.update(side_change=int(a['near_right']!=b['near_right']),mode_change=int(a['reason']!=b['reason']),
                  lost_control=int(a['reason']=='degraded_stop'),gap_missing=int(a['estimated_m'] is None),
                  reference_gap_missing=int(b['estimated_m'] is None))
    values['gap']=abs(a['estimated_m']-b['estimated_m']) if None not in (a['estimated_m'],b['estimated_m']) else None
    values['held_1s']=np.linalg.norm(a['held']-b['held'],axis=1).mean()
    for k in ('A9','A3'):
        values[k+'_match']=int(l[k]['matched'])
        values[k+'_detect']=int(l[k]['detected'])
        values[k+'_switch']=int(l[k]['matched']!=r[k]['matched'])
        values[k+'_projected']=int(l[k]['projected'])
    return values
def reduce(rows):
    d={'n':len(rows)}
    for k in rows[0]:
        v=[q[k] for q in rows if q[k]!=None]
        if k in ['a','v_target','v_next','steer','gap','held_1s']:
            d[k]=None if not v else float(np.mean(v))
            if k in ['a','v_target','gap','held_1s']:d[k+'_p90']=None if not v else float(np.percentile(v,90))
            if k=='gap':d['gap_pairs']=len(v)
        else:d[k]=int(sum(v))
    return d
def main():
    geo,summary=setup()
    methods=sys.argv[2:]
    assert methods[0]=='actual'
    inputs={m:read(W/'observations'/(m+'.json')) for m in methods}
    assert len(set(item['model_sha'] for item in inputs.values()))==1
    groups=['all','nonanchor','first31','last50','0-3','3-6','6-8','8+','one_per_meter']
    ix={g:[] for g in groups};seen=set()
    for i,h in enumerate(Q):
        x=geo[h]['cams'][1]['dist'];ix['all'].append(i)
        if h!=70:ix['nonanchor'].append(i);ix[distance_group(x)].append(i)
        ix['first31' if h<101 else 'last50'].append(i)
        if math.floor(x) not in seen:ix['one_per_meter'].append(i);seen.add(math.floor(x))
    results={};details={}
    # Freeze controls, then project the annotated boxes for analysis only.
    for name,policy in [('base',live.Driver),('guarded',live.QueueDriver)]:
        actions={m:replay(policy,inputs[m]['data'],geo,0.) for m in methods}
        labels={m:scoring_labels(inputs[m]['data'],geo) for m in methods}
        temp={};details[name]={}
        for m in methods:
            diffs=[compare(a,b,x,y) for a,b,x,y in zip(actions[m],actions['actual'],labels[m],labels['actual'])]
            temp[m]={g:reduce([diffs[i] for i in chosen]) for g,chosen in ix.items()}
            details[name][m]=dict(actions=actions[m],labels=labels[m],differences=diffs)
            q=temp[m]['nonanchor']
            print(name,m,*(f"{k}={q[k]}" for k in ['gap','gap_pairs','v_target','a','held_1s','side_change','A9_match','A3_match']),flush=True)
        results[name]=temp
    audit=dict(detector_sha=inputs['actual']['model_sha'],records=81,actions=results,
               projected_unmodeled=sum(x['unmapped_boxes'] for x in labels['actual']),
               unmodeled_frames=sum(x['unmapped_boxes']>0 for x in labels['actual']),
               measured_camera_counts={g:len(v) for g,v in ix.items()})
    write(W/(sys.argv[1]+'.json'),audit)
    write(W/'tmp'/(sys.argv[1]+'_detail.json'),details)
if __name__=='__main__':main()
