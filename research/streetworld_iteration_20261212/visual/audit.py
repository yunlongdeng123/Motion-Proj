"""Repeat the ego driver without track labels, replay mechanics, and measure support for camera comparisons."""
from continuity import *
from world import advance
from guardian import QueueDriver
from driver import Driver
from math import hypot
def valid_pose(s):
    D=pose(s['ego'])@np.linalg.inv(pose(s['ref_ego']))
    z=np.load(HERE/f"cache/{s['raw']:03}.npz")
    drift=[]
    for k in range(3):
        C=z[f'T{k}'];drift.append(np.linalg.norm((D@C-C)[:3,3]))
    z.close()
    return [float(max(drift)),float(abs(s['ego']['yaw']-s['ref_ego']['yaw'])*180/np.pi)]
def vec(x):
    return [x[k] for k in ['x','y','yaw','v']]
def pairs(a,b):
    n=min(len(a),len(b))
    def f(series):return next((round(i*.1,2) for i,x in enumerate(series) if abs(x)>1.e-8),None)
    def positions(car):
        def position(s):return s['ego']['x'] if car=='ego' else next(x['x'] for x in s['agents'] if x['id']==car)
        return [position(a[i])-position(b[i]) for i in range(n)]
    ego=positions('ego');rear=positions('rear')
    d=[a[i]['actions']['ego']['a']-b[i]['actions']['ego']['a'] for i in range(n-1)]
    r=[a[i]['actions']['rear']['a']-b[i]['actions']['rear']['a'] for i in range(n-1)]
    return dict(n=n,ego_command_s=f(d),ego_accel_delta=max(map(abs,d)),ego_delta_m=max(map(abs,ego)),rear_command_s=f(r),rear_delta_m=max(map(abs,rear)))
def audit(folder,case):
    p=folder/f'cases/{case}.json'
    d=read(p);seq=d['states']
    driver=(QueueDriver if 'guard' in case else Driver)(not case.endswith('_open'))
    errors=[];estimate=[];rows=[];sigs=[]
    for i,s in enumerate(seq):
        assert s['raw']==i+70 and s['roster']==sorted(q['id'] for q in s['agents'])
        assert len(s['roster'])==s['occupied_centres']==len(set(s['roster']))
        assert {'A3','A9','rear'}.issubset(s['roster'])
        rec=s['vision'];ego=s['ego']
        img=cv2.imread(str(folder/f"frames/{case}/raw{i+70:03}.png"))
        assert rgbsha(img)==s['rgb_sha']
        assert [rgbsha(im) for im in np.hsplit(img,3)]==[v['rgb_sha'] for v in rec['views']]
        assert rec['healthy']==bool(img.any())
        inputs=[dict(cam=v['cam'],xyxy=v['xyxy'],score=v['score']) for v in rec['detections']]
        out=driver.act(ego['v'],ego['yaw'],inputs,rec['healthy'])
        if 'brake' in case and 15<=i<30:
            out['a']=-3.;out['reason']='intervention';driver.a=-3.
        assert out==rec['decision']
        if i<len(seq)-1:
            assert out==s['actions']['ego']
            prev=dict(ego=ego,**{v['id']:v for v in s['agents']})
            end=seq[i+1];nxt=dict(ego=end['ego'],**{v['id']:v for v in end['agents']})
            for key,act in s['actions'].items():
                target=advance(prev[key],act['steer'],act['a'])
                errors.append(max(abs(a-b) for a,b in zip(vec(target),vec(nxt[key]))))
        if out['estimated_m'] is not None:estimate.append(out['estimated_m']-s['lead_gap_m'])
        rows.append(rec['detections'])
        sigs.append([round(z,6) if isinstance(z,float) else z for z in (s['t_s'],ego['v'],s['lead_gap_m'],out['a'],s['rear_gap_m'],out['estimated_m'],int(out['near_right']),int(s['collision']))])
    assert max(errors)<1.e-10
    pairs_pose=np.array([valid_pose(s) for s in seq])
    metrics=dict(summarize(rows),case_sha=sha(p),views_checked=3*len(seq),transitions=len(errors),
        exposure_same=int((pairs_pose.max(axis=1)<1.e-7).sum()),exposure_near=int(((pairs_pose[:,0]<.10)&(pairs_pose[:,1]<.1)).sum()),
        drift_max_m=pairs_pose[:,0].max(),roster_ok=True,max_state_error=max(errors),
        first_contact_s=seq[-1]['contact']['time_s'] if seq[-1]['collision'] else None,
        mae_m=np.abs(estimate).mean(),min_lead_gap_m=min(s['lead_gap_m'] for s in seq),speed_end=seq[-1]['ego']['v'],
        gap_end=seq[-1]['lead_gap_m'],first_stop_s=next((s['t_s'] for s in seq if s['ego']['v']<.05),None),
        x_m=seq[-1]['ego']['x']-seq[0]['ego']['x'],feasible=sum(s['feasible'] for s in seq),
        max_abs_ground_m=max(abs(s['clearance_m']) for s in seq),side=sum(r[6] for r in sigs))
    return metrics,sigs,seq
def main(name):
    folder=ROOT/name
    a=read(folder/'receipt.json');result={};S={};series={}
    for p in sorted((folder/'cases').glob('*.json')):
        case=p.stem
        result[case],series[case],S[case]=audit(folder,case)
    key='track_guard' if 'track_guard' in S else 'track'
    assert len(result)==(7 if key=='track_guard' else 5)
    M=HERE.parent/f'eval/vis_{name}/eligibility.json'
    if M.exists():
        metrics=read(M);assert metrics['verification']=='PASS'
        for k,r in result.items():
            old=metrics['cases'][k]
            assert r['case_sha']==old['case_sha256']
            r.update({key:old[key] for key in ('comfort_limits_passed','comfort_failures','min_following_ttc_s','loop_clip','reference_xy','offroad_steps')})
    checks={'tracking':pairs(S['raw'],S['track']),'brake':pairs(S[key],S[key+'_brake']),'outage':pairs(S[key+'_off'],S[key+'_open'])}
    assert checks['brake']['ego_command_s']==1.5 and checks['brake']['rear_command_s']>1.5
    if key=='track_guard':
        checks['guard']=pairs(S['track'],S[key]);checks['recam']=pairs(S['native_track_guard'],S[key])
    write(ROOT/f'audit_{name}.json',dict(results=result,checks=checks,source=sha(folder/'receipt.json'),audit=sha(__file__)))
    write(ROOT/f'series_{name}.json',series)
    print(name,[(k,v['A3'],round(v['gap_end'],2),v['first_contact_s']) for k,v in result.items()],checks['tracking'],checks['brake'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:main(name)
