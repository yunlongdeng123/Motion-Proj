"""Run paired 10 Hz feedback episodes. Labels and all tracks remain in the world branch."""
from world import *
from sensors import Sensors,rgbsha
import argparse,subprocess
def run(w,sensors,case,dest,n):
    t=time.time()
    s=w.reset()
    out=dest/'frames'/case;out.mkdir(parents=True,exist_ok=False)
    hit=None
    for i in range(n+1):
        w.label(s,hit)
        raw=s['raw']
        kind='native' if case=='native' else 'rgb'
        image,perception=sensors.observe(raw,s['ego'],s['ref_ego'],w.ctrl,w.log[raw],kind)
        assert cv2.imwrite(str(out/f'raw{raw:03}.png'),image,[cv2.IMWRITE_PNG_COMPRESSION,1])
        s['rgb_sha']=rgbsha(image)
        s['vision']=perception
        if s['collision'] or i==n:break
        inputs=perception['matches']
        s['actions']=w.decision(s,inputs,case)
        if not i%10:print(case,raw,round(s['ego']['v'],2),round(s['lead_gap_m'],2),round(s['rear_gap_m'],2),list(inputs),round(s['actions']['ego']['a'],2),round(time.time()-t,2),flush=True)
        s,hit=w.step(s,s['actions'])
    p=dest/'cases'/f'{case}.json'
    # Reference path horizon for route metrics is the logged segment, separate from lane lookahead.
    ref_path=[xy(w.refs[i]).tolist() for i in range(70,151)]
    data=dict(case_id=case,dt_s=DT,route_xy=ref_path,steering_route_xy=w.ego_route,states=w.history,
              rear_axle_to_center_m=1.458,wheelbase_m=2.8,reason='collision' if s['collision'] else 'horizon',
              source='scene-065 | raw070–150 | RGB-D warp',elapsed_s=time.time()-t,
              model_sha=sensors.model_hash,policy_sha=sha(HERE.parent/'official/repo/streetworld/policy/trajectory_idm_policy.py'),
              cache_sha=sha('cache/index.json'),code={p.name:sha(p) for p in [Path('run.py'),Path('project.cpp'),Path('sensors.py'),Path('world.py'),Path('prepare.py'),HERE.parent/'official/bridge.py']})
    write(p,data)
    print('COMPLETE',case,len(w.history),s['contact'],data['elapsed_s'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dest',default='r1');ap.add_argument('--n',type=int,default=80)
    ap.add_argument('cases',nargs='+',choices=['recam','brake','yield','native','blind','oracle'])
    args=ap.parse_args()
    assert 1<=args.n<=80
    w=World();sensors=Sensors()
    for case in args.cases:run(w,sensors,case,Path(args.dest),args.n)
