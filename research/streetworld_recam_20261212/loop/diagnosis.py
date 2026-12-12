"""Verify paired interventions and provide small, publishable summaries."""
from prepare import *
import argparse, math
from collections import Counter
def pos(o):
    return np.array([o['x'],o['y']])
def npc(s,tid):return next(a for a in s['agents'] if a['id']==tid)
def stats(x):
    return dict(mean=float(np.mean(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)),min=float(np.min(x)))
def analyse(dest):
    cases={p.stem:read(p) for p in sorted((dest/'cases').glob('*.json'))}
    data={c:d['states'] for c,d in cases.items()}
    summary={};pairs={}
    for c,rows in data.items():
        assert [s['raw'] for s in rows]==list(range(70,70+len(rows)))
        assert all(s['occupied_centres']==len(s['agents'])==len(set(s['roster'])) for s in rows)
        assert not any(s['collision'] for s in rows[:-1])
        for s in rows:
            image=cv2.imread(str(dest/f"frames/{c}/raw{s['raw']:03}.png"))
            assert hashlib.sha256(image[:,:,::-1].tobytes()).hexdigest()==s['rgb_sha']
            assert all(hashlib.sha256(im[:,:,::-1].tobytes()).hexdigest()==v['rgb_sha'] for im,v in zip(np.hsplit(image,3),s['vision']['views']))
        a=rows[-1];acts=[r['actions'] for r in rows[:-1]]
        val=dict(states=len(rows),actions=len(acts),cameras=len(rows)*3,completion_s=a['t_s'],progress_m=float(np.linalg.norm(pos(a['ego'])-pos(rows[0]['ego']))),
            final_gap=a['lead_gap_m'],min_gap=min(s['lead_gap_m'] for s in rows),min_rear_gap=min(s['rear_gap_m'] for s in rows),final_speed=a['ego']['v'],
            hit=a['contact']['dynamic_contacts'] if a['collision'] else [],impact_s=a['contact']['time_s'] if a['collision'] else None,
            feasible=sum(r['feasible'] for r in rows),surface_min=min(r['road']['measured_surface_known_ratio'] for r in rows),
            height_error_max=max(abs(r['clearance_m']) for r in rows),max_lane_dist=max(r['road']['lane_center_distance_m'] for r in rows),
            lead_matches=sum('A9' in r['vision']['matches'] for r in rows),detections=sum(len(r['vision']['detections']) for r in rows),
            steer_max=max(abs(t['ego']['steer']) for t in acts),min_acc=min(t['ego']['a'] for t in acts),
            hole_fraction=[stats([r['vision']['views'][k]['fill'] for r in rows]) for k in range(3)],
            actors=stats([len(s['agents']) for s in rows]),controls=dict(Counter(t['ego']['reason'] for t in acts)),
            blocked_merge_count=sum('merge_request' in s and not s['merge_request']['permitted'] for s in rows),case_sha=sha(dest/'cases'/f'{c}.json'))
        summary[c]=val
    base=data['recam']
    for c,states in data.items():
        if c=='recam':continue
        pair=list(zip(base,states))
        assert all(a['roster']==b['roster'] and a['occupied_centres']==b['occupied_centres'] for a,b in pair)
        assert all(npc(a,'A9')==npc(b,'A9') for a,b in pair)
        def series(fn):return [float(fn(a,b)) for a,b in pair]
        def first(x):return next((i/10 for i,v in enumerate(x) if abs(v)>1.e-6),None)
        rear=series(lambda a,b:np.linalg.norm(pos(npc(a,'rear'))-pos(npc(b,'rear'))))
        ego=series(lambda a,b:np.linalg.norm(pos(a['ego'])-pos(b['ego'])))
        rgb=series(lambda a,b:a['rgb_sha']!=b['rgb_sha'])
        if c in ['brake','yield']:
            assert max(ego[:16])==max(rear[:16])==max(rgb[:16])==0 and first(rgb)==1.6 and max(rear)>.1
        pairs[c]=dict(identical_roster_frames=len(pair),first_ego_s=first(ego),first_rear_s=first(rear),first_rgb_s=first(rgb),ego_peak_m=max(ego),rear_peak_m=max(rear),
                      ego_distance_m=ego,rear_distance_m=rear,rear_longitudinal_m=series(lambda a,b:npc(a,'rear')['x']-npc(b,'rear')['x']))
    if 'blind' in data: assert summary['blind']['hit']==['A9'] and not summary['recam']['hit']
    repeat=None
    if (HERE/'trial/cases/recam.json').exists() and dest.name=='r1':
        trial=read(HERE/'trial/cases/recam.json')['states']
        repeat=dict(identical_states=sum(a==b for a,b in zip(base,trial)),identical_rgb=sum(a['rgb_sha']==b['rgb_sha'] for a,b in zip(base,trial)))
        assert repeat['identical_rgb']==repeat['identical_states']==len(base)
    report=dict(schema=1,run=dest.name,summary=summary,pairs=pairs,repeat=repeat,
                decisions=sum(v['actions'] for v in summary.values()),states=sum(map(len,data.values())),
                evaluations=sum(len(v)*3 for v in data.values()),training_updates=0)
    write(dest/'diagnostic.json',report)
    print('states',report['states'],'controls',report['decisions'],'RGB',report['evaluations'],'cold repeat',repeat)
if __name__=='__main__':
    analyse(Path(__import__('sys').argv[1]))
