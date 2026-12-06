"""Compare executed outcomes on common horizons; keep planned HD and contacts separate."""
import argparse
import json
from pathlib import Path

import numpy as np

from driving_lab.common import OUT,read,write


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_folder',type=Path);a=parser.parse_args()
    items=[];episodes={};cases={}
    for p in sorted(a.run_folder.glob('*/episode.json')):
        e=read(p);m=e['driving_extension'];key='gpu_'+a.run_folder.name+'_'+p.parent.name
        c=read(OUT/'cases'/(key+'.json'));episodes[key]=e;cases[key]=c
        errors=[d['first_execution_error_m'] for d in c['decisions'] if d['first_execution_error_m'] is not None]
        item=dict(id=key,model=e['model'],case=e['case'],controller=m['controller'],traffic=m['traffic_version'],probe=m['probe'],
            duration_s=e['duration_s'],end_reason=e['end_reason'],executed_contact_count=len(e['collision_events']),
            contact_evidence=[dict(time_s=x['time_s'],status=x['evidence_status'],static_point_ids=x['static_point_ids'],
                dynamic_tracks=[y['track_id'] for y in x['dynamic_objects']]) for x in c['contacts']],
            official_planned_hd=read(p.parent/'official_score.json').get('hdscore'),
            mean_committed_error_m=None if not errors else float(np.mean(errors)),
            known_road_minimum_footprint_ratio=c['metrics']['min_known_drivable_ratio'],
            actual_ego_leader_events=sum(r.get('leader')=='ego' for r in e['traffic_events']))
        c['metrics']['mean_committed_point_error_m']=item['mean_committed_error_m']
        items.append(item)
    groups={}
    for v in items:groups.setdefault((v['model'],v['traffic'],v['case'],v['probe']),{})[v['controller']]=v
    comparisons=[]
    for key,pair in groups.items():
        if set(pair)!={'v1','v2'}:continue
        left,right=[pair[v] for v in ['v1','v2']];duration=min(left['duration_s'],right['duration_s'])
        means=[]
        for item in [left,right]:
            c=cases[item['id']];stop=c['frames'][0]['t']+duration
            errors=[d['first_execution_error_m'] for d in c['decisions'] if d['t']+.5<=stop+1e-7 and d['first_execution_error_m'] is not None]
            means.append(None if not errors else float(np.mean(errors)))
        comparisons.append(dict(model=key[0],traffic=key[1],case=key[2],probe=key[3],
            members=[left['id'],right['id']],common_duration_s=duration,common_committed_error_m=means,
            full_run_contact_counts=[left['executed_contact_count'],right['executed_contact_count']],
            full_run_end_reasons=[left['end_reason'],right['end_reason']]))
    probes=[]
    for model in ['uniad','ltf']:
        choices={v['probe']:v for v in items if v['model']==model and v['probe'] in ['follow_cruise','follow_brake']}
        if set(choices)!={'follow_cruise','follow_brake'}:continue
        left,right=[cases[choices[n]['id']] for n in ['follow_cruise','follow_brake']]
        fixture=episodes[choices['follow_brake']['id']]['driving_extension']['fixture']['track_id']
        positions=[];first=None;before=0.
        for f,g in zip(left['frames'],right['frames']):
            if abs((f['t']-left['frames'][0]['t'])-(g['t']-right['frames'][0]['t']))>1e-6:break
            A=next(o for o in f['objects'] if left['actors'][o[0]]['id']==fixture)
            B=next(o for o in g['objects'] if right['actors'][o[0]]['id']==fixture)
            delta=float(np.linalg.norm(np.array(A[1:3])-np.array(B[1:3])));t=g['t']-right['frames'][0]['t']
            positions.append(delta)
            if t<1.5-1e-6:before=max(before,delta)
            if t>=1.5 and first is None and delta>1e-5:first=t
        response=dict(intervention_time_s=1.5,first_response_time_s=first,
            pre_intervention_max_npc_difference_m=before,max_npc_response_m=max(positions),
            ego_leader_events=choices['follow_brake']['actual_ego_leader_events'])
        probes.append(dict(model=model,members=[choices[n]['id'] for n in ['follow_cruise','follow_brake']],**response))
        for c in [left,right]:c['metrics']['paired_response']=response
    from driving_lab.build import save_case
    catalog=read(OUT/'catalog.json');byid={c['id']:c for c in catalog}
    for c in cases.values():byid[c['id']]=save_case(c)
    catalog=list(byid.values());write(OUT/'catalog.json',catalog)
    (OUT/'catalog.js').write_text('window.DRIVING_CATALOG='+json.dumps(catalog,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    summary=dict(status='COMPLETED_EXECUTION_ANALYSIS',episodes=items,controller_pairs=comparisons,traffic_response_pairs=probes,
        method='Common committed horizon error; original full-run contacts and planned HD retained separately',
        automatic_candidate_promotion=False,reconstruction_changes=0)
    write(OUT/'gpu_behaviour_analysis.json',summary)
    print(json.dumps(dict(episodes=len(items),controller_pairs=len(comparisons),traffic_pairs=len(probes))))


if __name__=='__main__':main()
