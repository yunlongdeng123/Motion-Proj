"""Measure native terminations, plan execution, and repeat sensitivity from saved evidence."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def rows(path):return [json.loads(p.read_text()) for p in sorted((Path(path)/'trace').glob('step_*.json'))]


def main():
    all_runs=[json.loads(p.read_text()) for p in sorted((ROOT/'experiments').glob('*/complete.json'))]
    formal=[r for r in all_runs if r['full_native_episode']];summary=[]
    for r in formal:
        data=rows(r['path']);last=data[-1];bg=last['contacts'].get('background',{});fg=last['contacts'].get('foreground',{})
        reason='collision' if last['post_info']['collision'] else 'route_complete' if last['post_info']['rc']>=1 else 'route_deviation' if last['terminated'] else 'time_limit' if last['truncated'] else 'other'
        first_errors=[]
        for i,d in enumerate(data):
            if i+2>=len(data):continue
            p=np.asarray(d['original_control']['raw_plan_lidar_right_forward_m'])[0];box=d['input_info']['ego_box'];c,s=np.cos(box[6]),np.sin(box[6]);planned=np.array([p[1]*c+p[0]*s,p[1]*s-p[0]*c])+box[:2]
            actual=np.array(data[i+2]['input_info']['ego_box'][:2]);first_errors.append(float(np.linalg.norm(planned-actual)))
        summary.append(dict(scene=r.get('scene_name','scene-0383'),renderer=r.get('renderer','hugsim'),control_variant=r.get('control_variant','official'),variant=r.get('variant',r['level']),level=r['level'],steps=len(data),duration_s=last['post_info']['timestamp'],reason=reason,
            background_inside_points=bg.get('inside_point_count',0),background_collision=bg.get('official_result',False),foreground_ids=[o['id'] for o in fg.get('objects',[])],
            official_score=r['official_score'],mean_plan_0p5s_receding_horizon_error_m=float(np.mean(first_errors)) if first_errors else None,path=r['path']))
    easy=[r for r in all_runs if r['level']=='easy' and r.get('scene_name','scene-0383')=='scene-0383' and r.get('control_variant','official')=='official'];reference=rows(easy[0]['path']);repeats=[]
    for r in easy[1:]:
        fresh=rows(r['path']);first=None
        for i,(a,b) in enumerate(zip(reference,fresh)):
            plan_error=float(abs(np.asarray(a['original_control']['raw_plan_lidar_right_forward_m'])-np.asarray(b['original_control']['raw_plan_lidar_right_forward_m'])).max())
            action_error=max(abs(a['action'][k]-b['action'][k]) for k in ['acc','steer_rate'])
            same_images=all(a['images'][k]['pixel_sha256']==b['images'][k]['pixel_sha256'] for k in a['images'])
            if plan_error>1e-6 or action_error>1e-10 or not same_images:
                first=dict(step=i,plan_max_error_m=plan_error,action_max_error=action_error,input_images_identical=same_images,reference_action=a['action'],other_action=b['action']);break
        repeats.append(dict(reference=easy[0]['path'],other=r['path'],first_difference=first,steps=r['steps']))
    receipt=dict(status='SAVED_EVIDENCE_ANALYSED',formal=summary,native_easy_repeats=repeats,
        score_definition='unchanged official eval.json; plan scoring and executed collisions must be inspected separately',
        new_scene_training_updates=0)
    (ROOT/'native_analysis.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(formal=len(summary),native_public=sum(v['scene']=='scene-0383' for v in summary),repeat_pairs=len(repeats))),flush=True)


if __name__=='__main__':main()
