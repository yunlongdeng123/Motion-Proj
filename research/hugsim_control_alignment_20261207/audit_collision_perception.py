"""Compare saved UniAD boxes with the actual contacted actor, in the same BEV frame."""
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon

ROOT=Path(__file__).resolve().parent


def rectangle(x,y,heading,length,width):
    c,s=np.cos(heading),np.sin(heading)
    points=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]])
    return Polygon(points@np.array([[c,s],[-s,c]])+[x,y])


def main():
    raw=ROOT/'gpu_extracted';summary=json.loads((raw/'gpu_analysis.json').read_text(encoding='utf-8'));results=[]
    for record in summary['formal_episodes']:
        case=json.loads((raw/'gpu_job/viewer_data/cases'/(record['id']+'.json')).read_text(encoding='utf-8'))
        if not case['contacts']:continue
        contact=case['contacts'][-1];decision=case['decisions'][-1];frame=case['frames'][-2];targets=[]
        for hit in contact.get('dynamic_objects',[]):
            actor_index=next(i for i,a in enumerate(case['actors']) if a['id']==hit['track_id']);actor=case['actors'][actor_index]
            obj=next(o for o in frame['objects'] if o[0]==actor_index);truth=rectangle(obj[1],obj[2],obj[3],*actor['dimensions'][:2]);layers={}
            for name,key in [('tracking','boxes'),('detection','detection_boxes')]:
                best=None
                for box in decision['perception'][key]:
                    if box['score']<.3:continue
                    pred=Polygon(box['corners_view'])
                    if not pred.is_valid or not truth.is_valid:continue
                    union=truth.union(pred).area;iou=truth.intersection(pred).area/union if union else 0.
                    if best is None or iou>best['iou']:best=dict(iou=float(iou),score=box['score'],label=box['label'])
                layers[name]=best
            targets.append(dict(actor=actor['name'],track_id=actor['id'],pre_contact_t=frame['t'],contact_t=contact['time_s'],layers=layers))
        results.append(dict(id=record['id'],method=record['method'],renderer=record['renderer'],variant=record['variant'],targets=targets,
                            static_points=contact.get('background_count',0)))
    targets=[t for r in results for t in r['targets']]
    report=dict(status='SAVED_GPU_COLLISION_BOX_DIAGNOSTIC',cases=len(results),contacted_dynamic_objects=len(targets),score_threshold=.3,
        track_overlap_ge_0p1=sum(t['layers']['tracking'] is not None and t['layers']['tracking']['iou']>=.1 for t in targets),
        detection_overlap_ge_0p1=sum(t['layers']['detection'] is not None and t['layers']['detection']['iou']>=.1 for t in targets),rows=results,
        interpretation='Last pre-contact frame, existing actual neural boxes vs synchronized actor BEV rectangle. This is alignment evidence, without a visibility/occlusion ground-truth condition; it is not detector recall or proof of awareness.')
    (ROOT/'collision_perception_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))


if __name__=='__main__':main()
