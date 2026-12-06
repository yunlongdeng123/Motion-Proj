"""A9/A20 output diagnostics from actual model boxes and frozen scene actor poses."""
import numpy as np
from shapely.geometry import Polygon,MultiPoint

from driving_lab.common import OUT,RAW,read,write
from driving_lab.dynamics import box_corners


def main():
    case=read(OUT/'cases/capture_multiview_uniad_reactive_native.json')
    ep=read(RAW/'closed_loop/formal_r1/multiview/uniad/reactive/native/episode.json')
    mapping=read(RAW/'data/actor_mapping.json')['owner_to_track'];rows=[]
    threshold=.3;iou_threshold=.1
    for name,owner in [('A9','10'),('A20','21')]:
        tid=mapping[owner];values=[]
        for row,decision in zip(ep['rows'],case['decisions']):
            obj=next((o for o in row['objects'] if o['track_id']==tid),None)
            if obj is None:continue
            obj=dict(obj,pose=np.array(obj['pose']));gt=MultiPoint(box_corners(obj)[:,:2]).convex_hull
            record=dict(time_s=row['time_s'],gt_center_world=obj['pose'][:3,3].tolist())
            perception=decision['perception']
            for mode,boxes in [('tracking',perception['boxes']),('detection',perception.get('detection_boxes',[]))]:
                candidates=[]
                for b in boxes:
                    if b['score']<threshold or b['class_name'] not in ['car','truck','bus','trailer','construction_vehicle']:continue
                    pred=Polygon(b['footprint_world']);iou=gt.intersection(pred).area/gt.union(pred).area
                    candidates.append(dict(iou=float(iou),score=b['score'],track_id=b['track_id'],class_name=b['class_name']))
                record[mode]=max(candidates,key=lambda x:x['iou']) if candidates else dict(iou=0.,score=None,track_id=None)
            values.append(record)
        rows.append(dict(actor=name,track_id=tid,frames=len(values),rows=values,
            tracking_overlap_frames=sum(v['tracking']['iou']>=iou_threshold for v in values),
            detection_overlap_frames=sum(v['detection']['iou']>=iou_threshold for v in values),
            mean_tracking_best_iou=float(np.mean([v['tracking']['iou'] for v in values])),
            mean_detection_best_iou=float(np.mean([v['detection']['iou'] for v in values]))))
    result=dict(source='actual UniAD GPU outputs on unchanged archived inputs',confidence_threshold=threshold,
        diagnostic_bev_iou_threshold=iou_threshold,definition='best vehicle-box BEV overlap per actor and time; tracking and detection heads separate',
        actors=rows,new_rollout=False)
    write(OUT/'perception_task_diagnostic.json',result)
    print([{k:v for k,v in r.items() if k not in ['rows','track_id']} for r in rows])


if __name__=='__main__':main()
