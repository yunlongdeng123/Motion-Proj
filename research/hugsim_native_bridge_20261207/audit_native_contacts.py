"""Map captured collision witnesses back to immutable Gaussian row IDs and semantics."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2);cache={};reports=[]
    for receipt in sorted((ROOT/'experiments').glob('*/complete.json')):
        record=json.loads(receipt.read_text())
        if not record['full_native_episode'] and 'wiring' not in receipt.parent.name:continue
        scene=record.get('scene_name','scene-0383');source=ROOT/('assets/bridge_scenes' if scene=='scene-065' else 'assets/official_scenes')/scene/'scene.pth'
        if scene not in cache:
            capture,_=torch.load(source,map_location='cpu',weights_only=False)
            xyz=capture[1].detach().numpy();labels=capture[4].argmax(-1).numpy();opacity=capture[7].sigmoid().detach().numpy().reshape(-1)
            selected=np.flatnonzero((labels>1)&(labels!=10)&(opacity>.8))
            digest=hashlib.sha256()
            with source.open('rb') as f:
                for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
            cache[scene]=(xyz,labels,opacity,selected,digest.hexdigest())
        xyz,labels,opacity,selected,digest=cache[scene];output=Path(record['path']);events=[]
        for path in sorted((output/'trace').glob('step_*.json')):
            row=json.loads(path.read_text());bg=row['contacts'].get('background',{});inside=bg.get('point_ids',[])
            if not inside:continue
            original_ids=selected[np.asarray(inside)];points=xyz[original_ids];witness=np.asarray(bg['points_native'])
            error=float(abs(points-witness).max());assert error==0,error
            event=dict(step=row['step'],timestamp_s=row['post_info']['timestamp'],source_gaussian_ids=original_ids.tolist(),native_filtered_point_ids=inside,
                semantic_labels=labels[original_ids].tolist(),opacities=opacity[original_ids].tolist(),points_native=points.tolist(),
                exact_source_position_error_m=error,inside_count=len(inside),native_collision=bg['official_result'])
            assert event['native_collision']==(len(inside)>100)
            events.append(event)
        payload=dict(scene=scene,scene_checkpoint_sha256=digest,filtered_collision_points=len(selected),source=str(source.resolve()),events=events)
        (output/'trace/contact_sources.json').write_text(json.dumps(payload,indent=2)+'\n')
        reports.append(dict(run=receipt.parent.name,scene=scene,events_with_inside_points=len(events),collision_steps=sum(e['native_collision'] for e in events),maximum_source_position_error_m=max([e['exact_source_position_error_m'] for e in events]+[0.]),scene_sha256=digest))
    result=dict(status='PASSED',episodes=reports,rule='source argmax semantic >1 and !=10, opacity >0.8; native volume count strictly >100',all_witnesses_match_source_exactly=True)
    (ROOT/'contact_source_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status='PASSED',episodes=len(reports))),flush=True)


if __name__=='__main__':main()
