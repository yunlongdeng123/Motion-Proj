"""Export only observed native outputs into the existing trajectory workbench schema."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import gzip

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')


def transform(points,box):
    p=np.asarray(points,dtype=float);local=p[..., [1,0]].copy();local[...,1]*=-1
    c,s=np.cos(box[6]),np.sin(box[6]);return local@np.array([[c,s],[-s,c]])+np.asarray(box[:2])


def corners(box):
    x,y,z,w,l,h,a=box;c,s=np.cos(a),np.sin(a)
    return (np.array([[l/2,w/2],[l/2,-w/2],[-l/2,-w/2],[-l/2,w/2]])@np.array([[c,s],[-s,c]])+[x,y]).tolist()


def main():
    p=argparse.ArgumentParser();p.add_argument('--include-smoke',action='store_true');a=p.parse_args()
    out=ROOT/'viewer_data';out.mkdir(exist_ok=True);catalog=[];provenance=[]
    receipts=sorted((ROOT/'experiments').glob('*/complete.json'))
    for receipt_path in receipts:
        receipt=json.loads(receipt_path.read_text())
        if not receipt['full_native_episode'] and not a.include_smoke and 'wiring' not in receipt_path.parent.name:continue
        source=Path(receipt['path']);rows=[json.loads(p.read_text()) for p in sorted((source/'trace').glob('step_*.json'))]
        assert rows
        key=receipt_path.parent.name;formal=receipt['full_native_episode'];ids=rows[0]['actor_ids'];actors=[]
        scene_name=receipt.get('scene_name','scene-0383');bridge=scene_name=='scene-065';renderer=receipt.get('renderer','hugsim');variant=receipt.get('variant',receipt['level']);control=receipt.get('control_variant','official')
        mapping=json.loads((ROOT/f'control/scene065_{variant}_mapping.json').read_text()) if bridge else {}
        actor_id={aid:mapping[aid]['track_id'] if bridge else aid for aid in ids}
        infos=[r['input_info'] for r in rows]+[rows[-1]['post_info']]
        for j,aid in enumerate(ids):
            b=infos[0]['obj_boxes'][j];owner=mapping[aid]['owner'] if bridge else None
            name='A9' if owner==10 else 'A20' if owner==21 else '车辆 '+str(owner) if bridge else aid
            actors.append(dict(id=actor_id[aid],name=name,native_id=aid,dimensions=[b[4],b[3],b[5]],behavior='HUGSIM native planner'))
        frames=[]
        for i,info in enumerate(infos):
            box=info['ego_box'];objects=[]
            for j,b in enumerate(info['obj_boxes']):
                prev=infos[max(0,i-1)]['obj_boxes'][j];nxt=infos[min(i+1,len(infos)-1)]['obj_boxes'][j]
                delta=infos[min(i+1,len(infos)-1)]['timestamp']-infos[max(0,i-1)]['timestamp']
                speed=float(np.dot(np.asarray(nxt[:2])-prev[:2],[np.cos(b[6]),np.sin(b[6])])/delta) if delta else 0
                objects.append([j,b[0],b[1],b[6],speed,1])
            frames.append(dict(t=info['timestamp'],ego=[box[0],box[1],box[6],info['ego_velo']],ego_corners=corners(box),objects=objects,decision=min(i,len(rows)-1)))
        with (source/'data.pkl').open('rb') as f:official=pickle.load(f)[0]['frames']
        decisions=[];contacts=[];errors=[]
        camera_cfg=OmegaConf.load(ROOT/('control/scene065_camera.yaml' if bridge else 'vendor/HUGSIM/configs/sim/nuscenes_camera.yaml'))
        rect=np.eye(4);rect[:3,:3]=Rotation.from_euler('XYZ',camera_cfg.cam_rect.rot,degrees=True).as_matrix();rect[:3,3]=camera_cfg.cam_rect.trans
        for i,r in enumerate(rows):
            info=r['input_info'];b=info['ego_box'];t=info['timestamp'];plan=transform(r['original_control']['raw_plan_lidar_right_forward_m'],b)
            future=[];tracking=[]
            for j,q in enumerate(plan):
                target=t+.5*(j+1);matches=[f for f in frames if abs(f['t']-target)<1e-6]
                if matches:future.append(matches[0]['ego'][:2]);tracking.append(float(np.linalg.norm(np.asarray(future[-1])-q)))
            if tracking:errors.append(tracking[0])
            camera={}
            for cam,meta in r['images'].items():
                relative=Path('images')/key/f'{i:04}_{cam}.png';dest=out/relative;dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source/meta['path'],dest);camera[cam]=relative.as_posix()
            policy_root=source/'policy_recovered' if (source/'policy_recovered').exists() else source/'policy'
            policy=json.loads((policy_root/f'{i:04}.json').read_text());perception=dict(available=bool(policy.get('tracking') or policy.get('detection')),source='actual official UniAD result; saved complete input history cold replay' if policy_root.name=='policy_recovered' else 'actual official UniAD result',boxes=[],detection_boxes=[])
            ego=np.eye(4);ego[:3,:3]=Rotation.from_euler('XYZ',info['ego_rot']).as_matrix();ego[:3,3]=info['ego_pos']
            lidar_to_native=ego@rect@np.asarray(info['cam_params']['CAM_FRONT']['l2c'])
            def lidar_view(points):
                points=np.asarray(points);native=points@lidar_to_native[:3,:3].T+lidar_to_native[:3,3]
                return native[..., [2,0]]*[1,-1]
            for field,target in [('tracking','boxes'),('detection','detection_boxes')]:
                record=policy.get(field,{})
                for j,pts in enumerate(record.get('corners_lidar',[])):
                    foot=np.asarray(pts)[[0,3,7,4]]
                    perception[target].append(dict(corners_view=lidar_view(foot).tolist(),corners_lidar=pts,score=record['scores'][j],label=record['labels'][j],track_id=record.get('track_ids',[None]*len(record['scores']))[j]))
            raw=np.asarray(r['original_control']['raw_plan_lidar_right_forward_m']);calibrated=lidar_view(np.column_stack([raw,np.zeros(len(raw))]))
            decisions.append(dict(t=t,origin=b[:2],plan=plan.tolist(),model_plan_calibrated=calibrated.tolist(),official_scored_plan=official[i]['planned_traj']['traj'],actual_future=future,
                first_execution_error_m=tracking[0] if tracking else None,tracking_errors_m=tracking,
                control=dict(accel=r['action']['acc'],steer=r['post_info']['ego_steer'],steer_rate=r['action']['steer_rate']),
                camera=camera,perception=perception,native_contact_probe=r['contacts'],input_tensor_sha256=policy['tensor_sha256'],T_native_from_lidar=lidar_to_native.tolist(),
                plan_frame_audit='plan: native controller reference anchored at native ego box; calibrated model plan: actual front-camera-to-LiDAR transform'))
            bg=r['contacts'].get('background',{});fg=r['contacts'].get('foreground',{})
            if bg.get('official_result') or fg.get('official_result'):
                xyz=np.asarray(bg.get('points_native',[]));xy=xyz[:,[2,0]]*[1,-1] if xyz.size else np.empty((0,2))
                hits=fg.get('objects',[])
                contacts.append(dict(time_s=r['post_info']['timestamp'],evidence_status='HUGSIM 原生判定',
                    static_point_ids=bg.get('point_ids',[]),static_points=xy.tolist(),static_points_native=bg.get('points_native',[]),
                    background_count=bg.get('inside_point_count',0),background_threshold='strictly >100 semantic Gaussian centers',
                    dynamic_objects=[dict(track_id=actor_id[h['id']],native_id=h['id'],box=h['box']) for h in hits],dynamic_boxes=[dict(corners=corners(h['box'])) for h in hits],
                    source='native environment collision calls; no replacement decision',raw=r['contacts']))
        end=rows[-1];reason='native_time_limit' if end['truncated'] else ('native_collision' if end['post_info']['collision'] else ('route_complete' if end['post_info']['rc']>=1 else 'route_deviation' if end['terminated'] else 'engineering_step_cap'))
        kind=('hugsim_scene065_bridge' if formal else 'hugsim_bridge_engineering') if bridge else ('hugsim_native_closed_loop' if formal else 'hugsim_native_engineering')
        if control!='official':kind='hugsim_control_diagnostic' if formal else 'hugsim_control_engineering'
        case=dict(id=key,title=('坐标修正诊断 / ' if control!='official' else '')+'UniAD / '+scene_name+' / '+(renderer.upper()+' / ' if bridge else '')+variant,kind=kind,
            backend='official HUGSIM',model='uniad',traffic='official '+receipt['level'],scenario=receipt['level'],
            variant=(renderer.upper()+' / '+variant if bridge else '原生完整回合' if formal else '原生工程短程')+(' / 坐标修正' if control!='official' else ''),comparison_group=scene_name+'_'+variant+'_'+control,source=str(source),control_variant=control,
            actors=actors,frames=frames,decisions=decisions,contacts=contacts,map_id='native065' if bridge else 'native0383',official_score=receipt['official_score'],
            metrics=dict(duration_s=frames[-1]['t'],end_reason=reason,executed_contacts=len(contacts),mean_committed_point_error_m=float(np.mean(errors)) if errors else None,
                         error_definition='0.5s plan versus receding-horizon actual motion; native control updates every 0.25s',official_score=receipt['official_score']),
            ego_geometry=dict(dimensions=[3.,1.6,1.5],center_offset=[0,0,0],source='native HUGSIM ego_verts / whl'),
            actor_behavior='原生交通',plan_convention='pre-step raw plan; scorer plan archived separately',full_native_episode=formal)
        write(out/'cases'/f'{key}.json',case)
        (out/'cases'/f'{key}.js').write_text('window.DRIVING_CASES=window.DRIVING_CASES||{};window.DRIVING_CASES['+json.dumps(key)+']='+json.dumps(case,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
        catalog.append({k:case[k] for k in ['id','title','kind','backend','model','traffic','scenario','variant','comparison_group','metrics']})
        provenance.append(dict(id=key,source=str(source),receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest(),steps=len(rows),formal=formal))
    assert catalog
    # Ground samples are observed surface support, never invented lane boundaries.
    import open3d as o3d
    public_source=next(p['source'] for p in provenance if 'scene-0383' in p['source'])
    ground=np.asarray(o3d.io.read_point_cloud(str(Path(public_source)/'ground.ply')).points)
    ground=ground[np.isfinite(ground).all(1)];_,idx=np.unique(np.floor(ground[:,[2,0]]/.4).astype(np.int64),axis=0,return_index=True)
    xy=ground[idx][:,[2,0]]*[1,-1];xy=xy[(abs(xy[:,0])<200)&(abs(xy[:,1])<120)]
    with (ROOT/'assets/official_scenes/scene-0383/ground_param.pkl').open('rb') as f:poses,height,commands=pickle.load(f)
    route=np.asarray(poses)[:,[2,0],3]*[1,-1]
    maps=[dict(id='native0383',features=[dict(kind='lane',points=route.tolist())],surface_points=xy.tolist(),source='native semantic road Gaussian centers and original reference camera route; explicit road boundaries unavailable')]
    if any('scene-065' in p['source'] for p in provenance):
        contract=json.loads((ROOT/'scene065_adapter_contract.json').read_text());M=np.asarray(contract['T_hugsim_from_world'])
        with gzip.open(ROOT.parent/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz','rt') as f:hdmap=json.load(f)
        features=[]
        for item in hdmap['features']:
            kind=next(k for k in item if k!='id');spec=item[kind];points=spec.get('polyline',spec.get('polygon'))
            if not points:continue
            xyz=np.array([[p.get('x',0),p.get('y',0),p.get('z',0)] for p in points]);native=xyz@M[:3,:3].T+M[:3,3]
            features.append(dict(kind=kind,points=(native[:,[2,0]]*[1,-1]).tolist(),source='original measured Waymo HD map, common metric transform'))
        maps.append(dict(id='native065',features=features,source='original scene-065 Waymo HD map; does not replace native semantic collision or scoring'))
    write(out/'catalog.json',catalog);write(out/'maps.json',maps);write(out/'provenance.json',provenance)
    (out/'catalog.js').write_text('window.DRIVING_CATALOG='+json.dumps(catalog,ensure_ascii=False)+';',encoding='utf-8')
    (out/'maps.js').write_text('window.DRIVING_MAPS='+json.dumps(maps,ensure_ascii=False)+';',encoding='utf-8')
    print(json.dumps(dict(cases=len(catalog),formal=sum(p['formal'] for p in provenance),output=str(out))),flush=True)


if __name__=='__main__':main()
