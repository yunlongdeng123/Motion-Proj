"""Small CPU-only measured-geometry probes, separate from model inference."""
from pathlib import Path
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from prepare_scene_cpu import ROOT,DATA,inputs,box_at


def pose_at(instance,raw):
    a=instance['frame_annotations']
    if raw not in a['frame_idx']: return None
    i=a['frame_idx'].index(raw)
    return np.array(a['obj_to_world'][i]),np.array(a['box_size'][i])


def camera_project(xyz,camera,k):
    p=(xyz-camera[:3,3])@camera[:3,:3]
    uv=p@k.T
    uv=uv[:,:2]/np.maximum(uv[:,2:],1e-6)
    return uv,p[:,2]


def nearest_pixels(uv,depth,w,h):
    xy=np.rint(uv).astype(np.int64)
    good=(depth>.5)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    ids=np.where(good)[0]
    pixel=xy[ids,1]*w+xy[ids,0]
    order=np.lexsort((depth[ids],pixel))
    _,first=np.unique(pixel[order],return_index=True)
    chosen=ids[order[first]]
    return chosen,xy[chosen]


def source_sweep(raw,front,instances):
    lidar=np.fromfile(DATA/'lidar'/f'{raw:03}.bin',dtype=np.float32).reshape(-1,14)
    ego=np.loadtxt(DATA/'ego_pose'/f'{raw:03}.txt')
    xyz=lidar[:,3:6]@ego[:3,:3].T+ego[:3,3]
    owners=np.full(len(xyz),-1,dtype=np.int32)
    canonical=np.zeros_like(xyz)
    candidates=[]
    for key,instance in instances.items():
        row=pose_at(instance,raw)
        if row is not None: candidates.append((np.prod(row[1]),int(key),row))
    for _,key,(pose,size) in sorted(candidates):
        local=(xyz-pose[:3,3])@pose[:3,:3]
        inside=np.all(abs(local)<=size/2.+.05,axis=1)&(owners==-1)
        owners[inside]=key;canonical[inside]=local[inside]
    frame=json.loads((ROOT/'prepared/source_frames.json').read_text())
    row=next(x for x in frame if x['raw']==raw)
    image=np.array(Image.open(row['path']).convert('RGB'))
    camera=np.array(front[raw]['T_source_world_from_camera'])
    uv,depth=camera_project(xyz,camera,np.array(row['K']))
    ids,xy=nearest_pixels(uv,depth,832,480)
    rgb=image[xy[:,1],xy[:,0]]
    return dict(xyz=xyz[ids],owners=owners[ids],canonical=canonical[ids],rgb=rgb,
                road=(lidar[ids,10]>0)&(owners[ids]==-1),raw=raw)


def move_sweep(sweep,raw,instances):
    xyz=sweep['xyz'].copy();keep=np.ones(len(xyz),dtype=bool)
    for owner in np.unique(sweep['owners']):
        if owner<0: continue
        mask=sweep['owners']==owner
        row=pose_at(instances[str(owner)],raw)
        if row is None: keep[mask]=False;continue
        pose,_=row
        xyz[mask]=sweep['canonical'][mask]@pose[:3,:3].T+pose[:3,3]
    return xyz[keep],sweep['rgb'][keep],sweep['road'][keep],sweep['owners'][keep]


def main():
    front,instances=inputs()
    queries=json.loads((ROOT/'prepared/target_queries.json').read_text())['queries']
    out=ROOT/'prepared/geometry_probes';out.mkdir(exist_ok=False)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    records=[];panels=[];roundtrip=0.
    for raw in [104,119,143]:
        sweeps=[source_sweep(i,front,instances) for i in range(raw-2,raw+3)]
        moved=[move_sweep(s,raw,instances) for s in sweeps]
        xyz,rgb,road,owners=[np.concatenate([x[i] for x in moved]) for i in range(4)]
        # Dynamic particles are tied to one canonical object; verify target/source round-trip.
        for sweep in sweeps:
            for owner in np.unique(sweep['owners']):
                if owner<0:continue
                mask=sweep['owners']==owner;pose,_=pose_at(instances[str(owner)],sweep['raw'])
                restored=sweep['canonical'][mask]@pose[:3,:3].T+pose[:3,3]
                roundtrip=max(roundtrip,float(abs(restored-sweep['xyz'][mask]).max()))
        for case in ['right-2','right-1','right+1','right+2']:
            query=next(x for x in queries if x['raw']==raw and x['case']==case)
            uv,depth=camera_project(xyz,np.array(query['T_source_world_from_camera']),np.array(query['K']))
            ids,xy=nearest_pixels(uv,depth,832,480)
            image=np.zeros((480,832,3),dtype=np.uint8); image[xy[:,1],xy[:,0]]=rgb[ids]
            valid=np.zeros((480,832),dtype=np.uint8);valid[xy[:,1],xy[:,0]]=255
            road_map=np.zeros((480,832),dtype=np.uint8);road_map[xy[:,1],xy[:,0]]=road[ids]*255
            d=np.zeros((480,832),dtype=np.float32);d[xy[:,1],xy[:,0]]=depth[ids]
            label=f'{raw:03}_{case}'
            Image.fromarray(image).save(out/(label+'_colored.png'))
            Image.fromarray(valid).save(out/(label+'_valid.png'))
            np.savez_compressed(out/(label+'_raw.npz'),depth=d,measured_road=road_map)
            record=dict(raw=raw,case=case,aggregated_sweeps=list(range(raw-2,raw+3)),
                        projected_valid_pixels=len(ids),valid_fraction=len(ids)/(832*480),
                        target_object_pixels=int((owners[ids]==3).sum()),road_pixels=int(road[ids].sum()),
                        motion_compensated=True,source_rgb='real front view only',gaussian_inputs=0)
            records.append(record)
            if raw==119 and case in ['right-1','right+1']:
                # Three-pixel display splats are for legibility; conditioning images remain sparse one-pixel samples.
                enlarged=image.copy()
                import cv2
                enlarged=cv2.dilate(enlarged,np.ones((3,3),np.uint8))
                panel=Image.fromarray(enlarged);draw=ImageDraw.Draw(panel)
                draw.rectangle((0,0,832,32),fill='#0b1421');draw.text((12,5),f'CPU LiDAR / raw119 / {case}',font=font,fill='#91e2c2')
                panels.append(panel.resize((624,360)))
    assert roundtrip<1e-7
    contact=Image.new('RGB',(1248,360),'#0b1421')
    for i,panel in enumerate(panels):contact.paste(panel,(i*624,0))
    report=ROOT/'reports/input_previews';report.mkdir(parents=True,exist_ok=True)
    contact.save(report/'lidar_geometry_probes.jpg',quality=92)
    result=dict(status='CPU_MEASURED_GEOMETRY_PROBES_PREPARED',records=records,
                dynamic_roundtrip_max_m=roundtrip,gaussian_geometry_or_color_used=False,
                aggregation='five frame-level sweeps; all annotated actors canonicalized and moved to target time',
                model_input_adapter='diagnostic projections only; native StreetCrafter splat, three-camera colorization and GPU test pending',
                raw_arrays_remote_only=True,gpu_forwards=0)
    (ROOT/'checks/geometry_probes_cpu.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
