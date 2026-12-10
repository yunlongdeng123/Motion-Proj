"""Read-only fit exposure, RGB routing and raw147 return audit for raw039/FRONT_LEFT."""
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

JOBS = Path('/root/autodl-tmp/_wsjob')
ROOT = JOBS / 'S1_raw039_rgb_20261210'
BASE = JOBS / 'S1_front3_10k_20261209'
VETTED = JOBS / 'S1_front3_hugsim_screen_20261210'
LEFT = 'CAM_FRONT_LEFT'
ROI = np.s_[90:183, 140:278]
read = lambda p: json.loads(p.read_bytes())


def capture():
    sys.path.insert(0, str(VETTED / 'ops'))
    import replay_hugsim_static as hg
    prep, pb = hg.archived_decoder()
    src = read(ROOT/'lineage.json')['requested_seeds']['189707']
    raw, row = src['lidar_source']['raw'], src['lidar_source']['lidar_point_row']
    data = np.fromfile(BASE/'inputs/velodyne'/f'0065{raw:03d}.bin', '<f4').reshape(-1, 6)
    xyz = np.array(src['xyz_world_m'])
    frame = next(pb.Frame.FromString(payload) for i, payload, _ in prep.native.records(prep.RECORD, raw) if i == raw)
    assert frame.context.name == hg.CONTEXT and frame.timestamp_micros == src['lidar_source']['timestamp_micros']
    endpoints, _ = prep.first_rays(frame, pb)
    ego, keep, own, boxes = hg.capture_mask(frame, endpoints)
    err, idx = cKDTree(endpoints).query(xyz)
    assert err < .001 and np.linalg.norm(ego[:3,:3] @ data[row,:3] + ego[:3,3] - xyz) < .001
    tags = {l.id: int(l.type) for l in frame.laser_labels}
    margins = []
    for key, (center, c, s, pad, box) in boxes.items():
        dx, dy, dz = endpoints[idx] - center
        diff = abs(np.array([dx*c+dy*s, -dx*s+dy*c, dz])) - .5*np.array([box.length, box.width, box.height])
        margins.append(dict(track=key, waymo_label=tags[key], strict_max_axis_margin_m=float(diff.max()),
                            padded_max_axis_margin_m=float((diff-pad).max()), padding_m=pad.tolist()))
    closest = min(margins,key=lambda r:r['padded_max_axis_margin_m'])
    with np.load(VETTED/'checks/hugsim_static_world.npz') as z:
        actual = {}
        for k in ('ground','background'):
            d = cKDTree(z[k+'_xyz_world']).query(xyz)[0]
            represented = ((z[k+'_member_raw'] == raw) & (z[k+'_member_first_return_index'] == idx)).any()
            actual[k] = dict(member=bool(represented), nearest_m=float(d))
    ego_xyz = (endpoints[idx] - ego[:3,3]) @ ego[:3,:3]
    return dict(lineage=189707, raw=raw, velodyne_row=row, original_ply_row=src['ply_row'], first_return_index=int(idx),
                first_return_error_to_fused_m=float(err), xyz_world=xyz.tolist(), source_ego_xyz_m=ego_xyz.tolist(),
                dynamic_nn_m=src['closest_dynamic_input_m'], rgb_initial=src['training_initialized_rgb'],
                hug_capture_keep=bool(keep[idx]), hug_self=bool(own[idx]), closest_padded_box=closest, final_hug_membership=actual)


def point_projection(points, v):
    pose = np.array(v['T_source_world_from_camera'])
    cam = (points - pose[:3,3]) @ pose[:3,:3]
    z = cam[:,2]; q = cam @ np.array(v['K']).T
    xy = np.floor(q[:,:2]/np.where(z==0,1e-10,z)[:,None]).astype(int)
    x,y = xy.T
    inside = (z>.2) & (x>=0) & (x<v['W']) & (y>=0) & (y<v['H'])
    return inside, y.clip(0,v['H']-1), x.clip(0,v['W']-1), z


def supervised(v):
    with Image.open(v['valid']) as f: valid = np.asarray(f)>0
    with Image.open(v['instance']) as f: instance = np.asarray(f)
    sem = np.load(v['semantic'])
    background = valid & (instance==0) & (sem<=10)
    with np.load(v['depth']) as f: depth = f['depth']
    return background, sem, depth


def rgb_audit(src):
    # The old native confidence archive is a torch ZIP. mmap confines reads to selected tensors.
    import torch
    conf = torch.load(str(BASE/'runs/r1/formal_5k_to_10k/training_confidence.pt'), map_location='cpu',
                      mmap=True, weights_only=True)
    steps = []
    for stage in ('formal_0_to_2k','formal_2k_to_5k','formal_5k_to_10k'):
        path=BASE/'runs/r1'/stage/'steps.jsonl'
        steps.extend(json.loads(line) for line in path.read_bytes().splitlines())
    assert [r['step'] for r in steps]==list(range(1,10001))
    draws=Counter((r['raw'],r['camera_name']) for r in steps)
    all_views = read(JOBS/'S1_full_scene_retrain_20261206/prepared/views.json')
    assert len(draws)==480 and all(raw%5!=4 for raw,_ in draws)
    views = {v['raw']:v for v in all_views if v['camera']==LEFT}
    target=views[39]
    bg,sem,depth=supervised(target)
    with Image.open(target['valid']) as f: valid = np.asarray(f)>0
    patch = np.zeros(bg.shape,bool); patch[ROI] = True
    measured = patch & valid & (depth>0)
    selected = measured & bg & (sem!=10)
    y,x = np.nonzero(selected)
    pose=np.array(target['T_source_world_from_camera'])
    xyz=(np.column_stack([x+.5,y+.5,np.ones(len(x))]) @ np.linalg.inv(target['K']).T)*depth[y,x,None]
    points=xyz@pose[:3,:3].T+pose[:3,3]
    ok,yp,xp,_=point_projection(points,target);assert ok.all() and np.array_equal(xp,x) and np.array_equal(yp,y)
    audit_file=JOBS/'S1_front3_20k_20261209/diag/r1/step_010000/039_CAM_FRONT_LEFT/evidence.json'
    att=read(audit_file); largest=att['top_32']
    assert {k['lineage'] for k in largest}=={189707}
    children=np.array([k['source_world_xyz_m'] for k in largest])
    source=np.array([src['xyz_world']])
    neighbors=(37,38,40,41)
    pairs, agreement, support = [],[],[]
    centre_stats = {}
    for title, pts in [('seed',source),('top32_at_10k',children)]:
        centre_stats[title]=dict(valid_static_views=np.zeros(len(pts),int),
            valid_static_draws=np.zeros(len(pts),int), matching_depth_views=np.zeros(len(pts),int),
            far_surface_views=np.zeros(len(pts),int))
    for raw,v in sorted(views.items()):
        if raw%5==4:continue
        bg,s,dep=supervised(v)
        if raw in neighbors:
            entry=conf[f'{raw:03d}/{LEFT}']
            owner=entry['owner'].numpy()
            l1=owner*bg
            ssim=minimum_filter(l1,size=11,mode='constant',cval=0)
            inside,yy,xx,z=point_projection(points,v)
            usable=inside & (l1[yy,xx]>0)
            matched=usable & (dep[yy,xx]>.2) & (abs(z-dep[yy,xx])<.3)
            support.append(usable);agreement.append(matched)
            candidates=point_projection(children,v)
            cin,cy,cx,cz=candidates
            pairs.append(dict(raw=raw, rgb_draws_5k=sum(r['camera_name']==LEFT and r['raw']==raw for r in steps[:5000]),
                rgb_draws_10k=draws[raw,LEFT], fixed_roi_l1_support=float((l1[ROI]>0).mean()),
                fixed_roi_mean_owner_weight=float(l1[ROI].mean()), fixed_roi_ssim_support=float((ssim[ROI]>0).mean()),
                target_lidar_projects_eligible=int(usable.sum()), target_lidar_matches_train_depth=int(matched.sum()),
                children_in_image=int(cin.sum()), children_in_static_rgb=int((cin & bg[cy,cx]).sum()),
                children_over_measured_far_surface=int((cin & bg[cy,cx] & (dep[cy,cx]>cz+.3)).sum())))
        for label,pts in [('seed',source),('top32_at_10k',children)]:
            ins,yy,xx,z=point_projection(pts,v)
            mask=ins & bg[yy,xx]
            st=centre_stats[label]
            st['valid_static_views']+=mask
            st['valid_static_draws']+=mask.astype(int)*draws[raw,LEFT]
            st['matching_depth_views']+=mask & (dep[yy,xx]>.2) & (abs(dep[yy,xx]-z)<.3)
            st['far_surface_views']+=mask & (dep[yy,xx]>z+.3)
    for obj in centre_stats.values():
        for k,v in obj.items(): obj[k]=dict(min=int(v.min()),median=float(np.median(v)),max=int(v.max()))
    supports=np.sum(support,axis=0);matches=np.sum(agreement,axis=0)
    result=dict(draws_by_camera=dict(Counter(r['camera_name'] for r in steps)), fit_images_per_camera=dict(Counter(c for _,c in draws)),
                raw039_draws=draws[39,LEFT], central_measured_pixels=int(measured.sum()),target_static_nonsky_measured=len(x),
                nearby_fit_left=pairs, surface_eligible_any=int((supports>0).sum()), surface_eligible_all_four=int((supports==4).sum()),
                surface_depthmatch_any=int((matches>0).sum()),surface_depthmatch_two_or_more=int((matches>=2).sum()),
                lineage_centre_projection=centre_stats, target_sha=target['sha256'],
                projection_note="Source-world pinhole centres. Final 10K descendants projected at their final positions; visibility/alpha, changing training positions and individual step gradients are not inferred.")
    assert result['central_measured_pixels']==att['regions']['central']['sparse_static_lidar_pixels']
    return result


if __name__=='__main__':
    source=capture()
    result=dict(capture=source, supervision=rgb_audit(source), optimizer_updates=0)
    (ROOT/'rgb_support.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))
