"""Bind capture decisions to actual baseline Gaussian row order, then audit real support."""
import collections
import hashlib
import os
import sys

import numpy as np
from prepare_boxes import BASE, OUT, ROOT, digest, load_module, read, save_arrays, save_json


def audit_background(world, reject):
    sys.path.insert(0,str(ROOT.parent/'S1_front3_seed_coverage_20261210'))
    from seed_coverage import project
    views=read(ROOT.parent/'S1_full_scene_retrain_20261206/prepared/views.json')
    selected=[v for v in views if v['raw']%5==4]
    assert len(selected)==117
    cameras=collections.defaultdict(lambda:dict(views=0,baseline_pixels=0,retained_pixels=0,measured_pixels=0))
    focus={}
    for v in selected:
        q=(v,np.linalg.inv(v['T_source_world_from_camera']),np.asarray(v['K']),None)
        ids,pixels,depth=project(world,q)
        before=np.zeros(depth.size,bool)
        after=np.zeros(depth.size,bool)
        before[pixels]=True
        after[pixels[~reject[ids]]]=True
        counts=cameras[v['camera']]
        counts['views']+=1
        counts['baseline_pixels']+=int(before.sum())
        counts['retained_pixels']+=int(after.sum())
        counts['measured_pixels']+=int((depth>.2).sum())
        if v['camera']=='CAM_FRONT_LEFT' and v['raw'] in (39,119):
            roi=(140,90,278,183) if v['raw']==39 else (262,146,407,183)
            x0,y0,x1,y1=roi
            crop=np.s_[y0:y1,x0:x1]
            a,b=before.reshape(depth.shape)[crop],after.reshape(depth.shape)[crop]
            focus[str(v['raw'])]=dict(roi_xyxy=roi,measured_pixels=int((depth[crop]>.2).sum()),
                baseline_supported_pixels=int(a.sum()),retained_supported_pixels=int(b.sum()),lost_supported_pixels=int((a&~b).sum()))
    return dict(test='Initial seed centre and real sparse depth agree within 0.30 m at same pixel',regions=focus,
                all_heldout_by_camera=dict(cameras),role='Post-selection read-only diagnostics')


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    lookup_path=ROOT.parent/'S1_free_space_20261209/diagnostics/lookup_original_seeds.py'
    lookup=load_module('original_seed_order',lookup_path,'ed365c96a0800f3468efe6c8a7b1afdbab192cca133f11ffe0915e611c749285')
    meta=read(OUT/'capture_boxes.json')
    assert digest(OUT/'capture_row_mask.npz')==meta['mask_sha256']
    with np.load(OUT/'capture_row_mask.npz') as z:
        remove,strict,fixed=(z[n] for n in ('removed','strict_world','fixed_20cm'))
    _,_,world,kept,dynamic,bank,road,road_ids,baseline=lookup.original_rows(BASE)
    old_nn=dynamic.query(world,k=1,distance_upper_bound=.1,workers=1)[0]<.1
    drop=remove[kept]
    dropped_nn=int((remove & old_nn).sum())
    original_model=(np.pad(world[kept],((0,0),(0,1)),constant_values=1)@bank.transform.T)[:,:3]
    centers=np.ascontiguousarray(np.concatenate([original_model,road['xyz'][road_ids]]),dtype='<f4')
    reject=np.r_[drop,np.zeros(len(road_ids),bool)]
    ids=np.arange(len(centers),dtype='<i8')
    assert (len(kept),len(road_ids))==(442971,15927)
    assert int(reject.sum())>0 and (reject[len(kept):]==False).all()
    controls=[]
    for c in meta['controls']:
        i=np.searchsorted(kept,c['ply_row'])
        assert kept[i]==c['ply_row'] and bool(reject[i])==c['removed']
        controls.append(dict(**c,baseline_lineage=int(i)))
    kept_hash=hashlib.sha256(ids[~reject].tobytes()).hexdigest()
    native_mask=OUT/'native_capture_mask.npz'
    save_arrays(native_mask,xyz_model=centers,remove=reject)
    inv=np.linalg.inv(bank.transform)
    total_world=np.concatenate([world[kept],road['xyz'][road_ids]@inv[:3,:3].T+inv[:3,3]])
    coverage=audit_background(total_world,reject)
    save_json(OUT/'depth_support.json',coverage)
    output=dict(status='VERIFIED_BASELINE_ORDER_AND_CAPTURE_MASK',original_ply=len(world),captured_in_vehicle_boxes=int(remove.sum()),
        already_removed_by_native_10cm=dropped_nn,already_removed_by_native_body=int(remove.sum())-int(drop.sum())-dropped_nn,
        native_seed_count=len(centers),ordinary_before=len(kept),ordinary_after=int((~drop).sum()),newly_removed=int(drop.sum()),
        strict_world_native=int(strict[kept].sum()),fixed_20cm_native=int(fixed[kept].sum()),velocity_extra_native=int((drop & ~fixed[kept]).sum()),
        observed_road_before=len(road_ids),observed_road_after=len(road_ids),total_after=int((~reject).sum()),
        kept_lineage_i64_sha256=kept_hash,xyz_model_f32_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),native_mask_sha256=digest(native_mask),
        controls=controls,original_seed_order_sha256=digest(lookup_path),coverage_sha256=digest(OUT/'depth_support.json'),
        reference_static_sha256=meta['frozen_input_sha256'],capture_audit_sha256=digest(OUT/'capture_boxes.json'))
    assert output['newly_removed']+output['already_removed_by_native_body']+output['already_removed_by_native_10cm']==output['captured_in_vehicle_boxes']
    save_json(OUT/'native_selection.json',output)
    print(json_summary(output),coverage,flush=True)


def json_summary(record):
    return {k:v for k,v in record.items() if 'sha256' not in k and k!='controls'}


if __name__=='__main__':
    main()
