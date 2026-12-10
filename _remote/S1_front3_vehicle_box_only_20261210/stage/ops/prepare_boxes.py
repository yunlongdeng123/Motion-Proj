"""Classify fitted S1 native LiDAR returns using capture-frame HUGSIM vehicle boxes."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'S1_front3_10k_20261209'
STRICT = ROOT.parent / 'S1_front3_capture_screen_20261210'
HUG = ROOT.parent / 'S1_front3_hugsim_screen_20261210'
OUT = ROOT / 'checks'
# Original PLY rows, capture raws, native scan rows, expected vehicle membership.
WITNESSES = [(429771,110,47292,True), (334089,115,69894,True), (206775,147,43278,True),
             (218998,168,45846,True), (229896,123,41007,None)]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda:source.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save_json(path, obj):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def save_arrays(path, **data):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('xb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def load_module(name, path, identity):
    if digest(path) != identity:
        raise ValueError(f'Frozen dependency changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def memberships(points, boxes):
    margin = np.full(len(points), np.inf)
    uncompensated = np.full(len(points), np.inf)
    original = np.full(len(points), np.inf)
    owners = np.full(len(points), '', dtype=object)
    for token, (center,c,s,padding,box) in sorted(boxes.items()):
        dx,dy,dz = (points-center).T
        extent = np.abs(np.column_stack((dx*c+dy*s, -dx*s+dy*c, dz))) - .5*np.array(
            [box.length,box.width,box.height])
        delta = (extent-padding).max(axis=1)
        closer = delta < margin
        owners[closer] = token
        margin = np.minimum(margin,delta)
        original = np.minimum(original,extent.max(axis=1))
        uncompensated = np.minimum(uncompensated,(extent-.2).max(axis=1))
    return margin, original, uncompensated, owners


def main():
    receipts = STRICT/'checks/capture_static_classification.json'
    if digest(receipts) != '533852096bb3500c0aeea4b5e232b5858bcca3d6dee7008465fadfc259a6f68d':
        raise ValueError('Unexpected original fitted-return mapping')
    recorded = read(receipts)
    old = load_module('source_mapping',STRICT/'ops/classify_capture_static.py',recorded['classifier_sha256'])
    hug_path = HUG/'ops/replay_hugsim_static.py'
    hug = load_module('frozen_hug_boxes',hug_path,'ba622e3114373f03700083db8727764e751f15a4db4342095bfdffa08200ee63')
    mapped = STRICT/'checks/capture_static_mapping.npz'
    assert digest(mapped)==recorded['mapping_sha256'] and recorded['classification_complete']
    with np.load(mapped) as z:
        raw_of, return_of, old_strict = z['capture_raw'],z['return_index'],z['remove']
        assert np.array_equal(z['source_indices'],np.arange(len(raw_of))) and (return_of >= 0).all()
    inputs = ROOT/'inputs'
    ply = inputs/'points3d.ply'
    assert digest(ply)==recorded['source_ply_sha256'] and digest(inputs/'explicit_timeline.json')==recorded['timeline_sha256']
    vertices = PlyData.read(str(ply))['vertex'].data
    frames,capture,_,_ = old.timeline_rows(inputs,vertices)
    assert np.array_equal(capture,raw_of) and set(raw_of.tolist())==old.FIT_RAWS
    xyz = np.column_stack([vertices[n] for n in 'xyz'])
    pb, label = old.waymo_modules(old.WAYMO_SITE)
    remove = np.zeros(len(xyz),bool)
    strict_world = np.zeros_like(remove)
    base_margin = np.zeros_like(remove)
    controls, per_raw = [], []
    for raw,frame,payload_sha in old.frame_payloads(old.RECORD,pb.Frame):
        record=recorded['frames'][str(raw)]
        assert frame.context.name==old.CONTEXT and frame.timestamp_micros==record['timestamp_micros'] and payload_sha==record['record_payload_sha256']
        scan_path=inputs/'velodyne'/(frames[raw]['id']+'.bin')
        pose_path=inputs/'pose'/(frames[raw]['id']+'.txt')
        assert digest(scan_path)==record['scan_sha256'] and digest(pose_path)==record['pose_sha256']
        ego=np.asarray(frame.pose.transform).reshape(4,4)
        assert np.max(np.abs(ego-np.loadtxt(pose_path)))<1e-6
        rows=np.flatnonzero(raw_of==raw)
        scan=np.memmap(scan_path,mode='r',dtype='<f4').reshape(-1,6)
        points=scan[return_of[rows],:3].astype('f8')@ego[:3,:3].T+ego[:3,3]
        err=np.linalg.norm(points-xyz[rows],axis=1)
        assert err.max()<.001
        vehicles=[v for v in frame.laser_labels if v.type==label.Label.TYPE_VEHICLE]
        restricted=SimpleNamespace(pose=frame.pose,context=frame.context,laser_labels=vehicles)
        _,hug_keep,own,boxes=hug.capture_mask(restricted,points)
        padded,strict,fixed,owner=memberships(points,boxes)
        cut=padded<0
        # HUGSIM additionally drops self returns. Here a self return is removed only if inside a vehicle box.
        assert np.array_equal(~hug_keep, own | cut)
        remove[rows]=cut
        strict_world[rows]=strict<0
        base_margin[rows]=fixed<0
        per_raw.append(dict(raw=raw,points=len(rows),vehicles=len(vehicles),removed=int(cut.sum()),
                            self_only_retained=int((own & ~cut).sum()),source_error_max_m=float(err.max())))
        for ply_row,source_raw,scan_row,should_remove in WITNESSES:
            if raw!=source_raw:
                continue
            idx=int(np.searchsorted(rows,ply_row))
            assert rows[idx]==ply_row and return_of[ply_row]==scan_row
            if should_remove is not None:
                assert bool(cut[idx])==should_remove, (raw,ply_row,padded[idx])
            control=dict(ply_row=ply_row,raw=raw,return_row=scan_row,removed=bool(cut[idx]),track=owner[idx],
                         strict_margin_m=float(strict[idx]),padded_margin_m=float(padded[idx]),
                         fixed_20cm_margin_m=float(fixed[idx]),match_error_m=float(err[idx]))
            controls.append(control)
        if raw%25==0:
            print('Checked capture',raw,flush=True)
    assert len(per_raw)==160 and len(controls)==len(WITNESSES) and not (strict_world & ~base_margin).any() and not (base_margin & ~remove).any()
    path=OUT/'capture_row_mask.npz'
    save_arrays(path,removed=remove,strict_world=strict_world,fixed_20cm=base_margin)
    result=dict(rule='Waymo TYPE_VEHICLE at capture time in source world; per-face margin [0.2+0.1*abs(vlong), 0.2+0.1*abs(vlat), 0.2] metres; strict interior',
                input_rows=len(xyz),fit_captures=len(per_raw),heldout_captures_used=0,
                strict_world_rows=int(strict_world.sum()),base_20cm_rows=int(base_margin.sum()),
                padded_vehicle_rows=int(remove.sum()),kept_rows=int((~remove).sum()),prior_strict_ego_rows=int(old_strict.sum()),
                previously_strict_now_kept=int((old_strict & ~remove).sum()),max_source_return_error_m=max(v['source_error_max_m'] for v in per_raw),
                frozen_input_sha256=recorded['source_ply_sha256'],original_mapping_sha256=digest(mapped),mask_sha256=digest(path),
                frozen_hug_source_sha256=digest(hug_path),controls=sorted(controls,key=lambda q:q['raw']),per_capture=per_raw)
    save_json(OUT/'capture_boxes.json',result)
    print({k:v for k,v in result.items() if k not in ('per_capture','controls')},flush=True)


if __name__=='__main__':
    main()
