"""Independent CPU audit of time, camera geometry, crop and route scope."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')


def affine(width, height):
    scale = max(width/1920., height/1280.)
    rw, rh = round(1920*scale), round(1280*scale)
    left, top = round((rw-width)/2.), round((rh-height)/2.)
    return np.array([[rw/1920., 0., (rw/1920.-1)/2.-left],
                     [0., rh/1280., (rh/1280.-1)/2.-top], [0., 0., 1.]])


def main():
    scene = json.loads((ROOT/'checks/scene_cpu_ready.json').read_text())
    frames = json.loads((ROOT/'prepared/source_frames.json').read_text())
    packet = json.loads((ROOT/'prepared/target_queries.json').read_text())
    queries = packet['queries']
    world_to_omni = np.array(packet['world_to_omnire'])
    from prepare_scene_cpu import inputs
    front, _ = inputs()
    tracks = json.loads((ROOT/'prepared/target_track_projections.json').read_text())
    contract = json.loads((ROOT/'contracts/route_contract.json').read_text())
    assert len(frames) == 121 and [x['raw'] for x in frames] == list(range(64,185))
    assert len(queries) == len(tracks) == 484
    assert sum(x['evaluate'] for x in queries) == 160
    assert all(hashlib.sha256(Path(x['path']).read_bytes()).hexdigest() == x['sha256'] for x in frames)
    assert max(abs(np.diff([x['timestamp_s'] for x in frames])-.1)) < .02
    rotation_error = 0.
    physical_pose_error = 0.
    clock_error = 0.
    for case in ['right-2','right-1','right+1','right+2']:
        rows = [x for x in queries if x['case']==case]
        assert [x['raw'] for x in rows] == list(range(64,185))
        assert [x['raw'] for x in rows if x['evaluate']] == list(range(104,144))
        for row in rows:
            pose = np.array(row['T_omnire_from_camera'])
            rotation_error = max(rotation_error, float(abs(pose[:3,:3].T@pose[:3,:3]-np.eye(3)).max()))
            assert row['image_index'] == 3*row['raw'] and row['lateral_offset_m'] in [-2.,-1.,1.,2.]
            actual=front[row['raw']]
            expected=np.array(actual['T_source_world_from_camera'])
            ego=np.array(actual['T_world_from_ego_exposure'])
            expected[:3,3]-=row['lateral_offset_m']*ego[:3,1]
            physical_pose_error=max(physical_pose_error,float(abs(world_to_omni@expected-pose).max()))
            clock_error=max(clock_error,abs(row['exposure_normed_time']-(actual['model_timestamp']+1.98)/3.96))
            assert row['timestamp_s']==actual['timestamp_s']
    assert rotation_error < 1e-8
    assert physical_pose_error < 1e-8 and clock_error < 1e-12
    eval_tracks = [x for x in tracks if x['evaluate']]
    assert all(x['target_track_uuid']==contract['target_uuid'] for x in eval_tracks)
    visible = sum(x['expected_projection'] is not None for x in eval_tracks)
    k = np.array(scene['preprocessing']['rectified_K'])
    native_k = {name:affine(*shape)@k for name,shape in
                [('recam',[832,480]),('street',[1024,576]),('prg',[960,640]),('common',[832,468])]}
    common = native_k['common']
    homographies = {n:common@np.linalg.inv(kk) for n,kk in native_k.items()}
    rng = np.random.default_rng(20261209)
    xyz = rng.uniform([-2,-1,3],[2,1,30],(1000,3))
    projected = xyz@common.T; projected = projected[:,:2]/projected[:,2:]
    error = 0.
    for name in ['recam','street','prg']:
        uv = xyz@native_k[name].T
        mapped = uv@homographies[name].T; mapped=mapped[:,:2]/mapped[:,2:]
        error=max(error,float(abs(mapped-projected).max()))
        corners=np.array([[0,0,1],[831,0,1],[0,467,1],[831,467,1.]])
        inverse=corners@np.linalg.inv(homographies[name]).T
        inverse=inverse[:,:2]/inverse[:,2:]
        w,h=contract['methods'][{'recam':'ReCamDriving','street':'StreetCrafter','prg':'PRG-Fusion'}[name]]['canvas_wh']
        assert inverse[:,0].min()>=-.6 and inverse[:,0].max()<=w-.4
        assert inverse[:,1].min()>=-.6 and inverse[:,1].max()<=h-.4
    assert error<1e-9
    result=dict(status='CPU_SCENE_GEOMETRY_AND_SCOPE_AUDIT_PASSED',source_frames=121,evaluation_frames=40,
                queries=484,evaluation_queries=160,source_png_sha_passed=121,
                projected_target_visible_cases=visible,rotation_orthogonality_max=rotation_error,
                all_query_physical_pose_max_error=physical_pose_error,native_exposure_clock_max_error=clock_error,
                common_projection_max_error_px=error,common_canvas_wh=[832,468],
                native_K={n:kk.tolist() for n,kk in native_k.items()},
                native_to_common_homography={n:h.tolist() for n,h in homographies.items()},
                scientific_generation_results=None,gpu_forwards=0)
    (ROOT/'checks/inputs_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
