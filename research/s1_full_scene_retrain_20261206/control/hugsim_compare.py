"""Frozen physical viewpoints and the frozen S1 actor poses, shared with HUGSIM."""
from pathlib import Path
import argparse
import gzip
import json
import os
import subprocess
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
ALIGN = Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, write, sha, PARENT_SHA


def export(out, runtime=None):
    import torch
    from native_runtime import Runtime, SOURCE
    r = runtime if runtime is not None else Runtime(out/'native_pose_runtime')
    from components import rotation
    M = np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
    inv = np.linalg.inv(M); basis = M[:3, :3]/r.scale
    mapping = load(ALIGN/'data/actor_mapping.json')['owner_to_track']
    with gzip.open(ALIGN/'data/physics/map_tracks.json.gz', 'rt') as f:
        frames = json.load(f)['frames']
    clock = (np.array([f['timestamp_us'] for f in frames])-frames[0]['timestamp_us'])*1e-6
    offsets = np.array([f['map_offset'] for f in frames])
    requests = []
    with torch.no_grad():
        for packet in load(ROOT/'data/viewpoint_packets.json')['packets']:
            for camera in packet['cameras']:
                t = camera['model_timestamp']; physical = (t+1.98)/.2
                offset = np.array([np.interp(physical, clock, offsets[:, j]) for j in range(3)])
                positions, quaternions, available = r.bundle.bank.pose(max(-1.98, min(1.98, t)))
                positions = positions.cpu().numpy(); rotations = rotation(quaternions).cpu().numpy()
                poses = {}
                for aid, index in r.bundle.bank.index.items():
                    if not bool(available[index]):
                        continue
                    T = np.eye(4); T[:3, :3] = basis.T@rotations[index]
                    T[:3, 3] = inv[:3, :3]@positions[index]+inv[:3, 3]+offset
                    poses[mapping[str(aid)]] = T.tolist()
                Tcamera = np.array(camera['T_source_world_from_camera']); Tcamera[:3, 3] += offset
                spec = dict(K=camera['K'], width=camera['width'], height=camera['height'], T_world_camera=Tcamera.tolist())
                name = f'{packet["raw"]:03}_{packet["case"]}_{camera["camera"]}'
                for deleted in [False, True]:
                    stem = name+('_delete_a9' if deleted else '')
                    request = dict(time_s=physical, cameras={camera['camera']: spec}, actor_poses=poses,
                        deleted_track=mapping['10'] if deleted else None,
                        output=str(out/'raw_npz'/(stem+'.npz')),
                        paired_native_png=stem+'.png', map_offset=offset.tolist(), model_timestamp=t,
                        source_camera_T=camera['T_source_world_from_camera'])
                    requests.append(request)
    write(out/'requests.json', dict(status='FROZEN_NATIVE_POSES_EXPORTED', parent_sha256=PARENT_SHA,
        transform_sha256=sha(SOURCE/'inputs/transform_matrix.txt'), actor_mapping_sha256=sha(ALIGN/'data/actor_mapping.json'),
        basis='source world + interpolated Waymo map offset for BOTH camera and actors', requests=requests))


def render(out):
    requests = load(out/'requests.json')['requests']
    assert len(requests) == 396
    worker = ALIGN/'code/renderer_worker.py'
    queue = load(ALIGN/'queue/state.json')
    assert sha(worker) == queue['source_sha256']['renderer_worker.py']
    (out/'raw_npz').mkdir(exist_ok=True); (out/'images').mkdir(exist_ok=True)
    attempt = len(list(out.glob('worker_runtime*')))+1
    err = (out/f'renderer_r{attempt}.log').open('w')
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1',
               ALIGN_ROOT=str(ALIGN), ALIGN_HUGSIM_MODEL=str(ALIGN/'hugsim/formal_scene'))
    # The Python symlink still needs the original venv prefix (pyvenv.cfg) to
    # locate tinycudann and the HUGSIM raster extensions.
    worker_python = '/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/hugsim_env/bin/python'
    process = subprocess.Popen([worker_python, '-u', str(worker), 'hugsim', str(out/f'worker_runtime_r{attempt}')],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env, cwd=ALIGN)
    receipt = []
    try:
        line = process.stdout.readline()
        if not line: raise RuntimeError(f'HUGSIM worker failed; inspect renderer_r{attempt}.log')
        first = json.loads(line); assert first.get('ready') is True, first
        for request in requests:
            process.stdin.write(json.dumps(request)+'\n'); process.stdin.flush()
            result = json.loads(process.stdout.readline())
            assert result['output'] == request['output']
            with np.load(request['output']) as z:
                camera, spec = next(iter(request['cameras'].items()))
                rgb = z[camera]
                assert rgb.shape == (spec['height'], spec['width'], 3) and rgb.dtype == np.uint8
                path = out/'images'/request['paired_native_png']; Image.fromarray(rgb).save(path)
            receipt.append(dict(image=path.name, sha256=sha(path), time_s=request['time_s'], render_seconds=result['render_seconds']))
            if len(receipt) % 12 == 0:
                write(out/'status.json', dict(completed=len(receipt), total=len(requests), elapsed_unix=time.time()))
        process.stdin.write('{"op":"close"}\n'); process.stdin.flush()
        assert process.wait(timeout=40) == 0
    finally:
        if process.poll() is None:
            process.terminate(); process.wait(timeout=20)
        err.close()
    write(out/'complete.json', dict(status='SAME_POSE_HUGSIM_RENDER_COMPLETE', renders=len(receipt),
        requests_sha256=sha(out/'requests.json'), worker_sha256=sha(worker),
        scene_checkpoint_sha256=sha(ALIGN/'hugsim/formal_scene/inference.pth'),
        ground_checkpoint_sha256=sha(ALIGN/'hugsim/formal_ground/inference.pth'),
        original_S1_parent=PARENT_SHA, rows=receipt, scene_training_updates=0, policy_forwards=0))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['export', 'render'], required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); out = Path(a.output).resolve(); assert out.is_relative_to(ROOT)
    if a.mode == 'export':
        out.mkdir(parents=True, exist_ok=False); export(out)
    else:
        render(out)


if __name__ == '__main__':
    main()
