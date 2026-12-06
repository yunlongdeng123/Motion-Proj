"""只读诊断：相机小步扫描、纯转头控制及同位姿 HUGSIM，无编辑、无训练。"""
from pathlib import Path
import copy
import gzip
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')
OLD = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
ALIGN = Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')
sys.path.insert(0, str(OLD / 'ops'))
from fs_common import load, write, sha, perturb, backproject, ATTRS
from fs_evaluate import independent_depth, bilinear, world_directions, sky_reference

RAWS = [4, 39, 119, 134, 170, 194]
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']


def image(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy().transpose(1, 2, 0)
    Image.fromarray(np.rint(np.clip(x, 0, 1) * 255).astype('uint8')).save(path)


def prepare(data):
    old = load(OLD / 'data/viewpoint_packets.json')['packets']
    packets = []
    for raw in RAWS:
        rig = [next(v for v in data.views if v['raw'] == raw and v['camera'] == c) for c in CAMERAS]
        front = rig[0]
        T0 = np.array(front['T_source_world_from_camera'])
        E = np.array(front['T_world_from_ego_exposure'])
        for name, lat, yaw in [('yaw+0', 0, 0)] + [(f'lat{x:+g}', x, 0) for x in [-2, -1, -.5, -.25, -.1, .1, .25, .5, 1, 2]] + [(f'yaw{x:+g}', 0, x) for x in [-15, -5, -3, -1, 1, 3, 5, 15]]:
            T = perturb(T0, E, lat, yaw)
            A = T @ np.linalg.inv(T0)
            cameras = [dict(camera=v['camera'], K=v['K'], width=v['W'], height=v['H'],
                            model_timestamp=v['model_timestamp'], T_source_world_from_camera=(A @ np.array(v['T_source_world_from_camera'])).tolist()) for v in rig]
            packets.append(dict(raw=raw, case=name, lateral_m=lat, yaw_deg=yaw, A_world=A.tolist(), cameras=cameras,
                                centre_displacement_m=float(np.linalg.norm(T[:3, 3] - T0[:3, 3])), group='small_step' if abs(lat) <= .5 and abs(yaw) <= 3 else 'existing_control'))
        packets.extend(copy.deepcopy([p | dict(group='large_orbit_stress', lateral_m=None, yaw_deg=int(p['case'][5:]),
            centre_displacement_m=float(np.linalg.norm(np.array(p['cameras'][0]['T_source_world_from_camera'])[:3, 3] - T0[:3, 3]))) for p in old if p['raw'] == raw and p['case'].startswith('orbit')]))
    assert len(packets) == 126
    fit_c = np.array([v['T_source_world_from_camera'] for v in data.views if v['train']])[:, :3, 3]
    rig_errors = []
    for p in packets:
        rig = [next(v for v in data.views if v['raw'] == p['raw'] and v['camera'] == c) for c in CAMERAS]
        for c, v in zip(p['cameras'], rig):
            T = np.array(c['T_source_world_from_camera'])
            c['nearest_fitting_camera_centre_m'] = float(np.linalg.norm(fit_c - T[:3, 3], axis=1).min())
            rig_errors.append(float(abs(np.linalg.inv(np.array(p['cameras'][0]['T_source_world_from_camera'])) @ T - np.linalg.inv(np.array(rig[0]['T_source_world_from_camera'])) @ np.array(v['T_source_world_from_camera'])).max()))
    assert max(rig_errors) < 1e-8
    write(ROOT / 'packets.json', dict(packets=packets, pure_yaw_front_centre_fixed=True,
          rig_relative_error_max=max(rig_errors), source_views_sha256=sha(OLD / 'prepared/views.json'),
          edit=False, image_count_per_backend=378, fitted_raw=170, regression_raw=[4, 39, 119, 134, 194]))
    return packets


def metric_summary(error, mask):
    a = error[mask]
    return dict(n=int(mask.sum()), median_m=float(np.median(a)) if len(a) else None,
                p90_m=float(np.quantile(a, .9)) if len(a) else None,
                over_1m_fraction=float(np.mean(a > 1)) if len(a) else None)


def render_native(r, data, packets, backend):
    import torch
    from gaussian_renderer import merge_kwargs
    from native_runtime import SOURCE
    out = ROOT / backend
    out.mkdir(exist_ok=False)
    rows, controls, replays = [], [], []
    base_colors, base_rgb, clouds, refs = {}, {}, {}, {}
    M = np.loadtxt(SOURCE / 'inputs/transform_matrix.txt')
    inv = np.linalg.inv(M)
    for raw in RAWS:
        rig = [next(v for v in data.views if v['raw'] == raw and v['camera'] == c) for c in CAMERAS]
        cloud_parts, road_parts = [], []
        for v in rig:
            rgb, valid, sem, inst, dep = data.arrays(v)
            xyz, yy, xx = backproject(dep, np.array(v['K']), np.array(v['T_source_world_from_camera']))
            good = valid[yy, xx] & (sem[yy, xx] <= 9) & (inst[yy, xx] == 0)
            cloud_parts.append(xyz[good])
            road_parts.append(xyz[good & (sem[yy, xx] == 0)])
        clouds[raw] = np.concatenate(cloud_parts), np.concatenate(road_parts)
        refs[raw] = rig
    for p in packets:
        raw, case = p['raw'], p['case']
        for spec, v in zip(p['cameras'], refs[raw]):
            c = spec['camera']
            key = raw, c
            T = np.array(spec['T_source_world_from_camera'])
            cam = r.camera(raw, np.array(spec['K']), T, spec['width'], spec['height'], spec['model_timestamp'])
            with torch.no_grad():
                pkg = r.bundle.render(cam, aux=False)
                s, d = r.bundle.states(cam)
                if case == 'yaw+0':
                    base_colors[key] = [s['colors_precomp'].clone(), d['colors_precomp'].clone()]
                    base_rgb[key] = pkg['render'].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                rgb = pkg['render'].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                alpha = pkg['alpha'][0].cpu().numpy()
                depth = (pkg['depth'][0] / pkg['alpha'][0].clamp_min(1e-6) / r.scale).cpu().numpy()
                variance = (pkg['depth_variance'][0] / r.scale ** 2).cpu().numpy()
                stem = f'{raw:03}_{case}_{c}'
                image(out / (stem + '.png'), rgb)
                archived = OLD / ('formal_added5k/baseline' if backend == 's1' else 'formal_added5k/evaluation') / (stem + '.png')
                if archived.exists():
                    a = np.array(Image.open(archived).convert('RGB')).astype('int16')
                    b = np.array(Image.open(out / (stem + '.png')).convert('RGB')).astype('int16')
                    replays.append(dict(stem=stem, max_gray=int(abs(a - b).max()), mae_gray=float(abs(a - b).mean())))
                actual = cam.c2w.cpu().numpy().astype(float)
                world_recovered = inv @ actual
                world_recovered[:3, :3] *= r.scale
                # The stored model c2w rotation is unit length whereas its centre is scaled.
                expected_model = M @ T
                expected_model[:3, :3] /= r.scale
                pose_error = float(abs(actual - expected_model).max())
                centre_error = float(np.linalg.norm(world_recovered[:3, 3] - T[:3, 3]))
                row = dict(raw=raw, case=case, camera=c, group=p['group'], lateral_m=p['lateral_m'], yaw_deg=p['yaw_deg'],
                           centre_displacement_m=float(np.linalg.norm(T[:3, 3] - np.array(v['T_source_world_from_camera'])[:3, 3])),
                           nearest_fitting_camera_centre_m=spec['nearest_fitting_camera_centre_m'],
                           actual_model_pose_max_error=pose_error, requested_source_centre_error_m=centre_error)
                if c == 'CAM_FRONT':
                    measured = independent_depth(r, clouds[raw][0], v, T)
                    measured_road = independent_depth(r, clouds[raw][1], v, T)
                    known = measured > 0
                    road = known & (measured_road > 0) & (abs(measured_road - measured) < .1)
                    err = abs(depth - measured)
                    row.update(static_depth=metric_summary(err, known), road_depth=metric_summary(err, road),
                               road_alpha95_fraction=float(np.mean(alpha[road] >= .95)) if road.any() else None,
                               road_depth_std_p90_m=float(np.quantile(np.sqrt(variance[road]), .9)) if road.any() else None)
                    if case.startswith('yaw') and case != 'yaw+0':
                        T0 = np.array(v['T_source_world_from_camera'])
                        rays = world_directions(v, T)
                        q = (rays @ T0[:3, :3]) @ np.array(v['K']).T
                        warped, ok = bilinear(base_rgb[key], q[..., 0] / q[..., 2] - .5, q[..., 1] / q[..., 2] - .5)
                        row['yaw_overlap_mae_gray'] = float(abs(warped[ok] - rgb[ok]).mean() * 255)
                    if raw in [119, 194]:
                        np.savez_compressed(out / (stem + '_fields.npz'), alpha=alpha, expected_depth_m=depth,
                                            depth_variance_m2=variance, measured_static_depth_m=measured,
                                            measured_road_depth_m=measured_road, environment=pkg['env_rgb'].cpu().numpy(),
                                            static_alphaT=pkg['feature'][4].cpu().numpy(), K=np.array(spec['K']),
                                            T_source_world_from_camera=T, actual_model_c2w=actual)
                    if case in ['yaw+0', 'lat-0.25', 'lat+0.25', 'lat-0.5', 'lat+0.5', 'lat-2', 'lat+2']:
                        # Hold only colour fixed at the real camera; target geometry, sorting and opacity remain native.
                        st = dict(s, colors_precomp=base_colors[key][0])
                        dy = dict(d, colors_precomp=base_colors[key][1])
                        fixed_color = r.bundle._pass(cam, merge_kwargs(st, dy))[0] + (1 - pkg['alpha']) * pkg['env_rgb']
                        fixed = fixed_color.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                        image(out / 'controls' / (stem + '_base_colour.png'), fixed)
                        diff = abs(fixed - rgb) * 255
                        controls.append(dict(raw=raw, case=case, camera=c, base_colour_mae_gray=float(diff.mean()),
                                             over_10gray_fraction=float(np.mean(diff.mean(-1) > 10))))
                        static_rgb = r.bundle._pass(cam, merge_kwargs(s, dict(d, colors_precomp=torch.zeros_like(d['colors_precomp']))))[0]
                        image(out / 'components' / (stem + '_static.png'), static_rgb)
                        image(out / 'components' / (stem + '_dynamic.png'), pkg['raw_rgb'] - static_rgb)
                        image(out / 'components' / (stem + '_environment.png'), (1 - pkg['alpha']) * pkg['env_rgb'])
                rows.append(row)
                del pkg, s, d
        write(ROOT / 'state.json', dict(phase='READ_ONLY_GPU_' + backend, completed=len(rows), total=378,
                                        optimizer_updates=0, updated_unix=time.time()))
    assert len(rows) == 378
    assert not replays or max(x['max_gray'] for x in replays) == 0
    write(out / 'metrics.json', dict(rows=rows, appearance_controls=controls, archived_replay=replays,
          optimizer_updates=0, real_camera_training=False, depth_definition='unmodified scene; expected optical-z versus box-filtered sparse same-time real LiDAR, no novel RGB truth'))
    return rows


def export_hugsim(r, packets):
    import torch
    from native_runtime import SOURCE
    from components import rotation
    M = np.loadtxt(SOURCE / 'inputs/transform_matrix.txt')
    inv = np.linalg.inv(M)
    basis = M[:3, :3] / r.scale
    mapping = load(ALIGN / 'data/actor_mapping.json')['owner_to_track']
    with gzip.open(ALIGN / 'data/physics/map_tracks.json.gz', 'rt') as f:
        frames = json.load(f)['frames']
    times = (np.array([x['timestamp_us'] for x in frames]) - frames[0]['timestamp_us']) * 1e-6
    offsets = np.array([x['map_offset'] for x in frames])
    requests = []
    with torch.no_grad():
        for packet in packets:
            for spec in packet['cameras']:
                t = spec['model_timestamp']; physical = (t + 1.98) / .2
                offset = np.array([np.interp(physical, times, offsets[:, j]) for j in range(3)])
                p, q, available = r.bundle.bank.pose(max(-1.98, min(1.98, t)))
                positions, rotations = p.cpu().numpy(), rotation(q).cpu().numpy()
                poses = {}
                for aid, j in r.bundle.bank.index.items():
                    if bool(available[j]):
                        T = np.eye(4); T[:3, :3] = basis.T @ rotations[j]
                        T[:3, 3] = inv[:3, :3] @ positions[j] + inv[:3, 3] + offset
                        poses[mapping[str(aid)]] = T.tolist()
                T = np.array(spec['T_source_world_from_camera']); T[:3, 3] += offset
                stem = f'{packet["raw"]:03}_{packet["case"]}_{spec["camera"]}'
                requests.append(dict(time_s=physical, actor_poses=poses, cameras={spec['camera']: dict(K=spec['K'], width=spec['width'], height=spec['height'], T_world_camera=T.tolist())},
                    output=str(ROOT / 'hugsim' / (stem + '.npz')), stem=stem))
    write(ROOT / 'hugsim_requests.json', requests)


def hugsim():
    requests = load(ROOT / 'hugsim_requests.json')
    out = ROOT / 'hugsim'; out.mkdir(exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', ALIGN_ROOT=str(ALIGN), ALIGN_HUGSIM_MODEL=str(ALIGN / 'hugsim/formal_scene'))
    py = '/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/hugsim_env/bin/python'
    with (out / 'worker.log').open('w') as log:
        p = subprocess.Popen([py, '-Bu', str(ALIGN / 'code/renderer_worker.py'), 'hugsim', str(out / 'runtime')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env, cwd=ALIGN)
        rows = []
        try:
            assert json.loads(p.stdout.readline()).get('ready')
            for req in requests:
                p.stdin.write(json.dumps(req) + '\n'); p.stdin.flush()
                result = json.loads(p.stdout.readline())
                with np.load(result['output']) as z:
                    c = next(iter(req['cameras']))
                    Image.fromarray(z[c]).save(out / (req['stem'] + '.png'))
                Path(result['output']).unlink()
                old = OLD / 'paired_hugsim/images' / (req['stem'] + '.png')
                row = dict(stem=req['stem'], render_seconds=result['render_seconds'])
                if old.exists():
                    diff = abs(np.array(Image.open(old)).astype('int16') - np.array(Image.open(out / (req['stem'] + '.png'))).astype('int16'))
                    row['archived_replay_max_gray'] = int(diff.max())
                    assert diff.max() == 0
                rows.append(row)
                write(ROOT / 'state.json', dict(phase='READ_ONLY_GPU_hugsim', completed=len(rows), total=len(requests), updated_unix=time.time()))
            p.stdin.write('{"op":"close"}\n'); p.stdin.flush()
            assert p.wait(timeout=60) == 0
        finally:
            if p.poll() is None:
                p.terminate(); p.wait(timeout=30)
    write(out / 'metrics.json', dict(rows=rows, optimizer_updates=0, checkpoint_sha256=sha(ALIGN / 'hugsim/formal_scene/inference.pth')))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'hugsim':
        hugsim(); return
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.34)
    from native_runtime import Runtime
    from fs_data import Data
    from fs_model import FullScene
    from fs_checkpoint import sources
    data = Data(OLD / 'prepared')
    packets = prepare(data)
    # RGB loading in the frozen legacy reader otherwise retains 199 float64
    # images plus dynamic copies. Keep the same pixels and dimensions in fp32;
    # the loaded checkpoint, K, poses and all render inputs remain unchanged.
    original_array = np.array
    def bounded_image_array(value, *args, **kwargs):
        if isinstance(value, Image.Image) and value.mode == 'RGB' and not args and 'dtype' not in kwargs:
            return original_array(value, dtype=np.float32, **kwargs)
        return original_array(value, *args, **kwargs)
    with patch.object(np, 'array', bounded_image_array):
        r = Runtime(ROOT / 'native_runtime_r2')
    write(ROOT / 'runtime_adapter.json', dict(rgb_cache='float32 instead of float64; same image dimensions',
          frozen_source_changed=False, checkpoint_changed=False, output_validation='all reused poses must be pixel-exact'))
    for o in [r.bundle.static.optimizer, r.bundle.dynamic.optimizer, r.bundle.bank.optimizer, r.bundle.env.optimizer]:
        o.state.clear()
    for model in [r.bundle.static, r.bundle.dynamic]:
        for attr in ATTRS.values():
            getattr(model, attr).requires_grad_(False)
    for model in [r.bundle.env, r.bundle.shadow]:
        for param in model.parameters():
            param.requires_grad_(False)
    with torch.no_grad():
        export_hugsim(r, packets)
        render_native(r, data, packets, 's1')
    m = FullScene(r, OLD / 'prepared', load(OLD / 'plan.json'))
    checkpoint = OLD / 'weights/added5k_inference.pt.gz'
    assert sha(checkpoint) == '9d65aa6d72d97a437492e8068b305872243b54665f52a1ca8ce29cd004b39818'
    with gzip.open(checkpoint, 'rb') as f:
        state = torch.load(f, map_location='cpu', weights_only=False)
    assert state['code_sha256'] == sources()
    with torch.no_grad():
        for role, field in [('static', r.bundle.static), ('dynamic', r.bundle.dynamic)]:
            for key, attr in ATTRS.items():
                getattr(field, attr).copy_(state['model']['native'][role][key].to('cuda'))
        r.bundle.env.load_state_dict(state['model']['environment'], strict=True)
        m.extra.load_state_dict(state['model']['extra'], strict=True)
    r.bundle.step = 15000
    del state
    for param in m.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        render_native(r, data, packets, 'added5k')
    write(ROOT / 'native_complete.json', dict(status='COMPLETE', renders=756, training_updates=0,
          peak_reserved_bytes=torch.cuda.max_memory_reserved(), parent_sha256=r.checkpoint_sha256,
          added5k_inference_sha256=sha(checkpoint), source_sha256=sha(__file__)))


if __name__ == '__main__':
    main()
