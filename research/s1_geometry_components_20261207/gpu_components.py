"""只读原生诊断：深度、SH0、背景/实例与完整遮挡贡献。"""
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/_wsjob/S1_geometry_components_20261207')
OLD = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
PREV = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')
sys.path.insert(0, str(OLD / 'ops'))
from fs_common import load, write, sha, ATTRS, ACTOR_IDS


def png(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
        if x.ndim == 3:
            x = x.transpose(1, 2, 0)
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    Image.fromarray(np.rint(np.clip(x, 0, 1) * 255).astype('uint8')).save(path)


def array(x):
    return x.detach().cpu().numpy()


def fields(path, result, scale, **extra):
    rgb, feature, z, alpha, var = result[:5]
    np.savez_compressed(path, alpha=array(alpha[0]), expected_depth_m=array(z[0] / alpha[0].clamp_min(1e-6) / scale),
                        depth_std_m=array(var[0].clamp_min(0).sqrt() / scale),
                        raw_rgb=array(rgb), **extra)


def export_geometry(out, r, cam, s, d):
    from components import rotation
    # Camera-relative, metric coordinates: right, down, forward. No centering or
    # artistic stretching of ellipsoids; sigma is the native covariance std.
    R = cam.c2w[:3, :3]
    for role, st in [('static', s), ('dynamic', d)]:
        xyz = (st['means3D'] - cam.camera_center) @ R / r.scale
        pixels = xyz @ xyz.new_tensor([[cam.fx, 0., 0.], [0., cam.fy, 0.], [cam.cx, cam.cy, 1.]])
        uv = pixels[:, :2] / pixels[:, 2:3].clamp_min(1e-6)
        sigma = st['scales'] / r.scale
        mask = st['mask'] & (xyz[:, 2] > .5) & (xyz[:, 2] < 70) & (st['opacities'][:, 0] > .01)
        # Include centers just outside the image, as their footprint can enter it.
        mask &= (uv[:, 0] > -80) & (uv[:, 0] < cam.image_width + 80) & (uv[:, 1] > -80) & (uv[:, 1] < cam.image_height + 80)
        ids = mask.nonzero()[:, 0]
        tags = st['features'][:, 4:4 + 1 + len(ACTOR_IDS)].argmax(1)
        roster = xyz.new_tensor([0] + list(ACTOR_IDS)).long()
        axes = R.T[None] @ rotation(st['rotations'][ids])
        np.savez_compressed(out / f'geometry_{cam.raw:03}_{role}.npz', row_id=array(ids), xyz_camera_m=array(xyz[ids]),
                            sigma_m=array(sigma[ids]), axes_camera=array(axes), opacity=array(st['opacities'][ids, 0]),
                            owner=array(roster[tags[ids]]), rgb=array(st['colors_precomp'][ids]), uv=array(uv[ids]),
                            selection='active frustum centers + 80px margin; not visibility-weighted',
                            K=np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]]))


def render_model(r, backend, packets):
    import torch
    from gaussian_renderer import merge_kwargs
    out = ROOT / backend
    out.mkdir(exist_ok=False)
    rows = []
    passes = 0
    for p in packets:
        spec = p['cameras'][0]
        raw, case = p['raw'], p['case']
        cam = r.camera(raw, np.array(spec['K']), np.array(spec['T_source_world_from_camera']),
                       spec['width'], spec['height'], spec['model_timestamp'])
        stem = f'{raw:03}_{case}'
        s, d = r.bundle.states(cam)
        merged = merge_kwargs(s, d)
        full = r.bundle._pass(cam, merged); passes += 1
        env = r.bundle.env(cam.get_world_directions(False).permute(1, 2, 0)).permute(2, 0, 1)
        full_rgb = full[0] + (1 - full[3]) * env
        png(out / f'{stem}_full.png', full_rgb)
        png(out / f'{stem}_environment.png', (1 - full[3]) * env)
        old = PREV / backend / f'{stem}_CAM_FRONT.png'
        diff = abs(np.array(Image.open(old)).astype('int16') - np.array(Image.open(out / f'{stem}_full.png')).astype('int16'))
        assert diff.max() == 0, (backend, stem, diff.max())
        fields(out / f'{stem}_full.npz', full, r.scale, environment=array(env),
               K=np.array(spec['K']), T_source_world_from_camera=np.array(spec['T_source_world_from_camera']))
        # Real SH0: remove all higher SH bands; preserve geometry, opacity,
        # shadow factor, original environment and every sorting/mask decision.
        degrees = r.bundle.static.active_sh_degree, r.bundle.dynamic.active_sh_degree
        try:
            r.bundle.static.active_sh_degree = r.bundle.dynamic.active_sh_degree = 0
            ss, dd = r.bundle.states(cam)
            for orig, sh0 in [(s, ss), (d, dd)]:
                for name in ['means3D', 'scales', 'rotations', 'opacities', 'mask', 'features']:
                    assert torch.equal(orig[name], sh0[name]), name
            dc = r.bundle._pass(cam, merge_kwargs(ss, dd)); passes += 1
        finally:
            r.bundle.static.active_sh_degree, r.bundle.dynamic.active_sh_degree = degrees
        assert torch.equal(full[3], dc[3]) and torch.equal(full[2], dc[2])
        png(out / f'{stem}_sh0.png', dc[0] + (1 - dc[3]) * env)
        row = dict(raw=raw, case=case, backend=backend, full_replay_max_gray=int(diff.max()),
                   sh0_mae_gray=float((full_rgb - (dc[0] + (1-dc[3])*env)).abs().mean()*255),
                   sh0_alpha_depth_equal=True, instances=[])
        if case == 'yaw+0':
            export_geometry(out, r, cam, s, d)
            pp, qq, available = r.bundle.bank.pose(cam.timestamp)
            pose_rows = []
            for aid, j in r.bundle.bank.index.items():
                pose_rows.append(dict(actor=int(aid), available=bool(available[j]),
                    centre_camera_m=array((pp[j]-cam.camera_center) @ cam.c2w[:3, :3] / r.scale).tolist(),
                    half_dims_m=array(r.bundle.bank.half_dims[j] / r.scale).tolist()))
            write(out / f'actors_{raw:03}.json', pose_rows)
        # A genuine static-only scene, with the same shadow illumination.
        static = r.bundle._pass(cam, s); passes += 1
        png(out / f'{stem}_static_only.png', static[0] + (1-static[3])*env)
        fields(out / f'{stem}_static_only.npz', static, r.scale)
        colors = merged['colors_precomp']
        ns = len(s['means3D'])
        select_static = torch.arange(len(colors), device='cuda') < ns
        cs = r.bundle._pass(cam, dict(merged, colors_precomp=colors * select_static[:, None])); passes += 1
        png(out / f'{stem}_static_contribution.png', cs[0])
        png(out / f'{stem}_all_dynamic_contribution.png', full[0] - cs[0])
        reconstructed = cs[0].clone()
        # Every visible actor gets an independent pass. Select the requested
        # nearest white car after reviewing labeled native-pose thumbnails.
        tags = d['features'][:, 4:4+1+len(ACTOR_IDS)].argmax(1)
        for aid in ACTOR_IDS:
            mask = tags == list(ACTOR_IDS).index(aid) + 1
            if not (mask & d['mask']).any():
                continue
            sub = dict(d, mask=d['mask'] & mask)
            isolated = r.bundle._pass(cam, sub); passes += 1
            count = int((isolated[3] > .05).sum())
            if count < 30:
                continue
            a = isolated[3][0]
            alpha_np = array(a)
            yy, xx = np.nonzero(alpha_np > .05)
            bbox = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
            png(out / f'{stem}_actor{aid}_only.png', isolated[0] + (1-isolated[3])*.18)
            png(out / f'{stem}_actor{aid}_alpha.png', isolated[3])
            fields(out / f'{stem}_actor{aid}_only.npz', isolated, r.scale)
            # Same complete scene; zero every other RGB while retaining its
            # opacity. Alpha-T owner features are exact visible coverage.
            mask_all = torch.cat((torch.zeros(ns, dtype=torch.bool, device='cuda'), mask))
            contribution = r.bundle._pass(cam, dict(merged, colors_precomp=colors*mask_all[:, None])); passes += 1
            reconstructed += contribution[0]
            png(out / f'{stem}_actor{aid}_contribution.png', contribution[0])
            coverage = full[1][4+list(ACTOR_IDS).index(aid)+1]
            np.savez_compressed(out / f'{stem}_actor{aid}_coverage.npz', alphaT=array(coverage))
            m = a > .1
            leakage = cs[0][:, m].mean()*255 if m.any() else a.sum()*0
            row['instances'].append(dict(actor=aid, pixels_alpha05=count, bbox=bbox,
                sh0_roi_mae_gray=float((full[0]-dc[0])[:,m].abs().mean()*255),
                background_contribution_in_independent_silhouette_gray=float(leakage)))
        # Very small skipped actors can leave tiny residual; preserve it as an
        # explicit remainder, rather than falsely declaring RGB additivity.
        remainder = full[0] - reconstructed
        png(out / f'{stem}_other_remainder.png', remainder)
        row['unexported_actor_residual_max'] = float(remainder.abs().max())
        row['unexported_actor_residual_mean'] = float(remainder.abs().mean())
        rows.append(row)
        write(ROOT / 'state.json', dict(phase='READ_ONLY_GPU_'+backend, images_done=len(rows), raster_passes=passes,
                                       optimizer_updates=0, updated_unix=time.time()))
        print('DONE', backend, stem, len(row['instances']), flush=True)
    write(out / 'metrics.json', dict(rows=rows, raster_passes=passes, optimizer_updates=0,
        shape_export='true native covariance sigma and orientation in reference camera metric frame',
        sh0='both native static/dynamic active degree zero, unchanged environment and shadow',
        independent='other Gaussians removed', contribution='all original opacity and geometry retained, other RGB zero'))
    return passes


def main():
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.4)
    from native_runtime import Runtime
    from fs_model import FullScene
    from fs_checkpoint import sources
    original_array = np.array
    def bounded(value, *args, **kwargs):
        if isinstance(value, Image.Image) and value.mode == 'RGB' and not args and 'dtype' not in kwargs:
            return original_array(value, dtype=np.float32, **kwargs)
        return original_array(value, *args, **kwargs)
    start = time.time()
    with patch.object(np, 'array', bounded):
        r = Runtime(ROOT / 'native_runtime')
    for o in [r.bundle.static.optimizer, r.bundle.dynamic.optimizer, r.bundle.bank.optimizer, r.bundle.env.optimizer]:
        o.state.clear()
    for model in [r.bundle.static, r.bundle.dynamic]:
        for attr in ATTRS.values():
            getattr(model, attr).requires_grad_(False)
    packets = [p for p in load(PREV / 'packets.json')['packets']
               if p['raw'] in [119, 194] and p['case'] in ['yaw+0', 'lat-1', 'lat+1']]
    assert len(packets) == 6
    write(ROOT / 'packets.json', packets)
    with torch.no_grad():
        passes = render_model(r, 's1', packets)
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
    del state
    r.bundle.step = 15000
    with torch.no_grad():
        passes += render_model(r, 'added5k', packets)
    write(ROOT / 'gpu_complete.json', dict(status='READ_ONLY_DIAGNOSTICS_COMPLETE', raster_passes=passes,
        seconds=time.time()-start, training_updates=0, diffusion_calls=0, policy_calls=0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), parent_sha256=r.checkpoint_sha256,
        added5k_sha256=sha(checkpoint), source_sha256=sha(__file__)))


if __name__ == '__main__':
    main()
