"""Read-only native Gaussian attribution of the scene-065 raw039 left-view occlusion."""

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw


CASES = ((39, 'CAM_FRONT_LEFT'), (39, 'CAM_FRONT_RIGHT'),
         (119, 'CAM_FRONT_LEFT'), (119, 'CAM_FRONT_RIGHT'))
BOXES = {'central': (140, 90, 278, 183), 'road': (150, 205, 300, 245), 'sky': (25, 0, 125, 40)}
FORMAL = {5000: ('formal_2k_to_5k', 'formal_5k_review'),
          10000: ('formal_5k_to_10k', 'formal_10k_review')}
FEATURE_CHANNELS = 24


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def seal(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_runtime(train_root, folder):
    """Keep loader transform, scratch state and evidence writes out of the training root."""
    private = folder / 'source'
    private.mkdir()
    shutil.copytree(train_root / 'code', private / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('base_code', 'engine', 'cache'):
        (private / name).symlink_to((train_root / name).resolve(strict=True), target_is_directory=True)
    for name in ('config_C.json', 'protocol.json'):
        shutil.copyfile(train_root / name, private / name)
    (private / 'evidence').mkdir()
    shutil.copyfile(train_root / 'evidence/shadow_evidence.json', private / 'evidence/shadow_evidence.json')
    inputs = folder / 'inputs'
    inputs.mkdir()
    config = read(private / 'config_C.json')
    original_inputs = Path(config['source_path'])
    for item in original_inputs.iterdir():
        if item.name != 'transform_matrix.txt':
            (inputs / item.name).symlink_to(item, target_is_directory=item.is_dir())
    sys.path[:0] = [str(private / 'code'), str(train_root / 'review')]
    train = importlib.import_module('train')
    scene = importlib.import_module('scene')
    loader = scene.readWaymoInfo_add
    transform = np.loadtxt(original_inputs / 'transform_matrix.txt')

    def isolated_loader(args):
        options = deepcopy(args)
        options.source_path = str(inputs)
        result = loader(options)
        require(np.allclose(np.loadtxt(inputs / 'transform_matrix.txt'), transform, atol=1e-7, rtol=0),
                'Private loader normalization differs from the verified checkpoint scene')
        return result

    require(train.ROOT == private, 'Native restoration did not import the private source copy')
    return train, patch.object(scene, 'readWaymoInfo_add', isolated_loader), transform


def restore(train_root, step, folder):
    state = read(train_root / 'state.json')
    contract = train_root / 'checks/front3_contract.json'
    require(sha(contract) == state['contract_sha256'], 'Unexpected formal contract SHA-256')
    train_name, review_name = FORMAL[step]
    checkpoint = Path(state['stages'][train_name]['checkpoint']).resolve(strict=True)
    review = Path(state['stages'][review_name]['delivery']).resolve(strict=True).parent
    require(checkpoint.is_relative_to(train_root / 'runs') and review.is_relative_to(train_root / 'runs'),
            'Source checkpoint or reviewed PNG path escaped the historical run')
    receipt = read(checkpoint.with_suffix('.pt.json'))
    checkpoint_sha = sha(checkpoint)
    require(receipt['step'] == step and receipt['sha256'] == checkpoint_sha, 'Invalid formal checkpoint')
    review_evidence = read(review / 'metrics.json')
    query_path = train_root / 'review/original_camera_queries.json'
    require(review_evidence['checkpoint_sha256'] == checkpoint_sha
            and review_evidence['queries_sha256'] == sha(query_path), 'Mismatched formal review')
    metadata = {(row['raw'], row['camera']): row for row in review_evidence['probes']}
    queries = {(row['raw'], row['camera']): row for row in read(query_path)}
    train, isolated, transform = frozen_runtime(train_root, folder)
    setup = folder / 'setup'
    setup.mkdir()
    cli = SimpleNamespace(method='SH', phase='formal', until=step, output=str(setup), resume=str(checkpoint),
                          shared=False, min_seconds=0, shadow_geometry='R', shadow_objective='domain',
                          evaluate_only=True, full_interface=False, checkpoint_only=True)
    with isolated:
        _, bundle, _, counters, origin, restored, _ = train.setup(cli, setup, write_restore_probe=False)
    require(restored == step and counters['optimizer_updates'] == step and not counters['smoke'],
            'Strict formal restore observed unexpected training counters')
    for model in (bundle.static, bundle.dynamic):
        model.optimizer.state.clear()
    bundle.set_step(step)
    return bundle, transform, review, queries, metadata, {
        'step': step, 'checkpoint_sha256': checkpoint_sha, 'contract_sha256': sha(contract),
        'checkpoint': str(checkpoint), 'origin': origin, 'optimizer_updates_added': 0,
    }


def array(tensor):
    return tensor.detach().cpu().numpy()


def uint8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def summarize(value):
    return dict(p10=float(np.quantile(value, .10)), median=float(np.median(value)),
                p90=float(np.quantile(value, .90))) if value.size else None


def regions(valid, semantic):
    result = {}
    for name, (x0, y0, x1, y1) in BOXES.items():
        inside = np.zeros_like(valid)
        inside[y0:y1, x0:x1] = True
        result[name] = inside & valid
    result['central_semantic_sky'] = result['central'] & (semantic == 10)
    result['central_semantic_nonsky'] = result['central'] & (semantic < 19) & (semantic != 10)
    return {name: mask for name, mask in result.items() if mask.sum() >= 16}


def panel(path, items):
    width, height = 480, 344
    columns = min(3, len(items))
    canvas = Image.new('RGB', (width * columns, height * ((len(items) + columns - 1) // columns)), '#10202e')
    label = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = BOXES['central']
    for i, (name, picture) in enumerate(items):
        x, y = width * (i % columns), height * (i // columns)
        canvas.paste(Image.fromarray(picture), (x, y + 24))
        label.text((x + 8, y + 6), name, fill='#e7f0fa')
        label.rectangle((x + x0, y + 24 + y0, x + x1 - 1, y + 24 + y1 - 1), outline='#ffce72', width=1)
    canvas.save(path)


def exact_mass(bundle, cam, state, masks, expected_rgb, expected_alpha):
    """Feature gradient measures native per-row mean alpha×T with fixed geometry."""
    import torch
    from pair_render import raster

    weights = np.zeros((FEATURE_CHANNELS, *next(iter(masks.values())).shape), dtype=np.float32)
    for i, mask in enumerate(masks.values()):
        weights[i, mask] = 1 / mask.sum()
    leaves = state['means3D'].new_zeros((len(state['means3D']), FEATURE_CHANNELS), requires_grad=True)
    with torch.enable_grad():
        rgb, features, _, _ = raster(cam, bundle.args, bundle.static.active_sh_degree,
                                     dict(state, features=leaves), False)
        color_error = float((rgb.detach() - expected_rgb).abs().max())
        require(color_error <= 3e-5, f'Feature attribution changed native rasterization: {color_error}')
        mass = torch.autograd.grad((features * torch.from_numpy(weights).to(features.device)).sum(), leaves)[0]
    mass = array(mass[:, :len(masks)]).copy()
    require(np.isfinite(mass).all() and mass.min() >= -1e-8, 'Nonfinite or negative visibility attribution')
    alpha_error = max(abs(float(mass[:, i].sum(dtype=np.float64)) - float(expected_alpha[mask].mean()))
                      for i, mask in enumerate(masks.values()))
    require(alpha_error <= 2e-5, f'Gaussian visibility mass does not sum to native alpha: {alpha_error}')
    return mass, {'maximum_native_color_error': color_error, 'maximum_roi_alpha_mass_error': alpha_error}


def describe_rows(bundle, cam, state, count_static, order, mass, row_xyz, depth, sigma, owners):
    import torch
    ids = torch.as_tensor(order, device=state['means3D'].device, dtype=torch.long)
    rgba = array(state['colors_precomp'][ids])
    opacity = array(state['opacities'][ids, 0])
    means = np.c_[row_xyz[order], np.ones(len(order))]
    world = (means @ np.linalg.inv(bundle.bank.transform).T)[:, :3]
    clip = means @ array(cam.full_proj_transform)
    uv = (clip[:, :2] / clip[:, 3:4] + 1) * np.array([cam.image_width / 2, cam.image_height / 2]) - .5
    receivers = set(array(bundle.receivers).tolist())
    result = []
    for rank, row in enumerate(order):
        model = bundle.static if row < count_static else bundle.dynamic
        local = int(row if row < count_static else row - count_static)
        result.append(dict(rank=rank + 1, merged_row=int(row), model_row=local,
                           research_uid=int(model.research_uid[local]), birth_step=int(model.abc_birth[local]),
                           lineage=int(model._sgcm_lineage_ids[local]), owner=int(owners[row]),
                           mean_alpha_t=float(mass[row]), camera_depth_m=float(depth[row]),
                           sigma_max_m=float(sigma[row]), opacity=float(opacity[rank]),
                           receives_shadow=int(row) in receivers,
                           source_world_xyz_m=world[rank].tolist(), pixel_xy=uv[rank].tolist(),
                           native_sh_rgb=rgba[rank].tolist()))
    return result


def run_case(bundle, cam, row, golden, expected, folder, case):
    import torch
    from gaussian_renderer import merge_kwargs

    raw, camera = case
    with Image.open(row['valid']) as im:
        valid = np.array(im) > 0
    semantic = np.load(row['semantic'], allow_pickle=False)
    with np.load(row['depth'], allow_pickle=False) as lidar:
        lidar_depth = lidar['depth']
    masks = regions(valid, semantic)
    gt = array(cam.original_image.permute(1, 2, 0))
    with torch.no_grad():
        base = bundle.render(cam, aux=False)
        static, dynamic = bundle.states(cam)
        state = merge_kwargs(static, dynamic)
        state = {key: value.detach() if torch.is_tensor(value) else value for key, value in state.items()}
    pred = array(base['render'].permute(1, 2, 0))
    alpha = array(base['alpha'][0])
    require(sha(golden) == expected['sha256'], f'Prior published image changed: {golden}')
    with Image.open(golden) as im:
        difference = np.abs(uint8(pred).astype(np.int16) - np.array(im.convert('RGB')).astype(np.int16))
    require(difference.max() <= 1, f'Restored native render differs from reviewed pixels: {case}')
    mass, controls = exact_mass(bundle, cam, state, masks, base['raw_rgb'], alpha)
    alpha_t = mass[:, list(masks).index('central')]
    ranked = np.argsort(-alpha_t, kind='stable')
    ranked = ranked[alpha_t[ranked] > 0]
    count_static = len(static['means3D'])
    require(count_static == len(bundle.static.get_xyz) and len(dynamic['means3D']) == len(bundle.dynamic.get_xyz),
            'Unexpected merged row layout for the verified SH/R configuration')
    owners = np.r_[np.zeros(count_static, dtype=np.int64), array(bundle.dynamic._actor_id)]
    row_xyz = array(state['means3D'])
    optical_z = (row_xyz @ array(cam.world_view_transform)[:3, 2] + float(cam.world_view_transform[3, 2])) / bundle.scale
    sigma = array(state['scales'].amax(1)) / bundle.scale
    row_depth_image = array(base['depth'][0]) / np.maximum(alpha, 1e-6) / bundle.scale
    parts = {'sky_environment_transmitted': array(((1 - base['alpha']) * base['env_rgb']).permute(1, 2, 0))}

    @torch.no_grad()
    def pass_state(changes):
        rgb, _, _, a, _, _, _ = bundle._pass(cam, dict(state, **changes))
        return rgb, a

    owner_groups = defaultdict(float)
    for owner in np.unique(owners):
        selector = owners == owner
        owner_groups[str(owner)] = float(alpha_t[selector].sum(dtype=np.float64))
    # Color interventions preserve all alpha and depth ordering for an additive decomposition.
    for name, selected in (('static_visible_rgb', owners == 0), ('dynamic_visible_rgb', owners != 0)):
        selection = torch.as_tensor(selected, device=base['raw_rgb'].device)
        rgb, _ = pass_state({'colors_precomp': state['colors_precomp'] * selection[:, None]})
        parts[name] = array(rgb.permute(1, 2, 0))
    component_error = float(np.max(np.abs(sum(parts.values()) - pred)))
    require(component_error <= 4e-5, f'Visible layer RGB does not reconstruct native RGB: {component_error}')

    stats = {}
    for i, (name, mask) in enumerate(masks.items()):
        measured = lidar_depth[mask & (lidar_depth > 0)]
        stats[name] = dict(pixels=int(mask.sum()), gaussian_alpha=float(alpha[mask].mean()),
                           environment_transmittance=float((1 - alpha[mask]).mean()),
                           visible_static_mass=float(mass[owners == 0, i].sum(dtype=np.float64)),
                           visible_actor_mass=float(mass[owners != 0, i].sum(dtype=np.float64)),
                           rendered_depth_m=summarize(row_depth_image[mask & (alpha > .25)]),
                           sparse_static_lidar_depth_m=summarize(measured), sparse_static_lidar_pixels=int(measured.size),
                           base_rgb_mae_gray=float(np.abs(uint8(pred)[mask].astype(float) - uint8(gt)[mask]).mean()))

    groups = {'top_1': ranked[:1], 'top_8': ranked[:8], 'top_32': ranked[:32], 'top_64': ranked[:64]}
    groups['all_dynamic'] = np.flatnonzero(owners != 0)
    groups['static_nearer_than_5m'] = np.flatnonzero((owners == 0) & (optical_z > 0) & (optical_z < 5))
    groups['static_5_to_15m'] = np.flatnonzero((owners == 0) & (optical_z >= 5) & (optical_z < 15))
    groups['static_nearer_than_15m_sigma_at_least_0_3m'] = np.flatnonzero(
        (owners == 0) & (optical_z > 0) & (optical_z < 15) & (sigma >= .3))
    removed = {}
    shown = []
    tests = tuple(groups) if case == CASES[0] else ('top_8', 'top_32', 'all_dynamic')
    for name in tests:
        ids = groups[name]
        cull = state['mask'].clone()
        device_ids = torch.as_tensor(ids, device=cull.device)
        cull[device_ids] = False
        r, a = pass_state({'mask': cull})
        image = uint8(array((r + (1 - a) * base['env_rgb']).permute(1, 2, 0)))
        mean_changes = {}
        for tag, mask in masks.items():
            before = uint8(pred)[mask].astype(np.float32)
            after = image[mask].astype(np.float32)
            target = uint8(gt)[mask].astype(np.float32)
            mean_changes[tag] = dict(rgb_change_mae_gray=float(np.abs(before - after).mean()),
                                     mae_to_gt_gray=float(np.abs(after - target).mean()),
                                     mae_to_gt_delta_gray=float(np.abs(after - target).mean() - np.abs(before - target).mean()))
        removed[name] = dict(considered_rows=len(ids), active_rows=int(state['mask'][device_ids].sum()),
                             central_visible_mass_removed=float(alpha_t[ids].sum(dtype=np.float64)),
                             regions=mean_changes)
        if case == CASES[0] and name in ('top_8', 'top_32', 'top_64', 'all_dynamic', 'static_nearer_than_5m',
                                        'static_5_to_15m', 'static_nearer_than_15m_sigma_at_least_0_3m'):
            shown.append((name, image))
    if case == CASES[0]:
        with torch.no_grad():
            lit = bundle.render(cam, aux=False, shadow_override=False)['render']
        no_shadow = uint8(array(lit.permute(1, 2, 0)))
        removed['disable_shadow_only'] = {'central_rgb_change_mae_gray': float(
            np.abs(no_shadow[masks['central']].astype(float) - uint8(pred)[masks['central']]).mean())}
        shown.append(('disable_shadow_only', no_shadow))
        panel(folder / 'suppression.png', [('original', uint8(pred)), ('capture', uint8(gt)), *shown])

    depth_preview = np.clip(np.log1p(row_depth_image) / np.log1p(50), 0, 1)
    depth_preview[alpha <= .25] = 0
    panel(folder / 'components.png', [('original', uint8(pred)), ('capture', uint8(gt)),
          ('gaussian alpha', uint8(alpha)), ('static visible RGB', uint8(parts['static_visible_rgb'])),
          ('dynamic visible RGB', uint8(parts['dynamic_visible_rgb'])),
          ('environment visible RGB', uint8(parts['sky_environment_transmitted'])),
          ('expected Gaussian depth, log 0-50m', uint8(depth_preview))])
    result = dict(raw=raw, camera=camera, input_review_sha256=expected['sha256'],
                  max_8bit_replay_error=int(difference.max()), component_sum_max_error=component_error,
                  boxes_xyxy=BOXES, checks=controls, regions=stats, suppression=removed,
                  central_visible_mass_by_actor_or_static=owner_groups,
                  positive_rows=int(len(ranked)), top_32=describe_rows(bundle, cam, state, count_static,
                      ranked[:32], alpha_t, row_xyz, optical_z, sigma, owners))
    seal(folder / 'evidence.json', result)


def worker(root, output, step):
    import torch

    torch.set_num_threads(2)
    require(torch.cuda.is_available(), 'Native CUDA rasterizer requires the verified GPU runtime')
    output.mkdir(exist_ok=False)
    runtime = output / 'runtime'
    runtime.mkdir()
    bundle, transform, review, queries, metadata, source = restore(root, step, runtime)
    review_module = importlib.import_module('render_milestone')
    seal(output / 'restore.json', source)
    for case in CASES:
        raw, camera = case
        folder = output / f'{raw:03d}_{camera}'
        folder.mkdir()
        cam, _ = review_module.physical_camera(bundle, queries[case], transform)
        expected = metadata[case]
        run_case(bundle, cam, bundle.scene.inner.physical_views.rows[case],
                 review / expected['image'], expected, folder, case)
        print(json.dumps({'completed': str(folder)}), flush=True)
    paths = [file for folder in sorted(output.glob('???_CAM_*')) for file in sorted(folder.iterdir())]
    seal(output / 'manifest.json', dict(status='READ_ONLY_GPU_ATTRIBUTION_COMPLETE', **source,
         peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
         files=[dict(path=str(file.relative_to(output)), bytes=file.stat().st_size, sha256=sha(file)) for file in paths]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--step', choices=tuple(FORMAL), type=int, action='append')
    parser.add_argument('--gpu-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, output = args.train_root.resolve(strict=True), args.output.resolve()
    require(not output.is_relative_to(root), 'Diagnostic outputs must be outside the frozen training root')
    steps = args.step or [5000, 10000]
    if args.gpu_worker:
        require(len(steps) == 1, 'A GPU worker owns exactly one restored checkpoint')
        worker(root, output, steps[0])
        return
    output.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    for step in steps:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--train-root', str(root),
                        '--output', str(output / f'step_{step:06d}'), '--step', str(step), '--gpu-worker'],
                       env=env, check=True)


if __name__ == '__main__':
    main()
