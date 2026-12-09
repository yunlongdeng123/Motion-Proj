"""Verify camera exposure data and freeze the original temporal split on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


JOB_ROOT = Path('/root/autodl-tmp/_wsjob')
PREPARED = JOB_ROOT / 'S1_full_scene_retrain_20261206/prepared'
MULTIVIEW = JOB_ROOT / 's1_multiview_a9_20261204'
ORIGINAL = JOB_ROOT / 'shadow_takeover_20261201'
ISOLATED = JOB_ROOT / 'S1_front3_10k_20261209'
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
FIELDS = ('image', 'instance', 'semantic', 'depth', 'valid')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as source:
        hasher = hashlib.sha256()
        for block in iter(lambda: source.read(1 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index_views(rows):
    index = {(row['raw'], row['camera']): row for row in rows}
    expected = {(raw, camera) for raw in range(199) for camera in CAMERAS}
    require(len(rows) == len(expected) and set(index) == expected,
            'Expected exactly one observation per (raw, camera)')
    return index


def rotation_valid(matrix):
    return (np.isfinite(matrix).all() and np.array_equal(matrix[3], [0, 0, 0, 1])
            and np.max(abs(matrix[:3, :3].T @ matrix[:3, :3] - np.eye(3))) < 1e-6
            and abs(np.linalg.det(matrix[:3, :3]) - 1) < 1e-6)


def validate_view(row, original_row, calibration, actors, mask_ids, file_hashes, first_frame_timestamp):
    key = (row['raw'], row['camera'])
    size = (row['H'], row['W'])
    require(size == (320, 480), f'{key}: incorrect image dimensions')
    k = np.asarray(row['K'])
    source_pose = np.asarray(row['T_source_world_from_camera'])
    ego_pose = np.asarray(row['T_world_from_ego_exposure'])
    require(np.array_equal(source_pose, original_row['T_world_from_camera']),
            f'{key}: source-world pose differs from rectified image/label extractor')
    require(np.array_equal(k, original_row['K']) and np.array_equal(k, calibration['K']),
            f'{key}: intrinsics differ from rectifier')
    require(k[0, 0] > 0 and k[1, 1] > 0 and np.array_equal(k[2], [0, 0, 1]),
            f'{key}: invalid rectified intrinsics')
    require(rotation_valid(source_pose) and rotation_valid(ego_pose),
            f'{key}: invalid exposure rotation')
    require(np.max(abs(ego_pose @ calibration['T_ego_from_camera'] - source_pose)) < 1e-9,
            f'{key}: exposure ego pose and camera extrinsic do not compose')
    for field in ('frame_timestamp_us', 'timestamp_s', 'model_timestamp', 'shutter_s'):
        require(np.isfinite(row[field]) and row[field] == original_row[field],
                f'{key}: invalid {field} or disagreement with source')
    measured_offset_ms = (row['timestamp_s'] - row['frame_timestamp_us'] * 1e-6) * 1000
    model_exposure_time = -1.98 + (row['timestamp_s'] - first_frame_timestamp) * .2
    require(row['shutter_s'] > 0 and abs(measured_offset_ms - row['exposure_offset_ms']) < 1e-6
            and abs(row['model_timestamp'] - model_exposure_time) < 1e-9,
            f'{key}: invalid exposure shutter or physical exposure-clock mapping')

    paths = {field: Path(row[field]) for field in FIELDS}
    require(set(row['input_sha256']) == set(FIELDS), f'{key}: incomplete input digests')
    for field, path in paths.items():
        if path not in file_hashes:
            file_hashes[path] = digest(path)
        require(file_hashes[path] == row['input_sha256'][field], f'{key}: changed {field}')
    require(file_hashes[paths['image']] == original_row['sha256'] == row['sha256'],
            f'{key}: rectified RGB differs from frozen image')

    with Image.open(paths['image']) as source:
        image = np.array(source.convert('RGB'))
    with Image.open(paths['instance']) as source:
        instance = np.array(source)
    with Image.open(paths['valid']) as source:
        valid = np.array(source)
    semantic = np.load(paths['semantic'], allow_pickle=False)
    with np.load(paths['depth'], allow_pickle=False) as source:
        depth = source['depth']
    require(image.shape == (*size, 3) and all(array.shape == size for array in
            (instance, valid, semantic, depth)), f'{key}: misaligned input raster sizes')
    instance_ids = set(np.unique(instance).tolist())
    semantic_ids = set(np.unique(semantic).tolist())
    require(instance.dtype == np.uint8 and instance_ids <= (mask_ids | {0, 255}),
            f'{key}: invalid instance labels {sorted(instance_ids)}')
    require(semantic.dtype.kind in 'iu' and semantic_ids <= (set(range(19)) | {255}),
            f'{key}: expected Cityscapes train IDs')
    require(valid.dtype == np.uint8 and set(np.unique(valid).tolist()) <= {0, 255},
            f'{key}: expected a binary lens-valid mask')
    require(depth.dtype == np.float32 and np.isfinite(depth).all() and depth.min() >= 0
            and depth.max() < 90, f'{key}: invalid sparse optical depth')
    require((depth > 0).any(), f'{key}: missing static optical depth')
    lens = valid > 0
    return {
        'valid_pixels': int(lens.sum()),
        'void_instance_pixels': int(((instance == 255) & lens).sum()),
        'unmodeled_registered_instance_pixels': int(((instance != 255) & lens & ~np.isin(instance, [0] + actors)).sum()),
        'void_semantic_pixels': int(((semantic == 255) & lens).sum()),
        'sky_pixels': int(((semantic == 10) & (instance == 0) & lens).sum()),
        'known_actor_pixels': int((np.isin(instance, actors) & lens).sum()),
        'static_depth_pixels': int(((depth > 0) & (semantic <= 9) & (instance == 0) & lens).sum()),
        'actor_ids': sorted(instance_ids - {0, 255}),
        'unmodeled_registered_actor_ids': sorted(instance_ids - set(actors) - {0, 255}),
    }


def verify_front_caches(original, config, fit):
    timeline = original / 'inputs/explicit_timeline.json'
    frames = read(timeline)['frames']
    require([frame['raw'] for frame in frames] == list(range(199)),
            'Frozen original training camera timeline is incomplete')
    require(config['long_focus'] is True and config['is_fisheye'] is False
            and config.get('camera_indices') in (None, [0]) and config['testhold'] == 5,
            'Frozen original loader is not the expected baseline single-front-camera setup')
    for frame in frames:
        raw, name = frame['raw'], frame['id']
        paths = [original / 'inputs' / directory / f'{name}.png' for directory in
                 ('image/image_0', 'sky/sky_0', 'mask/mask_0/Annotations',
                  'dynamic_image/dynamic_image_0', 'dynamic_masks/dynamic_mask_0')]
        paths.append(original / 'cache' / f'camera_{raw:03d}.npz')
        if raw in fit:
            paths.extend([original / 'cache' / name for name in
                          (f'road_target_{raw:03d}.npz', f'shadow_targets/{raw:03d}.npz',
                           f'shadow_domains/{raw:03d}.npz')])
        for path in paths:
            require(path.is_file() and path.stat().st_size > 0, f'Missing original FRONT input {path}')
    return {'timeline_sha256': digest(timeline), 'native_front_rows': len(frames),
            'road_and_shadow_cache_fitting_raws_each': len(fit),
            'road_and_shadow_cache_coordinates': 'original CAM_FRONT pixels'}


def verify_isolated_inputs(original, isolated):
    shared_cache = isolated / 'cache'
    require(shared_cache.is_symlink() and shared_cache.resolve(strict=True) == (original / 'cache').resolve(strict=True),
            'The isolated scene cache does not resolve to the intended frozen original directory')
    original_inputs = original / 'inputs'
    copied_inputs = isolated / 'inputs'
    require(not copied_inputs.is_symlink() and copied_inputs.resolve(strict=True) != original_inputs.resolve(strict=True),
            'The writable scene inputs must be a separate directory')
    expected, staged = set(path.name for path in original_inputs.iterdir()), set(path.name for path in copied_inputs.iterdir())
    require(expected == staged, 'Isolated inputs do not contain the same initialization entries')
    shared = {}
    copies = {}
    for name in sorted(expected):
        source, target = original_inputs / name, copied_inputs / name
        if source.is_symlink():
            require(target.is_symlink() and target.resolve(strict=True) == source.resolve(strict=True),
                    f'Incorrect frozen input link {target}')
            shared[name] = str(target.resolve())
        else:
            require(target.is_file() and not target.is_symlink() and not source.samefile(target),
                    f'Writable input must be a separate regular file {target}')
            copies[name] = digest(target)
            require(copies[name] == digest(source), f'Isolated initialization changed {target}')
    evidence = {}
    for name in ('actor_roster.json', 'shadow_evidence.json'):
        source, target = (root / 'evidence' / name for root in (original, isolated))
        require(target.is_file() and not target.is_symlink() and not source.samefile(target),
                f'Writable evidence must be a separate regular file {target}')
        evidence[name] = digest(target)
        require(evidence[name] == digest(source), f'Isolated evidence changed {target}')
    return {'isolated_root': str(isolated), 'frozen_cache_link': str(shared_cache.resolve()),
            'frozen_input_symlinks': shared, 'isolated_input_bytes_sha256': copies,
            'isolated_evidence_bytes_sha256': evidence}


def audit(prepared, original, multiview, isolated):
    views_path = prepared / 'views.json'
    ready = read(prepared / 'ready.json')
    views_sha = digest(views_path)
    require(ready['status'] == 'CPU_INPUTS_VERIFIED' and views_sha == ready['views_sha256'],
            'Prepared views do not match their prior CPU verification seal')
    source_views = multiview / 'data/views.json'
    rows = index_views(read(views_path))
    native_rows = index_views(read(source_views))
    calibration_path = multiview / 'data/calibration.json'
    calibration = read(calibration_path)
    config_path = original / 'config_C.json'
    config = read(config_path)
    actor_roster_path = Path(config['editable_root']) / 'actor_roster.json'
    roster = {int(key): track for key, track in read(actor_roster_path).items()}
    mask_map_path = multiview / 'evidence/actor_map.json'
    mask_map = {entry['actor_id']: entry['track_id'] for entry in read(mask_map_path)['actors']}
    actors = config['dynamic_actor_ids']
    require(roster == mask_map and set(actors) <= set(roster),
            'Rectified-view mask IDs disagree with S1 canonical Waymo tracks')
    fit = [raw for raw in range(199) if raw % 5 != 4]
    holdout = [raw for raw in range(199) if raw % 5 == 4]
    front = verify_front_caches(original, config, set(fit))
    isolated_inputs = verify_isolated_inputs(original, isolated)
    first_frame_timestamp = rows[0, CAMERAS[0]]['frame_timestamp_us'] * 1e-6
    hashes = {}
    samples = {}
    totals = {}
    nominal_vs_exposure_rounding = {camera: {} for camera in CAMERAS}
    for key, row in rows.items():
        raw, camera = key
        record = validate_view(row, native_rows[key], calibration[camera], actors, set(mask_map), hashes,
                               first_frame_timestamp)
        offset = str(round((row['model_timestamp'] + 1.98) / .02) - raw)
        rounding = nominal_vs_exposure_rounding[camera]
        rounding[offset] = rounding.get(offset, 0) + 1
        split = 'fit' if raw in fit else 'holdout'
        total = totals.setdefault(camera, {}).setdefault(split, {'views': 0})
        total['views'] += 1
        for field, value in record.items():
            if field.endswith('_pixels'):
                total[field] = total.get(field, 0) + value
        if raw in (119, 170):
            samples.setdefault(str(raw), {})[camera] = {
                **record, 'split': split, 'model_exposure_timestamp': row['model_timestamp'],
                'exposure_offset_ms': row['exposure_offset_ms'], 'shutter_s': row['shutter_s'],
            }
    return {
        'status': 'FRONT3_CPU_INPUTS_VERIFIED', 'view_count': len(rows),
        'fit_raw': fit, 'holdout_raw': holdout, 'fitting_views': 480, 'heldout_views': 117,
        'source_views': str(views_path), 'source_views_sha256': views_sha,
        'undistortion_calibration_sha256': digest(calibration_path),
        'underlying_exposure_views_sha256': digest(source_views),
        'original_config_sha256': digest(config_path), 'original_actor_roster_sha256': digest(actor_roster_path),
        'mask_actor_map_sha256': digest(mask_map_path),
        'original_actor_ids_matched_to_mask_waymo_track': {actor: roster[actor] for actor in actors},
        'file_references_verified': len(rows) * len(FIELDS), 'unique_files_hashed': len(hashes),
        'original_front': front, 'isolated_inputs': isolated_inputs,
        'per_camera': totals, 'sample_rows': samples,
        'rounded_exposure_clock_minus_source_raw': nominal_vs_exposure_rounding,
        'raw_clock_convention': 'use explicit raw for split, identity and cache lookup and model_timestamp for exposure-time projection',
        'coordinate_convention': 'source-world rectified exposure camera, source LiDAR optical z in metres',
        'depth_mask_convention': '0 missing, positive static optical z; convert metres to original S1 normalized units at training adapter',
        'instance_mask_convention': '0 background, registered ID (may be unmodeled), or 255 unregistered; projection from padded exposure-aligned GT boxes',
        'training_supported_instance_ids': [0] + actors,
        'semantic_mask_convention': 'Cityscapes IDs, sky=10, void=255',
        'training_updates': 0, 'gpu_used': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    parser.add_argument('--multiview', type=Path, default=MULTIVIEW)
    parser.add_argument('--isolated', type=Path, default=ISOLATED)
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    result = json.dumps(audit(options.prepared, options.original, options.multiview, options.isolated),
                        indent=2, allow_nan=False)
    if options.output is None:
        print(result)
    else:
        with options.output.open('x', encoding='utf-8') as target:
            target.write(result + '\n')


if __name__ == '__main__':
    main()
