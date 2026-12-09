"""Map frozen S1 initialization lineages to fused PLY and source LiDAR rows on CPU."""

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


ORIGINAL = Path(__file__).resolve().parents[2] / 'shadow_takeover_20261201'
CONTROLS = {394265: (429771, 110, 47292), 200913: (218998, 168, 45846)}


def read_cloud(path):
    vertices = PlyData.read(str(path))['vertex'].data
    xyz = np.column_stack([vertices[component] for component in 'xyz']).astype(np.float64)
    return vertices, xyz


def cpu_track_bank(root, settings):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root/'base_code'), str(root/'engine')]

    import torch
    from editable_models import TrackBank
    from omegaconf import OmegaConf

    def on_cpu(constructor):
        def construct(*args, **kwargs):
            if kwargs.get('device') == 'cuda':
                kwargs['device'] = 'cpu'
            return constructor(*args, **kwargs)
        return construct

    torch.set_num_threads(1)
    with patch.object(torch, 'tensor', on_cpu(torch.tensor)), patch.object(torch, 'zeros', on_cpu(torch.zeros)):
        bank = TrackBank(OmegaConf.create(settings))
    if torch.cuda.is_initialized() or any(value.device.type != 'cpu' for value in bank.state_dict().values()):
        raise RuntimeError('TrackBank must use only CPU tensors')
    return bank


def read_timeline(inputs):
    timeline = json.loads((inputs/'explicit_timeline.json').read_text())
    frames = timeline['frames']
    calib_ids = sorted(path.stem for path in (inputs/'calib').glob('*.txt'))
    if [row['id'] for row in frames] != calib_ids or [row['raw'] for row in frames] != list(range(len(calib_ids))):
        raise ValueError('Frozen timeline and calibration frame order disagree')
    if any(a['model_time'] >= b['model_time'] for a, b in zip(frames, frames[1:])):
        raise ValueError('Frozen model time is not strictly increasing')
    return timeline


def original_rows(root):
    config_path = root/'config_C.json'
    settings = json.loads(config_path.read_text())
    if settings['initialization'] or settings['random_init_point'] != 0 or not settings['including_dynamic']:
        raise ValueError('Unsupported frozen source initializer')
    inputs = Path(settings['source_path'])
    if inputs.resolve() != (root/'inputs').resolve():
        raise ValueError('Source path differs from the frozen S1 input directory')
    ply_path = inputs/'points3d.ply'
    vertices, world = read_cloud(ply_path)
    dynamic_paths = sorted(inputs.glob('points3d_dynamic_*.ply'))
    if [int(path.stem.rsplit('_', 1)[1]) for path in dynamic_paths] != settings['dynamic_actor_ids']:
        raise ValueError('Dynamic PLY actor roster differs from the frozen S1 config')
    dynamic = cKDTree(np.concatenate([read_cloud(path)[1] for path in dynamic_paths]))
    distance, _ = dynamic.query(world, k=1, eps=0, distance_upper_bound=.1, workers=1)
    loader_rows = np.flatnonzero(distance >= .1)

    bank = cpu_track_bank(root, settings)
    # Match waymo_loader2.py's affine transform and RoadStatic's boolean indexing.
    model = (np.pad(world[loader_rows], ((0, 0), (0, 1)), constant_values=1) @ bank.transform.T)[:, :3]
    reject = bank.reject_static(model)
    kept = loader_rows[~reject]

    init_receipt_path = root/'evidence'/'road_initialization_latest.json'
    init_receipt = json.loads(init_receipt_path.read_text())
    if len(kept) != init_receipt['original_static_kept'] or int(reject.sum()) != init_receipt['original_static_excluded']:
        raise ValueError('Reconstructed original static seed counts disagree with the frozen receipt')

    with np.load(root/'cache'/'road_map.npz') as archive:
        road = {key: archive[key] for key in ('xyz', 'normal', 'views', 'rmse_m', 'rgb')}
    eligible = np.flatnonzero((road['views'] >= 2) & (road['rmse_m'] < .12))
    candidates = eligible[np.linspace(0, len(eligible)-1, min(16384, len(eligible))).astype(int)]
    road_ids = candidates[~bank.reject_static(road['xyz'][candidates])]
    if len(road_ids) != init_receipt['observed_road_seeds'] or road_ids.tolist() != init_receipt['road_ids']:
        raise ValueError('Reconstructed road seed order disagrees with the frozen receipt')
    for lineage, (ply_row, _, _) in CONTROLS.items():
        if int(kept[lineage]) != ply_row:
            raise ValueError(f'Control lineage {lineage} did not reproduce PLY row {ply_row}')

    return inputs, vertices, world, kept, dynamic, bank, road, road_ids, {
        'config': str(config_path),
        'road_initialization_receipt': str(init_receipt_path),
        'fused_ply_rows': len(world),
        'retained_after_dynamic_ply_distance': len(loader_rows),
        'excluded_by_reliable_training_actor_boxes': int(reject.sum()),
        'retained_original_static': len(kept),
        'appended_measured_road': len(road_ids),
        'scale_model_per_meter': bank.scale,
    }


def lidar_source(inputs, frames, times, scan_cache, world, time):
    raw_index = int(np.argmin(np.abs(times - time)))
    if abs(times[raw_index] - time) > 1e-6:
        raise ValueError(f'PLY time {time} did not match the frozen frame timeline')
    frame = frames[raw_index]
    frame_id = frame['id']
    if frame_id not in scan_cache:
        pose = np.loadtxt(inputs/'pose'/f'{frame_id}.txt')
        cloud = np.fromfile(inputs/'velodyne'/f'{frame_id}.bin', dtype=np.float32).reshape(-1, 6)
        scan_cache[frame_id] = (np.linalg.inv(pose), cloud, cKDTree(cloud[:, :3]))
    inverse, cloud, tree = scan_cache[frame_id]
    local = (inverse @ np.r_[world, 1])[:3]
    error, lidar_row = tree.query(local)
    return {
        'raw': frame['raw'], 'file': frame_id, 'timestamp_micros': frame['timestamp_micros'],
        'lidar_point_row': int(lidar_row), 'xyz_lidar_m': cloud[lidar_row, :3].tolist(),
        'distance_m': float(error), 'matched_within_1mm': bool(error < .001),
        'intensity': float(cloud[lidar_row, 3]), 'elongation': float(cloud[lidar_row, 4]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lineage', type=int, nargs='*', help='Original static source lineage ID')
    parser.add_argument('--source', type=Path, default=ORIGINAL, help='Frozen original S1 directory')
    parser.add_argument('--out', type=Path, help='Write JSON to a new file. Defaults to stdout.')
    args = parser.parse_args()

    inputs, vertices, world, kept, dynamic, bank, road, road_ids, counts = original_rows(args.source)
    timeline = read_timeline(inputs)
    frames = timeline['frames']
    times = np.array([frame['model_time'] for frame in frames])
    road_tree = cKDTree(road['xyz'])
    scans = {}
    records = {}
    for lineage in dict.fromkeys([*CONTROLS, *args.lineage]):
        if not 0 <= lineage < len(kept) + len(road_ids):
            raise ValueError(f'Lineage {lineage} is outside the frozen static initialization')
        if lineage >= len(kept):
            road_id = int(road_ids[lineage-len(kept)])
            model = road['xyz'][road_id]
            records[lineage] = {
                'seed_type': 'appended_measured_road', 'road_map_row': road_id,
                'xyz_model': model.tolist(),
                'xyz_world_m': (np.linalg.inv(bank.transform) @ np.r_[model, 1])[:3].tolist(),
                'training_initialized_rgb': road['rgb'][road_id].tolist(),
                'road_views': int(road['views'][road_id]), 'road_rmse_m': float(road['rmse_m'][road_id]),
            }
            continue

        ply_row = int(kept[lineage])
        vertex = vertices[ply_row]
        time = float(vertex['nx'])
        source = lidar_source(inputs, frames, times, scans, world[ply_row], time)
        if lineage in CONTROLS:
            expected = CONTROLS[lineage]
            if (ply_row, source['raw'], source['lidar_point_row']) != expected or not source['matched_within_1mm']:
                raise ValueError(f'Control lineage {lineage} did not reproduce its verified LiDAR source')

        model = (bank.transform @ np.r_[world[ply_row], 1])[:3]
        road_dist, road_row = road_tree.query(model)
        records[lineage] = {
            'seed_type': 'fused_static_lidar', 'ply_file': str(inputs/'points3d.ply'),
            'ply_row': ply_row, 'xyz_model': model.tolist(), 'xyz_world_m': world[ply_row].tolist(),
            'ply_time_model': time, 'file_rgb': [int(vertex[key]) for key in ('red', 'green', 'blue')],
            'training_initialized_rgb': [0, 0, 0],
            'closest_dynamic_input_m': float(dynamic.query(world[ply_row])[0]),
            'nearest_road_m': float(road_dist/bank.scale),
            'height_above_nearest_road_m': float(np.dot(model-road['xyz'][road_row], road['normal'][road_row])/bank.scale),
            'lidar_source': source,
        }

    result = {
        'status': 'PASS_FROZEN_STATIC_INITIALIZATION_AND_KNOWN_LIDAR_SOURCES',
        'waymo_context': timeline['context_id'], 'counts': counts,
        'known_controls': {lineage: records[lineage] for lineage in CONTROLS},
        'requested_seeds': {lineage: records[lineage] for lineage in dict.fromkeys(args.lineage)},
    }
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.out is None:
        print(payload)
    else:
        with args.out.open('x', encoding='utf-8') as output:
            output.write(payload + '\n')


if __name__ == '__main__':
    main()
