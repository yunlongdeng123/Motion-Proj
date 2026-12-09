"""Install verified HUGSIM static seed pools as a native S1 input PLY."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


PLY_NAME = 'points3d.ply'
VERTEX_DTYPE = np.dtype([(name, '<f4') for name in ('x', 'y', 'z', 'nx', 'ny', 'nz')]
                        + [(name, 'u1') for name in ('red', 'green', 'blue')] + [('time', '<f4')])


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def unchanged_siblings(source, target):
    actor_plys = sorted(path.name for path in source.glob('points3d_dynamic_*.ply'))
    require(actor_plys and actor_plys == sorted(path.name for path in target.glob('points3d_dynamic_*.ply')),
            'Vetted input directory must preserve the original dynamic PLY roster')
    hashes = {}
    for name in ('explicit_timeline.json', 'transform_matrix.txt', *actor_plys):
        original, copied = source / name, target / name
        old_digest = sha_file(original)
        require(copied.is_file() and (copied.samefile(original) or sha_file(copied) == old_digest),
                f'Unchanged native S1 input differs: {name}')
        hashes[name] = old_digest
    return hashes


def native_timeline(source):
    frames = json.loads((source / 'explicit_timeline.json').read_bytes())['frames']
    require([row['raw'] for row in frames] == list(range(199)), 'Unexpected native S1 timeline')
    times = np.asarray([row['model_time'] for row in frames], dtype=np.float32)
    require(np.all(np.isfinite(times)) and np.all(np.diff(times) > 0), 'Invalid native S1 capture timestamps')
    return times


def pool(archive, label, times, fit_raws):
    points = archive[f'{label}_xyz_world']
    rgb = archive[f'{label}_rgb']
    observations = archive[f'{label}_fit_rgb_views']
    offsets = archive[f'{label}_capture_offsets']
    source_raw = archive[f'{label}_capture_raw']
    return_index = archive[f'{label}_capture_first_return_index']
    count = len(points)
    require(count > 0 and points.shape == rgb.shape == (count, 3)
            and points.dtype.kind == rgb.dtype.kind == 'f' and np.all(np.isfinite(points))
            and np.all(np.isfinite(rgb) & (rgb >= 0) & (rgb <= 1)), f'Invalid native HUGSIM {label} XYZ or RGB')
    require(observations.shape == (count,) and observations.dtype.kind in 'iu' and np.all(observations > 0),
            f'HUGSIM {label} rows require validated fitting-view colors')
    require(offsets.shape == (count + 1,) and offsets.dtype.kind in 'iu' and offsets[0] == 0
            and offsets[-1] == len(source_raw) and np.all(offsets[1:] > offsets[:-1])
            and source_raw.shape == return_index.shape == (len(source_raw),)
            and source_raw.dtype.kind in 'iu' and return_index.dtype.kind in 'iu'
            and np.all(np.isin(source_raw, fit_raws)) and np.all(return_index >= 0),
            f'HUGSIM {label} requires valid fitted capture/first-return provenance for each row')
    representative = np.minimum.reduceat(source_raw, offsets[:-1].astype(np.int64))
    time = times[representative]
    packed_rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    vertices = np.empty(count, dtype=VERTEX_DTYPE)
    for axis, channel, values, colors in zip('xyz', ('red', 'green', 'blue'), points.T, packed_rgb.T):
        vertices[axis] = values
        vertices[f'n{axis}'] = time
        vertices[channel] = colors
    vertices['time'] = time
    packed_xyz = np.column_stack([vertices[axis] for axis in 'xyz'])
    require(np.all(np.isfinite(packed_xyz)), f'HUGSIM {label} coordinates overflow native S1 PLY precision')
    summary = {
        'point_rows': count, 'capture_rows': len(source_raw),
        'supporting_capture_raws': sorted(set(map(int, source_raw))),
        'fit_rgb_views_min': int(observations.min()), 'fit_rgb_views_max': int(observations.max()),
        'max_world_xyz_roundtrip_error_m': float(np.linalg.norm(points - packed_xyz, axis=1).max()),
        'max_rgb_roundtrip_error_unit': float(np.abs(rgb - packed_rgb / 255.0).max()),
    }
    return vertices, packed_rgb, summary


def atomic(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            staged.unlink()
            raise
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(source, target, world, selection_path, receipt):
    require(source.is_dir() and target.is_dir() and source.resolve() != target.resolve(),
            'Original and new S1 input directories must be distinct')
    original, output = source / PLY_NAME, target / PLY_NAME
    require(source.resolve() not in receipt.resolve().parents and receipt not in (output, world, selection_path),
            'Bootstrap receipt must have a separate output path')
    source_sha = sha_file(original)
    siblings = unchanged_siblings(source, target)
    times = native_timeline(source)
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    world_sha = sha_file(world)
    fit_raws = [raw for raw in range(len(times)) if raw % 5 != 4]
    require(selection['status'] == 'HUGSIM_STATIC_SELECTION_REPLAY_VERIFIED'
            and selection['mapping_sha256'] == world_sha
            and selection['fit_raws'] == fit_raws and selection['heldout_raws_used'] == 0
            and selection['fitted_rgb_views'] == 480, 'Unverified HUGSIM static point selection, file, or capture split')
    with np.load(world, allow_pickle=False) as archive:
        ground, ground_rgb, gs = pool(archive, 'ground', times, fit_raws)
        background, background_rgb, bs = pool(archive, 'background', times, fit_raws)
    count = len(ground) + len(background)
    require(gs['point_rows'] == selection['counts']['ground']['rows']
            and bs['point_rows'] == selection['counts']['background']['rows']
            and selection['final_static_rows'] == count, 'Vetted HUGSIM PLY pool counts differ from the selection receipt')
    properties = [f"property {'uchar' if VERTEX_DTYPE[name].itemsize == 1 else 'float'} {name}"
                  for name in VERTEX_DTYPE.names]
    header = '\n'.join(['ply', 'format binary_little_endian 1.0', f'element vertex {count}', *properties,
                        'end_header', '']).encode('ascii')
    payload = header + ground.tobytes() + background.tobytes()
    rgb_digest = hashlib.sha256()
    rgb_digest.update(ground_rgb.tobytes())
    rgb_digest.update(background_rgb.tobytes())
    installed_sha = digest(payload)
    record = {
        'status': 'HUGSIM_STATIC_BOOTSTRAP_VERIFIED',
        'source_selection': str(selection_path.absolute()), 'source_selection_sha256': digest(selection_bytes),
        'source_world_npz': str(world.absolute()), 'source_world_npz_sha256': world_sha,
        'source_static_ply': str(original.absolute()), 'source_static_ply_sha256': source_sha,
        'installed_static_ply': str(output.absolute()), 'installed_static_ply_sha256': installed_sha,
        'installed_rgb8_sha256': rgb_digest.hexdigest(),
        'ground_rows': len(ground), 'background_rows': len(background), 'static_rows': count,
        'fit_raws': fit_raws, 'ground_capture_rows': gs['capture_rows'], 'background_capture_rows': bs['capture_rows'],
        'capture_time_policy': 'Earliest supporting fitted raw mapped through the original native S1 timeline. WorldStatic does not use temporal gating.',
        'encoding': {'coordinate_system': 'unshifted Waymo source world', 'xyz': 'float32 in native S1 PLY',
                     'rgb': 'nearest uint8 in native S1 PLY', 'row_order': ['ground', 'background']},
        'pools': {'ground': gs, 'background': bs},
        'unchanged_sibling_sha256': siblings, 'installer_source_sha256': sha_file(Path(__file__)),
    }
    serialized = (json.dumps(record, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if receipt.exists():
        require(receipt.read_bytes() == serialized, 'Existing HUGSIM bootstrap receipt refers to another input')
    existing = sha_file(output) if output.is_file() else None
    require(existing in (None, source_sha, installed_sha), 'Existing target PLY belongs to another experiment')
    if existing != installed_sha or output.is_symlink():
        atomic(output, payload)
    require(sha_file(original) == source_sha and sha_file(output) == installed_sha and not output.is_symlink(),
            'Original or installed static PLY was altered during bootstrap')
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if not receipt.exists():
        atomic(receipt, serialized)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-inputs', type=Path, required=True)
    parser.add_argument('--output-inputs', type=Path, required=True)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    record = install(args.source_inputs, args.output_inputs, args.world, args.selection, args.receipt)
    print(json.dumps({key: record[key] for key in ('status', 'ground_rows', 'background_rows', 'static_rows',
                                                   'installed_static_ply_sha256')}, allow_nan=False))


if __name__ == '__main__':
    main()
