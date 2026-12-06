"""Read-only historical inputs -> a fresh fit140-only CPU training pack. No CUDA."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from fs_common import load, write, sha, split_check, backproject, consolidate, PARENT_SHA


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    config = load(args.plan)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = config['remote_sources']
    mv = Path(sources['multiview_root'])
    align = Path(sources['alignment_root'])
    parent = Path(sources['parent_checkpoint'])
    if sha(parent) != PARENT_SHA:
        raise ValueError('best S1 parent SHA mismatch')
    assert sha(sources['native_helper']) == sources['native_helper_sha256']
    assert sha(align/'data/geometry/views.json') == sources['geometry_views_sha256']
    assert sha(align/'data/geometry/split.json') == sources['geometry_split_sha256']
    split = load(align / 'data/geometry/split.json')
    split_check(split)
    views = load(align / 'data/geometry/views.json')
    assert len(views) == 597
    fit = set(split['fit_raw'])
    parts = []
    rows = []
    for v in views:
        v = dict(v, train=v['raw'] in fit)
        stem = f'{v["raw"]:03}_{v["camera"]}'
        paths = dict(image=mv/v['image'], instance=mv/f'data/masks/{stem}.png',
                     depth=mv/f'data/lidar_fast/{stem}.npz',
                     semantic=align/f'data/hugsim/semantics/{v["camera"]}/{v["raw"]:06}.npy',
                     valid=mv/f'data/{v["camera"]}_valid.png')
        hashes = {k: sha(x) for k, x in paths.items()}
        assert hashes['image'] == v['sha256'], stem
        rgb = np.array(Image.open(paths['image']).convert('RGB'))
        instance = np.array(Image.open(paths['instance']))
        valid = np.array(Image.open(paths['valid'])) > 0
        sem = np.load(paths['semantic'])
        depth = np.load(paths['depth'])['depth']
        assert rgb.shape == (v['H'], v['W'], 3)
        assert all(x.shape == (v['H'], v['W']) for x in (instance, valid, sem, depth))
        assert np.isfinite(depth).all() and depth.min() >= 0
        assert np.isin(sem, list(range(19)) + [255]).all()
        assert v.get('T_source_world_from_camera') is not None
        row = dict(v, **{k: str(x) for k, x in paths.items()}, input_sha256=hashes)
        rows.append(row)
        if not row['train']:
            continue
        # Source-world exposure geometry matches the frozen S1 renderer. Do not
        # accidentally mix the map-offset world with the camera source world.
        T = np.array(row['T_source_world_from_camera'])
        xyz, y, x = backproject(depth, np.array(row['K']), T)
        ok = valid[y, x] & (instance[y, x] == 0) & (sem[y, x] <= 9)
        ids = np.flatnonzero(ok)
        if len(ids) > 8000:
            ids = ids[np.linspace(0, len(ids)-1, 8000).astype(int)]
        y, x, xyz = y[ids], x[ids], xyz[ids]
        road = (sem[y, x] == 0).astype(float)
        parts.append(np.c_[xyz, rgb[y, x]/255., road, np.full(len(xyz), row['raw'])])
    supports = consolidate(parts, voxel=config['support']['voxel_m'], cap=config['support']['cap'], allowed_raw=fit)
    assert set(supports['fit_raw']).issubset(fit)
    np.savez_compressed(out/'supports.npz', **supports)
    write(out/'views.json', rows)
    write(out/'split.json', split)
    write(out/'ready.json', dict(status='CPU_INPUTS_VERIFIED', parent_sha256=PARENT_SHA,
          views=597, fitting_views=420, evaluation_views=177, added_static_supports=len(supports['rgb']),
          road_supports=int(supports['road_candidate'].sum()), all_input_sha256_checked=True,
          source_world='camera exposure world, no map offset added',
          support_provenance='fit140 only; at least two distinct times; sparse LiDAR cell-centre unprojection',
          quantization='subpixel LiDAR positions are unavailable in cached depth; <=0.5pixel cell uncertainty',
          views_sha256=sha(out/'views.json'), split_sha256=sha(out/'split.json'),
          supports_sha256=sha(out/'supports.npz'), parent_path=str(parent),
          gpu_used=False, optimizer_updates=0, diffusion_calls=0))


if __name__ == '__main__':
    main()
