"""归约共同稀疏深度支撑，并打包实际横移渲染。"""
from pathlib import Path
import argparse
import json
import zipfile

import numpy as np

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
SUPPORT = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207/added5k')


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(n=len(values), median_m=float(np.median(values)), p90_m=float(np.quantile(values, .9)))


def main(args):
    source = ROOT / 'renders' / args.source
    manifest = json.loads((source / 'render_complete.json').read_text())
    views = manifest['views']
    assert manifest['checkpoint_step'] == 25000 and len(views) == 198
    assert len({(r['raw'], r['case'], r['camera']) for r in views}) == 198
    rows = []
    for row in views:
        if row['raw'] not in [119, 194] or row['camera'] != 'CAM_FRONT':
            continue
        name = f'{row["raw"]:03}_{row["case"]}_CAM_FRONT_fields.npz'
        with np.load(SUPPORT / name) as reference, np.load(source / row['path'] / 'native.npz') as rendered:
            measured = reference['measured_static_depth_m']
            road = reference['measured_road_depth_m']
            known = measured > 0
            road_mask = known & (road > 0) & (abs(road - measured) < .1)
            depth = rendered['depth'].squeeze()
            assert depth.shape == measured.shape == (320, 480)
            errors = abs(depth.astype(float) - measured.astype(float))
            rows.append(dict(raw=row['raw'], case=row['case'], camera=row['camera'],
                lateral_m=row['lateral_m'], static_depth=summary(errors[known]), road_depth=summary(errors[road_mask]),
                road_alpha95_fraction=float((rendered['opacity'].squeeze()[road_mask] >= .95).mean()),
                support_source=name))
    assert len(rows) == 22
    result = dict(stage='25k', rows=rows, raw=[119, 194],
                  convention='expected optical-z, same archived box-filtered static LiDAR projections')
    (source / 'sparse_depth_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    destination = ROOT / 'lateral25k_display_and_fields.zip'
    assert not destination.exists()
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(source.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(source))
    print(json.dumps(dict(package=str(destination), bytes=destination.stat().st_size,
                          views=198, sparse_checks=22)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='25k_lateral_r2')
    main(parser.parse_args())
