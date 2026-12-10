"""Read the processed OmniRe scan and frozen HUGSIM initial static points for the same return."""
import gzip
import json
from pathlib import Path

import numpy as np

JOBS = Path('/root/autodl-tmp/_wsjob')
out = JOBS/'S1_raw039_rgb_20261210'
capture = json.loads((out/'rgb_support.json').read_bytes())['capture']
raw = capture['raw']
source = np.asarray(capture['xyz_world'])
ego_source = np.asarray(capture['source_ego_xyz_m'])
op = JOBS/'OmniRe_scene065_gpu_20261208/data/processed/validation/065/lidar'/f'{raw:03}.bin'
points = np.memmap(op, dtype='<f4', mode='r').reshape(-1,14)
distances = np.linalg.norm(points[:,3:6]-ego_source, axis=1)
idx = int(distances.argmin())
assert distances[idx]<.001
point = points[idx,3:6]
hg = JOBS/'hugsim_alignment_20261206/data'
with gzip.open(hg/'physics/map_tracks.json.gz','rt') as fs:
    frame = next(v for v in json.load(fs)['frames'] if v['raw']==raw)
matrix = np.asarray(json.loads((hg/'hugsim/world_transform.json').read_bytes())['T_hugsim_from_world'])
hpoint = matrix[:3,:3]@(source+frame['map_offset'])+matrix[:3,3]
with np.load(hg/'hugsim/initial_points_frozen.npz') as z:
    hd = np.linalg.norm(z['xyz_hugsim']-hpoint,axis=1)
    gd = z['ground'].astype(bool)
    nearest = {'any_m':float(hd.min()),'ground_m':float(hd[gd].min()),'background_m':float(hd[~gd].min())}
result=dict(omnire_processed_row=idx, omni_ego_endpoint=point.tolist(), omni_source_error_m=float(distances[idx]),
            lidar_truncated_min_forward_m=-2, lidar_truncated_max_forward_m=80, load_kept=bool(-2 < point[0] < 80),
            hugsim_initial_points_frozen_nearest=nearest, hugsim_point_query=hpoint.tolist(),source_raw=raw)
print(json.dumps(result))
(out/'reference_return.json').write_text(json.dumps(result,indent=2)+'\n')
