"""仅用 fit140 真实天空建立方向支持图，用于区分未观测与未拟合。"""
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')
OLD = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
W, H = 2048, 1024


def bins(directions):
    theta = np.arctan2(directions[..., 1], directions[..., 0])
    phi = np.arctan2(directions[..., 2], np.linalg.norm(directions[..., :2], axis=-1))
    x = np.floor((theta + np.pi) / (2 * np.pi) * W).astype(int) % W
    y = np.clip(np.floor((phi + np.pi / 2) / np.pi * H).astype(int), 0, H - 1)
    return y * W + x


def main():
    views = json.loads((OLD / 'prepared/views.json').read_text())
    n = W * H
    counts = np.zeros((3, n), np.int32)
    sums = np.zeros((3, n, 3), np.float64)
    squares = np.zeros((n, 3), np.float64)
    times = np.zeros(n, np.uint16)
    last_raw = np.full(n, -1, np.int16)
    cameras = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']
    used = []
    for v in views:
        if not v['train']:
            continue
        sem = np.load(v['semantic'])
        inst = np.array(Image.open(v['instance']))
        valid = np.array(Image.open(v['valid'])) > 0
        sky = binary_erosion((sem == 10) & (inst == 0) & valid, iterations=3)
        yy, xx = np.nonzero(sky)
        rays = np.c_[xx + .5, yy + .5, np.ones(len(xx))] @ np.linalg.inv(v['K']).T @ np.array(v['T_source_world_from_camera'])[:3, :3].T
        index = bins(rays)
        rgb = np.array(Image.open(v['image']).convert('RGB'))[yy, xx].astype(float)
        c = cameras.index(v['camera'])
        np.add.at(counts[c], index, 1)
        np.add.at(sums[c], index, rgb)
        np.add.at(squares, index, rgb * rgb)
        unique = np.unique(index)
        new = unique[last_raw[unique] != v['raw']]
        times[new] += 1
        last_raw[new] = v['raw']
        used.append((v['raw'], v['camera'], len(xx)))
        if len(used) % 30 == 0:
            print('SKY', len(used), flush=True)
    count = counts.sum(0)
    mean = sums.sum(0) / count.clip(1)[:, None]
    std = np.sqrt(np.maximum(0, squares / count.clip(1)[:, None] - mean * mean))
    camera_means = sums / counts.clip(1)[:, :, None]
    shared = (counts > 0).sum(0) >= 2
    difference = []
    for i in range(3):
        for j in range(i + 1, 3):
            mask = (counts[i] >= 4) & (counts[j] >= 4)
            a = abs(camera_means[i, mask] - camera_means[j, mask]).mean(-1)
            difference.append(dict(cameras=[cameras[i], cameras[j]], bins=int(mask.sum()),
                                   median_gray=float(np.median(a)) if len(a) else None,
                                   p90_gray=float(np.quantile(a, .9)) if len(a) else None))
    np.savez_compressed(ROOT / 'sky_support.npz', width=W, height=H, mean_rgb=mean.reshape(H, W, 3).astype('float32'),
                        std_rgb=std.reshape(H, W, 3).astype('float32'), time_count=times.reshape(H, W),
                        sample_count=count.reshape(H, W), camera_count=(counts > 0).sum(0).reshape(H, W).astype('uint8'))
    summary = dict(status='FIT140_ONLY_DIRECTIONAL_SKY_SUPPORT', fitted_images=len(used), heldout_images=0,
                   sky_pixels=sum(x[2] for x in used), angular_bin_width_degrees=360 / W,
                   sky_boundary_erosion_pixels=3, distinct_fitting_times=int(len(set(x[0] for x in used))),
                   camera_color_comparisons=difference, evidence_type='infinite-sky directions; no finite-depth visibility guarantee',
                   updated_unix=time.time(), training_updates=0)
    (ROOT / 'sky_support.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
