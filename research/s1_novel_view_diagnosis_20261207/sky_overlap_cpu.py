"""同一真实时刻、同一世界天空方向的跨摄像头 RGB 检查。"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, map_coordinates

ROOT = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')
OLD = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')


def arrays(v):
    rgb = np.array(Image.open(v['image']).convert('RGB')).astype(float)
    mask = binary_erosion((np.load(v['semantic']) == 10) &
                          (np.array(Image.open(v['instance'])) == 0) &
                          (np.array(Image.open(v['valid'])) > 0), iterations=3)
    return rgb, mask


def main():
    views = json.loads((OLD / 'prepared/views.json').read_text())
    raws = sorted(set(v['raw'] for v in views if v['train']))
    rows, pixels = [], {c: [] for c in ['CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']}
    for raw in raws:
        front = next(v for v in views if v['raw'] == raw and v['camera'] == 'CAM_FRONT')
        f_rgb, f_mask = arrays(front)
        yy, xx = np.nonzero(f_mask)
        rays = np.c_[xx + .5, yy + .5, np.ones(len(xx))] @ np.linalg.inv(front['K']).T @ np.array(front['T_source_world_from_camera'])[:3, :3].T
        for camera in pixels:
            side = next(v for v in views if v['raw'] == raw and v['camera'] == camera)
            s_rgb, s_mask = arrays(side)
            q = rays @ np.array(side['T_source_world_from_camera'])[:3, :3] @ np.array(side['K']).T
            u, v = q[:, 0] / q[:, 2] - .5, q[:, 1] / q[:, 2] - .5
            x = np.clip(np.rint(u).astype(int), 0, side['W'] - 1)
            y = np.clip(np.rint(v).astype(int), 0, side['H'] - 1)
            good = (q[:, 2] > 0) & (u >= 2) & (v >= 2) & (u < side['W'] - 3) & (v < side['H'] - 3) & s_mask[y, x]
            if good.sum() < 32:
                continue
            warped = np.stack([map_coordinates(s_rgb[..., c], [v[good], u[good]], order=1, mode='nearest') for c in range(3)], -1)
            a = f_rgb[yy[good], xx[good]]
            delta = warped - a
            ids = np.linspace(0, len(a) - 1, min(2048, len(a))).astype(int)
            pixels[camera].append((raw, a[ids], warped[ids]))
            rows.append(dict(raw=raw, pair=camera, pixels=int(good.sum()), mae_gray=float(abs(delta).mean()),
                             median_signed_RGB_gray=np.median(delta, axis=0).tolist(), p90_gray=float(np.quantile(abs(delta).mean(1), .9))))
    summary = {}
    for camera, groups in pixels.items():
        train = [x for x in groups if x[0] % 2 == 0]
        check = [x for x in groups if x[0] % 2 == 1]
        train_delta = np.concatenate([b - a for _, a, b in train])
        offset = np.median(train_delta, axis=0)
        uncorrected = np.concatenate([b - a for _, a, b in check])
        corrected = uncorrected - offset
        selected = [r for r in rows if r['pair'] == camera]
        summary[camera] = dict(times=len(selected), median_same_time_mae_gray=float(np.median([r['mae_gray'] for r in selected])),
            diagnostic_offset_side_minus_front_RGB_gray=offset.tolist(), calibration_times=len(train), check_times=len(check),
            check_before_mae_gray=float(abs(uncorrected).mean()), check_after_constant_offset_mae_gray=float(abs(corrected).mean()))
    result = dict(status='SAME_TIME_REAL_SKY_OVERLAP', fit_only=True, source_raws=raws, rows=rows, summary=summary,
                  input_scene_changed=False, evidence_type='same world direction; two eroded true-sky masks; diagnostic colour offset only, not applied to scene')
    (ROOT / 'sky_overlap.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
