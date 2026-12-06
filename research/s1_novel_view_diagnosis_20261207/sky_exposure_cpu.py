"""拟合时刻内部验证曝光元数据是否能解释天空色差。"""
import json
import numpy as np
from scipy.ndimage import map_coordinates
from sky_overlap_cpu import arrays, ROOT, OLD


def main():
    views = json.loads((OLD / 'prepared/views.json').read_text())
    saved = json.loads((ROOT / 'sky_overlap.json').read_text())['rows']
    summaries = {}
    for camera in ['CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
        rows = [r for r in saved if r['pair'] == camera]
        X, delta = [], []
        for r in rows:
            f = next(v for v in views if v['raw'] == r['raw'] and v['camera'] == 'CAM_FRONT')
            s = next(v for v in views if v['raw'] == r['raw'] and v['camera'] == camera)
            X.append([np.log(s['shutter_s'] / f['shutter_s']), 1.])
            delta.append(r['median_signed_RGB_gray'])
        X, delta = np.array(X), np.array(delta)
        train = np.array([r['raw'] % 2 == 0 for r in rows])
        coef = np.linalg.lstsq(X[train], delta[train], rcond=None)[0]
        before, after = [], []
        for i, r in enumerate(rows):
            if train[i]:
                continue
            front = next(v for v in views if v['raw'] == r['raw'] and v['camera'] == 'CAM_FRONT')
            side = next(v for v in views if v['raw'] == r['raw'] and v['camera'] == camera)
            a, mask = arrays(front); b, smask = arrays(side)
            y, x = np.nonzero(mask)
            rays = np.c_[x + .5, y + .5, np.ones(len(x))] @ np.linalg.inv(front['K']).T @ np.array(front['T_source_world_from_camera'])[:3, :3].T
            q = rays @ np.array(side['T_source_world_from_camera'])[:3, :3] @ np.array(side['K']).T
            u, v = q[:, 0] / q[:, 2] - .5, q[:, 1] / q[:, 2] - .5
            xx, yy = np.clip(np.rint(u).astype(int), 0, 479), np.clip(np.rint(v).astype(int), 0, 319)
            good = (q[:, 2] > 0) & (u >= 2) & (v >= 2) & (u < 477) & (v < 317) & smask[yy, xx]
            if good.sum() < 32:
                continue
            warped = np.stack([map_coordinates(b[..., c], [v[good], u[good]], order=1, mode='nearest') for c in range(3)], -1)
            d = warped - a[y[good], x[good]]
            ids = np.linspace(0, len(d) - 1, min(2048, len(d))).astype(int)
            before.append(d[ids]); after.append(d[ids] - X[i] @ coef)
        before, after = np.concatenate(before), np.concatenate(after)
        summaries[camera] = dict(log_shutter_ratio_vs_mean_RGB_offset_correlation=float(np.corrcoef(X[:, 0], delta.mean(1))[0, 1]),
            calibration_times=int(train.sum()), check_times=int((~train).sum()),
            coefficient_RGB_by_log_shutter=coef[0].tolist(), intercept_RGB=coef[1].tolist(),
            check_before_full_RGB_mae_gray=float(abs(before).mean()), check_after_full_RGB_mae_gray=float(abs(after).mean()))
    result = dict(status='FIT_INTERNAL_EXPOSURE_REPLAY', model='diagnostic additive RGB offset = A*log(side/front shutter)+B',
                  summaries=summaries, inputs='fit140 actual shutter metadata, same-direction true sky overlap', scene_updated=False,
                  note='该天空诊断不等同完整场景相机响应标定；完整方案还使用静态表面对照')
    (ROOT / 'sky_exposure.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()
