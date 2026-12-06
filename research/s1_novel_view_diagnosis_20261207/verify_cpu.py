"""CPU独立复核保存字段的几何、统计和方向支撑。"""
from pathlib import Path
import json
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
WORK = HERE.parents[2]
RAW = WORK / '_remote/S1_novel_view_diagnosis_20261207/raw'


def main():
    packets = json.loads((RAW / 'packets.json').read_text())['packets']
    matrix = np.loadtxt(RAW / 'transform_matrix.txt')
    scale = np.linalg.norm(matrix[:3, 0])
    inv = np.linalg.inv(matrix)
    metric_diffs, pose_errors, projection_errors, color_errors = [], [], [], []
    field_count = 0
    image_count = 0
    for model in ['s1', 'added5k', 'hugsim']:
        for path in (RAW / model).glob('*.png'):
            with Image.open(path) as im:
                assert im.size == (480, 320) and im.mode == 'RGB'
            image_count += 1
        if model == 'hugsim':
            continue
        rows = json.loads((RAW / model / 'metrics.json').read_text())['rows']
        for path in (RAW / model).glob('*_fields.npz'):
            raw = int(path.name[:3])
            case = path.name.split('_')[1]
            row = next(x for x in rows if x['raw'] == raw and x['case'] == case and x['camera'] == 'CAM_FRONT')
            with np.load(path) as z:
                dep = z['expected_depth_m']
                measured = z['measured_static_depth_m']
                road = z['measured_road_depth_m']
                for kind, mask in [('static_depth', measured > 0), ('road_depth', (measured > 0) & (road > 0) & (abs(road - measured) < .1))]:
                    e = abs(dep[mask] - measured[mask])
                    assert len(e) == row[kind]['n']
                    # NumPy1.x GPU-host reductions interpolate in float64;
                    # explicit promotion preserves those semantics under2.x.
                    metric_diffs.append(abs(float(np.quantile(e.astype('float64'), .9)) - row[kind]['p90_m']))
                T = z['T_source_world_from_camera']
                actual = z['actual_model_c2w'].astype(float)
                recovered = inv @ actual
                pose_errors.append(float(np.linalg.norm(recovered[:3, 3] - T[:3, 3])))
                pixels = np.array([[u, v, 1.] for u in [20, 240, 460] for v in [20, 160, 300]])
                points_camera = pixels @ np.linalg.inv(z['K']).T * 20
                source = points_camera @ T[:3, :3].T + T[:3, 3]
                model_points = source @ matrix[:3, :3].T + matrix[:3, 3]
                inferred_camera = (np.c_[model_points, np.ones(len(model_points))] @ np.linalg.inv(actual).T)[:, :3]
                projected = inferred_camera @ z['K'].T
                projection_errors.append(float(abs(projected[:, :2] / projected[:, 2:] - pixels[:, :2]).max()))
            field_count += 1
        controls = json.loads((RAW / model / 'metrics.json').read_text())['appearance_controls']
        for row in controls:
            stem = f'{row["raw"]:03}_{row["case"]}_CAM_FRONT'
            a = np.array(Image.open(RAW / model / (stem + '.png'))).astype(float)
            b = np.array(Image.open(RAW / model / 'controls' / (stem + '_base_colour.png'))).astype(float)
            color_errors.append(abs(float(abs(a - b).mean()) - row['base_colour_mae_gray']))
    assert image_count == 1134 and field_count == 84
    assert max(metric_diffs) < 1e-7
    assert max(pose_errors) < 2e-6 and max(projection_errors) < .001
    assert max(color_errors) < .15
    atlas = np.load(RAW / 'sky_support.npz')
    W, H = int(atlas['width']), int(atlas['height'])
    support = []
    y, x = np.indices((320, 480))
    for p in packets:
        if p['raw'] not in [119, 194] or p['case'] not in ['yaw+0', 'yaw-15', 'yaw+15']:
            continue
        v = p['cameras'][0]
        T = np.array(v['T_source_world_from_camera'])
        ray = np.stack([x + .5, y + .5, np.ones_like(x)], -1) @ np.linalg.inv(v['K']).T @ T[:3, :3].T
        xx = np.floor((np.arctan2(ray[..., 1], ray[..., 0]) + np.pi) / (2 * np.pi) * W).astype(int) % W
        yy = np.clip(np.floor((np.arctan2(ray[..., 2], np.linalg.norm(ray[..., :2], axis=-1)) + np.pi / 2) / np.pi * H).astype(int), 0, H - 1)
        count = atlas['time_count'][yy, xx]
        support.append(dict(raw=p['raw'], case=p['case'], top100rows_fit2_time_angular_support=float(np.mean(count[:100] >= 2))))
    result = dict(status='CPU_INDEPENDENT_REPLAY_PASSED', native_image_dimensions_checked=image_count,
                  saved_fields_checked=field_count, sparse_p90_reductions=len(metric_diffs),
                  p90_float_reduction_max_error=max(metric_diffs), optical_centre_error_max_m=max(pose_errors),
                  point_projection_max_error_pixels=max(projection_errors),
                  quantized_color_control_mae_difference_max_gray=max(color_errors),
                  angular_sky_support=support, support_definition='fit140 true sky directions; top100 rows; 0.176 degree bins',
                  training_updates=0, human_verdict=None)
    (HERE / 'cpu_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
