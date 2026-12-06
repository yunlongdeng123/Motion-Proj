"""Record inspected counterexamples and independently replay quantized RGB metrics."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[3]
HERE = WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'
RAW = WORKSPACE/'_remote/S1_full_scene_retrain_20261206/raw'
ACTORS = (2, 3, 4, 8, 10, 11, 12, 13, 14, 18, 19, 20, 21, 23, 24, 26)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    review = load(RAW/'visual_review.template.json')
    inspected = []
    for p in sorted((HERE/'review').glob('*contact.json')):
        for row in load(p):
            inspected.append(dict(row, sha256=sha(HERE/row['path'])))
    assert len(inspected) == 90
    review.update(status='CODEX_REVIEW_FAILED', reviewer='Codex', human_verdict=None,
                  sky_continuous=False, trees_poles_stable=False, road_stable=False,
                  observed_vehicle_surfaces_stable=False,
                  reviewed_images=inspected, review_scope='30 fixed views per backend; 90 images total; counterexample-based rejection',
                  notes=[
                      '三前视共同训练补齐了原地偏航15°的大部分灰区，左右真实相机画质显著提高。',
                      '天空连续性未通过：raw119偏航+15°、raw039原机位出现直边色块；raw004/039天空保留浅色灯杆状污染。',
                      '树木与杆件未通过：raw119横移+1m/+2m仍有重复灯杆、树冠拉伸及物体边缘的蓝色缺口。',
                      '道路未通过：raw039横移+2m车道线存在延伸和重影；道路深度P90为0.549m，正确可见贡献49.8%。',
                      '已观测车辆表面未通过：raw119横移+1m的近场白车后部仍有横向拖影，raw039近场车尾模糊。',
                      'HUGSIM同位姿参考的背景、细杆和道路更清晰；其车辆在横移1–2m及绕视时也出现碎裂，应同时查看。',
                      '正式5K未通过继续门限，新增10K未启动；保留新权重用于定位问题，原S1仍为当前最佳基线。'
                  ])
    review['counterexamples'] = {
        'sky_continuous': ['119_yaw+15_CAM_FRONT_delete_a9.png', '039_yaw+0_CAM_FRONT.png'],
        'trees_poles_stable': ['119_lat+1_CAM_FRONT.png', '119_lat+2_CAM_FRONT_delete_a9.png'],
        'road_stable': ['039_lat+2_CAM_FRONT_delete_a9.png'],
        'observed_vehicle_surfaces_stable': ['119_lat+1_CAM_FRONT.png', '039_yaw+0_CAM_FRONT.png']}
    write(HERE/'visual_review.json', review)
    rows = []
    for model in ['s1', 'added5k']:
        metrics = load(HERE/f'results/{model}/metrics.json')
        for row in metrics['rows']:
            stem = f'{row["raw"]:03}_{row["camera"]}'
            rgb = np.asarray(Image.open(HERE/f'results/{model}/{stem}.png').convert('RGB'), dtype=np.float64)/255
            gt = np.asarray(Image.open(HERE/f'reference/{stem}.png').convert('RGB'), dtype=np.float64)/255
            inst = np.asarray(Image.open(HERE/f'reference/{stem}_instance.png'))
            sem = np.load(HERE/f'reference/{stem}_semantic.npy')
            valid = np.asarray(Image.open(HERE/f'reference/{row["camera"]}_valid.png')) > 0
            valid &= (inst != 255) & (sem != 255)
            valid &= (sem <= 10) | np.isin(inst, ACTORS)
            for key, mask in [('psnr', valid), ('background_psnr', valid & (inst == 0))]:
                score = float(-10*np.log10(max(1e-12, ((rgb[mask]-gt[mask])**2).mean())))
                rows.append(dict(model=model, raw=row['raw'], camera=row['camera'], metric=key,
                                 png_cpu=score, float_gpu=row[key], difference=score-row[key]))
    maximum = max(abs(r['difference']) for r in rows)
    assert maximum < .03, maximum
    write(HERE/'cpu_metric_replay.json', dict(status='QUANTIZED_RGB_REPLAY_PASSED', comparisons=len(rows),
          max_difference_db=maximum, tolerance_db=.03, arithmetic='CPU float64 from delivered 8-bit RGB; GPU metric used unquantized RGB', rows=rows))
    print('REVIEW_FAILED_WITH_BOUND_EVIDENCE', len(inspected))
    print('CPU_RGB_METRIC_REPLAY_PASSED', len(rows), maximum)


if __name__ == '__main__':
    main()
