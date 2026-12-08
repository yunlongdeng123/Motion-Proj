"""Build the final same-pose 5K / 25K / 40K reconstruction comparison."""
from pathlib import Path
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path('C:/Users/dengyunlong/Desktop/worldsim_cursor')
MAIN = WORK / 'deliverables/research/OmniRe_scene065_gpu_20261208'
REPORT = WORK / 'deliverables/research/OmniRe_lateral_40k_20261209'
ARTIFACTS = Path('D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208')
VIEWS = ARTIFACTS / 'views40k'
EVIDENCE = ARTIFACTS / 'final40_evidence'
FONT = 'C:/Windows/Fonts/msyh.ttc'
OFFSETS = [-2, -1, -.5, -.25, -.1, 0, .1, .25, .5, 1, 2]
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']
RAWS = [4, 39, 119, 134, 170, 194]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def case(offset):
    return f'lat{offset:+g}' if offset else 'yaw+0'


def contacts():
    REPORT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(FONT, 17)
    for raw in [119, 194]:
        for sign, name in [(1, 'positive'), (-1, 'negative')]:
            offsets = [0, sign*.25, sign*.5, sign, sign*2]
            canvas = Image.new('RGB', (1600, 768), '#111e2c')
            draw = ImageDraw.Draw(canvas)
            for row, stage in enumerate(['5k', '25k', '40k']):
                for col, offset in enumerate(offsets):
                    source = MAIN / 'results' / stage / str(raw) / case(offset) / 'CAM_FRONT/rgb.png'
                    image = Image.open(source).convert('RGB').resize((320, 213), Image.Resampling.LANCZOS)
                    x, y = col*320, row*256
                    canvas.paste(image, (x, y+43))
                    title = '原机位' if offset == 0 else f'横移 {offset:+g}m'
                    draw.text((x+8, y+10), f'OmniRe {stage.upper()} · {title}', font=font, fill='#dceafa')
            canvas.save(REPORT / f'lateral_{raw}_{name}.png')


def analysis():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    datasets = {
        '5k': read(WORK / '_remote/OmniRe_scene065_gpu_20261208/sparse_depth_5k.json')['rows'],
        '25k': read(MAIN / 'results/25k/sparse_depth_metrics.json')['rows'],
        '40k': read(EVIDENCE / 'records/sparse_depth_metrics.json')['rows'],
    }
    curves = []
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=170)
    fig.patch.set_facecolor('#111e2c')
    font = FontProperties(fname=FONT)
    for stage, color in [('5k', '#daae77'), ('25k', '#78bded'), ('40k', '#7de0bd')]:
        for ax, metric, title in zip(axes, ['road_depth', 'static_depth'], ['道路支撑', '静态支撑']):
            values = []
            for offset in OFFSETS:
                rows = [r for r in datasets[stage] if r['raw'] in [119, 194] and r['case'] == case(offset)]
                assert len(rows) == 2
                values.append(float(np.median([r[metric]['p90_m'] for r in rows])))
            curves.append(dict(stage=stage, metric=metric, lateral_m=OFFSETS, frame_median_p90_m=values))
            ax.plot(OFFSETS, values, '-o', markersize=3, color=color, label=stage.upper())
            ax.set_title(title, fontproperties=font)
            ax.set_xlabel('横移 / 米', fontproperties=font)
            ax.set_ylabel('深度偏差 P90 / 米', fontproperties=font)
            ax.set_facecolor('#111e2c')
            ax.grid(alpha=.15)
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORT / 'depth_curve.png', facecolor=fig.get_facecolor())
    plt.close(fig)
    psnr = []
    for stage in datasets:
        q = read(MAIN / 'results' / stage / 'factual_native.json')['views']
        for cam in range(3):
            values = [v['psnr_db'] for v in q if v['camera'] == cam]
            assert len(values) == 6
            psnr.append(dict(stage=stage, camera=CAMERAS[cam], mean_psnr_db=float(np.mean(values))))
    a = next(v for v in curves if v['stage'] == '25k' and v['metric'] == 'road_depth')['frame_median_p90_m']
    b = next(v for v in curves if v['stage'] == '40k' and v['metric'] == 'road_depth')['frame_median_p90_m']
    result = dict(curves=curves, native_fitted_camera_psnr=psnr,
                  road_p90_improved_offsets_25_to_40=sum(y < x for x, y in zip(a, b)), offsets=len(OFFSETS),
                  samples=[119, 194], sparse_scope='same archived support; camera-dependent occlusion is not corrected')
    write(REPORT / 'analysis.json', result)
    return datasets, result


def architecture():
    source = WORK / 'deliverables/research/OmniRe_lateral_25k_20261208/architecture.svg'
    text = source.read_text(encoding='utf-8').replace('冻结 25K 完整检查点', '5K / 25K / 40K 权重').replace('198 RGB · 66 深度场', '固定横移 · 连续路径')
    (REPORT / 'architecture.svg').write_text(text, encoding='utf-8')


def main():
    contacts()
    (REPORT / 'records').mkdir(exist_ok=True)
    for p in (EVIDENCE / 'records').iterdir():
        shutil.copy2(p, REPORT / 'records' / p.name)
    for name in ['local_extraction_receipt.json', 'manifest.json']:
        shutil.copy2(EVIDENCE / name, REPORT / 'records' / ('evidence_' + name))
    manifest = read(VIEWS / 'render_complete.json')
    assert len(manifest['views']) == 378
    images = []
    for row in manifest['views']:
        if row['case'] != 'yaw+0' and not row['case'].startswith('lat'):
            continue
        destination = REPORT / 'images/40k' / f'{row["raw"]:03}_{row["case"]}_{row["camera"]}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(VIEWS / row['path'] / 'rgb.png', destination)
        images.append(destination.relative_to(REPORT).as_posix())
    assert len(images) == 198
    (REPORT / 'videos').mkdir(exist_ok=True)
    for name in ['yaw+0.mp4', 'lat+1.mp4', 'sequence_complete.json']:
        shutil.copy2(ARTIFACTS / 'sequence40k' / name, REPORT / 'videos' / name)
    datasets, result = analysis()
    architecture()
    packets = read(WORK / 'deliverables/research/OmniRe_scene065_pre_gpu_20261208/query_packets.json')['packets']
    packets = [p for p in packets if p['case'] == 'yaw+0' or p['case'].startswith('lat')]
    review_path = REPORT / 'visual_review.json'
    headline = read(review_path)['headline'] if review_path.exists() else '40K 同机位图像、深度与连续路径已生成。'
    payload = dict(packets=packets, metrics=datasets, offsets=OFFSETS, analysis=result)
    (REPORT / 'viewer_data.js').write_text('window.DATA=' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';', encoding='utf-8')
    template = Path(__file__).with_name('lateral40_template.html').read_text(encoding='utf-8')
    (REPORT / 'index.html').write_text(template.replace('__HEADLINE__', headline), encoding='utf-8')
    write(REPORT / 'image_paths.json', images)
    print('FINAL40_REPORT_READY', len(images), result['road_p90_improved_offsets_25_to_40'], flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--contacts-only', action='store_true')
    args = parser.parse_args()
    contacts() if args.contacts_only else main()
