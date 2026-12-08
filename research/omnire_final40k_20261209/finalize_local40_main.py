"""Publish retrieved 40K outputs to the existing local workbench."""
from pathlib import Path
import json
import runpy
import shutil

from build_lateral40_report import WORK, MAIN, REPORT, ARTIFACTS, read, write


def main():
    stage = Path(__file__).parent
    backup = stage / 'final40_main_backup'
    backup.mkdir(exist_ok=True)
    for name in ['index.html', 'analysis_fragment.html', 'training_status.json', 'visual_review.json', 'weights_and_runtime.json']:
        p = MAIN / name
        if p.exists() and not (backup / name).exists():
            shutil.copy2(p, backup / name)
    status = read(MAIN / 'training_status.json')
    status.update(headline='原配置40K已完成；378个同机位测试视图及两条199帧路径已取回。',
                  phase='GPU_RENDERING_AND_PACKAGING_COMPLETE_KEEP_ON',
                  last_logged_step=40000, last_complete_checkpoint_step=40000,
                  checkpoint_sha256='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911',
                  execution='从25K完整状态恢复至40K；未保存的4343步重放单列，正式配置未改。',
                  note='Final trained checkpoint and completed GPU rendering', keep_on=True)
    write(MAIN / 'training_status.json', status)
    review = read(REPORT / 'visual_review.json')
    review['findings'] = [
        '原生前视拟合图PSNR：5K 24.27、25K 30.35、40K 31.84dB。',
        '共同道路支撑上，25K至40K的−1m汇总P90为1.632→1.431m，+1m为1.171→1.512m；正向局部回退保留。',
        '40K为本轮完整训练基线；后续优先定位近车侧面、道路几何和遮挡贡献。',
    ]
    write(REPORT / 'visual_review.json', review)
    shutil.copy2(REPORT / 'visual_review.json', MAIN / 'visual_review.json')
    sequence = MAIN / 'sequences/40k_native'
    sequence.mkdir(parents=True, exist_ok=True)
    for name in ['yaw+0.mp4', 'lat+1.mp4', 'sequence_complete.json']:
        shutil.copy2(ARTIFACTS / 'sequence40k' / name, sequence / name)
    for name in ['weights_and_runtime.json']:
        shutil.copy2(MAIN / name, REPORT / 'records' / name)
    for name in ['full_040000.pt.receipt.json', 'full_040000.pt.validation.json']:
        shutil.copy2(ARTIFACTS / 'weights' / name, REPORT / 'records' / name)
    shutil.copy2(ARTIFACTS / 'lateral25k/sparse_depth_metrics.json', stage / 'sparse_depth_25k.json')
    runpy.run_path(str(stage / 'plot_depth_curves.py'), run_name='__main__')
    runpy.run_path(str(stage / 'build_analysis_fragment.py'), run_name='__main__')
    path = MAIN / 'analysis_fragment.html'
    fragment = path.read_text(encoding='utf-8')
    fragment = fragment.replace('<section><h2>', '<p><a href="../OmniRe_lateral_40k_20261209/index.html">40K 最终横移：5K / 25K / 40K 与连续视频</a></p><section><h2>', 1)
    path.write_text(fragment, encoding='utf-8')
    runpy.run_path(str(stage / 'build_viewer.py'), run_name='__main__')
    shutil.copy2(MAIN / 'training_status.json', REPORT / 'records' / 'training_status.json')
    print('MAIN_FINAL40_PUBLISHED', flush=True)


if __name__ == '__main__':
    main()
