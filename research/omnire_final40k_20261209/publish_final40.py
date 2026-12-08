"""Verify final artifacts and publish source in an isolated Git worktree."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
PUBLICATION = ROOT / 'publication/reports'
REPORT = PUBLICATION / 'OmniRe_lateral_40k_20261209'
MAIN = PUBLICATION / 'OmniRe_scene065_gpu_20261208'
REPO = ROOT / 'final40_source_git'
BRANCH = 'research/omnire-final40k-20261209'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, check=True)


def stage():
    entries = json.loads((REPORT / 'publication_manifest.json').read_text())
    for entry in entries:
        target = REPORT / entry['path']
        if not target.exists() and entry['path'].startswith('images/40k/'):
            raw, case, camera = target.stem.split('_', 2)
            source = ROOT / 'renders/40k_native' / str(int(raw)) / case / camera / 'rgb.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        elif not target.exists() and entry['path'].startswith('videos/'):
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / 'sequences/40k_native' / target.name, target)
        assert target.stat().st_size == entry['bytes'] and sha(target) == entry['sha256'], entry['path']
    main_entries = json.loads((MAIN / 'final40_publication_manifest.json').read_text())
    for entry in main_entries:
        target = MAIN / entry['path']
        if not target.exists() and entry['path'].endswith('.mp4'):
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / 'sequences/40k_native' / target.name, target)
        assert target.stat().st_size == entry['bytes'] and sha(target) == entry['sha256'], entry['path']
    links = {
        MAIN / 'results/smoke': ROOT / 'renders/smoke_preview_r1',
        MAIN / 'results/40k': ROOT / 'renders/40k_native',
        MAIN / 'audit20k': ROOT / 'blackspot_diagnosis_report_20261209',
    }
    for target, source in links.items():
        assert source.exists()
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)
    refs = 0
    for raw in [4, 39, 119, 134, 170, 194]:
        for offset in [-2, -1, -.5, -.25, -.1, 0, .1, .25, .5, 1, 2]:
            case = f'lat{offset:+g}' if offset else 'yaw+0'
            for camera in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                name = f'{raw:03}_{case}_{camera}.png'
                paths = [REPORT / 'images/40k' / name,
                         PUBLICATION / 'OmniRe_lateral_25k_20261208/images/25k' / name,
                         MAIN / 'results/5k' / str(raw) / case / camera / 'rgb.png']
                paths += [PUBLICATION / 'S1_novel_view_diagnosis_20261207/results' / label / name
                          for label in ['s1', 'added5k', 'hugsim']]
                assert all(path.is_file() for path in paths), name
                refs += len(paths)
    assert (MAIN / 'index.html').exists() and (MAIN / 'audit20k/index.html').exists()
    if not REPO.exists():
        subprocess.run(['git', '-C', str(ROOT / 'lateral25_source_git'), 'worktree', 'add', '-b', BRANCH,
                        str(REPO), '533934976bc57555738c1f52c048675bbb1beda8'], check=True, capture_output=True)
    code = REPO / 'research/omnire_final40k_20261209'
    docs = REPO / 'docs/autoresearch/omnire_final40k_20261209'
    code.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    for source in (REPORT / 'ops').iterdir():
        (code / source.name).write_text(source.read_text(encoding='utf-8-sig').rstrip() + '\n')
    for source in (REPORT / 'records').iterdir():
        if source.suffix in ['.json', '.yaml']:
            # Original source bytes remain in the report; Git documentation uses clean line endings.
            text = '\n'.join(line.rstrip() for line in source.read_text(encoding='utf-8-sig').splitlines()) + '\n'
            (docs / source.name).write_text(text)
    for name in ['analysis.json', 'cpu_verification.json', 'browser_validation.json', 'main_viewer_validation.json', 'visual_review.json']:
        (docs / name).write_text((REPORT / name).read_text(encoding='utf-8-sig').rstrip() + '\n')
    for name in ['architecture.svg', 'depth_curve.png', 'lateral_119_positive.png', 'lateral_194_negative.png']:
        shutil.copy2(REPORT / name, docs / name)
    (code / 'README.md').write_text('''# OmniRe scene-065 40K 最终横移结果

沿原官方扩展配置完成到索引40000的训练，保留完整状态、Adam、采样器和RNG。新增恢复段25001…40000共15000次更新；此前未保存的4343次更新另计为重放，最终有效日历40001次，未修改学习率、损失、采样及高斯控制参数。

![Architecture components](../../docs/autoresearch/omnire_final40k_20261209/architecture.svg)

固定物理机位完成378个测试视图，其中横移198图；三前视、六时刻、±0.1/0.25/0.5/1/2米。另有原机位与+1米两条199帧/10Hz路径，12个重合帧像素差0。66份前视浮点RGB重组像素差0，22组道路/静态深度P90独立CPU归约差0。真实Chrome1440/780/375的新工作台、视频操作及原工作台新增40K阶段通过。

5K至25K黑斑清理和车辆清晰度提升明显；25K至40K原机位继续改善，前视拟合PSNR30.3505→31.8382dB。两帧汇总道路支撑P90在11个横移点中有8个下降，−1米1.6323→1.4307米、+1米1.1709→1.5118米。raw119正向局部回退保留。近车侧缘拖影和大横移车体碎裂仍明显，建议后续优先检查几何及遮挡贡献，不继续自动追加训练。

配置审计确认trainer逐字段相同，其余模型除SMPL模块外逐字段相同。与合并后的官方配置仅六处差异：数据路径、scene_idx、CPU预加载、关闭SMPL输入、移除SMPLNodes、每5K保存。三摄960×640与全部图拟合沿用官方数据默认；该变体准确名称为OmniRe-noSMPL / 官方扩展训练配置 / scene-065 / 40K。

本地工作台`deliverables/research/OmniRe_lateral_40k_20261209/index.html`。完整权重`D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208/weights/full_040000.pt`，2081105238字节，SHA256 a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911。无损gzip及恢复后原字节分别核验，模型和Adam的223个张量、513575911个浮点标量全部有限。远端根目录`/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208`。原S1与固定参考扩散更新0，用户要求保持开机，电源动作0。

CPU入口`build_lateral40_report.py`、`verify_final40.py`；浏览器入口`validate_final40_browser.py`和`validate_main40.py`。GPU入口沿用既有`render_queries.py`和`render_sequence.py`，数据、源码及环境依赖见weights_and_runtime.json。failure_ledger_delta:none；human_verdict:null。

免责声明：本轮为配置对齐的noSMPL单场景适配，不是完整论文基准复现。新机位没有实拍RGB真值，稀疏深度受覆盖与遮挡影响；原机位PSNR为拟合指标。记录车辆时序的连续相机视频不作为驾驶策略闭环证据。
''')
    (REPO / 'docs/RESEARCH_STATUS.md').write_text('''# 当前研究状态

2026-12-09 · OmniRe-noSMPL官方扩展40K训练、固定横移与连续路径完成。

任务`OMNIRE-FINAL40K-20261209`。40K完整检查点及本地无损恢复通过，378测试视图、398连续帧、18拟合图完成。5K至25K改善明显；25K至40K原机位继续提升，但横移收益不一致，raw119正向局部回退保留。两帧道路支撑的11个偏移中8个汇总P90下降，±1米侧缘拖影及±2米碎裂仍明显，未宣布新视角科学验收通过。

同机位198个横移图与5K、25K、历史S1和HUGSIM可交互比较，Chrome三宽和同步视频通过。原位相机与新机位分开，22组稀疏深度CPU复核差0、66组浮点RGB重组差0。官方trainer配置逐字段一致，仅noSMPL与场景/预加载/保存策略差异单列。原S1与固定参考扩散保持原版。

[执行与组件图](../research/omnire_final40k_20261209/README.md) · [配置差异](autoresearch/omnire_final40k_20261209/configuration_alignment.json) · [CPU验证](autoresearch/omnire_final40k_20261209/cpu_verification.json)。原恢复段的4343次重放单列，不增加正式方法日历。GPU保持开机，电源动作0；不恢复旧控制器、不自动追加训练。failure_ledger_delta:none；human_verdict:null。
''')
    index = REPO / 'docs/EXPERIMENTS.md'
    text = index.read_text()
    if 'OMNIRE-FINAL40K-20261209' not in text:
        index.write_text(text + '\n- `OMNIRE-FINAL40K-20261209` [官方扩展40K最终横移与连续路径](../research/omnire_final40k_20261209/README.md)。\n')
    git('add', 'research/omnire_final40k_20261209', 'docs/autoresearch/omnire_final40k_20261209', 'docs/RESEARCH_STATUS.md', 'docs/EXPERIMENTS.md')
    git('diff', '--cached', '--check')
    result = dict(status='VERIFIED', report_files=len(entries), main_files=len(main_entries),
                  manifest_sha256=sha(REPORT / 'publication_manifest.json'),
                  main_manifest_sha256=sha(MAIN / 'final40_publication_manifest.json'),
                  resolved_comparison_references=refs)
    (ROOT / 'final40_publication_verified.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    print(git('diff', '--cached', '--stat').stdout)


def commit(proxy):
    git('diff', '--cached', '--check')
    git('commit', '-m', 'research: finish OmniRe extended 40K lateral evaluation and delivery')
    revision = git('rev-parse', 'HEAD').stdout.strip()
    git('-c', 'http.proxy='+proxy, 'push', '-u', 'origin', BRANCH)
    remote = git('-c', 'http.proxy='+proxy, 'ls-remote', 'origin', 'refs/heads/'+BRANCH).stdout.split()[0]
    assert remote == revision and not git('status', '--porcelain').stdout.strip()
    result = dict(status='PUSHED_AND_VERIFIED', branch=BRANCH, commit=revision, worktree_clean=True)
    (ROOT / 'final40_git_receipt.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['stage', 'commit'])
    p.add_argument('--proxy')
    args = p.parse_args()
    stage() if args.action == 'stage' else commit(args.proxy)
