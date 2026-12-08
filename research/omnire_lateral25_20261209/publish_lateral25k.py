"""独立归档25K横移结果和续训入口，不暂存共享工作树的改动。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
PUBLICATION = ROOT/'publication/reports'
REPORT = PUBLICATION/'OmniRe_lateral_25k_20261208'
REPO = ROOT/'lateral25_source_git'
BRANCH = 'research/omnire-lateral25-resume-20261209'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, check=True)


def stage():
    manifest = json.loads((REPORT/'publication_manifest.json').read_text())
    for row in manifest:
        target = REPORT/row['path']
        if not target.exists() and row['path'].startswith('images/'):
            folder, filename = Path(row['path']).parts[1:]
            if folder == '25k':
                raw, case, camera = filename[:-4].split('_', 2)
                source = ROOT/'renders/25k_lateral_r2'/str(int(raw))/case/camera/'rgb.png'
            else:
                raw, camera = filename[:-4].split('_', 1)
                index = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'].index(camera)
                source = ROOT/'renders/25k_lateral_r2/native_factual'/f'{raw}_{index}'/'gt.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        assert target.stat().st_size == row['bytes'] and sha(target) == row['sha256'], row['path']
    old_report = PUBLICATION/'S1_novel_view_diagnosis_20261207'
    if not old_report.exists():
        old_report.symlink_to('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207/report', target_is_directory=True)
    primary = PUBLICATION/'OmniRe_scene065_gpu_20261208'
    (primary/'results').mkdir(parents=True, exist_ok=True)
    for label, source in [('5k', ROOT/'renders/5k_native_r2'), ('25k', ROOT/'renders/25k_lateral_r2')]:
        path = primary/'results'/label
        if not path.exists():
            path.symlink_to(source, target_is_directory=True)
    references = primary/'references'
    if not references.exists():
        references.symlink_to('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207/report/results', target_is_directory=True)
    if not REPO.exists():
        subprocess.run(['git', '-C', str(ROOT/'source_git'), 'worktree', 'add', '-b', BRANCH, str(REPO),
                        '6faa5985120e76ca51bddaa2bf13a234e9697e17'], capture_output=True, check=True)
    code = REPO/'research/omnire_lateral25_20261209'
    docs = REPO/'docs/autoresearch/omnire_lateral25_20261209'
    code.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    for path in (REPORT/'ops').glob('*.py'):
        (code/path.name).write_text(path.read_text(encoding='utf-8-sig').rstrip()+'\n')
    for name in ['cpu_verification.json', 'browser_validation.json', 'main_viewer_validation.json',
                 'depth_curves.json', 'visual_review.json']:
        obj = json.loads((REPORT/name).read_text())
        (docs/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    for path in (REPORT/'records').glob('*.json'):
        obj = json.loads(path.read_text(encoding='utf-8-sig'))
        (docs/path.name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    for name in ['architecture.svg', 'lateral_119_positive.png', 'lateral_194_negative.png', 'depth_curve.png']:
        shutil.copy2(REPORT/name, docs/name)
    (code/'README.md').write_text('''# OmniRe 25K 横移与40K续训

冻结原配置的完整25K检查点完成198个横移视图，六个时刻、三摄、11个平移量。前视66份浮点场及18张拟合原机位图保留。并行过程中训练从27,714步推进到28,531步，推理进程显存约2.5GiB，训练约9.3GiB。原生完整恢复入口的三摄复核图像素差0。

![Architecture components](../../docs/autoresearch/omnire_lateral25_20261209/architecture.svg)

主训练从完整25K恢复，原进程停在29,343步且25K后未完整保存，4,343步作为必要重放记账。前10步采样和高斯数均与历史相同，下一步浮点差沿用已测原生CUDA变化的记录。40K按原日历继续，完整保存后由恢复控制器调用378同机位渲染、分量、深度及199帧连续路径，另有无损完整检查点压缩控制器。第一次恢复预检的Path/mmap参数问题和第一次独立渲染缺CUDA路径问题均在单独现场保留。

本地工作台为`deliverables/research/OmniRe_lateral_25k_20261208/index.html`，原始包及306项数据在`D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208/lateral25k`。GPU入口`render_lateral_checkpoint.py`只读取权重。CPU入口`build_lateral_report.py`和`verify_lateral_report.py`生成/验证离线对照。远端根目录为`/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208`，查询使用原生帧索引状态。

免责声明：25K为中途权重，OmniRe使用全部199时刻/597图拟合，历史S1三摄使用140拟合时刻。原生帧索引与历史曝光时序存在差别，深度比较限共同稀疏支持域，人工verdict保持空。
''')
    latest = json.loads((ROOT/'state.json').read_text())
    with (Path(latest['run'])/'train.jsonl').open('rb') as stream:
        byte_count = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, byte_count-8192))
        last = json.loads(stream.read().split(b'\n')[-2])
    (REPO/'docs/RESEARCH_STATUS.md').write_text(f'''# 当前研究状态

2026-12-09 · OmniRe原配置25K恢复至40K，25K横移测试已并行完成。

任务 `OMNIRE-LATERAL25-20261209`。原配置、学习率和原生采样日历下，25K完整状态从25001继续到40000。最近核验step {last['step']}，主训练PID {latest['child_pid']}，恢复控制器PID22854。完整30K检查点已落盘，原进程25K之后至29,343步的4,343次未落盘更新作为重放记账。

198个25K横移图、66份前视浮点场、18张拟合机位图和三路原生入口冷复核完成。散点暗斑减少、车辆原位更清楚，±1m仍见侧缘拖影，±2m分层更明显；按原计划继续40K复核。图像与字段重组66项像素差0，共用道路支撑P90的独立归约差0，Chrome1440/780/375通过。

[横移入口与组件图](../research/omnire_lateral25_20261209/README.md) · [并行容量](autoresearch/omnire_lateral25_20261209/parallel_capacity_passed.json) · [恢复记录](autoresearch/omnire_lateral25_20261209/resume_preflight.json)。原始字段已取回，GPU继续开机；根任务40K后的GPU评价队列继续，未执行电源动作。failure_ledger_delta:none；human_verdict:null。
''')
    index = REPO/'docs/EXPERIMENTS.md'
    text = index.read_text()
    if 'OMNIRE-LATERAL25-20261209' not in text:
        index.write_text(text+'\n- `OMNIRE-LATERAL25-20261209` [25K同机位横移与40K恢复](../research/omnire_lateral25_20261209/README.md)。\n')
    git('add', 'research/omnire_lateral25_20261209', 'docs/autoresearch/omnire_lateral25_20261209',
        'docs/RESEARCH_STATUS.md', 'docs/EXPERIMENTS.md')
    git('diff', '--cached', '--check')
    print(git('diff', '--cached', '--stat').stdout)
    (ROOT/'lateral25_publication_verified.json').write_text(json.dumps(dict(
        files=len(manifest), manifest_sha256=sha(REPORT/'publication_manifest.json'), status='VERIFIED',
        updated_unix=time.time()), indent=2))


def commit(proxy):
    git('diff', '--cached', '--check')
    git('commit', '-m', 'research: resume OmniRe 40K and validate parallel 25K lateral views')
    revision = git('rev-parse', 'HEAD').stdout.strip()
    git('-c', 'http.proxy='+proxy, 'push', '-u', 'origin', BRANCH)
    remote = git('-c', 'http.proxy='+proxy, 'ls-remote', 'origin', 'refs/heads/'+BRANCH).stdout.split()[0]
    assert remote == revision and not git('status', '--porcelain').stdout.strip()
    result = dict(status='PUSHED_AND_VERIFIED', branch=BRANCH, commit=revision, worktree_clean=True)
    (ROOT/'lateral25_git_receipt.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['stage', 'commit'])
    parser.add_argument('--proxy', default='http://127.0.0.1:43313')
    args = parser.parse_args()
    if args.action == 'stage':
        stage()
    else:
        commit(args.proxy)
