"""发布诊断与待执行方案；只改独立Git工作树，不创建训练队列。"""
from pathlib import Path
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')
REPORT = ROOT / 'report'
REPO = ROOT / 'source_git'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, check=True)


def stage():
    rows = json.loads((REPORT / 'report_manifest.json').read_text())
    for row in rows:
        p = REPORT / row['path']
        if not p.exists() and row['path'].startswith('results/'):
            source = ROOT / row['path'][len('results/'):]
            p.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, p)
        assert p.stat().st_size == row['bytes'] and digest(p) == row['sha256'], str(p)
    (ROOT / 'publication_verified.json').write_text(json.dumps(dict(status='VERIFIED', files=len(rows),
        manifest_sha256=digest(REPORT / 'report_manifest.json'), updated_unix=time.time()), indent=2))
    task = REPO / 'research/s1_novel_view_diagnosis_20261207'
    docs = REPO / 'docs/autoresearch/s1_novel_view_diagnosis_20261207'
    task.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    normalizations = []
    for p in (REPORT / 'ops').glob('*.py'):
        dest = task / p.name
        s = p.read_text(encoding='utf-8-sig')
        normalized = s.rstrip() + '\n'
        assert ast.dump(ast.parse(s)) == ast.dump(ast.parse(normalized))
        dest.write_text(normalized)
        normalizations.append(dict(source=p.name, executed_sha256=digest(p), git_sha256=digest(dest)))
    for name in ['plan_5k.json', 'plan_audit.json', 'diagnosis.json', 'cpu_verification.json', 'verification.json']:
        shutil.copy2(REPORT / name, docs / name)
    for name in ['architecture.svg', 'depth_curve.png', 'lateral_119.png', 'lateral_194.png']:
        shutil.copy2(REPORT / name, docs / name)
    for model in ['s1', 'added5k', 'hugsim']:
        shutil.copy2(ROOT / model / 'metrics.json', docs / (model + '_metrics.json'))
    for name in ['evidence_receipt.json', 'sky_overlap.json', 'sky_exposure.json', 'sky_support.json', 'runtime_adapter.json', 'attempt1.json', 'native_complete.json']:
        shutil.copy2(ROOT / name, docs / name)
    shutil.copytree(REPORT / 'audit_sources', docs / 'audit_sources', dirs_exist_ok=True)
    (docs / 'source_normalization.json').write_text(json.dumps(normalizations, indent=2))
    (task / 'README.md').write_text('''# 原生场景新机位诊断与5K方案

相机小步扫描与只读控制的可重放源码。当前只完成诊断，训练器处于方案阶段。

![Architecture components](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/architecture.svg)

[完整方案](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/plan_5k.json) · [诊断](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/diagnosis.json) · [CPU复核](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/cpu_verification.json)。

远端现场 `/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207`；本地交互报告 `deliverables/research/S1_novel_view_diagnosis_20261207/index.html`。GPU入口 `gpu_probe.py` 仅渲染完整原生场景及固定颜色诊断；`make_plan.py` 仅生成待执行合同，未提供训练启动器。使用原S1与三摄5K精简权重；HUGSIM复用已有同场景权重。所有车辆保留，物理时刻和相机矩阵逐项配对。

运行时沿用冻结完整场景ops，依赖旧现场实际数据和原生CUDA扩展；本轮RGB缓存使用fp32，旧594图逐像素复现。原始字段和来源清单保存在现场 `evidence.tar`，本地已逐文件验收；Git只归档源码、协议和轻量证据。
''', encoding='utf-8')
    archive = REPO / 'docs/archive/2026-12/STATUS_BEFORE_S1_NOVEL_DIAG_20261207.md'
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(REPO / 'docs/RESEARCH_STATUS.md', archive)
    (REPO / 'docs/RESEARCH_STATUS.md').write_text('''# 当前研究状态

2026-12-07 · 原生场景新机位诊断完成，新的5K训练方案待实施。

用户要求先定位原机位附近/远偏移退化，再提供完整5K方案。只读完成原S1、三摄5K、HUGSIM共1134同位姿渲染，另有84颜色控制和84分量raster。相机链最大光心误差1.54微米，594历史图逐像素复现；10–25cm整体较稳，约0.5m起局部退化，1–2m加重。实际同刻天空存在曝光相关色差，fit内部曝光重放：左14.44→3.00、右35.01→2.95灰阶。旧三摄5K深度缓存与损失排除车辆，新增实测车面约束需独立提取。

下一轮正式仍从用户最佳原S1 f2473563…82c428 初始化，新增5K：4100真实RGB步骤与900虚拟几何步骤；相机响应/共享天空、局部表面与错误可见贡献、车辆已观测表面和可恢复拓扑管理。现有三摄5K作为对照。新训练器和新方法smoke尚未实施；训练/扩散/下游前向新增0。

[唯一诊断与方案](autoresearch/s1_novel_view_diagnosis_20261207/diagnosis.json) · [方法源码与输入角色](../research/s1_novel_view_diagnosis_20261207/README.md) · [完整5K合同](autoresearch/s1_novel_view_diagnosis_20261207/plan_5k.json) · [既有失败卡](research_failures/entries/S1-FULL-F01.md)。其他独立驾驶/原生HUGSIM任务继续，未干预其进程或电源。
''', encoding='utf-8')
    index = REPO / 'docs/EXPERIMENTS.md'
    txt = index.read_text()
    if 'S1-NOVEL-VIEW-20261207' not in txt:
        index.write_text(txt + '\n- `S1-NOVEL-VIEW-20261207`：[原生新机位诊断与5K方案](../research/s1_novel_view_diagnosis_20261207/README.md)，[数值/合同](autoresearch/s1_novel_view_diagnosis_20261207/diagnosis.json)。\n')
    failure = REPO / 'docs/research_failures/entries/S1-FULL-F01.md'
    text = failure.read_text()
    if '2026-12-07 · 小位移诊断' not in text:
        failure.write_text(text + '''

## 2026-12-07 · 小位移诊断

只读追加证据，原科学门限与权重不变。6时刻、21机位、3摄、3后端1134主图，raw170拟合帧单列，主归约其余5个回归时刻。原S1/三摄5K/HUGSIM各198旧图像素差0，实际光心传递误差最大1.54微米。重点帧119/194的10–25cm整体较稳，约0.5m起近车/细杆局部拖影，1–2m明显加重；三摄5K道路支持域P90中位数原位0.121、0.5m0.210、1m0.565、2m0.964m。冻结颜色控制仍有主要形变，±0.5m渲染差中位0.396灰阶。

同刻/同世界天空方向的三摄RGB有曝光相关差异；fit140内部70时刻估计低维曝光响应，另外70拟合时刻左14.439→2.995、右35.006→2.954灰阶。旧lidar_fast主动剔除标注车辆点且fs_losses只约束instance==0，新5K需单独提取车辆实测表面监督。新5K拟从原最佳S1重启目标，加入颜色响应、显式三维贡献与新机位几何约束、可恢复拓扑；尚未实现或启动。failure_ledger_delta: updated S1-FULL-F01；human_verdict:null。

证据：[诊断](../../autoresearch/s1_novel_view_diagnosis_20261207/diagnosis.json)，[CPU复核](../../autoresearch/s1_novel_view_diagnosis_20261207/cpu_verification.json)，[方案](../../autoresearch/s1_novel_view_diagnosis_20261207/plan_5k.json)。
''')
    # Keep the existing limitation paragraph last after appending new evidence.
    lines = failure.read_text().splitlines()
    disclaimers = [line for line in lines if line.startswith('免责声明：')]
    if disclaimers:
        body = '\n'.join(line for line in lines if not line.startswith('免责声明：')).rstrip()
        failure.write_text(body + '\n\n' + '\n'.join(disclaimers) + '\n')
    subprocess.run([sys.executable, str(REPO / 'scripts/build_research_failure_index.py')], cwd=REPO, check=True, capture_output=True)
    # Git copies use LF; immutable report/raw sources retain original bytes.
    copied_normalizations = []
    for folder in [task, docs]:
        for p in folder.rglob('*'):
            if p.suffix not in ['.json', '.py', '.md', '.svg']:
                continue
            before = digest(p)
            value = p.read_text(encoding='utf-8-sig')
            normalized = value.rstrip() + '\n'
            if p.suffix == '.py':
                assert ast.dump(ast.parse(value)) == ast.dump(ast.parse(normalized))
            if p.suffix == '.json':
                assert json.loads(value) == json.loads(normalized)
            p.write_text(normalized, encoding='utf-8')
            if digest(p) != before:
                copied_normalizations.append(dict(path=str(p.relative_to(REPO)), raw_sha256=before, git_sha256=digest(p)))
    (docs / 'copied_text_normalization.json').write_text(json.dumps(dict(
        note='Git text is LF-normalized; source SHA values refer to immutable original report/raw copies.',
        files=copied_normalizations), indent=2) + '\n')
    paths = ['research/s1_novel_view_diagnosis_20261207', 'docs/autoresearch/s1_novel_view_diagnosis_20261207',
             'docs/RESEARCH_STATUS.md', 'docs/EXPERIMENTS.md', 'docs/archive/2026-12/STATUS_BEFORE_S1_NOVEL_DIAG_20261207.md', 'docs/research_failures']
    git('add', '--', *paths)
    git('diff', '--cached', '--check')
    print(git('diff', '--cached', '--stat').stdout)
    print(git('diff', '--cached', '--', 'docs/RESEARCH_STATUS.md', 'docs/research_failures/entries/S1-FULL-F01.md').stdout)


def commit():
    git('diff', '--cached', '--check')
    if git('diff', '--cached', '--name-only').stdout.strip():
        git('commit', '-m', 'research(worldsim): diagnose local novel-view decay and propose geometry-aware 5k')
    branch = 'research/s1-novel-view-diagnosis-20261207'
    head = git('rev-parse', 'HEAD').stdout.strip()
    git('push', 'origin', 'HEAD:refs/heads/' + branch)
    remote = git('ls-remote', 'origin', 'refs/heads/' + branch).stdout.split()[0]
    assert head == remote
    receipt = dict(commit=head, branch=branch, remote_ref_verified=True, worktree_clean=not git('status', '--porcelain').stdout.strip(),
                   failure_ledger_delta='updated S1-FULL-F01', updated_unix=time.time())
    (ROOT / 'git_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    if '--commit' in sys.argv:
        commit()
    else:
        stage()
