"""独立工作树归档诊断源码与轻量证据；原场景、模型与旧报告不变。"""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import time

ROOT=Path('/root/autodl-tmp/_wsjob/S1_geometry_components_20261207')
REPORT=ROOT/'report'
REPO=ROOT/'source_git'
BASE=Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207/source_git')
BRANCH='research/s1-geometry-components-20261207'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git','-C',str(REPO),*args],capture_output=True,text=True,check=True)


def stage():
    manifest=json.loads((REPORT/'report_manifest.json').read_text())
    for row in manifest:
        p=REPORT/row['path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],row['path']
    if not REPO.exists():
        assert not subprocess.check_output(['git','-C',str(BASE),'status','--porcelain']).strip()
        subprocess.run(['git','-C',str(BASE),'worktree','add','-b',BRANCH,str(REPO),'4868e9c0df566b465f3b03e2138ebea31e5468b3'],check=True,capture_output=True)
    assert git('branch','--show-current').stdout.strip()==BRANCH
    task=REPO/'research/s1_geometry_components_20261207';task.mkdir(parents=True,exist_ok=True)
    docs=REPO/'docs/autoresearch/s1_geometry_components_20261207';docs.mkdir(parents=True,exist_ok=True)
    for p in (REPORT/'ops').glob('*.py'):
        text=p.read_text(encoding='utf-8-sig');normalized=text.rstrip()+'\n'
        assert ast.dump(ast.parse(text))==ast.dump(ast.parse(normalized))
        (task/p.name).write_text(normalized,encoding='utf-8')
    for name in ['diagnosis.json','shape_metrics.json','depth_metrics.json','instance_metrics.json','cpu_verification.json','verification.json']:
        obj=json.loads((REPORT/name).read_text());(docs/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for name in ['architecture.svg','depth_added5k_119.jpg','decomposition_added5k_119.jpg','sh0_added5k_119.jpg','shape_view_1440.png']:
        shutil.copy2(REPORT/name,docs/name)
    for name in ['gpu_complete.json','shape_mass_complete.json','evidence_receipt.json','shape_mass_receipt.json']:
        obj=json.loads((ROOT/name).read_text());(docs/name).write_text(json.dumps(obj,indent=2)+'\n')
    (task/'README.md').write_text('''# 新视角四项补充诊断

冻结用户最佳原S1：D＋影域修正10K，以及既有三摄完整场景新增5K，检查scene-065的raw119/194、原机位与横移±1m；所有车辆保留。

![Architecture components](../../docs/autoresearch/s1_geometry_components_20261207/architecture.svg)

新增366次只读raster，无训练、扩散或下游模型调用。12张完整RGB与上一轮像素完全相同，另一次冷恢复重放12组完整float RGB/alpha完全相同。SH0同时关闭静态/车辆高阶球谐，12组深度/alpha不变；独立实例与完整遮挡可见贡献分别导出。最近白色SUV为A9/actor10，右侧白色皮卡为actor8。

原生GPU入口依赖冻结S1恢复运行时与旧完整场景ops：`/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/ops`，Python为`/root/autodl-tmp/envs/drivingeditor/bin/python`。先`gpu_components.py`，再`gpu_shape_mass.py`；本地CPU脚本`analyze_components.py`、`build_report.py`、`verify_components.py`、`verify_report.py`生成交互报告及独立归约。源码不创建训练队列。CPU路径支持环境变量覆盖；真实Chrome检查使用本机Chrome与SwiftShader WebGL。

当前交互报告：`deliverables/research/S1_geometry_components_20261207/index.html`；远端现场`/root/autodl-tmp/_wsjob/S1_geometry_components_20261207`，完整原始数组在`evidence.tar`及`shape_mass.tar`，本地均保留。原最佳权重和旧报告未改。

[诊断与数据口径](../../docs/autoresearch/s1_geometry_components_20261207/diagnosis.json) · [独立CPU验证](../../docs/autoresearch/s1_geometry_components_20261207/cpu_verification.json) · [真实Chrome验证](../../docs/autoresearch/s1_geometry_components_20261207/verification.json)。

免责声明：本轮两回归时刻、前视、±1m平移不代表所有机位；高长短比本身不判错，道路误差限稀疏静态LiDAR支持域。人工verdict保持空，新5K训练未实施。
''',encoding='utf-8')
    archive=REPO/'docs/archive/2026-12/STATUS_BEFORE_S1_GEOMETRY_COMPONENTS_20261207.md';archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():shutil.copy2(REPO/'docs/RESEARCH_STATUS.md',archive)
    (REPO/'docs/RESEARCH_STATUS.md').write_text('''# 当前研究状态

2026-12-07 · 原生场景新视角四项补充诊断完成；新5K仍处方案阶段。

按用户指定补齐原机位与横移±1m深度、三维高斯中心/尺度/朝向、真实SH0及独立静态背景/最近白车。原S1与已有三摄5K共366次只读raster；12张历史PNG、12组冷恢复float RGB/alpha精确重放。两回归时刻raw119/194，不带编辑；无训练、扩散、下游模型调用。

厚道路核（法向sigma>5cm）承担三摄5K约43.5%–48.2%的静态可见质量。最近白SUV为A9/actor10；主体核心静态贡献仅0.04%–0.13%，独立白车仍有侧缘拖影，优先修车体表面/深度分布及透明边缘。独立背景中原白车核心投影的灰色RGB主要为环境填充（约66%–85%），不能直接认定为静态几何车影。三摄5K的SH0全图差约2.8–3.3灰阶，主要结构问题保留。

[唯一诊断](autoresearch/s1_geometry_components_20261207/diagnosis.json) · [组件图与入口](../research/s1_geometry_components_20261207/README.md) · [既有失败卡](research_failures/entries/S1-FULL-F01.md)。完整交互报告与三维查看器位于本地deliverables/research/S1_geometry_components_20261207。下一轮仍从原最佳S1初始化，按已有完整5K方案优先处理道路厚度/可见贡献和实测车辆表面约束；本轮不启动训练。
''',encoding='utf-8')
    idx=REPO/'docs/EXPERIMENTS.md';text=idx.read_text()
    if 'S1-GEOMETRY-COMPONENTS-20261207' not in text:idx.write_text(text+'\n- `S1-GEOMETRY-COMPONENTS-20261207`：[四项补充诊断](../research/s1_geometry_components_20261207/README.md)，[完整数值](autoresearch/s1_geometry_components_20261207/diagnosis.json)。\n')
    card=REPO/'docs/research_failures/entries/S1-FULL-F01.md';text=card.read_text();lines=text.splitlines();disclaimer=[x for x in lines if x.startswith('免责声明：')]
    if '四项分量诊断' not in text:
        body='\n'.join(x for x in lines if not x.startswith('免责声明：')).rstrip()
        card.write_text(body+'''

## 2026-12-07 · 四项分量诊断

task/run `S1-GEOMETRY-COMPONENTS-20261207/read_only_4_controls`。原S1与三摄5K、raw119/194、实际前视与横移±1m，新增366次只读raster，无优化/扩散。12历史PNG与12组冷恢复float重放完全相同；SH0深度/alpha逐位不变。此处真实SH0与上轮冻结原机位颜色为独立控制，不能混称。

道路附近法向sigma的P90在三摄5K约0.106m；法向sigma>0.05m的道路高斯实际承担约43.5%–48.2%静态可见质量，非仅离线计数。白SUV A9/actor10多数核最大sigma中位0.0249m、P95约0.224m；车体侧缘拖影在独立实例仍在，射线深度分散与少量大核并存，不能归为所有车辆高斯过大。白车高alpha核心静态alphaT约0.04%–0.13%；半透明边缘存在正常多层混合。移除车后的背景灰块RGB约66%–85%来自环境透射，独立背景灰块不直接等于完整场景的静态几何泄漏。

三摄5K的SH0全图变化约2.8–3.3灰阶，结构问题仍在。新增证据支持优先约束道路实际可见表面厚度、车辆已观测表面与深度分布，继续做共享天空曝光一致性。未改变旧门限、最佳权重或5K训练预算；本轮未启动新5K。

[诊断](../../autoresearch/s1_geometry_components_20261207/diagnosis.json) · [方法与组件图](../../../research/s1_geometry_components_20261207/README.md)。failure_ledger_delta: updated S1-FULL-F01；human_verdict:null。
'''+ '\n\n'+'\n'.join(disclaimer)+'\n')
    subprocess.run([sys.executable,str(REPO/'scripts/build_research_failure_index.py')],cwd=REPO,capture_output=True,check=True)
    git('add','research/s1_geometry_components_20261207','docs/autoresearch/s1_geometry_components_20261207',
        'docs/RESEARCH_STATUS.md','docs/EXPERIMENTS.md','docs/research_failures/entries/S1-FULL-F01.md',
        'docs/RESEARCH_FAILURES.md','docs/archive/2026-12/STATUS_BEFORE_S1_GEOMETRY_COMPONENTS_20261207.md')
    git('diff','--cached','--check')
    print(git('diff','--cached','--stat').stdout)
    (ROOT/'publication_verified.json').write_text(json.dumps(dict(status='VERIFIED',files=len(manifest),
        manifest_sha256=sha(REPORT/'report_manifest.json'),updated_unix=time.time()),indent=2))


def commit_push(proxy):
    git('diff','--cached','--check')
    git('commit','-m','research: diagnose S1 depth, covariance and instance artifacts')
    commit=git('rev-parse','HEAD').stdout.strip();git('-c','http.proxy='+proxy,'push','-u','origin',BRANCH)
    ref=git('-c','http.proxy='+proxy,'ls-remote','origin','refs/heads/'+BRANCH).stdout.split()[0]
    assert ref==commit and not git('status','--porcelain').stdout.strip()
    (ROOT/'git_receipt.json').write_text(json.dumps(dict(status='PUSHED_REF_VERIFIED',branch=BRANCH,commit=commit,
        remote_ref=ref,worktree_clean=True,updated_unix=time.time()),indent=2));print('PUSHED',commit)


if __name__=='__main__':
    if sys.argv[1]=='stage':stage()
    elif sys.argv[1]=='commit':commit_push(sys.argv[2])
