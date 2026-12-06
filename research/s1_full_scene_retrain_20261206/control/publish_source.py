"""Publish only this isolated task; never stage the user's dirty shared checkout."""
from pathlib import Path
import ast
import os
import shutil
import subprocess
import sys
import json
import time

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, write, sha


def main():
    repo = ROOT/'source_git'
    task = repo/'research/s1_full_scene_retrain_20261206'
    docs = repo/'docs/autoresearch/s1_full_scene_retrain_20261206'
    task.mkdir(parents=True, exist_ok=True); docs.mkdir(parents=True, exist_ok=True)
    files = list((ROOT/'ops').glob('*.py'))+list((ROOT/'control').glob('*.py'))+[ROOT/'plan.json', ROOT/'gpu_commands.json', ROOT/'run_queue.py']
    normalization = []
    for p in files:
        target = task/p.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
        original = p.read_text(encoding='utf-8-sig'); normalized = original.rstrip()+'\n'
        if p.suffix == '.py':
            assert ast.dump(ast.parse(original)) == ast.dump(ast.parse(normalized))
        target.write_text(normalized, encoding='utf-8')
        normalization.append(dict(source=str(p.relative_to(ROOT)), executed_sha256=sha(p), git_sha256=sha(target)))
    shutil.copy2(ROOT/'data/viewpoint_packets.json', task/'viewpoint_packets.json')
    shutil.copy2(ROOT/'data/split.json', task/'split.json')
    (task/'README.md').write_text('''# S1 三前视完整场景重训

从最佳 S1：D＋影域修正10K（f2473563…82c428）权重初始化新目标，重置Adam。三前视共同训练天空、完整静态背景几何、局部道路薄面及车辆已观测规范空间几何。140拟合时刻/420图，39回归与20增量留出共177评价图。原S1可能见过20增量留出；两组独立报告。

```mermaid
flowchart LR
 A[最佳S1原10K] --> T[完整场景联合优化]
 B[三摄RGB / LiDAR / 标定] --> T
 T --> S[天空 / 背景几何 / 道路 / 车辆]
 S --> G[新增5K数值与图像验收]
 G -->|通过| C[完整状态接续至新增10K]
```

冻结合同见plan.json，分阶段CLI见gpu_commands.json。真实GPU约600秒smoke包含完整保存、评价、恢复和第101步独立重放；工程与正式更新分账。5K所有门限通过才继续10K，失败保留证据，不改门限。
正式新增5K已完成，20项继续门限7通过、13未通过，新增10K未启动。侧向PSNR提高约7.70/7.60dB，已支持天空灰区降至0；天空色块、道路所有权与横移几何尚未通过。原S1仍为用户最佳基线。完整恢复权重及精简推理权重已取回本机D盘并验SHA，运行时依赖见权重侧档。

执行目录 `/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206`；本地HTML `deliverables/research/S1_full_scene_retrain_20261206/index.html`。训练恢复须使用现场原字节源码与执行包；Git副本仅归一化行尾，AST与执行版一致。human_verdict保持null。

传感器入口：`control/render_full_scene.py --checkpoint /root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/weights/added5k_inference.pt.gz --output 全新目录`，stdin/stdout JSONL，显式OpenCV相机到世界矩阵、像素K和独立物理秒；支持source/map坐标、删/移车、外部交通位姿。输出RGB/alpha/期望光学深度/方差/所有者可见权重。24组原生评价RGB像素差0。

[继续判定](../../docs/autoresearch/s1_full_scene_retrain_20261206/gate5k.json) · [失败边界](../../docs/research_failures/entries/S1-FULL-F01.md)。

免责声明：同位姿HUGSIM396图采用道路/场景各30K迭代，资产不同，不作为同预算排名。视角探针含raw170训练时刻；绕视实际位移4.4–19.5米，单列压力组。原固定参考二维扩散未参与本轮训练，未观测完整车面仍需独立三维先验验证。
''', encoding='utf-8')
    state = load(ROOT/'queue/live_state.json')
    write(docs/'queue_state.json', state)
    for relative in ['prepared/ready.json', 'receipts/start_identity.json', 'smoke/native_preflight/receipt.json',
                     'smoke/complete.json', 'smoke/gradient_audit.json', 'replay/exact_restore.json',
                     'replay/next_step.json', 'smoke_accepted.json', 'formal_added5k/complete.json',
                     'formal_added5k/baseline/metrics.json', 'formal_added5k/evaluation/metrics.json',
                     'formal_added10k/complete.json', 'formal_added10k/evaluation/metrics.json', 'gate5k.json', 'gate10k.json',
                     'paired_hugsim/complete.json','api_check_5k/complete.json','gpu_work_complete.json',
                     'formal_added5k/evaluation/evidence_manifest.json','formal_added5k/evaluation/visual_review.json',
                     'receipts/final_source_integrity.json','receipts/checkpoint5k_cpu.json',
                     'cpu_metric_replay.json','weights_and_runtime.json']:
        p = ROOT/relative
        if p.exists():
            target = docs/relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, target)
    write(docs/'git_source_normalization.json', dict(note='LF and one final newline; Python AST matches executed files; raw source preserved in execution bundle and task root', files=normalization))
    old = repo/'docs/RESEARCH_STATUS.md'; archive = repo/'docs/archive/2026-12/STATUS_BEFORE_S1_FULL_SCENE_20261206.md'
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(old, archive)
    old.write_text('# 当前研究状态\n\n2026-12-06 · 最佳 S1 三前视完整场景重训。\n\n当前队列状态：`'+state['status']+'`，当前阶段：`'+state['current']+'`。\n\n正式新增5K完成，继续门限7/20通过，10K未启动。侧向真实相机改善、支持天空灰区降至0；前视背景退化，天空接缝、道路可见贡献和横移几何未达标。原S1仍为当前最佳基线。真实GPU smoke及恢复共1650工程更新单列，正式5000；新增扩散/策略前向0。\n\n[唯一队列状态](autoresearch/s1_full_scene_retrain_20261206/queue_state.json)，[方法与源码](../research/s1_full_scene_retrain_20261206/README.md)，[失败边界](research_failures/entries/S1-FULL-F01.md)。完整恢复与推理权重已双端核验，原生字段和输入保留；交互报告包含原S1、新5K、HUGSIM同位姿396图及实际相机光心。其他独立驾驶任务运行期间保持AutoDL开机，不干预其控制器。\n', encoding='utf-8')
    failure = repo/'docs/research_failures/entries/S1-FULL-F01.md'
    shutil.copy2(ROOT/'control/S1-FULL-F01.md',failure)
    subprocess.run([sys.executable,str(repo/'scripts/build_research_failure_index.py')],cwd=repo,check=True,capture_output=True)
    index = repo/'docs/EXPERIMENTS.md'; text = index.read_text()
    if 'S1-FULL-SCENE-20261206' not in text:
        index.write_text(text+'\n- `S1-FULL-SCENE-20261206`：[三前视完整场景重训](../research/s1_full_scene_retrain_20261206/README.md)，[状态与证据](autoresearch/s1_full_scene_retrain_20261206/queue_state.json)。\n', encoding='utf-8')
    for folder in [task, docs]:
        for p in folder.rglob('*'):
            if p.suffix not in ['.json', '.svg', '.md']:
                continue
            original = p.read_text(encoding='utf-8-sig'); normalized = original.rstrip()+'\n'
            if p.suffix == '.json':
                assert json.loads(original) == json.loads(normalized)
            p.write_text(normalized, encoding='utf-8')
    def git(*args):
        return subprocess.run(['git', '-C', str(repo), *args], text=True, capture_output=True, check=True)
    paths = ['research/s1_full_scene_retrain_20261206', 'docs/autoresearch/s1_full_scene_retrain_20261206',
             'docs/RESEARCH_STATUS.md', 'docs/EXPERIMENTS.md', 'docs/archive/2026-12/STATUS_BEFORE_S1_FULL_SCENE_20261206.md',
             'docs/research_failures/entries/S1-FULL-F01.md','docs/research_failures/ENTRIES.md',
             'docs/research_failures/IDS.md','docs/research_failures/VERSIONS.md',
             'docs/research_failures/ids/S1-FULL.md','docs/research_failures/versions/S1-FULL-1.md']
    git('add', '--', *paths); git('diff', '--cached', '--check')
    stat = git('diff', '--cached', '--stat').stdout
    if '--commit' not in sys.argv:
        write(ROOT/'queue/git_staged.json', dict(status='STAGED_FOR_AGENT_REVIEW', stat=stat, paths=paths))
        print(stat)
        return
    if stat:
        git('commit', '-m', 'feat(worldsim): deliver full-scene S1 5k weights and failed view gates')
    head = git('rev-parse', 'HEAD').stdout.strip(); branch = 'research/s1-full-scene-retrain-20261206'
    result = subprocess.run(['git', '-C', str(repo), 'push', 'origin', 'HEAD:refs/heads/'+branch], text=True, capture_output=True,
                            env=dict(os.environ, GIT_TERMINAL_PROMPT='0'), timeout=120)
    receipt = dict(commit=head, branch=branch, push_returncode=result.returncode, push_output=(result.stdout+result.stderr)[-1500:], updated_unix=time.time(), failure_ledger_delta='added S1-FULL-F01', failure_ledger_refs=['S1-FULL-F01'])
    if result.returncode == 0:
        remote = git('ls-remote', 'origin', 'refs/heads/'+branch).stdout.split()[0]
        assert remote == head; receipt['remote_ref_verified'] = True
    write(ROOT/'queue/git_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
