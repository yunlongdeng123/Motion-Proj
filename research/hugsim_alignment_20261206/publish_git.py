"""Only this task's isolated worktree is staged; keep shared dirty files intact."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
from align_common import ROOT,write,sha,power_policy

def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');p.add_argument('--no-push',action='store_true');a=p.parse_args();repo=ROOT/'source_git';task=repo/'research/hugsim_alignment_20261206';task.mkdir(parents=True,exist_ok=True);q=json.loads((ROOT/'queue/state.json').read_text());snapshots=[p for p in (ROOT/'executed').glob('night_queue*/code') if sha(p/'night_queue.py')==q['source_sha256']['night_queue.py']];source=max(snapshots,key=lambda p:p.stat().st_mtime)
    for name,value in q['source_sha256'].items():assert sha(source/name)==value;shutil.copy2(source/name,task/name)
    shutil.copy2(ROOT/'contract.json',task/'contract.json');shutil.copy2(Path(__file__),task/'publish_git.py')
    publication=task/'publication_runtime';publication.mkdir(exist_ok=True)
    for name in ['make_report.py','finalize_artifacts.py']:shutil.copy2(ROOT/'code'/name,publication/name)
    if (ROOT/'observer_local.py').exists():shutil.copy2(ROOT/'observer_local.py',publication/'windows_observer.py')
    docs=repo/'docs/autoresearch/hugsim_alignment_20261206';docs.mkdir(parents=True,exist_ok=True);write(docs/'queue_state.json',q)
    for p in (ROOT/'evidence').glob('*.json'):shutil.copy2(p,docs/p.name)
    for p in (ROOT/'geometry').glob('evaluation_*/metrics.json'):
        target=docs/'geometry'/p.parent.name/'metrics.json';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    for p in (ROOT/'closed_loop').glob('*/complete.json'):
        target=docs/'closed_loop'/p.parent.name/'complete.json';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    original=repo/'docs/RESEARCH_STATUS.md';archive=repo/'docs/archive/2026-12/STATUS_BEFORE_HUGSIM_ALIGNMENT_20261206.md';archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():shutil.copy2(original,archive)
    original.write_text('# 当前研究状态\n\n2026-12-06 · scene-065 HUGSIM 接口对齐与原始 S1 几何修复。\n\n'+f"当前队列状态：`{q['status']}`。先完成 UniAD/VAD/LTF 物理协议、三维查询、IDM 和同场景72回合评测，再进入道路2K、车辆2K、联合1K的几何分支。正式与 smoke 分账，科学门限失败阻断依赖阶段。\n\n原始 S1 父模型为 f2473563…82c428；本轮几何分支仅使用真实 RGB、LiDAR 和标注，扩散监督0。HUGSIM 参考采用官方车辆模板、官方训练架构及实测 LiDAR/SegFormer 预处理；不把适配预处理写成作者原始预处理。\n\n[唯一执行状态与证据](autoresearch/hugsim_alignment_20261206/queue_state.json)。完整数据、权重和 HTML 在 `/root/autodl-tmp/_wsjob/hugsim_alignment_20261206`，本地报告为 `deliverables/research/hugsim_alignment_20261206/index.html`。\n\n最新电源安排见 `queue/power_policy.json`：全部可推进任务、CPU交付、本地SHA核验与Git验证完成后，核对其他任务并执行官方关机；旧KEEP_ON回执保留。不恢复旧控制器。旧研究状态原字节保存在 [归档](archive/2026-12/STATUS_BEFORE_HUGSIM_ALIGNMENT_20261206.md)。\n",encoding='utf-8')
    index=repo/'docs/EXPERIMENTS.md';text=index.read_text();entry='\n- `HUGSIM-ALIGN-20261206`：[队列与证据](autoresearch/hugsim_alignment_20261206/queue_state.json)，[执行源码](../research/hugsim_alignment_20261206/README.md)。\n'
    if 'HUGSIM-ALIGN-20261206' not in text:index.write_text(text+entry,encoding='utf-8')
    (task/'README.md').write_text('''# HUGSIM 接口对齐与几何修复

scene-065；A9=actor10。执行 `night_queue.py`，入口环境、正式预算和门限见 `contract.json`。GPU 权重与数据保留于独立现场，代码不从旧任务恢复控制器。

```mermaid
flowchart LR
 R[真实相机 / LiDAR / 地图] --> C[标定 / 时钟 / 坐标协议]
 C --> S[S1 / 三前视 / HUGSIM 渲染]
 S --> P[UniAD / VAD / LTF]
 P --> A[共同控制器 / 自车动力学]
 A --> W[IDM / 占用 / 道路 / 碰撞]
 W --> S
 W --> E[官方评分 / 物理指标 / 轨迹]
 E --> G[道路 / 车辆 / 联合几何修复]
```

上游几何正式更新上限5K；HUGSIM参考为30K道路加30K场景迭代，原作者最后一轮不更新优化器，实际59,998次。真实GPU smoke、恢复、失败尝试与正式更新分别记录。人工评价保持未填写。
''',encoding='utf-8')
    import ast
    normalization={}
    for p in task.rglob('*'):
        if p.is_file() and p.suffix in ['.py','.md','.json']:
            original=p.read_text(encoding='utf-8-sig');normalized=original.rstrip()+'\n'
            if p.suffix=='.py':assert ast.dump(ast.parse(original))==ast.dump(ast.parse(normalized))
            with p.open('w',encoding='utf-8',newline='\n') as stream:stream.write(normalized)
            normalization[str(p.relative_to(task))]=sha(p)
    # Windows-origin evidence may use CRLF. Normalize only the Git copies;
    # preserve the original receipt bytes in ROOT/evidence.
    for p in docs.rglob('*.json'):
        original=p.read_text(encoding='utf-8-sig');normalized=original.rstrip()+'\n'
        assert json.loads(original)==json.loads(normalized)
        with p.open('w',encoding='utf-8',newline='\n') as stream:stream.write(normalized)
        normalization['docs/'+str(p.relative_to(docs))]=sha(p)
    write(docs/'git_source_normalization.json',dict(note='Git text uses LF and one terminal newline; Python AST checked against executed source; immutable executed bytes retained remotely',normalized_sha256=normalization))
    def git(*args,check=True):return subprocess.run(['git','-C',str(repo),*args],text=True,capture_output=True,check=check)
    paths=['research/hugsim_alignment_20261206','docs/autoresearch/hugsim_alignment_20261206','docs/RESEARCH_STATUS.md','docs/EXPERIMENTS.md','docs/archive/2026-12/STATUS_BEFORE_HUGSIM_ALIGNMENT_20261206.md'];git('add','--',*paths);git('diff','--cached','--check');stat=git('diff','--cached','--stat').stdout
    if stat:git('commit','-m','feat(worldsim): '+('archive HUGSIM alignment results' if a.final else 'queue audited HUGSIM alignment and geometry repair'))
    head=git('rev-parse','HEAD').stdout.strip();receipt=dict(commit=head,branch='research/hugsim-alignment-20261206',source_snapshot=str(source),staged_stat=stat,power_policy=power_policy(),final=a.final,updated_unix=time.time(),failure_ledger_delta='none; engineering recoveries and stage gates retained in task evidence')
    if not a.no_push:
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0');r=subprocess.run(['git','-C',str(repo),'push','origin','HEAD:refs/heads/'+receipt['branch']],capture_output=True,text=True,env=env,timeout=120);receipt.update(push_returncode=r.returncode,push_output=(r.stdout+r.stderr)[-2500:])
        if not r.returncode:remote=git('ls-remote','origin','refs/heads/'+receipt['branch']).stdout.split()[0];assert remote==head;receipt['remote_ref_verified']=True
    git('bundle','create',str(ROOT/'research_source.bundle'),'HEAD');write(ROOT/'queue/git_receipt.json',receipt)
    if a.final:
        assert receipt.get('remote_ref_verified'),receipt;write(ROOT/'queue/git_final_verified.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
