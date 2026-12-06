"""Publish only this task's code and compact metrics from an isolated worktree."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE='c31e13c81a32597cdc1bc58e8e77212ccdc196a9'
BRANCH='research/driving-bev-pre-gpu-20261206'


def main():
    network=json.loads((ROOT/'network.json').read_text())
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    proxy=network.get('proxy')
    if proxy:
        for k in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env[k]=proxy
    def git(repo,*args):
        prefix=['git','-C',str(repo)]
        if proxy:prefix+=['-c','http.proxy='+proxy]
        p=subprocess.run(prefix+list(args),env=env,capture_output=True,text=True,timeout=180)
        if p.returncode:raise RuntimeError('Git failed at '+args[0]+' (details retained by Git locally)')
        return p.stdout.strip()
    repo=ROOT/'source_git'
    if not repo.exists():
        git('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/source_git','worktree','add','--detach',str(repo),BASE)
    task=repo/'research/driving_bev_pre_gpu_20261206';task.mkdir(parents=True,exist_ok=True)
    selected=[]
    for sub in ['driving_lab','tests','web','vendor']:
        selected.extend(p for p in (ROOT/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ['.py','.js','.json','.html','.css'])
    for name in ['README.md','requirements-cpu.txt','gpu_contract.json','run_cpu.py','run_gpu.py','import_gpu.py',
                 'policy_capture_worker.py','renderer_bounded_worker.py','run_bounded_probe.py','collect_recorded_gpu.py','import_recorded_capture.py',
                 'local_delivery.py','fetch_resumable.py','post_delivery_power.py','freeze_delivery.py','analyse_gpu.py','audit_perception.py','export_preview.py','export_perception_preview.py','gpu_queue.py','export_gpu_results.py','publish_git.py']:
        if (ROOT/name).exists():selected.append(ROOT/name)
    selected+=list((ROOT/'handoff').glob('*.json'))
    for p in selected:
        dest=task/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    # Preserve the audited exact source bytes through every checkout platform.
    (task/'.gitattributes').write_text('* -text\n')
    docs=repo/'docs/autoresearch/driving_bev_pre_gpu_20261206';docs.mkdir(parents=True,exist_ok=True)
    for p in [ROOT/'linux_cpu_acceptance.json',ROOT/'queue/state.json',ROOT/'queue/gpu_summary.json',
              ROOT/'queue/gpu_behaviour_analysis.json',ROOT/'queue/recorded_capture_receipt.json',ROOT/'queue/perception_task_diagnostic.json']:
        if p.exists():shutil.copy2(p,docs/p.name)
    git(repo,'add','--','research/driving_bev_pre_gpu_20261206','docs/autoresearch/driving_bev_pre_gpu_20261206')
    # Keep audited vendor bytes, including their original terminal blank lines.
    git(repo,'-c','core.whitespace=cr-at-eol,-blank-at-eof','diff','--cached','--check')
    changes=git(repo,'diff','--cached','--stat')
    if changes:git(repo,'commit','-m','feat(driving): add trajectory diagnostics and versioned closed-loop evaluation')
    head=git(repo,'rev-parse','HEAD');git(repo,'push','origin','HEAD:refs/heads/'+BRANCH)
    remote=git(repo,'ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert remote==head
    code={str(p.relative_to(task)):hashlib.sha256(p.read_bytes()).hexdigest() for p in task.rglob('*') if p.is_file()}
    receipt=dict(commit=head,branch=BRANCH,remote_ref_verified=True,code_files=len(code),code_sha256=code,
                 summary_included=(ROOT/'queue/gpu_summary.json').exists(),worktree=str(repo),reconstruction_changes=0)
    (ROOT/'queue/git_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='code_sha256'}),flush=True)


if __name__=='__main__':main()
