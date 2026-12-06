"""Publish only owned source, pinned vendor code and compact native evidence."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parent
BRANCH='research/hugsim-native-bridge-20261207'
BASE='c31e13c81a32597cdc1bc58e8e77212ccdc196a9'


def main():
    proxy=json.loads((ROOT.parent/'driving_bev_pre_gpu_20261206/network.json').read_text())['proxy'];env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    for name in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env[name]=proxy
    def git(repo,*args):
        p=subprocess.run(['git','-C',str(repo),'-c','http.proxy='+proxy]+list(args),env=env,capture_output=True,text=True,timeout=180)
        if p.returncode:raise RuntimeError('Git '+args[0]+' failed: '+p.stderr[-1000:])
        return p.stdout.strip()
    repo=ROOT/'source_git'
    if not repo.exists():git(ROOT.parent/'hugsim_alignment_20261206/source_git','worktree','add','--detach',str(repo),BASE)
    task=repo/'research/hugsim_native_bridge_20261207';task.mkdir(parents=True,exist_ok=True)
    sources=list(ROOT.glob('*.py'))+[ROOT/'README.md']
    for directory in ['control','official_client','vendor/HUGSIM']:
        sources.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ['.py','.yaml','.json','.md','.txt','.html','.css','.js'] and '__pycache__' not in p.parts)
    for name in ['official_source_manifest.json','client_source_audit.json','trajdata_source.json','scene065_adapter_contract.json','constraints.txt']:
        if (ROOT/name).exists():sources.append(ROOT/name)
    for p in sources:
        target=task/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    (task/'.gitattributes').write_text('* -text\n')
    docs=repo/'docs/autoresearch/hugsim_native_bridge_20261207';docs.mkdir(parents=True,exist_ok=True)
    for name in ['native_analysis.json','native_control_audit.json','contact_source_audit.json','bridge_formal_summary.json','control_diagnostic_summary.json','perception_recovery_summary.json','local_acceptance.json']:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,docs/name)
    if (ROOT/'publication/receipt.json').exists():shutil.copy2(ROOT/'publication/receipt.json',docs/'remote_archive.json')
    git(repo,'add','--','research/hugsim_native_bridge_20261207','docs/autoresearch/hugsim_native_bridge_20261207')
    # Keep imported official files byte-identical, including authored whitespace.
    git(repo,'-c','core.whitespace=cr-at-eol,-blank-at-eof','diff','--cached','--check','--',
        'research/hugsim_native_bridge_20261207','docs/autoresearch/hugsim_native_bridge_20261207',
        ':(exclude)research/hugsim_native_bridge_20261207/vendor/**',
        ':(exclude)research/hugsim_native_bridge_20261207/official_client/**')
    if git(repo,'diff','--cached','--stat'):git(repo,'commit','-m','feat(worldsim): run native HUGSIM baseline and bridge frozen S1 scenes')
    head=git(repo,'rev-parse','HEAD');git(repo,'push','origin','HEAD:refs/heads/'+BRANCH)
    remote=git(repo,'ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert head==remote
    receipt=dict(commit=head,branch=BRANCH,remote_ref_verified=True,worktree=str(repo),new_training_updates=0,source_files=len(sources))
    (ROOT/'git_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
