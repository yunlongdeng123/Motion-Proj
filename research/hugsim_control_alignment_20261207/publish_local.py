"""Publish owned CPU code and compact evidence from a sparse isolated checkout."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parents[1]/'deliverables/research/hugsim_control_alignment_20261207'
BRANCH='research/hugsim-control-alignment-20261207';BASE='d5dd3fdb29af13c7890a1fc901ba03bf1391d6b8'


def main():
    repo=ROOT/'source_git_sparse';task=repo/'research'/ROOT.name;docs=repo/'docs/autoresearch'/ROOT.name
    task.mkdir(parents=True,exist_ok=True);docs.mkdir(parents=True,exist_ok=True)
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.js'))+[ROOT/'README.md',ROOT/'report_template.html']
    for name in ['frozen_hugsim','sources','gpu_job']:
        paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for name in ['source_manifest.json','checkpoint_audit.json','cpu_checks.json','input_checks.json','gpu_job_manifest.json','gpu_contract.json','analysis_summary.json']:
        paths.append(ROOT/name)
    for name in ['gpu_archive_acceptance.json','gpu_input_acceptance.json','gpu_local_acceptance.json','collision_perception_audit.json','static_contact_audit.json','gpu_result_summary.json']:
        if (ROOT/name).exists():paths.append(ROOT/name)
    for path in paths:
        dest=task/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    (task/'.gitattributes').write_text('* -text\n',encoding='utf-8')
    for path in OUT.iterdir():
        if path.is_file() and path.suffix in ['.json','.html','.js','.svg','.png'] and path.name not in ['git_receipt.json','file_manifest.json','delivery_complete.json']:
            shutil.copy2(path,docs/path.name)
    (docs/'.gitattributes').write_text('* -text\n',encoding='utf-8')
    gpu=OUT.parent/'hugsim_control_alignment_gpu_20261207'
    if gpu.exists():
        gpu_docs=docs/'gpu_results';gpu_docs.mkdir(exist_ok=True)
        for path in gpu.iterdir():
            if path.is_file() and path.suffix in ['.json','.html','.js','.css','.png','.svg'] and path.name not in ['file_manifest.json','gpu_delivery_complete.json','git_receipt.json']:
                shutil.copy2(path,gpu_docs/path.name)
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    def git(*args):
        answer=subprocess.run(['git','-C',str(repo),'-c','http.proxy=http://127.0.0.1:10808']+list(args),env=env,capture_output=True,text=True,encoding='utf-8',timeout=180)
        if answer.returncode:raise RuntimeError('Git '+args[0]+': '+answer.stderr[-1000:])
        return answer.stdout.strip()
    git('merge-base','--is-ancestor',BASE,'HEAD')
    git('add','--','research/'+ROOT.name,'docs/autoresearch/'+ROOT.name)
    changed=git('diff','--cached','--name-only').splitlines()
    assert all(p.startswith(('research/'+ROOT.name+'/','docs/autoresearch/'+ROOT.name+'/')) for p in changed)
    if changed:git('commit','-m','fix(worldsim): validate UniAD adapters in native HUGSIM closed loops')
    head=git('rev-parse','HEAD');git('push','origin','HEAD:refs/heads/'+BRANCH)
    remote=git('ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert remote==head
    assert git('status','--porcelain')==''
    receipt=dict(status='PUSHED_AND_REF_VERIFIED',commit=head,branch=BRANCH,base=BASE,changed_files=len(changed),
        worktree=str(repo),worktree_clean=True,remote_ref_verified=True,original_native_sources_modified=False,
        checkout='sparse isolated worktree; no unrelated checkout changes staged',publication_on_remote=False,gpu_execution_verified=(ROOT/'gpu_input_acceptance.json').exists())
    for path in [ROOT/'git_receipt.json',OUT/'git_receipt.json']:path.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))


if __name__=='__main__':main()
