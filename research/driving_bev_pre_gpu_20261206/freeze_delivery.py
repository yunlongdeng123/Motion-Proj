"""Freeze the current trajectory workbench, exact source and optional remote mirror."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

from driving_lab.common import OUT,STAGE,read,sha,write

HOST='wm-vgpu-1011';REMOTE='/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206'
PY='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mirror-remote',action='store_true');a=parser.parse_args()
    source=OUT/'source';source.mkdir(exist_ok=True)
    receipt=read(STAGE/'handoff/cpu_acceptance.json')
    for name,digest in receipt['code_sha256'].items():
        p=STAGE/name;assert sha(p)==digest,name
        q=source/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    shutil.copy2(STAGE/'handoff/cpu_acceptance.json',OUT/'acceptance.json')
    with zipfile.ZipFile(OUT/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file():z.write(p,'source/'+str(p.relative_to(source)).replace('\\','/'))
    # Dynamic queue snapshots are separate receipts, not immutable payload members.
    excluded={'file_manifest.json','publication.json','remote_publication_receipt.json','git_publication_receipt.json',
              'gpu_delivery_receipt.json','queue_live.json','queue_live.js','local_observer_status.json'}
    files={str(p.relative_to(OUT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in excluded and p.suffix!='.tmp'}
    write(OUT/'file_manifest.json',files)
    target=STAGE/'publication';target.mkdir(exist_ok=True);archive=target/'trajectory_workbench.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(OUT/name,name)
        z.write(OUT/'file_manifest.json','file_manifest.json')
    state='GPU_RESULTS_VERIFIED' if (OUT/'gpu_delivery_receipt.json').exists() else 'CPU_AND_RECORDED_INPUT_CAPTURE_VERIFIED_GPU_QUEUE_ACTIVE'
    publication=dict(status=state,archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        manifest_files=len(files),manifest_sha256=sha(OUT/'file_manifest.json'),
        viewer_cases=len(read(OUT/'catalog.json')),reconstruction_changes=0,created_unix=time.time(),
        external_inputs='camera paths reference the separately SHA-verified original and GPU-download assets')
    write(OUT/'publication.json',publication)
    if a.mirror_remote:
        p=subprocess.run(['ssh',HOST,'mkdir','-p',REMOTE+'/local_publication'],capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr[-500:]
        destination=REMOTE+'/local_publication/'+publication['archive_sha256']+'.zip'
        p=subprocess.run(['scp',str(archive),HOST+':'+destination],capture_output=True,text=True,timeout=600);assert p.returncode==0,p.stderr[-500:]
        for name in ['gpu_behaviour_analysis.json','recorded_capture_receipt.json','perception_task_diagnostic.json']:
            if (OUT/name).exists():
                p=subprocess.run(['scp',str(OUT/name),HOST+':'+REMOTE+'/queue/'+name],capture_output=True,text=True,timeout=40);assert p.returncode==0,p.stderr[-500:]
        code='import hashlib,json,pathlib; p=pathlib.Path('+repr(destination)+'); print(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)))'
        p=subprocess.run(['ssh',HOST,PY,'-'],input=code,capture_output=True,text=True,timeout=40);assert p.returncode==0,p.stderr[-500:]
        result=json.loads(p.stdout);assert result['sha256']==publication['archive_sha256'] and result['bytes']==publication['archive_bytes']
        write(OUT/'remote_publication_receipt.json',dict(**result,path=destination,verified=True))
        p=subprocess.run(['ssh',HOST,PY,REMOTE+'/publish_git.py'],capture_output=True,text=True,timeout=240);assert p.returncode==0,p.stderr[-1000:]
        write(OUT/'git_publication_receipt.json',json.loads(p.stdout))
    print(json.dumps(publication,ensure_ascii=False))


if __name__=='__main__':main()
