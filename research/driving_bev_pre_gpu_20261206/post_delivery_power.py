"""Apply the standing shutdown rule only after verified delivery and all other work."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
REMOTE='/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206'
PY='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python'
HOST='wm-vgpu-1011'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');q.replace(p)


def audit():
    assert os.name=='posix' and str(ROOT)==REMOTE
    blockers=[];identity=read(ROOT/'handoff/gpu_identity.json')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader'],capture_output=True,text=True)
    current_gpu=gpu.stdout.strip()
    if gpu.returncode or boot!=identity['boot_id'] or current_gpu!=identity['gpu']:blockers.append('GPU mode or startup identity differs')
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
    if apps.returncode or apps.stdout.strip():blockers.append('GPU compute processes remain')
    lease_records=[]
    for name in ['RESOURCE_LEASE.json','POWER_DEPENDENCY.json']:
        for p in ROOT.parent.glob('*/'+name):
            try:
                d=read(p);pid=int(d.get('pid',0));proc=Path('/proc',str(pid),'cmdline')
                if d.get('active') and pid>0 and proc.exists() and str(p.parent).encode() in proc.read_bytes():
                    lease_records.append(dict(path=str(p),pid=pid,phase=d.get('phase')))
                elif d.get('active') and d.get('source_task'):
                    source=Path(d['source_task'])
                    if not (source/'delivery_complete.json').exists() and not (p.parent/'delivery_complete.json').exists():
                        blockers.append('Unclosed task handoff remains: '+str(p))
            except (ValueError,OSError):blockers.append('Unreadable resource dependency '+str(p))
    if lease_records:blockers.append('Other resource or delivery dependencies remain')
    active=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            exe=(proc/'exe').resolve().name
            if not exe.startswith('python'):continue
            cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if '/bin/jupyter-lab ' in cmd or '/bin/tensorboard ' in cmd:continue
            active.append(dict(pid=int(proc.name),command=cmd[:500]))
        except OSError:continue
    if active:blockers.append('Active Python or experiment/controller process remains')
    for command in ['atq','crontab']:
        if not shutil.which(command):continue
        result=subprocess.run([command]+(['-l'] if command=='crontab' else []),capture_output=True,text=True,timeout=5)
        lines=[s for s in result.stdout.splitlines() if s.strip() and not s.lstrip().startswith('#')]
        if lines:blockers.append('Scheduled jobs remain: '+command)
    try:
        state=read(ROOT/'queue/state.json');ack=read(ROOT/'queue/local_delivery_ack.json')
        exported=read(ROOT/'queue/export.json');git=read(ROOT/'queue/git_receipt.json')
        assert state['status']=='COMPLETE' and state['phase']=='DELIVERY_VERIFIED'
        assert ack['local_manifest_verified'] and ack['viewer_import_verified']
        assert ack['archive_sha256']==exported['sha256'] and ack['git_commit']==git['commit'] and git['summary_included'] and git['remote_ref_verified']
    except (OSError,AssertionError,KeyError):blockers.append('This task delivery has not completed')
    return dict(ready_to_shutdown=not blockers,blockers=blockers,boot_id=boot,gpu=current_gpu,
        compute_pids=apps.stdout.strip(),active_dependencies=lease_records,active_python=active,checked_unix=time.time())


def remote_call(*flags):
    p=subprocess.run(['ssh','-o','ConnectTimeout=12',HOST,PY,REMOTE+'/post_delivery_power.py',*flags],capture_output=True,text=True,timeout=40)
    if p.returncode:raise RuntimeError('Remote power audit failed: '+p.stderr[-500:])
    return json.loads(p.stdout)


def local_close():
    assert os.name=='nt'
    folder=ROOT/'power';folder.mkdir(exist_ok=True);start=time.time()
    while time.time()-start<4*3600:
        state=remote_call('--remote-audit');write(folder/'last_audit.json',state)
        if state['ready_to_shutdown']:break
        time.sleep(30)
    else:
        write(folder/'closure_state.json',dict(status='KEPT_ON_OTHER_DEPENDENCIES',last_audit=state));return
    # Require a second independent, quiet audit before creating the concrete intent.
    time.sleep(10);second=remote_call('--remote-audit')
    if not second['ready_to_shutdown']:return local_close()
    ack=read(ROOT/'gpu_download/local_delivery_ack.json')
    intent=dict(action='official bash /usr/bin/shutdown',authorization='standing project rule: complete all work then shutdown GPU instance',
        boot_id=state['boot_id'],gpu=state['gpu'],delivery_ack=ack,audits=[state,second],created_unix=time.time())
    write(folder/'shutdown_intent.json',intent);digest=hashlib.sha256((folder/'shutdown_intent.json').read_bytes()).hexdigest()
    p=subprocess.run(['scp',str(folder/'shutdown_intent.json'),HOST+':'+REMOTE+'/power/shutdown_intent.json'],capture_output=True,text=True,timeout=40)
    assert p.returncode==0,p.stderr[-500:]
    issued=subprocess.run(['ssh','-o','ConnectTimeout=12',HOST,PY,REMOTE+'/post_delivery_power.py','--shutdown-sha',digest],capture_output=True,text=True,timeout=45)
    checks=[]
    for _ in range(3):
        time.sleep(5);p=subprocess.run(['ssh','-o','ConnectTimeout=8','-o','ConnectionAttempts=1',HOST,'true'],capture_output=True,text=True,timeout=12)
        checks.append(dict(returncode=p.returncode,connection_refused='Connection refused' in p.stderr))
    receipt=dict(status='SSH_REFUSED_AFTER_SHUTDOWN' if all(c['connection_refused'] for c in checks) else 'SHUTDOWN_ISSUED_REQUIRES_REVIEW',
        intent_sha256=digest,command_returncode=issued.returncode,command_output=issued.stdout[-1000:],ssh_checks=checks,
        cloud_console_queried=False,recorded_unix=time.time())
    write(folder/'shutdown_receipt.json',receipt)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--remote-audit',action='store_true');parser.add_argument('--shutdown-sha');args=parser.parse_args()
    if args.remote_audit:
        (ROOT/'power').mkdir(exist_ok=True);print(json.dumps(audit()));return
    if args.shutdown_sha:
        intent=ROOT/'power/shutdown_intent.json';assert hashlib.sha256(intent.read_bytes()).hexdigest()==args.shutdown_sha
        d=read(intent);state=audit();assert state['ready_to_shutdown'] and d['boot_id']==state['boot_id'] and d['gpu']==state['gpu']
        write(ROOT/'power/execution.json',dict(intent_sha256=args.shutdown_sha,final_audit=state,command='bash /usr/bin/shutdown'))
        print(json.dumps(dict(status='FINAL_AUDIT_PASSED_SHUTDOWN_ISSUED',intent_sha256=args.shutdown_sha)),flush=True)
        result=subprocess.run(['bash','/usr/bin/shutdown']);sys.exit(result.returncode)
    local_close()


if __name__=='__main__':main()
