"""Durable resource-aware smoke -> diagnostic evaluation queue; no power operation."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PY='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python'


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--resume-formal-run');args=parser.parse_args()
    queue=ROOT/'queue';queue.mkdir(exist_ok=True)
    lock=(queue/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status='RUNNING',phase='WAIT_RESOURCE',pid=os.getpid(),reconstruction_changes=0,
               created_unix=time.time(),power_policy='complete validation and delivery before power decision')
    def save():
        state['updated_unix']=time.time();write(queue/'state.json',state)
        write(ROOT/'RESOURCE_LEASE.json',dict(active=state['status']!='COMPLETE',pid=os.getpid(),
            task='driving items2to5; trajectory, policy, traffic and evidence',phase=state['phase'],
            state=str(queue/'state.json'),power_policy=state['power_policy'],updated_unix=time.time()))
    environment=dict(os.environ,DRIVING_RAW='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206',
        DRIVING_OUT=str(ROOT/'publication'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    try:
        quiet=None
        while True:
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
            current=int(Path('/sys/fs/cgroup/memory.current').read_text());limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
            memory_stat=dict((line.split()[0],int(line.split()[1])) for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
            reclaimable=memory_stat.get('inactive_file',0)
            leases=[]
            for p in ROOT.parent.glob('*/RESOURCE_LEASE.json'):
                if p.parent==ROOT:continue
                try:
                    d=json.loads(p.read_text());pid=int(d.get('pid',0));proc=Path('/proc')/str(pid)/'cmdline'
                    if d.get('active') and pid>0 and proc.exists() and str(p.parent).encode() in proc.read_bytes():
                        leases.append(dict(path=str(p),pid=pid,task=d.get('task'),phase=d.get('phase')))
                except (ValueError,OSError):pass
            state.update(gpu_compute_pids=apps,available_host_bytes=limit-current,
                reclaimable_file_bytes=reclaimable,effective_available_host_bytes=limit-current+reclaimable,preceding_leases=leases)
            # A keepalive/power lease does not reserve an idle GPU exclusively.
            # Actual compute processes and memory are the execution gate.
            ready=not apps and limit-current+reclaimable>40*(1<<30)
            quiet=(quiet or time.time()) if ready else None
            save()
            if quiet and time.time()-quiet>=15:break
            time.sleep(10)
        phases=[('GPU_FORMAL','--formal')] if args.resume_formal_run else [('GPU_SMOKE','--smoke'),('GPU_FORMAL','--formal')]
        for phase,flag in phases:
            state.update(phase=phase);save()
            log=(queue/(phase.lower()+'.log')).open('a' if args.resume_formal_run else 'w')
            command=[PY,'-Bu',str(ROOT/'run_gpu.py'),flag]
            if args.resume_formal_run:command+=['--resume-formal-run',args.resume_formal_run]
            child=subprocess.Popen(command,cwd=ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child_pid']=child.pid;save()
            while child.poll() is None:save();time.sleep(10)
            log.close();state[phase.lower()+'_returncode']=child.returncode;save()
            if child.returncode:raise RuntimeError(phase+' failed; inspect '+str(queue/(phase.lower()+'.log')))
        for phase,script in [('EXPORT','export_gpu_results.py'),('GIT_PUBLISH','publish_git.py')]:
            state.update(phase=phase);save()
            with (queue/(phase.lower()+'.log')).open('w') as log:
                result=subprocess.run([PY,'-Bu',str(ROOT/script)],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(phase+' failed; inspect '+str(queue/(phase.lower()+'.log')))
        state.update(phase='GPU_COMPLETE_AWAITING_DELIVERY',status='GPU_COMPLETE',completed_unix=time.time());save()
        while not (queue/'local_delivery_ack.json').exists():save();time.sleep(10)
        ack=json.loads((queue/'local_delivery_ack.json').read_text())
        exported=json.loads((queue/'export.json').read_text());git=json.loads((queue/'git_receipt.json').read_text())
        assert ack['archive_sha256']==exported['sha256'] and ack['git_commit']==git['commit']
        assert ack['local_manifest_verified'] and ack['viewer_import_verified']
        state.update(phase='DELIVERY_VERIFIED',status='COMPLETE');save()
    except Exception as error:
        state.update(status='ENGINEERING_FAILED',error=repr(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()
