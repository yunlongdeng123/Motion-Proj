"""Own the complete GPU run, mandatory replay, and lightweight delivery."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

from prepare_workspace import ROOT, SOURCE, hash_file

TRAIN = ROOT/'code/train.py'
CHECK = ROOT/'checks/training_contract.json'
FRONT3 = ROOT.parent/'S1_front3_10k_20261209'
MIN_FREE_BYTES = 18*(1<<30)


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)


def ledger(path):
    with path.open() as stream:
        return [json.loads(row) for row in stream]


def smi(*arguments):
    return subprocess.check_output(['nvidia-smi',*arguments],text=True,timeout=20).strip()


def process_args(pid):
    if pid:
        try:
            return Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except (FileNotFoundError,ProcessLookupError):
            pass
    return ''


def checkpoint(run,step):
    target=run/f'complete_{step:06}.pt'
    receipt=read(target.with_suffix('.pt.json'))
    assert receipt['step']==step and receipt['bytes']==target.stat().st_size
    assert receipt['sha256']==hash_file(target),target
    return target


def checkpoint_candidates(run):
    cands=list(run.glob('complete_*.pt'))+list((run/'rolling').glob('step_*.pt'))
    return sorted(cands,key=lambda path:int(path.stem.rsplit('_',1)[-1]),reverse=True)


def compare_state(before,after):
    """Run the existing all-field CPU equality check on this isolated ABI."""
    import numpy as np
    import torch
    sys.path[:0]=[str(ROOT/k) for k in ('code','base_code','engine')]
    from checkpoint import load
    totals=Counter()

    def equal(a,b,key):
        if torch.is_tensor(a):
            assert torch.equal(a,b),key
            totals['tensors']+=1
        elif isinstance(a,np.ndarray):
            assert np.array_equal(a,b),key
            totals['arrays']+=1
        elif isinstance(a,dict):
            assert a.keys()==b.keys(),key
            for k,value in a.items():
                equal(value,b[k],f'{key}.{k}')
        elif isinstance(a,(list,tuple)):
            assert type(a) is type(b) and len(a)==len(b),key
            for i,(left,right) in enumerate(zip(a,b)):
                equal(left,right,f'{key}[{i}]')
        else:
            assert a==b,key
            totals['leaves']+=1

    equal(load(before),load(after),'state')
    return dict(totals)


class Job:
    def __init__(self,attempt):
        self.attempt=ROOT/'runs'/attempt
        self.attempt.mkdir()
        self.state={
            'pid':os.getpid(),'attempt':attempt,'target_step':10000,
            'contract_sha256':hash_file(CHECK),'stages':{},'recoveries':[],
            'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'gpu':smi('--query-gpu=name,uuid,memory.total','--format=csv,noheader'),
            'power_policy':'KEEP_ON','power_actions':0,
        }

    def publish(self,phase,**extra):
        self.state.update(phase=phase,updated_unix=time.time(),**extra)
        write(self.attempt/'state.json',self.state)
        write(ROOT/'state.json',self.state)

    def wait_gpu(self):
        while True:
            apps = smi('--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader')
            other = read(FRONT3/'state.json') if (FRONT3/'state.json').is_file() else {}
            other_live = 'run_front3.py' in process_args(other.get('pid')) and other.get('status') not in {
                'remote_train_and_review_complete','requires_recovery'}
            if not (apps or other_live):
                self.publish('GPU_AVAILABLE',waiting_for=None)
                return
            self.publish('WAIT_GPU',waiting_for={'processes':apps,'front3_phase':other.get('status') if other_live else None})
            time.sleep(20)

    def execute(self,name,command,run):
        log=ROOT/'logs'/f'{self.attempt.name}_{name}.log'
        with log.open('xb') as stream:
            worker=subprocess.Popen([sys.executable,'-u',*map(str,command)],cwd=ROOT,
                                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            self.publish(name,worker_pid=worker.pid,active_run=str(run),active_log=str(log))
            code=worker.wait()
        self.state['worker_pid']=None
        return code, log

    def train(self,name,method,phase,until,variant,resume=None,shared=False,seconds=0):
        old=self.state['stages'].get(name)
        if old:
            run=Path(old['run'])
            assert checkpoint(run,old['step'])==Path(old['checkpoint'])
            return run,read(run/'finished.json'),list(map(Path,old['segments']))
        segments=[]
        for retry in range(3):
            tag=name if not retry else f'{name}_retry{retry}'
            run=self.attempt/tag
            args=[TRAIN,'--method',method,'--phase',phase,'--until',until,'--output',run,
                  '--shadow-geometry','R','--shadow-objective',variant,'--checkpoint-only']
            if resume:
                args+=['--resume',resume]
            if shared:
                args+=['--shared']
            if seconds:
                args+=['--min-seconds',seconds]
            code,log=self.execute(tag,args,run)
            segments.append(run)
            if code==0:
                proof=read(run/'finished.json')
                step=proof['step']
                assert step==until or (seconds and step>=until),proof
                assert proof['counters']['optimizer_updates']==step,proof
                assert proof['counters']['smoke']==(phase in {'smoke','replay'}),proof
                self.state['stages'][name]={'run':str(run),'step':step,'checkpoint':str(checkpoint(run,step)),
                                           'segments':list(map(str,segments))}
                self.publish(name+'_COMPLETE')
                return run,proof,segments
            error=log.read_text(errors='replace')[-3200:]
            recoverable=any(x in error for x in ('CUDA out of memory','CUDA error','Input/output error','BrokenPipeError'))
            if not recoverable:
                raise RuntimeError(f'{tag} exit {code}: {error}')
            recovered=None
            if phase in {'warmup','formal'}:
                for p in checkpoint_candidates(run):
                    try:
                        meta=read(p.with_suffix('.pt.json'))
                        if meta['step']<until and meta['sha256']==hash_file(p):
                            recovered=p
                            break
                    except (OSError,ValueError,KeyError):
                        continue
            if recovered:
                resume,shared=recovered,False
            self.state['recoveries'].append({'stage':tag,'exit':code,'log':str(log),
                                             'resume':str(resume) if resume else None})
            self.publish('RETRY_TRAINING')
            time.sleep(8)
        raise RuntimeError(f'All attempts failed: {name}')

    def review(self,name,source,step,phase='formal',reference=False,probes=False):
        old=self.state['stages'].get(name)
        if old:
            output=Path(old['review'])
            assert read(output/'review_receipt.json')['sha256']==hash_file(source)
            return output
        for retry in range(2):
            tag=name if not retry else name+'_retry'
            output=self.attempt/tag
            args=[ROOT/'ops/review.py','--checkpoint',source,'--out',output,'--expected-step',step,'--phase',phase]
            if reference:
                args+=['--reference']
            if probes:
                args+=['--probes-only']
            code,log=self.execute(tag,args,output)
            if code==0:
                result=read(output/'review_receipt.json')
                assert result['step']==step and result['sha256']==hash_file(source)
                assert result['validation_count']==(4 if probes else 39)
                assert len(list((output/'frames').glob('*/joint.png')))==(4 if probes else 15)
                self.state['stages'][name]={'step':step,'review':str(output)}
                self.publish(name+'_COMPLETE')
                return output
        raise RuntimeError(f'Failed read-only review: {log}')

    def smoke(self):
        if self.state.get('smoke_receipt'):
            report=read(Path(self.state['smoke_receipt']))
            assert report['contract_sha256']==self.state['contract_sha256']
            return
        run,proof,_=self.train('smoke','SH','smoke',700,'domain',seconds=600)
        sample=ledger(run/'steps.jsonl')
        assert [row['step'] for row in sample]==list(range(1,proof['step']+1))
        assert all(math.isfinite(row['loss']) and row['raw']%5!=4 for row in sample)
        assert proof['active_training_wall_seconds']>=600 and proof['training_cuda_event_seconds']>=600
        key='free_space_loss'
        counted=[r for r in sample if abs(float(r['stats'].get(key,0)))>1e-10]
        assert counted, f'The new {key} was never exercised.'
        anchor=checkpoint(run,600)
        positive_after_anchor=[r['step'] for r in counted if r['step']>600]
        assert positive_after_anchor,'The loss was not exercised after the replay checkpoint.'
        replay_end=max(611,positive_after_anchor[0])
        replay,_,_=self.train('smoke_replay','SH','replay',replay_end,'domain',anchor)
        self.publish('SMOKE_EXACT_STATE')
        probes=compare_state(anchor,replay/'restore_probe_complete.pt')
        old={row['step']:row for row in sample if 600<row['step']<=replay_end}
        errors={}
        for row in ledger(replay/'steps.jsonl'):
            other=old[row['step']]
            assert other['raw']==row['raw']
            errors[row['step']]={'loss':abs(other['loss']-row['loss']),
                                 'free_space_delta':abs(other['stats'].get(key,0)-row['stats'].get(key,0))}
        assert len(errors)==replay_end-600 and max(x['loss'] for x in errors.values())<=.002
        assert max(x['free_space_delta'] for x in errors.values())<=1e-4
        source=checkpoint(run,proof['step'])
        images=self.review('smoke_review',source,proof['step'],phase='smoke')
        receipt={'status':'PASS_600S_GPU_LOSS_SAVE_RESTORE_REPLAY_REVIEW',
                 'contract_sha256':self.state['contract_sha256'],'exact_state_fields':probes,
                 'nonzero_free_space_updates':len(counted),'replay':errors,'replay_end':replay_end,
                 'replayed_nonzero_free_space_step':positive_after_anchor[0],
                 'active_training_wall_seconds':proof['active_training_wall_seconds'],
                 'training_cuda_event_seconds':proof['training_cuda_event_seconds'],
                 'engineering_optimizer_updates':proof['step']+len(errors),
                 'smoke_peak_reserved_mib':max(row['memory_reserved_mib'] for row in sample),
                 'review':str(images),'next_stage_entry':'Same-method complete-state resume, used at the formal 5K boundary'}
        target=self.attempt/'smoke_passed.json'
        write(target,receipt)
        self.publish('SMOKE_PASSED',smoke_receipt=str(target))

    def deliver(self,step,review,reference=None):
        existing=self.attempt/f'delivery_{step:06}.json'
        if existing.exists():
            return
        files={}
        for prefix,home in [('candidate',review),('reference',reference)]:
            if home is None:
                continue
            metrics=home/f'eval/{step:06}/metrics.json'
            pairs=[('metrics.json',metrics),('review_receipt.json',home/'review_receipt.json'),
                   ('lineage_review.json',home/'lineage_review.json')]
            pairs+= [(p.relative_to(home).as_posix(),p) for p in sorted((home/'frames').rglob('*.png'))]
            for name,p in pairs:
                assert p.stat().st_size<(3<<20)
                files[f'{prefix}/{name}']={'path':str(p),'size':p.stat().st_size,'sha256':hash_file(p)}
        receipt=Path(self.state['smoke_receipt'])
        files['smoke_passed.json']={'path':str(receipt),'size':receipt.stat().st_size,'sha256':hash_file(receipt)}
        bundle=self.attempt/f'selected_media_{step:06}.tar.gz'
        temporary=bundle.with_name(bundle.name+'.tmp')
        with tarfile.open(temporary,'w:gz',compresslevel=2) as archive:
            for relative,metadata in files.items():
                archive.add(metadata['path'],arcname=relative,recursive=False)
        temporary.replace(bundle)
        assert bundle.stat().st_size<(36<<20)
        write(existing,{'step':step,'contract_sha256':self.state['contract_sha256'],
                        'files':files,'no_weights':True,'bundle':{
                            'path':str(bundle),'size':bundle.stat().st_size,'sha256':hash_file(bundle)}})
        self.publish(f'MILESTONE_{step}_READY',**{f'delivery_{step}':str(existing)})

    def formal(self):
        assert read(Path(self.state['smoke_receipt']))['status'].startswith('PASS_600S')
        mid,_,a=self.train('formal_0_to_5k','SH','formal',5000,'domain')
        inspect=self.review('review_5k',checkpoint(mid,5000),5000)
        old=self.review('reference_5k',checkpoint(SOURCE/'runs/S1',5000),5000,reference=True)
        self.deliver(5000,inspect,old)
        final,_,b=self.train('formal_5k_to_10k','SH','formal',10000,'domain',checkpoint(mid,5000))
        inspect=self.review('review_10k',checkpoint(final,10000),10000)
        self.deliver(10000,inspect)
        planned={}
        actual_updates=0
        total_active_wall=0.
        total_active_cuda=0.
        for segment in a+b:
            previous_wall=previous_cuda=0.
            for row in ledger(segment/'steps.jsonl'):
                assert row['raw']%5!=4 and math.isfinite(row['loss'])
                row_wall=row['active_training_wall_seconds']-previous_wall
                row_cuda=row['training_cuda_event_seconds']-previous_cuda
                planned[row['step']]=(row,row_wall,row_cuda)
                previous_wall+=row_wall
                previous_cuda+=row_cuda
                actual_updates+=1
            total_active_wall+=previous_wall
            total_active_cuda+=previous_cuda
        assert sorted(planned)==list(range(1,10001))
        counts=Counter(row['raw'] for row,_,_ in planned.values())
        assert len(counts)==160
        self.publish('REMOTE_COMPLETE',formal_updates=10000,replayed_formal_updates=actual_updates-10000,
                     sampled_training_raws=len(counts),active_run=None,worker_pid=None,
                     planned_total_train_iteration_seconds=sum(row_wall for _,row_wall,_ in planned.values()),
                     actual_total_train_iteration_seconds=total_active_wall,
                     actual_total_cuda_event_seconds=total_active_cuda,
                     peak_allocated_mib=max(row['memory_peak_mib'] for row,_,_ in planned.values()),
                     peak_reserved_mib=max(row['memory_reserved_mib'] for row,_,_ in planned.values()),
                     free_space_nonzero_formal_updates=sum(
                        row['stats'].get('free_space_loss',0)>0 for row,_,_ in planned.values()),
                     free_space_row_cap_formal_updates=sum(
                        row['stats'].get('free_space_row_cap_hit',0) for row,_,_ in planned.values()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--attempt',default='r1')
    parser.add_argument('--recover-completed')
    args=parser.parse_args()
    for name in (args.attempt,args.recover_completed):
        if name and not name.replace('_','').isalnum():
            parser.error('Use an alphanumeric attempt name.')
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TMPDIR=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    if shutil.disk_usage(ROOT).free<MIN_FREE_BYTES:
        raise RuntimeError('Insufficient remote workspace for complete checkpoints.')
    with (ROOT/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=read(CHECK)
        for rel,digest in contract['files'].items():
            assert hash_file(ROOT/rel)==digest,rel
        job=Job(args.attempt)
        if args.recover_completed:
            previous=read(ROOT/'runs'/args.recover_completed/'state.json')
            assert previous['contract_sha256']==job.state['contract_sha256']
            job.state.update(stages=previous['stages'])
            if previous.get('smoke_receipt'):
                job.state['smoke_receipt']=previous['smoke_receipt']
        try:
            job.wait_gpu()
            job.smoke()
            job.formal()
        except Exception as error:
            job.publish('REQUIRES_RECOVERY',error=repr(error),worker_pid=None)
            traceback.print_exc()
            raise


if __name__=='__main__':
    main()
