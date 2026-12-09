"""Run the first 2K formal steps under a cap, then continue from saved state."""
import fcntl
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ops'))
from run_queue import CHECK, FRONT3, TRAIN, Job, checkpoint, checkpoint_candidates, hash_file, read, smi


class ParallelJob(Job):
    def __init__(self):
        super().__init__('r4_parallel')
        self.prefix_segments=[]
        self.prefix_checkpoint=None

    def shared_prefix(self):
        stage='formal_0_to_5k_shared_prefix'
        run=self.attempt/stage
        arg=[ROOT/'diagnostics/memory_capped_entry.py',TRAIN,'--method','SH','--phase','formal',
             '--until',2000,'--output',run,'--shadow-geometry','R','--shadow-objective','domain','--checkpoint-only']
        code,log=self.execute(stage,arg,run)
        self.prefix_segments.append(run)
        if code==0:
            proof=read(run/'finished.json')
            assert proof['step']==proof['counters']['optimizer_updates']==2000 and not proof['counters']['smoke']
            self.prefix_checkpoint=checkpoint(run,2000)
        else:
            # Free allocator state before waiting for the full device.
            error=log.read_text(errors='replace')[-4000:]
            if 'out of memory' not in error.lower():
                raise RuntimeError(f'Shared prefix exited with {code}: {error}')
            for p in checkpoint_candidates(run):
                try:
                    meta=read(p.with_suffix('.pt.json'))
                    if meta['bytes']==p.stat().st_size and meta['sha256']==hash_file(p):
                        self.prefix_checkpoint=p
                        break
                except (OSError,ValueError,KeyError):
                    pass
            self.state['recoveries'].append({'stage':stage,'log':str(log),'reason':'shared_memory_limit',
                                             'resume':str(self.prefix_checkpoint) if self.prefix_checkpoint else None})
        recovered_step=0 if self.prefix_checkpoint is None else read(self.prefix_checkpoint.with_suffix('.pt.json'))['step']
        self.publish('SHARED_PREFIX_COMPLETE',shared_prefix_step=recovered_step,
                     shared_prefix_checkpoint=str(self.prefix_checkpoint) if self.prefix_checkpoint else None)

    def train(self,name,method,phase,until,variant,resume=None,shared=False,seconds=0):
        if name=='formal_0_to_5k':
            resume=self.prefix_checkpoint
            run,proof,segments=super().train(name,method,phase,until,variant,resume,shared,seconds)
            combined=self.prefix_segments+segments
            # A memory allocation failure before the first step has no ledger.
            combined=[p for p in combined if (p/'steps.jsonl').is_file()]
            self.state['stages'][name]['segments']=list(map(str,combined))
            self.publish(name+'_COMPLETE')
            return run,proof,combined
        return super().train(name,method,phase,until,variant,resume,shared,seconds)


def main():
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                      TMPDIR=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1',S1_SHARED_CUDA_LIMIT_MIB='9216')
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for rel,digest in read(CHECK)['files'].items():
            assert hash_file(ROOT/rel)==digest
        assert (ROOT/'coordination').resolve()==(FRONT3/'coordination').resolve()
        assert hash_file(ROOT/'code/phase_barrier.py')==hash_file(FRONT3/'code/phase_barrier.py')
        previous=read(ROOT/'runs/r3/state.json')
        receipt=read(Path(previous['smoke_receipt']))
        assert receipt['contract_sha256']==previous['contract_sha256']==hash_file(CHECK)
        job=ParallelJob()
        job.state.update(stages=previous['stages'],smoke_receipt=previous['smoke_receipt'],
                         shared_formal_allocator_limit_mib=9216)
        try:
            free=int(smi('--query-gpu=memory.free','--format=csv,noheader,nounits').splitlines()[0])
            if free>=14*1024:
                job.shared_prefix()
            else:
                job.publish('SHARED_START_DEFERRED',free_mib=free)
            job.wait_gpu()
            job.formal()
        except Exception as error:
            job.publish('REQUIRES_RECOVERY',worker_pid=None,error=repr(error))
            traceback.print_exc()
            raise


if __name__=='__main__':
    main()
