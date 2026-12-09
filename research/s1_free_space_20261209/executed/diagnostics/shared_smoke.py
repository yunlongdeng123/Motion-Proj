"""Run the short capped smoke under the existing shared CUDA phase lock."""
import fcntl
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ops'))
from run_queue import CHECK, FRONT3, Job, hash_file, read, smi, write


class BoundedSmoke(Job):
    def execute(self,name,command,run):
        return super().execute(name,[ROOT/'diagnostics/memory_capped_entry.py',*command],run)


def main():
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                      TMPDIR=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for relative,digest in read(CHECK)['files'].items():
            assert hash_file(ROOT/relative)==digest,relative
        coordination=ROOT/'coordination'
        assert coordination.resolve()==(FRONT3/'coordination').resolve()
        assert hash_file(ROOT/'code/phase_barrier.py')==hash_file(FRONT3/'code/phase_barrier.py')
        free=int(smi('--query-gpu=memory.free','--format=csv,noheader,nounits').splitlines()[0])
        assert free>=16*1024,free
        job=BoundedSmoke('shared_smoke')
        job.state['engineering_allocator_limit_mib']=11264
        args=['--attempt','r2']
        try:
            job.smoke()
            args+=['--recover-completed','shared_smoke']
        except BaseException as error:
            job.publish('SHARED_SMOKE_REQUEUED',error=repr(error))
            traceback.print_exc()
    # The uncapped formal queue requires GPU exclusivity. If engineering needed
    # more headroom, it repeats the smoke from scratch before starting formal.
    os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'ops/run_queue.py'),*args])


if __name__=='__main__':
    main()
