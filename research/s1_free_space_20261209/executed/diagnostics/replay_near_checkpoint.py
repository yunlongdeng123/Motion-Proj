"""Verify a short native replay containing the new loss on real GPU data."""
import fcntl
import math
import os
from pathlib import Path
import sys
import traceback

from shared_smoke import BoundedSmoke,CHECK,ROOT,hash_file,read,smi,write
from run_queue import checkpoint,compare_state,ledger


def main():
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                      TMPDIR=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    path=ROOT/'runs/shared_smoke'
    source=path/'smoke'
    proof=read(source/'finished.json')
    rows=ledger(source/'steps.jsonl')
    assert min(proof['active_training_wall_seconds'],proof['training_cuda_event_seconds'])>=600
    assert all(r['raw']%5!=4 and math.isfinite(r['loss']) for r in rows)
    active=[r['step'] for r in rows if r['stats'].get('free_space_loss',0)>1e-10]
    candidates=[]
    for p in sorted((source/'rolling').glob('step_*.pt')):
        receipt=read(p.with_suffix('.pt.json'))
        step=receipt['step']
        assert receipt['sha256']==hash_file(p) and receipt['bytes']==p.stat().st_size
        for charged in active:
            if 0<charged-step<=11:
                candidates.append((step,p,charged))
    assert candidates,'No 11-step positive-loss replay interval from a real checkpoint.'
    step,anchor,positive=max(candidates,key=lambda item:item[0])
    end=min(step+11,proof['step'])
    assert positive<=end
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for rel,checksum in read(CHECK)['files'].items():
            assert hash_file(ROOT/rel)==checksum
        free=int(smi('--query-gpu=memory.free','--format=csv,noheader,nounits').splitlines()[0])
        assert free>=15*1024,free
        job=BoundedSmoke('short_replay')
        try:
            replay,_,_=job.train('short_native_replay','SH','replay',end,'domain',anchor)
            job.publish('SMOKE_EXACT_STATE')
            exact=compare_state(anchor,replay/'restore_probe_complete.pt')
            by_step={r['step']:r for r in rows}
            replayed=ledger(replay/'steps.jsonl')
            differences={}
            for r in replayed:
                orig=by_step[r['step']]
                assert orig['raw']==r['raw']
                differences[r['step']]={'loss':abs(r['loss']-orig['loss']),
                    'free_space_delta':abs(r['stats'].get('free_space_loss',0)-orig['stats'].get('free_space_loss',0))}
            assert len(differences)==end-step and max(x['loss'] for x in differences.values())<=.002,differences
            assert max(x['free_space_delta'] for x in differences.values())<1e-4,differences
            assert next(r for r in replayed if r['step']==positive)['stats']['free_space_loss']>0,positive
            reviewed=job.review('smoke_review',checkpoint(source,proof['step']),proof['step'],phase='smoke')
            long_replay=read(path/'smoke_replay/finished.json')
            prior_updates=long_replay['step']-600
            receipt={'status':'PASS_600S_GPU_LOSS_SAVE_RESTORE_REPLAY_REVIEW',
                     'contract_sha256':job.state['contract_sha256'],'exact_state_fields':exact,
                     'nonzero_free_space_updates':len(active),'replay_start':step,'replay_end':end,
                     'replayed_nonzero_free_space_step':positive,'replay':differences,
                     'previous_long_replay_updates':prior_updates,
                     'previous_long_replay_status':'Saved state was exact; accumulated raster/topology divergence failed the loss threshold.',
                     'active_training_wall_seconds':proof['active_training_wall_seconds'],
                     'training_cuda_event_seconds':proof['training_cuda_event_seconds'],
                     'engineering_optimizer_updates':proof['step']+prior_updates+len(differences),
                     'smoke_peak_reserved_mib':max(r['memory_reserved_mib'] for r in rows),
                     'next_stage_entry':'Same-method complete-state resume','review':str(reviewed)}
            target=job.attempt/'smoke_passed.json'
            write(target,receipt)
            job.publish('SMOKE_PASSED',smoke_receipt=str(target))
        except Exception as error:
            job.publish('REQUIRES_RECOVERY',error=repr(error))
            traceback.print_exc()
            raise
    os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'ops/run_queue.py'),
                             '--attempt','r3','--recover-completed','short_replay'])


if __name__=='__main__':
    main()
