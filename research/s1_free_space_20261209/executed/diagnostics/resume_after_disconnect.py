"""Continue the interrupted formal run from the newest verified saved state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ops'))
from run_queue import CHECK, FRONT3, MIN_FREE_BYTES, Job, checkpoint_candidates, hash_file, process_args, read, smi


SHARED_LIMIT_MIB = 10240
PEER = ROOT.parent / 'S1_front3_20k_20261209'


def saved_state(run, limit):
    for path in checkpoint_candidates(run):
        try:
            receipt = read(path.with_suffix('.pt.json'))
            if (receipt['step'] < limit and receipt['bytes'] == path.stat().st_size
                    and receipt['sha256'] == hash_file(path)):
                return path, receipt
        except (OSError, ValueError, KeyError):
            continue
    raise RuntimeError(f'No complete checkpoint in {run}')


def last_logged_step(run):
    latest = None
    with (run / 'steps.jsonl').open('rb') as stream:
        for line in stream:
            if line.endswith(b'\n'):
                latest = json.loads(line)['step']
    if latest is None:
        raise RuntimeError(f'No flushed update in {run}')
    return latest


class RecoveredJob(Job):
    def __init__(self, attempt, old, prefix_segments, resume, receipt, share):
        super().__init__(attempt)
        self.prefix_segments = prefix_segments
        self.resume = resume
        self.share = share
        self.state.update(stages=old['stages'], smoke_receipt=old['smoke_receipt'],
                          recoveries=old['recoveries'] + [receipt],
                          shared_prefix_step=old['shared_prefix_step'],
                          shared_prefix_checkpoint=old['shared_prefix_checkpoint'])

    def peer_can_share(self, compute_apps):
        peer = read(PEER / 'state.json')
        worker = peer.get('worker_pid')
        if compute_apps != {worker} or str(PEER / 'train/continue_front3.py') not in process_args(worker):
            return False
        free = int(smi('--query-gpu=memory.free', '--format=csv,noheader,nounits').splitlines()[0])
        return free >= SHARED_LIMIT_MIB + 4096

    def wait_gpu(self):
        if self.share:
            return
        super().wait_gpu()

    def execute(self, name, command, run):
        if self.share:
            compute = smi('--query-compute-apps=pid', '--format=csv,noheader,nounits')
            compute_apps = {int(line) for line in compute.splitlines()}
            if compute_apps and self.peer_can_share(compute_apps):
                self.state['shared_recovery_allocator_limit_mib'] = SHARED_LIMIT_MIB
                wrapper = ROOT / 'diagnostics/memory_capped_entry.py'
                code, log = super().execute(name, [wrapper, *command], run)
                if code and 'out of memory' in log.read_text(errors='replace')[-4000:].lower():
                    self.share = False
                    super().wait_gpu()
                return code, log
            if compute_apps:
                super().wait_gpu()
        return super().execute(name, command, run)

    def train(self, name, method, phase, until, variant, resume=None, shared=False, seconds=0):
        if name != 'formal_0_to_5k':
            return super().train(name, method, phase, until, variant, resume, shared, seconds)

        run, proof, segments = super().train(name, method, phase, until, variant, self.resume, shared, seconds)
        segments = self.prefix_segments + segments
        self.state['stages'][name]['segments'] = list(map(str, segments))
        self.publish(name + '_COMPLETE')
        return run, proof, segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--share-with-front3-continuation', action='store_true')
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                      TMPDIR=str(ROOT / 'tmp'), PYTHONDONTWRITEBYTECODE='1',
                      S1_SHARED_CUDA_LIMIT_MIB=str(SHARED_LIMIT_MIB))
    if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError('Insufficient disk space for complete checkpoints')
    with (ROOT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for relative, digest in read(CHECK)['files'].items():
            assert hash_file(ROOT / relative) == digest, relative
        previous = ROOT / 'runs/r4_parallel'
        old = read(previous / 'state.json')
        assert old['phase'] == 'formal_0_to_5k' and old['shared_prefix_step'] == 2000
        assert old['contract_sha256'] == read(Path(old['smoke_receipt']))['contract_sha256'] == hash_file(CHECK)
        interrupted = previous / 'formal_0_to_5k'
        resume, proof = saved_state(interrupted, 5000)
        last = last_logged_step(interrupted)
        assert 2000 < proof['step'] <= last < 5000
        receipt = {'stage': 'formal_0_to_5k', 'reason': 'instance_connection_interrupted_and_worker_exited',
                   'previous_gpu': old['gpu'], 'old_run': str(interrupted),
                   'last_logged_step': last, 'resume': str(resume),
                   'resume_step': proof['step'], 'resume_sha256': proof['sha256']}
        share = args.share_with_front3_continuation
        if share:
            assert (ROOT / 'coordination').resolve() == (FRONT3 / 'coordination').resolve()
            assert hash_file(ROOT / 'code/phase_barrier.py') == hash_file(FRONT3 / 'code/phase_barrier.py')
        attempt = 'r6_shared_recovery' if share else 'r5_disconnect_recovery'
        job = RecoveredJob(attempt, old, [previous / 'formal_0_to_5k_shared_prefix', interrupted], resume, receipt, share)
        try:
            job.publish('RECOVERY_READY', resume_step=proof['step'])
            job.wait_gpu()
            job.formal()
        except Exception as error:
            job.publish('REQUIRES_RECOVERY', worker_pid=None, error=repr(error))
            traceback.print_exc()
            raise


if __name__ == '__main__':
    main()
