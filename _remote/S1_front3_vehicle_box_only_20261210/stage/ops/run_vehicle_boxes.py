"""GPU smoke and formal 5K/10K from scratch for the capture-box-only three-camera ablation."""
import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import shutil
import traceback

from run_front3 import Job, ROOT, CAMERAS, checkpoint, equal_saved_state, read, rows, sha, write

BASE=ROOT.parent/'S1_front3_10k_20261209'
CONTRACT=ROOT/'checks/front3_contract.json'
PHASES=('formal_0_to_2k','formal_2k_to_5k','formal_5k_to_10k')


def verify_prepared():
    cfg=read(CONTRACT)
    for n,digest in cfg['source_sha256'].items():
        if sha(ROOT/n)!=digest:
            raise RuntimeError(f'Prepared input differs: {n}')
    for n,digest in cfg['external_sha256'].items():
        if sha(Path(n))!=digest:
            raise RuntimeError(f'Frozen dependency differs: {n}')
    assert sha(BASE/'checks/front3_contract.json')==cfg['control_contract_sha256']
    assert read(ROOT/'checks/cpu_prune.json')['mask_sha256']==sha(ROOT/'checks/native_capture_mask.npz')
    for step,ref in cfg['control_checkpoints'].items():
        p=Path(ref['path'])
        assert p.is_file() and p.stat().st_size==ref['bytes'] and read(Path(str(p)+'.json'))['sha256']==ref['sha256']
    return cfg


class BoxJob(Job):
    def train(self,name,method,phase,step,variant,resume=None,shared=False,seconds=0):
        run,proof=super().train(name,method,phase,step,variant,resume,shared,seconds)
        p=run/'capture_box_initialization.json'
        if resume:
            assert not p.exists(), 'Resumed checkpoint was filtered twice'
        else:
            receipt=read(p)
            sel=read(ROOT/'checks/native_selection.json')
            assert receipt['rows_after']==sel['total_after'] and receipt['roads_retained']==sel['observed_road_after']
            assert receipt['kept_lineage_sha256']==sel['kept_lineage_i64_sha256'] and receipt['optimizer_updates']==0
        if phase in ('warmup','formal'):
            got=rows(run/'steps.jsonl')
            previous=rows(Path(read(BASE/'state.json')['stages'][name]['run'])/'steps.jsonl')
            assert [(r['step'],r['raw'],r['camera_name']) for r in got]==[(r['step'],r['raw'],r['camera_name']) for r in previous], 'Camera draw sequence differs from the control'
        return run,proof

    def diagnostic(self,name,source,run,step,phase,out):
        out.mkdir(parents=True,exist_ok=True)
        geom=out/f'geometry_{name}.json'
        self.execute(f'{phase}_{step}_{name}_near', [ROOT/'review/screen_geometry.py','--source-root',source,
            '--run',run,'--step',step,'--phase',phase,'--output',geom],run)
        self.execute(f'{phase}_{step}_{name}_full', [ROOT/'review/export_holdout.py','--source',source,
            '--run',run,'--step',step,'--phase',phase,'--output',out/name],run)
        actual=read(out/name/'manifest.json')
        assert len(actual['rows'])==(117 if phase=='formal' else 4)
        return geom

    def smoke(self):
        if self.state.get('smoke_receipt'):
            saved=read(Path(self.state['smoke_receipt']))
            assert saved['status']=='PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW' and saved['contract_sha256']==sha(CONTRACT)
            return
        # The native R -> SH checkpoint transition accepts exactly step 2000.
        r,proof=self.train('smoke_r_2000','R','smoke',2000,'legacy')
        anchor=checkpoint(r,600)
        replay,_=self.train('smoke_r_replay','R','replay',611,'legacy',resume=anchor)
        state_fields=equal_saved_state(anchor,replay/'restore_probe_complete.pt')
        first=rows(r/'steps.jsonl')
        expected={row['step']:row for row in first}
        differences=[]
        for row in rows(replay/'steps.jsonl'):
            other=expected[row['step']]
            assert (row['raw'],row['camera_name'])==(other['raw'],other['camera_name'])
            differences.append(abs(row['loss']-other['loss']))
        assert len(differences)==11 and max(differences)<=.002
        sh,second=self.train('smoke_native_shared_transition','SH','replay',2001,'domain',
            resume=checkpoint(r,2000),shared=True,seconds=max(0.,600.-proof['training_iteration_wall_seconds']))
        combined=first+rows(sh/'steps.jsonl')
        assert [v['step'] for v in combined]==list(range(1,second['step']+1))
        assert all(math.isfinite(v['loss']) and v['raw']%5!=4 for v in combined)
        draws=Counter(v['camera_name'] for v in combined)
        assert set(draws)==CAMERAS and second['origin']['shared_updates']==2000
        seconds=proof['training_iteration_wall_seconds']+second['training_iteration_wall_seconds']
        cuda=proof['training_cuda_event_seconds']+second['training_cuda_event_seconds']
        assert seconds>=600 and cuda>0
        folder=super().review('smoke_native_review',sh,second['step'],'replay')
        self.diagnostic('trial',ROOT,sh,second['step'],'replay',folder/'paired_smoke')
        evidence=dict(status='PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW',contract_sha256=sha(CONTRACT),
            checked_next_stage='R@2000 to SH@2001 or later',restored_fields=state_fields,
            replay_loss_absolute_differences=differences,training_camera_counts=draws,training_iteration_wall_seconds=seconds,
            training_cuda_event_seconds=cuda,peak_allocated_mib=max(v['memory_peak_mib'] for v in combined),
            peak_reserved_mib=max(v['memory_reserved_mib'] for v in combined),engineering_optimizer_updates=second['step']+11,
            formal_optimizer_updates=0,review=str(folder))
        path=self.attempt/'smoke_passed.json'
        write(path,evidence)
        self.publish('smoke_passed',smoke_receipt=str(path))

    def review(self,name,run,step,engineering=False):
        folder=super().review(name,run,step,engineering)
        if engineering:
            return folder
        paired=folder/'paired'
        control=Path(self.contract['control_checkpoints'][str(step)]['path']).parent
        self.diagnostic('control',BASE,control,step,'formal',paired)
        self.diagnostic('trial',ROOT,run,step,'formal',paired)
        self.execute(f'{name}_paired_report',[ROOT/'review/paired_report.py',paired],run)
        assert len(read(paired/'paired_scores.json')['rows'])==117
        self.state.setdefault('paired_reports',{})[str(step)]=str(paired/'index.html')
        self.publish(f'paired_{step}_ready')
        return folder


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--attempt')
    p.add_argument('--recover-completed')
    args=p.parse_args()
    contract=verify_prepared()
    if args.check_only:
        print('CPU_READY_GPU_SMOKE_PENDING',sha(CONTRACT))
        return
    for name in (args.attempt,args.recover_completed):
        if name is not None and not name.replace('_','').isalnum():
            p.error('Use an alphanumeric attempt name.')
    if not args.attempt:
        p.error('--attempt is required on GPU')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('This entry requires an active GPU')
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TMPDIR=str(ROOT/'tmp'))
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if shutil.disk_usage(ROOT).free < 12*(1<<30):
            raise RuntimeError('Insufficient space for training and restored checkpoints')
        job=BoxJob(args.attempt)
        job.contract=contract
        job.state['contract_sha256']=sha(CONTRACT)
        if args.recover_completed:
            prior=read(ROOT/'runs'/args.recover_completed/'state.json')
            assert prior['contract_sha256']==job.state['contract_sha256']
            for key in ('stages','smoke_receipt','paired_reports'):
                if key in prior:
                    job.state[key]=prior[key]
        try:
            job.smoke()
            job.formal()
        except Exception as err:
            job.publish('requires_recovery',error=repr(err),worker_pid=None)
            traceback.print_exc()
            raise


if __name__=='__main__':
    main()
