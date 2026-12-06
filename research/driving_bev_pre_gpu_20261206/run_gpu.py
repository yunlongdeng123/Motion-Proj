"""Explicit GPU handoff. No service or autorun is installed by CPU preparation."""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from driving_lab.common import OUT, RAW, STAGE, VENDOR, read, sha, write


def preflight():
    vendor = read(STAGE/'vendor/SOURCE.json')['sha256']
    for name, digest in vendor.items():
        p = STAGE/'vendor/trajectory_adapter_v1.py' if name=='trajectory_adapter_v1.py' else VENDOR/name
        assert sha(p) == digest
    handoff = STAGE/'handoff/cpu_acceptance.json'
    cpu = read(handoff) if handoff.exists() else (read(OUT/'acceptance.json') if (OUT/'acceptance.json').exists() else {})
    for relative, digest in cpu.get('code_sha256', {}).items():
        assert sha(STAGE/relative) == digest, 'source changed after CPU acceptance: '+relative
    status = dict(stage='PRE_GPU', cpu_acceptance=cpu.get('status', 'NOT_YET_VALIDATED'),
        source_files_verified=len(vendor), gpu_execution_started=False, power_actions=0,
        existing_scene='unchanged multiview scene; no training or reconstruction job',
        pending_checks=['real UniAD/VAD box API capture', 'same-input plan invariance',
                        'real policy history replay', '10-minute GPU smoke', 'GPU final policy feedback'])
    binary = shutil.which('nvidia-smi')
    if binary:
        p = subprocess.run([binary, '--query-gpu=name,uuid,memory.free', '--format=csv,noheader'], capture_output=True, text=True)
        status['visible_gpu'] = p.stdout.strip() if p.returncode == 0 else None
    else:
        status['visible_gpu'] = None
    status['available_runtime_paths'] = {v: Path(v).exists() for v in [
        '/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python',
        '/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/mmlab_env/bin/python',
        '/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/ltf_env/bin/python',
        '/root/autodl-tmp/_wsjob/s1_multiview_a9_20261204']}
    status['ready_state'] = 'CPU_READY_WAITING_GPU_START' if cpu.get('status')=='PASSED_CPU' else 'CPU_VALIDATION_PENDING'
    return status


def replay_policy(path, Client, tag='cold_policy_replay'):
    import cv2
    import numpy as np
    from driving_lab.live import ALIGN_REMOTE
    e = read(path)
    folder = path.parent/tag
    client = Client(e['model'], 'physical_state', folder)
    errors = []
    try:
        with np.load(path.parent/'packet_000.npz') as f:
            zero = {k: np.zeros_like(f[k]) for k in f.files if k.startswith('CAM_BACK')}
        for warm in e['warmup']:
            images = {k: cv2.cvtColor(cv2.imread(str(ALIGN_REMOTE/v)), cv2.COLOR_BGR2RGB) for k, v in warm['image_files'].items()}
            np.savez(folder/'input.npz', info=json.dumps(warm['input_info']), **images, **zero)
            response = client.act(folder/'input.npz')
            errors.append(float(np.max(abs(np.asarray(response['trajectory_flu_m'])-np.asarray(warm['policy']['trajectory_flu_m'])))))
        for i, row in enumerate(e['rows']):
            response = client.act(path.parent/f'packet_{i:03}.npz')
            errors.append(float(np.max(abs(np.asarray(response['trajectory_flu_m'])-np.asarray(row['policy']['trajectory_flu_m'])))))
            a, b = row['policy'].get('perception'), response.get('perception')
            if a and a.get('available') and b and b.get('available'):
                assert len(a['boxes']) == len(b['boxes'])
                for x, y in zip(a['boxes'], b['boxes']):
                    errors.append(float(np.max(abs(np.asarray(x['corners_world'])-np.asarray(y['corners_world'])))))
    finally:
        client.close()
    assert max(errors) <= 1e-5, max(errors)
    return dict(status='PASSED', max_plan_or_box_difference=max(errors), actual_forward_calls=len(e['warmup'])+len(e['rows']))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight-only', action='store_true')
    action.add_argument('--smoke', action='store_true')
    action.add_argument('--formal', action='store_true')
    parser.add_argument('--minimum-smoke-seconds', type=int, default=600)
    parser.add_argument('--resume-formal-run', type=Path)
    a = parser.parse_args()
    if a.preflight_only:
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
        return
    if os.name == 'nt':
        raise RuntimeError('GPU handoff must run in the existing AutoDL Linux environments')
    ready = preflight()
    if ready['ready_state']!='CPU_READY_WAITING_GPU_START':
        raise RuntimeError('A matching CPU acceptance receipt is required')
    if not ready['visible_gpu'] or not all(ready['available_runtime_paths'].values()):
        raise RuntimeError('GPU or the existing isolated runtime is not available')
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    if busy:
        raise RuntimeError('Existing GPU task remains active; retain its state and rerun this entry after it finishes: '+busy)
    from driving_lab.live import ALIGN_REMOTE, run_episode
    contract = read(STAGE/'gpu_contract.json')
    base = ALIGN_REMOTE/'extension/driving_bev_pre_gpu_20261206'
    base.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        if a.minimum_smoke_seconds < 600:
            raise ValueError('The authorized GPU smoke minimum is 600 seconds')
        run = base/('smoke_'+str(time.time_ns()))
        run.mkdir()
        started = time.monotonic()
        rows, replay, plain_replay, next_step = [], None, None, None
        i = 0
        while time.monotonic()-started < a.minimum_smoke_seconds or i < len(contract['smoke_cases']):
            choice = contract['smoke_cases'][i % len(contract['smoke_cases'])]
            dest = str((run/str(i)).relative_to(ALIGN_REMOTE))
            path, Client = run_episode(**choice, output=dest, duration=2.)
            e = read(path)
            assert e['history_scene_token_constant']
            if choice['model'] in ['uniad','vad']:
                assert all(r['policy']['perception']['available'] for r in e['rows'])
            if replay is None:
                replay = replay_policy(path, Client)
                import gpu_adapter_smoke
                plain_replay = replay_policy(path, gpu_adapter_smoke.Client, 'capture_disabled_plan_equivalence')
                longer_path, _ = run_episode(**choice, output=dest+'_state_restore_next_step', duration=2.5)
                longer = read(longer_path)
                import numpy as np
                errors = []
                for left, right in zip(e['rows'], longer['rows']):
                    assert left['input_sha256']==right['input_sha256']
                    errors.append(float(np.max(abs(np.asarray(left['ego_pose_world'])-np.asarray(right['ego_pose_world'])))))
                    errors.append(float(np.max(abs(np.asarray(left['policy']['trajectory_flu_m'])-np.asarray(right['policy']['trajectory_flu_m'])))))
                assert len(longer['rows'])>len(e['rows']) and max(errors)<=1e-5
                assert (path.parent/'resume_state.json').exists()
                next_step = dict(status='PASSED', saved_state=str(path.parent/'resume_state.json'),
                    restoration='deterministic full input/state replay then one additional real GPU decision',
                    maximum_prefix_error=max(errors), extra_episode=str(longer_path))
            rows.append(dict(path=str(path), choice=choice, forwards=e['policy_forwards']))
            write(run/'progress.json', dict(rows=rows, elapsed_s=time.monotonic()-started))
            i += 1
        receipt = dict(status='PASSED', elapsed_s=time.monotonic()-started,
            contract_sha256=sha(STAGE/'gpu_contract.json'), rows=rows, cold_history_replay=replay,
            capture_disabled_plan_equivalence=plain_replay,
            full_state_next_decision=next_step,
            reconstruction_changes=0, power_actions=0, next_stage='explicit --formal only')
        write(base/'gpu_smoke_pass.json', receipt)
    else:
        passed = read(base/'gpu_smoke_pass.json')
        assert passed['status']=='PASSED' and passed['elapsed_s']>=600
        assert passed['contract_sha256']==sha(STAGE/'gpu_contract.json')
        run = a.resume_formal_run.resolve() if a.resume_formal_run else base/('formal_'+str(time.time_ns()))
        assert run.parent==base.resolve() and run.name.startswith('formal_')
        run.mkdir(exist_ok=bool(a.resume_formal_run))
        rows = []
        for i, choice in enumerate(contract['formal_cases']):
            completed=run/str(i)/'episode.json'
            if completed.exists() and (completed.parent/'official_score.json').exists():
                e=read(completed);m=e['driving_extension']
                assert e['status']=='COMPLETE' and e['model']==choice['model'] and e['case']==choice['case']
                assert all(m[k]==choice[k] for k in ['controller','traffic_version','probe'])
                rows.append(dict(path=str(completed),choice=choice,reused_verified_complete=True))
                write(run/'progress.json',dict(rows=rows));continue
            partial=run/str(i)
            if partial.exists():
                assert partial.resolve().parent==run
                archive=STAGE/'engineering'/(run.name+'_incomplete_'+str(i)+'_'+str(time.time_ns()))
                archive.parent.mkdir(exist_ok=True);partial.rename(archive)
                write(run/('recovery_'+str(i)+'.json'),dict(preserved_incomplete=str(archive),new_policy_forwards_before_failure=0 if not (archive/'policy').exists() else None))
            while True:
                current=int(Path('/sys/fs/cgroup/memory.current').read_text());limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
                stats=dict((v.split()[0],int(v.split()[1])) for v in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
                available=limit-current+stats.get('inactive_file',0)
                if available>40*(1<<30):break
                write(run/'resource_wait.json',dict(next_episode=i,effective_available_host_bytes=available,reason='protect heavy scene initialization',updated_unix=time.time()))
                time.sleep(10)
            dest = str((run/str(i)).relative_to(ALIGN_REMOTE))
            path, _ = run_episode(**choice, output=dest)
            rows.append(dict(path=str(path), choice=choice))
            write(run/'progress.json', dict(rows=rows))
        write(run/'complete.json', dict(status='COMPLETE', rows=rows, reconstruction_changes=0, power_actions=0))


if __name__ == '__main__':
    main()
