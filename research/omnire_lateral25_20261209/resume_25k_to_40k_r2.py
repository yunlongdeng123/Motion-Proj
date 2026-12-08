"""Resume the original OmniRe run, then execute its existing 40K evaluation."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
RUN = ROOT / 'runs/formal_resume_25k_to_40k_20261208'
CONTROL = ROOT / 'resume_25k_to_40k_20261208_r2'
SOURCE = ROOT / 'runs/formal_continue_40k/full_025000.pt'
TARGET = RUN / 'full_040000.pt'
CONFIG = ROOT / 'configs/omnire_no_smpl.yaml'
sys.path.insert(0, str(ROOT / 'ops'))
from run_queue import ENV


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_name(path.name + '.resume.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def status(phase, **details):
    state = dict(phase=phase, updated_unix=time.time(), keep_on=True,
                 controller_pid=os.getpid(), run=str(RUN), source=str(SOURCE),
                 start_index=25001, target_index=40000, **details)
    write(CONTROL / 'state.json', state)
    write(ROOT / 'state.json', state)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def launch(name, cmd):
    with (CONTROL / f'{name}.log').open('x') as log:
        process = subprocess.Popen(
            [str(ROOT/'env/bin/python'), '-u'] + [str(x) for x in cmd],
            env=ENV, cwd=ROOT/'vendor/drivestudio', stdout=log, stderr=subprocess.STDOUT)
    status(name, child_pid=process.pid, command=[str(x) for x in cmd])
    return process


def run(name, *cmd):
    process = launch(name, cmd)
    result = process.wait()
    if result:
        raise RuntimeError(f'{name} returned {result}; see {CONTROL / (name + ".log")}')


def preflight():
    import torch
    from omegaconf import OmegaConf
    assert not RUN.exists() and not TARGET.exists()
    assert not (ROOT / 'renders/40k_native').exists()
    assert all(not Path('/proc', str(pid)).exists() for pid in [7806, 7653])
    previous = ROOT / 'resume_25k_to_40k_20261208'
    status_before = read(ROOT/'state.json')
    assert status_before['phase'] == 'FAILED_ENGINEERING' and 'order to use mmap' in status_before['error']
    assert not (previous/'GPU_FORMAL_RESUME.log').exists()
    stopped = read(previous / 'state_before_resume.json')
    assert stopped['phase'] == 'TRAINING_STOPPED_20K_BLACK_SPOTS_CONFIRMED'
    shutil.copy2(previous / 'state_before_resume.json', CONTROL / 'state_before_resume.json')
    shutil.copy2(ROOT / 'state.json', CONTROL / 'preflight_attempt1_failure.json')
    shutil.copy2(ROOT / 'postprocess_state.json', CONTROL / 'postprocess_before_resume.json')
    status('VERIFYING_25K_CHECKPOINT')
    receipt = read(ROOT / 'archives/full_025000.pt.gz.json')
    assert str(SOURCE) == receipt['source'] and SOURCE.stat().st_size == receipt['original_bytes']
    digest = sha(SOURCE)
    assert digest == receipt['original_sha256']
    package = torch.load(str(SOURCE), map_location='cpu', mmap=True, weights_only=False)
    assert package['schema'] == 'OmniRe.full_state.v1' and package['next_step'] == 25001
    for key in ['groups', 'optimizer', 'statistics', 'sampler', 'camera_sampler', 'rng', 'roster']:
        assert package[key], key
    assert package['optimizer']['state'] and len(package['camera_sampler']) == 3
    assert set(package['rng']) == {'python', 'numpy', 'torch', 'cuda'} and package['rng']['cuda']
    prior = dict(package['config'])
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    prior.pop('log_dir', None)
    cfg.pop('log_dir', None)
    assert prior == cfg and cfg['trainer']['optim']['num_iters'] == 40000
    gate = read(ROOT / 'gpu_smoke_passed.json')
    assert gate['seconds_before_replay'] >= 600 and gate['loaded_state_bitwise_exact']
    assert gate['config_sha256'] == sha(CONFIG)
    assert gate['data_ready_sha256'] == sha(ROOT / 'data_ready.json')
    names = ['full_state.py', 'gpu_engine.py', 'render_queries.py']
    source_id = hashlib.sha256(''.join(name+sha(ROOT/'ops'/name) for name in names).encode()).hexdigest()
    assert gate['source_id'] == source_id
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,memory.total',
                                   '--format=csv,noheader'], text=True).strip()
    assert gate['gpu_name'] in gpu
    write(CONTROL / 'preflight.json', dict(checkpoint=str(SOURCE), checkpoint_sha256=digest,
        exact_configuration_match=True, next_step=25001, stop_step=40000, data_sha256=gate['data_ready_sha256'],
        source_id=source_id, boot_id=boot_id, gpu=gpu, original_smoke_seconds=gate['seconds_before_replay'],
        optimizer_slots=len(package['optimizer']['state']), sampler_keys=sorted(package['sampler']),
        historical_last_logged_step=stopped['last_logged_step'],
        repeat_updates=stopped['last_logged_step']-25000, planned_updates=15000, keep_on=True))


def first_updates(child):
    deadline = time.monotonic() + 900
    log = RUN / 'train.jsonl'
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f'Trainer exited during restore: {child.returncode}')
        if log.exists():
            data = log.read_bytes().split(b'\n')[:-1]
            if len(data) >= 10:
                records = [json.loads(line) for line in data[:10]]
                assert [x['step'] for x in records] == list(range(25001, 25011))
                assert all(math.isfinite(x) for row in records for x in row['losses'].values())
                prior_log = SOURCE.parent / 'train.jsonl'
                expected = {}
                with prior_log.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if 25001 <= row['step'] <= 25010:
                            expected[row['step']] = row
                assert len(expected) == len(records)
                same_samples = [row['image_id'] == expected[row['step']]['image_id'] for row in records]
                same_topology = [row['gaussians'] == expected[row['step']]['gaussians'] for row in records]
                assert all(same_samples) and all(same_topology), 'Resume changed samples or initial Gaussian counts'
                matched_loss_deltas = [abs(value - expected[row['step']]['losses'][key])
                    for row, same in zip(records, same_samples) if same
                    for key, value in row['losses'].items() if key in expected[row['step']]['losses']]
                proof = dict(status='RESUMED_TRAINING', child_pid=child.pid, steps=[25001, 25010],
                             sampled_images_equal=sum(same_samples), gaussian_count_equal=sum(same_topology),
                             max_absolute_matched_loss_delta=max(matched_loss_deltas, default=None),
                             checkpoint_phase='formal', records=records)
                write(CONTROL / 'resume_verified.json', proof)
                status('GPU_FORMAL_25001_TO_40000', child_pid=child.pid, verified_next_updates=10)
                return
        time.sleep(2)
    raise RuntimeError('Trainer has not emitted ten updates; inspect the running process and log')


def main():
    preflight()
    trainer = launch('GPU_FORMAL_RESUME', [ROOT/'ops/gpu_engine.py', 'formal', '--config', CONFIG,
                                         '--resume', SOURCE, '--output', RUN])
    first_updates(trainer)
    assert trainer.wait() == 0, 'Resume failed; retain rolling checkpoints and logs'
    complete = read(RUN / 'training_complete.json')
    assert complete['last_step'] == 40000 and complete['updates'] == 15000 and TARGET.is_file()
    write(CONTROL / 'training_complete.json', complete)
    run('RENDER_40K_SAME_POSES', ROOT/'ops/render_queries.py', '--checkpoint', TARGET,
        '--output', ROOT/'renders/40k_native')
    views = read(ROOT/'renders/40k_native/render_complete.json')['views']
    assert len(views) == 378
    status('NATIVE40K_AND_RENDER_DONE_KEEP_ON', queries=len(views), checkpoint=str(TARGET))
    run('PREPARE_DIAGNOSTICS_40K', ROOT/'ops/prepare_diagnostics.py', '--source', '40k_native', '--stage', '40k')
    run('MEASURE_DEPTH_40K', ROOT/'ops/measure_depth.py', '--source', '40k_native', '--stage', '40k')
    run('PACKAGE_VIEWS_40K', ROOT/'ops/package_views.py', '--source', ROOT/'renders/40k_native',
        '--output', 'views_40k_display.zip')
    run('RENDER_SEQUENCE_40K', ROOT/'ops/render_sequence.py', '--checkpoint', TARGET,
        '--output', ROOT/'sequences/40k_native')
    shutil.make_archive(str(ROOT/'sequence_40k_display'), 'zip', ROOT/'sequences/40k_native')
    status('GPU_RENDERING_AND_PACKAGING_COMPLETE_KEEP_ON', checkpoint=str(TARGET), queries=len(views),
           next_action='40K/20K same-pose review and verified local delivery')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        status('FAILED_ENGINEERING', error=str(exc), traceback=traceback.format_exc())
        raise
