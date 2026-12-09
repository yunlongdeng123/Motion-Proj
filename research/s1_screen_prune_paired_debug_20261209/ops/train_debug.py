"""Run a fixed-budget patched S1 replay with an exact 10K-state migration audit."""

import argparse
from collections import Counter
from copy import deepcopy
import importlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

from prepare_debug_source import BASE, DEBUG, ENGINE, PARENT_SHA, read, require, sha, verify_runtime, write


CONTINUATION = BASE.parent / 'S1_front3_20k_20261209'
CONTROL = CONTINUATION / 'runs/r2_after_reconnect/smoke'
ANCHOR_STEP = 10100
TERMINAL_STEP = 10350
PATCH_SHA = 'c62e064fb738ba7a78949833c852638a791a7d67758eb0658c4ec0a223460a54'
PAIR_KEYS = ('step', 'raw', 'camera_name', 'observation_id', 'pose_timestamp', 'time_shift')


def verified_checkpoint(path, step, expected_sha=None):
    proof = read(path.with_suffix('.pt.json'))
    require(proof['status'] == 'COMPLETE_STATE_SAVED' and proof['method'] == 'SH' and proof['step'] == step
            and proof['bytes'] == path.stat().st_size, f'Invalid checkpoint receipt: {path}')
    digest = sha(path)
    require(digest == proof['sha256'] and (expected_sha is None or expected_sha == digest),
            f'Checkpoint SHA differs: {path}')
    return digest


def history(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def control_log():
    completed = read(CONTROL / 'finished.json')
    entry = read(CONTROL / 'continuation_entry.json')
    compile_path = CONTINUATION / 'train/continue_front3.py'
    require(entry['mode'] == 'smoke' and entry['start_step'] == 10000 and entry['anchor_step'] == ANCHOR_STEP
            and entry['resume_sha256'] == PARENT_SHA and entry['position_lr_max_steps'] == 30000
            and entry['native_phase'] == 'formal' and entry['native_shadow_start_step'] == 4000
            and entry['entry_sha256'] == sha(compile_path), 'Unexpected unmodified control entry or parent')
    require(completed['step'] == TERMINAL_STEP and completed['counters']['optimizer_updates'] == TERMINAL_STEP
            and not completed['counters']['smoke'] and completed['training_iteration_wall_seconds'] >= 600,
            'The unmodified control must finish at its predetermined natural endpoint')
    rows = history(CONTROL / 'steps.jsonl')
    require([row['step'] for row in rows] == list(range(10001, TERMINAL_STEP + 1))
            and all(row['shadow_active'] and math.isfinite(row['loss']) for row in rows),
            'Unmodified control history is incomplete')
    sys.path.insert(0, str(compile_path.parent))
    compiler = importlib.import_module('continue_front3')
    require(Path(compiler.__file__).resolve() == compile_path.resolve(), 'Wrong native calendar helper')
    return rows, compiler


def native_runtime(runtime, source):
    sys.path[:0] = [str(runtime / 'code'), str(runtime / 'review')]
    trainer = importlib.import_module('train')
    checkpoint = importlib.import_module('checkpoint')
    scene = importlib.import_module('scene')
    from scene import gaussian_model

    require(trainer.ROOT == runtime and Path(gaussian_model.__file__).resolve() == runtime / ENGINE
            and trainer.sources() == source['runtime_source_sha256'], 'Native imports do not use the sealed patched runtime')
    loader = scene.readWaymoInfo_add
    original_transform = BASE / 'inputs/transform_matrix.txt'
    require(sha(original_transform) == source['original_transform_sha256'], 'Original scene normalization changed')

    def private_loader(args):
        import numpy as np

        options = deepcopy(args)
        options.source_path = str(runtime / 'inputs')
        result = loader(options)
        require(np.allclose(np.loadtxt(runtime / 'inputs/transform_matrix.txt'), np.loadtxt(original_transform),
                            rtol=0, atol=1e-7) and sha(original_transform) == source['original_transform_sha256'],
                'Private camera normalization differs from the sealed original')
        return result

    return trainer, checkpoint, patch.object(scene, 'readWaymoInfo_add', private_loader)


def compare_state(before, after):
    import numpy as np
    import torch

    counts = Counter()

    def compare(a, b, path):
        if torch.is_tensor(a):
            require(torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b), f'Changed tensor at {path}')
            counts['tensors'] += 1
        elif isinstance(a, np.ndarray):
            require(isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), f'Changed array at {path}')
            counts['arrays'] += 1
        elif isinstance(a, dict):
            require(isinstance(b, dict) and a.keys() == b.keys(), f'Changed dictionary keys at {path}')
            for name in a:
                compare(a[name], b[name], f'{path}.{name}')
        elif isinstance(a, (tuple, list)):
            require(type(a) is type(b) and len(a) == len(b), f'Changed sequence at {path}')
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f'{path}[{i}]')
        else:
            require(type(a) is type(b) and a == b, f'Changed value at {path}')
            counts['leaves'] += 1

    compare(before, after, 'checkpoint')
    return dict(counts)


def train(runtime, source, output, until):
    control, compiler = control_log()
    parent = Path(source['parent_checkpoint']).resolve(strict=True)
    verified_checkpoint(parent, 10000, PARENT_SHA)
    trainer, checkpoint, loader = native_runtime(runtime, source)
    native_restore = checkpoint.restore
    native_setup = trainer.setup
    native_load = checkpoint.load
    archived = source['archived_checkpoint_source_sha256']
    changed = source['runtime_source_sha256']

    def migration_restore(path, *args, **kwargs):
        require(Path(path).resolve(strict=True) == parent and trainer.sources() == changed,
                'Migration is allowed only from the exact original 10K state into the verified one-file patch')

        def strict_original_load(path, **options):
            data = native_load(path, **options)
            require(data['source_sha256'] == archived and data['step'] == 10000,
                    'Original checkpoint does not bind the archived source manifest')
            return data

        # The original restore still checks config, protocol, method, and shadow contract.
        # Only its expected source map is temporarily bound to the already verified original.
        with patch.object(checkpoint, 'load', strict_original_load), patch.object(checkpoint, 'sources', lambda: archived):
            return native_restore(path, *args, **kwargs)

    def audited_setup(cli, directory):
        result = native_setup(cli, directory)
        _, bundle, _, counters, _, first, _ = result
        probe = directory / 'restore_probe_complete.pt'
        before, after = native_load(parent), native_load(probe)
        require(before.pop('source_sha256') == archived and after.pop('source_sha256') == changed,
                'Migrated native save failed to bind the patched source manifest')
        counts = compare_state(before, after)
        require(first == 10000 and counters['optimizer_updates'] == 10000
                and bundle.shadow_enabled and bundle.args.position_lr_max_steps == 30000,
                'Exact 10K state or formal learning-rate/shadow schedule not retained')
        write(directory / 'migration_audit.json', {
            'status': 'EXACT_10K_MIGRATION_BEFORE_FIRST_UPDATE', 'parent_sha256': PARENT_SHA,
            'restore_checkpoint_sha256': read(probe.with_suffix('.pt.json'))['sha256'],
            'already_saved_optimizer_updates': 10000, 'native_learning_rate_horizon': 30000,
            'allowed_source_sha_difference': {ENGINE: [archived[ENGINE], changed[ENGINE]]},
            'exact_state_fields': counts, 'optimizer_rng_sampler_lineage_included': True,
        })
        return result

    output.mkdir(parents=True, exist_ok=False)
    full_control_checkpoint = CONTROL / f'complete_{TERMINAL_STEP:06d}.pt.json'
    write(output / 'debug_contract.json', {
        'start_step': 10000, 'common_checkpoint_step': ANCHOR_STEP,
        'declared_terminal_step': TERMINAL_STEP, 'selected_stop_step': until,
        'parent_sha256': PARENT_SHA, 'patched_engine_sha256': changed[ENGINE],
        'control_path': str(CONTROL), 'control_log_sha256': sha(CONTROL / 'steps.jsonl'),
        'control_terminal_checkpoint_sha256': read(full_control_checkpoint)['sha256'],
        'control_training_iteration_wall_seconds': read(CONTROL / 'finished.json')['training_iteration_wall_seconds'],
        'walltime_stopping_for_patch': False, 'optimizer_phase': 'native formal, engineering run',
    })
    compiled = compiler.compile_main(runtime / 'code/train.py', ANCHOR_STEP)
    with loader, patch.object(trainer, 'restore', migration_restore), patch.object(trainer, 'setup', audited_setup):
        namespace = dict(trainer.__dict__)
        exec(compiled, namespace)
        sys.argv = [str(runtime / 'code/train.py'), '--method', 'SH', '--phase', 'formal', '--shadow-geometry', 'R',
                    '--shadow-objective', 'domain', '--until', str(until), '--output', str(output),
                    '--resume', str(parent), '--checkpoint-only']
        namespace['main']()
    done = read(output / 'finished.json')
    rows = history(output / 'steps.jsonl')
    require(done['step'] == until and done['counters']['optimizer_updates'] == until
            and len(rows) == until - 10000, 'Patched optimizer budget differed from the declared stop')
    for row, reference in zip(rows, control):
        require(all(row[key] == reference[key] for key in PAIR_KEYS), f'Paired schedule differs at step {row["step"]}')
        require(row['shadow_active'] and math.isfinite(row['loss']), f'Unexpected training state at step {row["step"]}')
    checkpoints = {step: verified_checkpoint(output / f'complete_{step:06d}.pt', step)
                   for step in sorted({ANCHOR_STEP, until})}
    for step in checkpoints:
        data = native_load(output / f'complete_{step:06d}.pt')
        require(data['source_sha256'] == changed and data['counters']['optimizer_updates'] == step,
                f'Debug checkpoint {step} is not bound to the patched source')
        del data
    write(output / 'paired_training_audit.json', {
        'status': 'PAIRED_DEBUG_TRAINING_COMPLETE', 'step': until, 'paired_optimizer_updates': len(rows),
        'parent_sha256': PARENT_SHA, 'patched_engine_sha256': changed[ENGINE],
        'identical_camera_sequence_fields': list(PAIR_KEYS), 'checkpoint_sha256': checkpoints,
        'control_wall_seconds_through_matched_step': sum(row['iteration_wall_seconds'] for row in control[:len(rows)]),
        'patched_wall_seconds_through_matched_step': done['training_iteration_wall_seconds'],
        'first_100_forward_loss_max_abs_difference': max(abs(a['loss'] - b['loss'])
                                                        for a, b in zip(rows[:100], control[:100])),
        'formal_continuation_updates': 0,
    })


def review(runtime, source, run, step):
    require(run.is_relative_to(DEBUG / 'runs'), 'Review must use an isolated patched run')
    _, _, loader = native_runtime(runtime, source)
    verified_checkpoint(run / f'complete_{step:06d}.pt', step)
    evaluator = importlib.import_module('render_milestone')
    require(Path(evaluator.__file__).resolve() == runtime / 'review/render_milestone.py', 'Unexpected evaluator source')
    with loader:
        sys.argv = [str(runtime / 'review/render_milestone.py'), '--run', str(run), '--step', str(step),
                    '--source-root', str(runtime), '--phase', 'formal']
        evaluator.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    fit = commands.add_parser('train')
    fit.add_argument('--runtime', type=Path, default=DEBUG / 'source')
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--until', type=int, choices=(ANCHOR_STEP, TERMINAL_STEP), default=TERMINAL_STEP)
    evaluation = commands.add_parser('review')
    evaluation.add_argument('--runtime', type=Path, default=DEBUG / 'source')
    evaluation.add_argument('--run', type=Path, required=True)
    evaluation.add_argument('--step', type=int, choices=(ANCHOR_STEP, TERMINAL_STEP), required=True)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode = True
    runtime = args.runtime.resolve(strict=True)
    require(runtime.is_relative_to(DEBUG), 'Use a runtime inside the isolated debug job')
    source = verify_runtime(runtime)
    require(source['patched_engine_sha256'] == PATCH_SHA, 'The debug Gaussian screen-pruning patch is not the agreed version')
    if args.action == 'train':
        output = args.output.resolve()
        require(output.is_relative_to(DEBUG / 'runs'), 'Choose a fresh run directory inside the isolated debug job')
        train(runtime, source, output, args.until)
    else:
        review(runtime, source, args.run.resolve(strict=True), args.step)


if __name__ == '__main__':
    main()
