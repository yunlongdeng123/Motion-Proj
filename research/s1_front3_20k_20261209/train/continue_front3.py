"""Extend the sealed S1 front3 trainer's entry point while retaining its restore contract."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys


SOURCE_ROOT = Path('/root/autodl-tmp/_wsjob/S1_front3_10k_20261209')
NATIVE_TRAIN_SHA = '8cc8c8f2529a1186948b0dba9a2bc6368ace9f6f406b59839455177829e9a4fb'
PARENT_CHECKPOINT = SOURCE_ROOT / 'runs/r1/formal_5k_to_10k/complete_010000.pt'
PARENT_SHA = '4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b'
FINAL_STEP = 20000


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def compile_main(source_path, anchor=None):
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != NATIVE_TRAIN_SHA:
        raise ValueError(f'The sealed native training source changed: {source_path}')
    syntax = ast.parse(source, filename=str(source_path))
    functions = [node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name == 'main']
    if len(functions) != 1:
        raise ValueError('Expected one native trainer main()')
    main = functions[0]
    original_guard = ast.dump(ast.parse("cli.phase == 'formal' and cli.until > 10000", mode='eval').body)
    guards = [node for node in main.body if isinstance(node, ast.If) and ast.dump(node.test) == original_guard]
    if len(guards) != 1:
        raise ValueError('Expected one original 10000-update entry guard')
    guard = guards[0]
    guard.test.values[1].comparators[0].value = FINAL_STEP
    guard.body[0].exc.args[0].value = f'Formal continuation stops at {FINAL_STEP} updates.'

    if anchor is not None:
        original_milestones = ast.dump(ast.parse(
            '[600,611,1200] if engineering else [2000,5000,10000,20000]', mode='eval'
        ).body)
        milestones = [
            node.value for node in ast.walk(main)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'milestones' for t in node.targets)
            and ast.dump(node.value) == original_milestones
        ]
        if len(milestones) != 1:
            raise ValueError('Expected one original checkpoint milestone calendar')
        milestones[0].orelse.elts.append(ast.Constant(value=anchor))

    # Compile the entry function only. Its globals and all other installed
    # functions are the original native training module.
    module = ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[]))
    return compile(module, str(source_path), 'exec')


def verify_resume(args):
    resume = (args.resume or PARENT_CHECKPOINT).resolve(strict=True)
    marker_path = resume.with_name(resume.name + '.json')
    marker = read(marker_path)
    expected = args.resume_sha256
    start = marker['step']
    if args.mode in ('formal', 'smoke'):
        if resume != PARENT_CHECKPOINT.resolve(strict=True) or start != 10000:
            raise ValueError(f'{args.mode} starts at the sealed 10000-update checkpoint')
        expected = expected or PARENT_SHA
        if expected != PARENT_SHA:
            raise ValueError('Expected the sealed parent checkpoint SHA-256')
    elif args.mode == 'replay':
        prior = read(resume.parent / 'continuation_entry.json')
        if prior['mode'] != 'smoke' or not 10000 < start < FINAL_STEP:
            raise ValueError('Replay must start at an engineering checkpoint')
        if prior['anchor_step'] != start:
            raise ValueError('Replay requires the recorded engineering anchor')
    elif args.mode == 'formal-recovery':
        prior_output = resume.parent.parent if resume.parent.name == 'rolling' else resume.parent
        prior = read(prior_output / 'continuation_entry.json')
        if prior['mode'] not in ('formal', 'formal-recovery') or not 10000 < start < FINAL_STEP:
            raise ValueError('Formal recovery requires a formal continuation checkpoint')

    if expected is None:
        raise ValueError('Pass --resume-sha256 for a replay or rolling recovery checkpoint')
    if (marker['status'] != 'COMPLETE_STATE_SAVED' or marker['method'] != 'SH'
            or marker['bytes'] != resume.stat().st_size or marker['sha256'] != expected
            or sha(resume) != expected):
        raise ValueError(f'Resume checkpoint does not match its bound SHA-256: {resume}')
    if not start < args.until <= FINAL_STEP:
        raise ValueError(f'Target updates must advance from {start} through at most {FINAL_STEP}')
    if args.mode in ('formal', 'formal-recovery') and args.until != FINAL_STEP:
        raise ValueError('The formal run targets exactly 20000 updates')
    if args.mode == 'smoke':
        if (args.anchor not in (10100, 10111) or not start < args.anchor < args.until
                or not math.isfinite(args.min_seconds) or args.min_seconds < 600):
            raise ValueError('Smoke requires a separate anchor and at least 600 native iteration seconds')
    elif args.anchor is not None or args.min_seconds:
        raise ValueError('Extra checkpoint anchoring and minimum duration apply to smoke only')
    return resume, expected, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('smoke', 'replay', 'formal', 'formal-recovery'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--until', required=True, type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--resume-sha256')
    parser.add_argument('--min-seconds', type=float, default=0)
    parser.add_argument('--anchor', type=int)
    parser.add_argument('--checkpoint-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = SOURCE_ROOT / 'code/train.py'
    compiled = compile_main(source, args.anchor)
    resume, resume_sha, start = verify_resume(args)
    output = args.output.resolve()
    if output.is_relative_to(SOURCE_ROOT):
        raise ValueError('Use a fresh output outside the sealed 10K job')
    output.mkdir(parents=True, exist_ok=False)

    config = read(SOURCE_ROOT / 'config_C.json')
    if config['position_lr_max_steps'] != 30000:
        raise ValueError('Unexpected native learning-rate horizon')
    receipt = {
        'mode': args.mode,
        'native_trainer': str(source),
        'native_trainer_sha256': NATIVE_TRAIN_SHA,
        'entry_sha256': sha(Path(__file__)),
        'resume': str(resume),
        'resume_sha256': resume_sha,
        'start_step': start,
        'minimum_stop_step': args.until,
        'anchor_step': args.anchor,
        'minimum_training_iteration_wall_seconds': args.min_seconds,
        'native_phase': 'formal',
        'native_shadow_start_step': 4000,
        'position_lr_max_steps': config['position_lr_max_steps'],
        'native_checkpoint_hash_checks': True,
    }
    (output / 'continuation_entry.json').write_text(json.dumps(receipt, indent=2) + '\n')

    sys.path.insert(0, str(source.parent))
    import train as native_train
    if Path(native_train.__file__).resolve() != source:
        raise ValueError('Imported training module is not the sealed source')
    namespace = dict(native_train.__dict__)
    exec(compiled, namespace)
    sys.argv = [
        str(source), '--method', 'SH', '--phase', 'formal', '--shadow-geometry', 'R',
        '--shadow-objective', 'domain', '--until', str(args.until), '--output', str(output),
        '--resume', str(resume), '--checkpoint-only',
    ]
    if args.min_seconds:
        sys.argv.extend(('--min-seconds', str(args.min_seconds)))
    namespace['main']()


if __name__ == '__main__':
    main()
