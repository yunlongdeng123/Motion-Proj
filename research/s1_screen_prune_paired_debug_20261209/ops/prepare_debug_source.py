"""Prepare an isolated native S1 runtime for the one-file screen-pruning ablation."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


JOBS = Path('/root/autodl-tmp/_wsjob')
BASE = JOBS / 'S1_front3_10k_20261209'
DEBUG = JOBS / 'S1_front3_screen_debug_20261209'
PARENT_SHA = '4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b'
ENGINE = 'engine/scene/gaussian_model.py'
ENGINE_BASE_SHA = '2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6'
SOURCE_DIRS = ('code', 'base_code', 'engine')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def code_hashes(root):
    return {str(path.relative_to(root)): sha(path) for name in SOURCE_DIRS
            for path in sorted((root / name).rglob('*.py'))}


def prepare(runtime, patch_path, patch_sha):
    require(runtime.is_relative_to(DEBUG) and runtime != DEBUG, 'Use an isolated debug runtime below its job root')
    require(re.fullmatch(r'[a-f0-9]{64}', patch_sha) and patch_sha != ENGINE_BASE_SHA
            and sha(patch_path) == patch_sha, 'The proposed Gaussian patch SHA differs')
    state = read(BASE / 'state.json')
    contract_path = BASE / 'checks/front3_contract.json'
    contract_sha = sha(contract_path)
    require(state['contract_sha256'] == contract_sha, 'The frozen 10K source contract changed')
    parent = Path(state['stages']['formal_5k_to_10k']['checkpoint']).resolve(strict=True)
    receipt = read(parent.with_suffix('.pt.json'))
    require(parent.is_relative_to(BASE / 'runs') and receipt['step'] == 10000 and receipt['method'] == 'SH'
            and receipt['sha256'] == PARENT_SHA and receipt['bytes'] == parent.stat().st_size,
            'Unexpected original 10K checkpoint identity')
    sealed = read(contract_path)['source_sha256']
    old_code = {name: digest for name, digest in sealed.items() if name.split('/')[0] in SOURCE_DIRS}
    require(old_code.get(ENGINE) == ENGINE_BASE_SHA and code_hashes(BASE) == old_code,
            'Archived code file set or digest differs from the 10K contract')
    support = ('config_C.json', 'protocol.json', 'review/render_milestone.py', 'review/original_camera_queries.json')
    for name in support:
        require(sha(BASE / name) == sealed[name], f'Archived resource differs: {name}')
    original_inputs = Path(read(BASE / 'config_C.json')['source_path']).resolve(strict=True)
    original_transform = original_inputs / 'transform_matrix.txt'
    require(original_inputs == (BASE / 'inputs').resolve(strict=True), 'Unexpected original camera-input path')
    runtime.mkdir(exist_ok=False)
    for name in (*old_code, *support):
        target = runtime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(patch_path if name == ENGINE else BASE / name, target)
    evidence = runtime / 'evidence'
    evidence.mkdir()
    shutil.copyfile(BASE / 'evidence/shadow_evidence.json', evidence / 'shadow_evidence.json')
    (runtime / 'cache').symlink_to((BASE / 'cache').resolve(strict=True), target_is_directory=True)
    (runtime / 'coordination').symlink_to((BASE / 'coordination').resolve(strict=True), target_is_directory=True)
    inputs = runtime / 'inputs'
    inputs.mkdir()
    for item in original_inputs.iterdir():
        if item.name != 'transform_matrix.txt':
            (inputs / item.name).symlink_to(item.resolve(strict=True), target_is_directory=item.is_dir())
    shutil.copyfile(original_transform, inputs / 'transform_matrix.txt')
    changed = dict(old_code)
    changed[ENGINE] = patch_sha
    require(code_hashes(runtime) == changed, 'The isolated runtime contains an unapproved code change')
    for name in support:
        require(sha(runtime / name) == sealed[name], f'Runtime resource differs: {name}')
    result = {
        'status': 'ISOLATED_SCREEN_DEBUG_SOURCE_VERIFIED', 'runtime': str(runtime),
        'parent_checkpoint': str(parent), 'parent_sha256': PARENT_SHA,
        'parent_contract_sha256': contract_sha, 'patched_path': ENGINE,
        'original_engine_sha256': ENGINE_BASE_SHA, 'patched_engine_sha256': patch_sha,
        'archived_checkpoint_source_sha256': old_code, 'runtime_source_sha256': changed,
        'resources_sha256': {name: sealed[name] for name in support},
        'shadow_evidence_sha256': sha(evidence / 'shadow_evidence.json'),
        'original_transform_sha256': sha(original_transform),
        'cache_path': str((runtime / 'cache').resolve()),
        'coordination_path': str((runtime / 'coordination').resolve()),
    }
    write(runtime / 'debug_source_receipt.json', result)
    return result


def verify_runtime(runtime):
    receipt = read(runtime / 'debug_source_receipt.json')
    require(receipt['status'] == 'ISOLATED_SCREEN_DEBUG_SOURCE_VERIFIED' and receipt['runtime'] == str(runtime)
            and receipt['parent_sha256'] == PARENT_SHA and receipt['patched_path'] == ENGINE
            and receipt['original_engine_sha256'] == ENGINE_BASE_SHA, 'Unexpected debug source receipt')
    archived = receipt['archived_checkpoint_source_sha256']
    changed = dict(archived, **{ENGINE: receipt['patched_engine_sha256']})
    require(receipt['runtime_source_sha256'] == changed and code_hashes(runtime) == changed,
            'Unapproved difference in debug training sources')
    for name, expected in receipt['resources_sha256'].items():
        require(sha(runtime / name) == expected, f'Unapproved difference in {name}')
    require(sha(runtime / 'evidence/shadow_evidence.json') == receipt['shadow_evidence_sha256'],
            'Debug runtime shadow evidence changed')
    require((runtime / 'cache').is_symlink() and str((runtime / 'cache').resolve()) == receipt['cache_path'],
            'Debug cache no longer points to the frozen 10K cache')
    require((runtime / 'coordination').is_symlink()
            and (runtime / 'coordination').resolve() == (BASE / 'coordination').resolve()
            and str((runtime / 'coordination').resolve()) == receipt['coordination_path'],
            'Debug phases no longer share the existing GPU coordination directory')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, default=DEBUG / 'source')
    parser.add_argument('--patch', type=Path, required=True)
    parser.add_argument('--patch-sha256', required=True)
    args = parser.parse_args()
    result = prepare(args.runtime.resolve(), args.patch.resolve(strict=True), args.patch_sha256)
    print(json.dumps({key: result[key] for key in ('status', 'runtime', 'parent_sha256', 'patched_engine_sha256')}))


if __name__ == '__main__':
    main()
