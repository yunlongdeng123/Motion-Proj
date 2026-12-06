"""Export learned fields without Adam; retains the explicit original-S1 runtime dependency."""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import sys
import torch

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, sha, write, PARENT_SHA


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); source = Path(a.checkpoint); out = Path(a.output)
    assert source.resolve().is_relative_to(ROOT) and out.resolve().is_relative_to(ROOT)
    assert not out.exists(); out.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(source); assert digest == load(str(source)+'.json')['sha256']
    torch.set_num_threads(2)
    state = torch.load(source, map_location='cpu', weights_only=False)
    assert state['schema'] == 'S1.full_scene.complete.v1' and state['phase'] == 'formal'
    assert state['parent_sha256'] == PARENT_SHA
    result = dict(schema='S1.full_scene.inference.v1', parent_sha256=PARENT_SHA, added_step=state['added_step'],
        config=state['config'], code_sha256=state['code_sha256'], inputs_ready_sha256=state['inputs_ready_sha256'],
        source_complete_checkpoint_sha256=digest,
        model={k: state['model'][k] for k in ['native', 'environment', 'extra']},
        runtime_dependency='frozen original S1 and prepared supports; inference field bundle is not a standalone renderer')
    temp = out.with_name(out.name+'.tmp')
    with temp.open('wb') as stream:
        with gzip.GzipFile(filename='', fileobj=stream, mode='wb', compresslevel=1, mtime=0) as z:
            torch.save(result, z, _use_new_zipfile_serialization=False)
        stream.flush(); os.fsync(stream.fileno())
    temp.replace(out)
    receipt = dict(status='INFERENCE_FIELDS_EXPORTED', schema=result['schema'], path=str(out), sha256=sha(out), bytes=out.stat().st_size,
        source_complete_checkpoint_sha256=digest, parent_sha256=PARENT_SHA, added_step=state['added_step'], optimizer_state_included=False,
        runtime_dependency=result['runtime_dependency'], scene_training_updates=0, cuda_context_created=False)
    write(str(out)+'.json', receipt); print(receipt)


if __name__ == '__main__':
    main()
