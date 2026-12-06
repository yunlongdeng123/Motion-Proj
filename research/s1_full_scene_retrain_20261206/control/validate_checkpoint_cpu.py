"""Read-only formal checkpoint inventory and next-sample replay, no CUDA context."""
from pathlib import Path
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import torch

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, sha, write, Sampler, PARENT_SHA


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--steps-log', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); path = Path(a.checkpoint)
    assert path.resolve().is_relative_to(ROOT)
    torch.set_num_threads(2)
    sidecar = load(str(path)+'.json')
    digest = sha(path); assert digest == sidecar['sha256']
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['schema'] == 'S1.full_scene.complete.v1' and state['parent_sha256'] == PARENT_SHA
    assert state['phase'] == 'formal' and state['added_step'] == sidecar['added_step']
    assert state['config'] == load(ROOT/'plan.json')
    assert state['inputs_ready_sha256'] == sha(ROOT/'prepared/ready.json')
    assert state['code_sha256'] == {p.name: sha(p) for p in (ROOT/'ops').glob('*.py')}
    seen = []
    def finite(value, prefix):
        if torch.is_tensor(value):
            assert value.device.type == 'cpu'
            if value.is_floating_point():
                assert torch.isfinite(value).all(), prefix
            seen.append(prefix)
        elif isinstance(value, dict):
            for k, v in value.items(): finite(v, prefix+'.'+str(k))
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value): finite(v, prefix+'.'+str(i))
    finite(state['model'], 'model')
    groups = state['model']['optimizer']['param_groups']
    assert len(groups) == 19 and len({g['name'] for g in groups}) == 19
    assert all(float(s['step']) == state['added_step'] for s in state['model']['optimizer']['state'].values())
    views = load(ROOT/'prepared/views.json'); sampler = Sampler(views); sampler.restore(state['sampler'])
    assert sampler.draws == state['added_step']
    predicted = sampler.views[sampler.next()]
    following = [json.loads(line) for line in Path(a.steps_log).read_text().splitlines() if json.loads(line)['step'] == state['added_step']+1]
    if following:
        assert following[0]['raw'] == predicted['raw'] and following[0]['camera'] == predicted['camera']
    result = dict(status='CPU_CHECKPOINT_VERIFIED', checkpoint=str(path), checkpoint_sha256=digest,
        added_step=state['added_step'], formal=True, cpu_tensor_checks=len(seen), optimizer_groups=len(groups),
        every_Adam_step_matches=True, sampler_draws=state['sampler']['draws'], next_sample=dict(raw=predicted['raw'], camera=predicted['camera']),
        next_sample_matches_recorded_update=True if following else None, next_update_not_executed=not bool(following),
        native_static_points=len(state['model']['native']['static']['xyz']),
        native_dynamic_points=len(state['model']['native']['dynamic']['xyz']), added_static_points=len(state['model']['extra']['xyz']),
        native_road_attachment_rows=len(state['model']['road_ids']), code_and_input_identity=True,
        new_training_updates=0, cuda_context_created=False)
    write(a.output, result); print(json.dumps(result))


if __name__ == '__main__':
    main()
