"""New-objective checkpoints: whole learned field, Adam, sampler and all RNGs."""
from pathlib import Path
import random
import os
import copy
import numpy as np
import torch
from fs_common import sha, write, PARENT_SHA


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu(v) for v in value)
    if isinstance(value, list):
        return [cpu(v) for v in value]
    return copy.deepcopy(value)


def sources():
    return {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}


def save(path, model, data, step, phase, config, gate5k=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    torch.cuda.synchronize()
    state = dict(schema='S1.full_scene.complete.v1', parent_sha256=PARENT_SHA,
                 base_updates=10000, added_step=step, phase=phase, config=config,
                 model=cpu(model.payload()), sampler=data.sampler.state(),
                 rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                 rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                 inputs_ready_sha256=sha(data.root/'ready.json'), code_sha256=sources(), gate5k=gate5k)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    write(str(path)+'.json', dict(schema=state['schema'], sha256=sha(path), added_step=step,
          base_updates=10000, phase=phase, parent_sha256=PARENT_SHA, bytes=path.stat().st_size))
    return state


def compare(a, b, path='state'):
    if torch.is_tensor(a):
        assert torch.equal(a.detach().cpu(), b.detach().cpu()), path
        return 1
    if isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
        return 1
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        return sum(compare(a[k], b[k], path+'.'+str(k)) for k in a)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        return sum(compare(x, y, path+f'.{i}') for i, (x, y) in enumerate(zip(a, b)))
    assert a == b, path
    return 1


def restore(path, model, data, config):
    from fs_common import load
    assert sha(path) == load(str(path)+'.json')['sha256']
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['schema'] == 'S1.full_scene.complete.v1'
    assert state['parent_sha256'] == PARENT_SHA
    assert state['config'] == config and state['code_sha256'] == sources()
    assert state['inputs_ready_sha256'] == sha(data.root/'ready.json')
    model.restore(state['model'])
    data.sampler.restore(state['sampler'])
    random.setstate(state['rng_python'])
    np.random.set_state(state['rng_numpy'])
    torch.set_rng_state(state['rng_cpu'])
    torch.cuda.set_rng_state_all(state['rng_cuda'])
    if hasattr(model, 'r'):
        model.r.bundle.step = 10000+state['added_step']
    checks = compare(model.payload(), state['model']) + compare(data.sampler.state(), state['sampler'])
    checks += compare(random.getstate(), state['rng_python'])+compare(np.random.get_state(), state['rng_numpy'])
    checks += compare(torch.get_rng_state(), state['rng_cpu'])+compare(torch.cuda.get_rng_state_all(), state['rng_cuda'])
    return state, checks
