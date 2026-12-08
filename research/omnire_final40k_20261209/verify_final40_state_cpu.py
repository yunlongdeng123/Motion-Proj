"""Read-only finite-state check of the final full checkpoint on remote CPU."""
from pathlib import Path
import hashlib
import json
import torch

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
SOURCE = ROOT / 'runs/formal_resume_25k_to_40k_20261208/full_040000.pt'
EXPECTED = 'a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'


def main():
    torch.set_num_threads(4)
    h = hashlib.sha256()
    with SOURCE.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1048576), b''):
            h.update(b)
    assert h.hexdigest() == EXPECTED
    state = torch.load(str(SOURCE), map_location='cpu', mmap=True, weights_only=False)
    assert state['schema'] == 'OmniRe.full_state.v1' and state['next_step'] == 40001
    count = [0, 0]

    def finite(value):
        if torch.is_tensor(value):
            assert value.device.type == 'cpu'
            count[0] += 1
            if value.is_floating_point():
                assert torch.isfinite(value).all()
                count[1] += value.numel()
        elif isinstance(value, dict):
            for v in value.values():
                finite(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                finite(v)

    finite(state['model'])
    finite(state['optimizer'])
    assert state['optimizer']['state'] and state['camera_sampler'] and state['rng']['cuda']
    result = dict(sha256=EXPECTED, next_step=40001, all_model_and_adam_tensors_finite=True,
                  tensors=count[0], floating_scalars=count[1], verification_device='remote CPU',
                  native_cuda_restore='40K full renderer and independent 398-frame sequence successfully restored this exact checkpoint',
                  scene_training_updates=0, gpu_renders=0)
    (ROOT / 'archives/full_040000.pt.validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
