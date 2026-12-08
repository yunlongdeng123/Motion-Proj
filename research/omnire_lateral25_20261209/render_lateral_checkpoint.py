"""用官方模型并行渲染冻结检查点的同机位横移扫描。"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
sys.path.insert(0, str(ROOT / 'ops'))
sys.path.insert(0, str(ROOT / 'vendor/drivestudio'))

import numpy as np
import torch
from omegaconf import OmegaConf
from datasets.driving_dataset import DrivingDataset
from render_queries import inputs, png
from utils.misc import import_str


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def checkpoint_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def device(value):
    if torch.is_tensor(value):
        return value.cuda()
    if isinstance(value, dict):
        return {key: device(item) for key, item in value.items()}
    if isinstance(value, list):
        return [device(item) for item in value]
    return copy.deepcopy(value)


def latest_training():
    state = json.loads((ROOT / 'state.json').read_text())
    path = Path(state['run']) / 'train.jsonl'
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        lines = stream.read().split(b'\n')[:-1]
    return json.loads(lines[-1])


def resource_snapshot():
    stat = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return dict(gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                                             '--format=csv,noheader'], text=True).strip(),
                anonymous_bytes=int(stat['anon']), file_cache_bytes=int(stat['file']),
                own_cuda_allocated=torch.cuda.memory_allocated(), own_cuda_reserved=torch.cuda.memory_reserved(),
                own_peak_reserved=torch.cuda.max_memory_reserved(),
                max_host_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()))


@torch.no_grad()
def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    before_training = latest_training()
    source = Path(args.checkpoint)
    package = torch.load(str(source), map_location='cpu', mmap=True, weights_only=False)
    assert package['schema'] == 'OmniRe.full_state.v1' and package['next_step'] == args.step + 1
    cfg = OmegaConf.create(package['config'])
    working = copy.deepcopy(cfg)
    for name in list(working.model):
        if name not in package['model']['models']:
            working.model.pop(name)
    dataset = DrivingDataset(data_cfg=working.data)
    trainer = import_str(working.trainer.type)(
        **working.trainer, num_timesteps=dataset.num_img_timesteps, model_config=working.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=package['scene_aabb'], device=torch.device('cuda'))
    trainer.load_state_dict(device(package['model']))
    trainer.set_eval()
    trainer.render_each_class = False
    # Official model weights suffice for inference. Training Adam and its
    # mutable buffers stay in the independent training process.
    assert not hasattr(trainer, 'optimizer') or trainer.optimizer is None
    del package
    packet_source = json.loads((ROOT / 'query_packets.json').read_text())
    packets = [packet for packet in packet_source['packets']
               if packet['case'] == 'yaw+0' or packet['case'].startswith('lat')]
    assert len(packets) == 66 and sum(len(packet['cameras']) for packet in packets) == 198
    specs = {(packet['raw'], packet['case'], spec['camera']): spec
             for packet in packets for spec in packet['cameras']}
    rows = []

    def render(raw, case, camera):
        spec = specs[raw, case, camera]
        im, cam = inputs(spec, raw, 'native')
        result = trainer(im, cam, novel_view=True)
        assert torch.isfinite(result['rgb']).all() and torch.isfinite(result['depth']).all()
        folder = output / str(raw) / case / camera
        folder.mkdir(parents=True, exist_ok=False)
        png(folder / 'rgb.png', result['rgb'])
        if camera == 'CAM_FRONT':
            np.savez_compressed(folder / 'native.npz', **{key: result[key].cpu().numpy()
                for key in ['rgb', 'rgb_gaussians', 'rgb_sky', 'rgb_sky_blend', 'depth', 'opacity']})
        rows.append(dict(raw=raw, case=case, camera=camera, lateral_m=next(p['lateral_m'] for p in packets
            if p['raw'] == raw and p['case'] == case), path=folder.relative_to(output).as_posix()))
        torch.cuda.synchronize()
        if len(rows) % 12 == 0:
            write(output/'progress.json', dict(completed=len(rows), total=198,
                  training_step=latest_training()['step'], resources=resource_snapshot()))
            print('LATERAL', len(rows), flush=True)

    trials = [(119, 'yaw+0', 'CAM_FRONT'), (119, 'lat-2', 'CAM_FRONT'), (119, 'lat+2', 'CAM_FRONT'),
              (194, 'yaw+0', 'CAM_FRONT'), (194, 'lat-2', 'CAM_FRONT'), (194, 'lat+2', 'CAM_FRONT')]
    for raw, case, camera in trials:
        render(raw, case, camera)
    after_trial = latest_training()
    assert after_trial['step'] > before_training['step'], 'Parallel training did not advance during capacity check'
    write(output/'parallel_capacity_passed.json', dict(status='PARALLEL_NATIVE_RENDER_PASSED',
          inference_checkpoint=args.step, memory_fraction=args.memory_fraction,
          training_step_before=before_training['step'], training_step_after=after_trial['step'],
          resources=resource_snapshot(), rendered_trials=len(trials)))
    completed = set(trials)
    for packet in packets:
        for spec in packet['cameras']:
            key = packet['raw'], packet['case'], spec['camera']
            if key not in completed:
                render(*key)
    # Factual loader images retain the learned camera correction and provide
    # the same original-camera reference used by the existing OmniRe report.
    factual = []
    for raw in [4, 39, 119, 134, 170, 194]:
        for camera in range(3):
            im, cam = dataset.full_image_set.get_image(raw * 3 + camera, 2)
            im, cam = device(im), device(cam)
            result = trainer(im, cam, novel_view=False)
            folder = output/'native_factual'/f'{raw:03}_{camera}'
            folder.mkdir(parents=True, exist_ok=False)
            png(folder/'rgb.png', result['rgb'])
            png(folder/'gt.png', im['pixels'])
            factual.append(dict(raw=raw, camera=camera,
                psnr_db=float(-10*torch.log10((result['rgb']-im['pixels']).square().mean()))))
    write(output/'factual_native.json', dict(views=factual, camera_refinement=True))
    after_training = latest_training()
    write(output/'render_complete.json', dict(status='NATIVE_RENDER_COMPLETE', checkpoint=str(source),
          checkpoint_step=args.step, checkpoint_sha256=checkpoint_sha(source), views=rows,
          time_mode='native', camera_refinement=False, diffusion=False, geometry_edits=False,
          raw=[4, 39, 119, 134, 170, 194], lateral_m=[-2, -1, -.5, -.25, -.1, 0, .1, .25, .5, 1, 2],
          factual_images=18, optimizer_updates=0, seconds=time.monotonic()-start,
          training_step_before=before_training['step'], training_step_after=after_training['step'],
          resources=resource_snapshot()))
    print('LATERAL_COMPLETE', len(rows), 'training', after_training['step'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--output', required=True)
    parser.add_argument('--memory-fraction', type=float, default=.20)
    options = parser.parse_args()
    try:
        main(options)
    except BaseException:
        folder = Path(options.output)
        if folder.exists():
            write(folder/'failed.json', dict(status='FAILED_RENDER', traceback=traceback.format_exc()))
        raise
