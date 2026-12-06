"""GPU entry prepared on CPU. Fresh S1 -> added5K -> gated added10K."""
import argparse
from pathlib import Path
import json
import time
import subprocess
from fs_common import load, write, sha, PARENT_SHA
from fs_data import Data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--inputs', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--phase', choices=['smoke', 'replay', 'formal'], required=True)
    p.add_argument('--until', type=int, default=5000)
    p.add_argument('--resume')
    p.add_argument('--gate5k')
    p.add_argument('--smoke-receipt')
    args = p.parse_args()
    config = load(args.plan)
    data = Data(args.inputs)
    data.verify_files()  # CPU, before a CUDA context is opened.
    out = Path(args.output).resolve()
    if not out.is_relative_to(Path(config['job_root'])):
        raise ValueError('output must be inside the new isolated job')
    out.mkdir(parents=True, exist_ok=False)
    if args.phase == 'formal':
        smoke = load(args.smoke_receipt) if args.smoke_receipt else {}
        if smoke.get('status') != 'GPU_SMOKE_ACCEPTED' or smoke.get('parent_sha256') != PARENT_SHA:
            raise ValueError('real GPU smoke / replay / evaluation receipt required')
        from fs_checkpoint import sources
        assert smoke['code_sha256'] == sources() and smoke['inputs_ready_sha256'] == sha(data.root/'ready.json')
        assert args.until in (5000, 10000)
        if args.until == 10000:
            gate = load(args.gate5k) if args.gate5k else {}
            if not args.resume or gate.get('status') != 'PASSED' or gate.get('continue_to_added_10k') is not True:
                raise ValueError('added10K requires a passed actual5K numerical/image gate')
    elif args.phase == 'replay' and not args.resume:
        raise ValueError('replay requires a smoke boundary checkpoint')
    # Do not coexist with another GPU experiment. No old controller is resumed.
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    if apps or free < 28000:
        raise RuntimeError(f'GPU occupied or insufficient free memory: {apps}, {free}MiB')
    import torch
    from native_runtime import Runtime
    from fs_model import FullScene
    from fs_losses import objectives
    from fs_checkpoint import save, restore, sources
    from fs_evaluate import evaluate
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(27*2**30/torch.cuda.get_device_properties(0).total_memory)
    r = Runtime(out/'runtime')
    from fs_native_preflight import check
    check(r, data, out/'native_preflight', config)
    # Always evaluate the actual original S1, before extra supports are inserted.
    if not args.resume:
        evaluate(r, data, out/'baseline', quick=args.phase != 'formal')
    model = FullScene(r, args.inputs, config)
    step, gate_binding = 0, None
    if args.resume:
        state, exact = restore(args.resume, model, data, config)
        step, gate_binding = state['added_step'], state['gate5k']
        if args.phase == 'formal':
            assert state['phase'] == 'formal', 'smoke cannot seed formal training'
        write(out/'exact_restore.json', dict(status='EXACT', checks=exact, step=step))
    if args.phase == 'formal' and args.until == 10000:
        gate = load(args.gate5k) if args.gate5k else {}
        assert gate.get('continue_to_added_10k') is True and gate.get('step') == 5000
        if step == 5000:
            assert gate['checkpoint_sha256'] == sha(args.resume)
            gate_binding = dict(path=str(Path(args.gate5k).resolve()), sha256=sha(args.gate5k), checkpoint_sha256=sha(args.resume))
        else:
            assert step > 5000 and gate_binding and sha(args.gate5k) == gate_binding['sha256']
    if args.phase != 'replay' and args.phase == 'formal' and step >= args.until:
        raise ValueError('resume is already at/above the requested budget')
    from utils.loss_utils import ssim
    start = time.monotonic()
    gradient_seen = {}
    while True:
        v, cam, (gt, valid, sem, instance, depth) = data.next(r)
        env = r.bundle.env(cam.get_world_directions(False).permute(1, 2, 0)).permute(2, 0, 1)
        package = r.bundle.render(cam, aux=False, env_rgb=env.detach())
        package['env_rgb_trainable'] = env
        loss, parts = objectives(package, gt, valid, sem, instance, depth, r.scale, ssim)
        loss = loss+model.regularizer(step)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite full-scene loss')
        loss.backward()
        for g in model.optimizer.param_groups:
            magnitude = 0.
            for param in g['params']:
                if param.grad is not None:
                    if not torch.isfinite(param.grad).all():
                        raise FloatingPointError(g['name']+' nonfinite gradient')
                    magnitude += float(param.grad.detach().abs().sum())
            gradient_seen[g['name']] = gradient_seen.get(g['name'], 0.)+magnitude
        row = dict(step=step+1, raw=v['raw'], camera=v['camera'], loss=float(loss.detach()),
                   **{k: float(z.detach()) for k, z in parts.items()})
        model.step(step)
        step += 1
        r.bundle.step = 10000+step
        row.update(elapsed_s=time.monotonic()-start, allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20)
        with (out/'steps.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        if args.phase == 'replay':
            write(out/'next_step.json', row)
            break
        if step % 25 == 0:
            write(out/'status.json', row)
            print('FULL_SCENE_PROGRESS', json.dumps(row), flush=True)
        if args.phase == 'smoke' and step == 100:
            save(out/'boundary_000100.pt', model, data, step, 'smoke', config)
            evaluate(r, data, out/'boundary_evaluation', quick=True, checkpoint_sha256=sha(out/'boundary_000100.pt'))
        if args.phase == 'smoke' and step == 101:
            write(out/'boundary_next_step.json', row)
        if args.phase == 'formal' and step % 1000 == 0:
            save(out/f'complete_added_{step:06}.pt', model, data, step, 'formal', config, gate_binding)
        done = (step >= 300 and time.monotonic()-start >= 600) if args.phase == 'smoke' else step >= args.until
        if done:
            target = out/f'complete_added_{step:06}.pt'
            if not target.exists():
                save(target, model, data, step, args.phase, config, gate_binding)
            evaluate(r, data, out/'evaluation', quick=args.phase == 'smoke', checkpoint_sha256=sha(target))
            write(out/'gradient_audit.json', dict(all_groups_nonzero=all(x > 0 for x in gradient_seen.values()), groups=gradient_seen))
            write(out/'complete.json', dict(status='GPU_RUN_COMPLETE', phase=args.phase, added_step=step,
                  base_updates=10000, elapsed_s=time.monotonic()-start, checkpoint=str(target),
                  checkpoint_sha256=sha(target), inputs_ready_sha256=sha(data.root/'ready.json'),
                  code_sha256=sources(), parent_sha256=PARENT_SHA, new_diffusion_calls=0,
                  power_actions=0, automatic_10k_continuation=False))
            break


if __name__ == '__main__':
    main()
