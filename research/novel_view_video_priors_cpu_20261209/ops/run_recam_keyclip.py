"""Native 121-frame inference; only raw104..143 are exported for route decisions."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')


def main(args):
    case=f'right{args.offset:+g}'
    source=ROOT/'prepared/source_videos/w064_184.mp4'
    condition=ROOT/'prepared/conditions/recam'/case/'context.mp4'
    if args.validate_only:
        assert args.offset in [-2.,-1.,1.,2.]
        assert source.exists()
        print(json.dumps(dict(status='CPU_ENTRY_VALIDATED_GPU_NOT_RUN',case=case,source=str(source),condition=str(condition),
                              condition_ready=condition.exists(),context=[64,184],score=[104,143],steps=args.steps,seed=args.seed)))
        return
    assert args.offset in [-2.,-1.,1.,2.]
    memory_limit=Path('/sys/fs/cgroup/memory.max')
    if memory_limit.exists() and memory_limit.read_text().strip().isdigit():
        assert int(memory_limit.read_text())>2147483648, 'The native full-clip reader exceeded the 2GiB CPU-mode quota; recheck GPU-mode host RAM before inference'
    if args.stage == 'formal':
        gate = json.loads((ROOT/'checks/gpu_smoke_passed.json').read_text())
        assert gate['status'] == 'PASSED' and gate['real_gpu_seconds'] >= 600
        assert gate['cold_replay_passed'] and gate['output_decode_passed']
        assert gate['next_case_entry_passed'] and gate['finite_output_passed']
        assert gate['model_sha256'] == '873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6'
        assert gate['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    import torch
    from recamdriving.pipeline import PipelineConfig,ReCamDrivingPipeline
    from recamdriving.video import load_video_tensor,save_video,validate_video_pair
    assert torch.cuda.is_available(),'GPU inference is deferred until the GPU phase'
    assert condition.exists(),'Native dense condition is not rendered yet'
    assert args.steps==50,'Keep the original pretrained sampling budget'
    started=time.monotonic()
    output=ROOT/'runs'/f'{args.stage}_{case}_seed{args.seed}{args.suffix}'
    output.mkdir(parents=True,exist_ok=False)
    validate_video_pair(source,condition)
    pipeline=ReCamDrivingPipeline.from_pretrained(ROOT/'weights/ReCamDriving.ckpt',vae_path=ROOT/'weights/Wan2.1_VAE.pth',device='cuda')
    with torch.inference_mode():
        frames=pipeline(load_video_tensor(source),load_video_tensor(condition),args.offset,
                        config=PipelineConfig(num_inference_steps=args.steps,seed=args.seed))
    assert len(frames)==121
    for i,image in enumerate(frames):
        if 104<=64+i<=143:
            folder=output/'keyframes';folder.mkdir(exist_ok=True)
            image.save(folder/f'{64+i:03}.png')
    # The native exporter validates 121 frames. Export the full context at sensor time.
    save_video(frames,output/'context_10hz.mp4',fps=10)
    import imageio.v2 as imageio
    import numpy as np
    imageio.mimsave(output/'key40_10hz.mp4',[np.array(x) for x in frames[40:80]],fps=10,macro_block_size=1)
    proof=dict(status='KEYCLIP_GENERATED',stage=args.stage,offset_right_m=args.offset,seed=args.seed,steps=args.steps,
               input_context=[64,184],native_generated_frames=121,evaluation_frames=[104,143],
               native_default_fps=24,export_fps=10,changed_neural_layers=False,
               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               condition_sha256=hashlib.sha256(condition.read_bytes()).hexdigest(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),memory_allocated_bytes=torch.cuda.max_memory_allocated(),
               elapsed_seconds=time.monotonic()-started,gpu_name=torch.cuda.get_device_name(),
               gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
               keyframe_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((output/'keyframes').glob('*.png'))})
    (output/'complete.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--offset',type=float,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--stage',choices=['engineering','formal'],default='engineering')
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--suffix',default='',help='Unique replay identifier; previous attempts are preserved')
    main(p.parse_args())
