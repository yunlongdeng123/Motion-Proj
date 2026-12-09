"""Observed native inference and case-boundary recovery, without changing model layers."""
from pathlib import Path
import argparse,hashlib,json,subprocess,time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from recamdriving.pipeline import PipelineConfig,ReCamDrivingPipeline
from recamdriving.video import load_video_tensor,save_video,validate_video_pair,inspect_video

ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
MODEL_SHA='873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')


def main(a):
 torch.set_num_threads(4)
 assert torch.cuda.is_available() and a.offset in [-2,-1,1,2]
 case=f'right{a.offset:+g}';source=ROOT/'prepared/source_videos/w064_184.mp4'
 cond=ROOT/'prepared/conditions/recam'/case/'context.mp4'
 contract=dict(source_sha256=sha(source),condition_sha256=sha(cond),model_sha256=MODEL_SHA,
               runner_sha256=sha(__file__),route_contract_sha256=sha(ROOT/'contracts/route_contract.json'),
               offset_right_m=a.offset,steps=50,seed=0,
               gpu_uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip())
 if a.stage=='formal':
  gate=json.loads((ROOT/'checks/gpu_smoke_passed.json').read_text())
  assert gate['status']=='PASSED' and gate['real_gpu_seconds']>=600
  for k in ['source_sha256','model_sha256','runner_sha256','route_contract_sha256','gpu_uuid']:assert gate[k]==contract[k]
  assert gate['condition_sha256'][case]==contract['condition_sha256']
 out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False)
 write(out/'contract.json',contract);validate_video_pair(source,cond)
 started=time.monotonic()
 pipeline=ReCamDrivingPipeline.from_pretrained(ROOT/'weights/ReCamDriving.ckpt',vae_path=ROOT/'weights/Wan2.1_VAE.pth',device='cuda')
 calls=[];original=pipeline.model.forward
 def observed(*args,**kw):
  n=len(calls)+1;t=time.monotonic();e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
  # Exclude an accidental quadratic math fallback; keep the native SDP kernels.
  with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
   if n==1:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:result=original(*args,**kw)
    operators=[x.key for x in prof.key_averages() if any(s in x.key.lower() for s in ['attention','flash','efficient'])]
    write(out/'attention_backend.json',dict(operators=operators,input_shape=list(args[0].shape)))
   else:result=original(*args,**kw)
  assert torch.isfinite(result).all(),'nonfinite native model output'
  e1.record();torch.cuda.synchronize();calls.append(dict(step=n,seconds=time.monotonic()-t,cuda_seconds=e0.elapsed_time(e1)/1000,peak_reserved_bytes=torch.cuda.max_memory_reserved()))
  write(out/'progress.json',dict(stage='DENOISING',steps_done=n,steps_total=50,elapsed_seconds=time.monotonic()-started,calls=calls))
  return result
 pipeline.model.forward=observed
 with torch.inference_mode():
  if a.restore:
   prior=ROOT/'runs'/a.restore
   checkpoint=json.loads((prior/'checkpoint.json').read_text())
   for k in ['source_sha256','condition_sha256','model_sha256','offset_right_m','steps','seed']:assert checkpoint[k]==contract[k]
   assert sha(prior/'encoded_latents.pt')==checkpoint['encoded_latents_sha256']
   saved=torch.load(prior/'encoded_latents.pt',map_location='cpu',weights_only=True)
   source_latent=saved['source'].cuda();condition_latent=saved['condition'].cuda()
   gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True);gpu_start.record()
  else:
   real=load_video_tensor(source);dense=load_video_tensor(cond)
   assert tuple(real.shape)==tuple(dense.shape)==(1,3,121,480,832)
   gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True);gpu_start.record()
   source_latent=pipeline.encode_video(real);condition_latent=pipeline.encode_video(dense)
   del real,dense
  for t in [source_latent,condition_latent]:assert torch.isfinite(t).all()
  torch.save(dict(source=source_latent.cpu(),condition=condition_latent.cpu()),out/'encoded_latents.pt')
  write(out/'checkpoint.json',dict(**contract,encoded_latents_sha256=sha(out/'encoded_latents.pt'),recovery='reload native weights, restore encoded inputs, replay native50 sampler with fixed CPU generator seed0'))
  frames=pipeline.generate_from_latents(source_latent,condition_latent,a.offset,config=PipelineConfig(num_inference_steps=50,seed=0))
  gpu_end.record();torch.cuda.synchronize();gpu_seconds=gpu_start.elapsed_time(gpu_end)/1000
 assert len(frames)==121 and len(calls)==50
 all_frame_sha256={str(64+i):hashlib.sha256(np.array(frame).tobytes()).hexdigest() for i,frame in enumerate(frames)}
 folder=out/'keyframes';folder.mkdir()
 for i in range(40,80):frames[i].save(folder/f'{64+i:03}.png')
 save_video(frames,out/'context_10hz.mp4',fps=10)
 import imageio.v2 as imageio
 imageio.mimsave(out/'key40_10hz.mp4',[np.array(x) for x in frames[40:80]],fps=10,macro_block_size=1)
 for name,count in [('context_10hz.mp4',121),('key40_10hz.mp4',40)]:
  v=inspect_video(out/name);assert v.frame_count==count and v.width==832 and v.height==480 and abs(v.fps-10)<.01
 result=dict(**contract,status='KEYCLIP_GENERATED',stage=a.stage,case=case,restore_from=a.restore,
             context_frames=121,keyframes=40,elapsed_seconds=time.monotonic()-started,real_gpu_seconds=sum(x['cuda_seconds'] for x in calls),pipeline_gpu_event_seconds=gpu_seconds,
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
             gpu_name=torch.cuda.get_device_name(),finite_model_outputs=50,output_decode_passed=True,
             keyframe_sha256={p.name:sha(p) for p in folder.glob('*.png')},all_frame_rgb_sha256=all_frame_sha256,changed_neural_layers=False)
 write(out/'complete.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--offset',type=int,required=True);p.add_argument('--name',required=True)
 p.add_argument('--stage',choices=['engineering','formal'],default='engineering');p.add_argument('--restore')
 main(p.parse_args())
