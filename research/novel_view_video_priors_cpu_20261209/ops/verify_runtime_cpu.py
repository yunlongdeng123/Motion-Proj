"""Finish CPU verification after the already-running mirror installer completes."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')


def main():
    started=time.monotonic()
    while True:
        active=[]
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:cmd=p.read_bytes().replace(b'\0',b' ').decode()
            except (OSError,UnicodeDecodeError):continue
            if str(ROOT/'env/bin/python')+' -m pip install' in cmd:active.append(p.parent.name)
        if not active:break
        assert time.monotonic()-started<1200
        time.sleep(5)
    python=str(ROOT/'env/bin/python')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    versions=subprocess.check_output([python,'-c','import sys,torch,torchvision;print(sys.version);print(torch.__version__,torchvision.__version__,torch.cuda.is_available());assert torch.__version__.startswith("2.7.1") and torchvision.__version__.startswith("0.22.1")'],env=env,text=True)
    (ROOT/'checks/runtime_ready.json').write_text(json.dumps(dict(status='PINNED_RUNTIME_INSTALLED',python=python,versions=versions,index='tuna',gpu_calls=0),indent=2))
    with (ROOT/'checks/official_cpu_tests.log').open('w') as f:
        subprocess.run([python,'-m','pytest','-q',str(ROOT/'vendor/ReCamDriving/tests')],cwd=str(ROOT/'vendor/ReCamDriving'),env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
    code='''from pathlib import Path
import json,torch
from recamdriving.pipeline import ReCamDrivingPipeline
torch.set_num_threads(4)
r=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
p=ReCamDrivingPipeline.from_pretrained(r/'weights/ReCamDriving.ckpt',vae_path=r/'weights/Wan2.1_VAE.pth',device='cpu',dtype=torch.bfloat16)
n=0
for m in [p.model,p.vae]:
 for t in m.state_dict().values():
  if t.is_floating_point():
   assert torch.isfinite(t).all();n+=t.numel()
(r/'checks/strict_cpu_weight_load.json').write_text(json.dumps(dict(status='STRICT_MODEL_AND_VAE_CPU_LOAD_PASSED',floating_parameters=n,gpu_forwards=0,training_updates=0),indent=2))
print('STRICT_CPU_MODEL_READY',n)
'''
    with (ROOT/'checks/strict_cpu_weight_load.log').open('w') as f:
        subprocess.run([python,'-c',code],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
    subprocess.run(['python3',str(ROOT/'ops/finalize_cpu_checks.py')],env=env,check=True,timeout=600)
    p=ROOT/'checks/runtime_mirror_switch.json';receipt=json.loads(p.read_text())
    receipt['status']='ACCELERATED_RUNTIME_AND_CPU_LOAD_PASSED';receipt['remaining_cuda_measured_mbps']=10.6
    p.write_text(json.dumps(receipt,indent=2)+'\n')
    (ROOT/'checks/provisioning_state.json').write_text(json.dumps(dict(status='MODEL_RUNTIME_CPU_VERIFIED',gpu_inference_allowed=False,recovered_from_slow_mirror=True),indent=2)+'\n')


if __name__=='__main__':main()
