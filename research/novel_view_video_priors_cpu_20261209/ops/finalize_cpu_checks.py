"""Finalize only CPU checks; this program never starts a GPU queue."""
from pathlib import Path
import ast
import hashlib
import json
import os
import subprocess

ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')


def main():
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    native=str(ROOT/'env/bin/python')
    old='/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/env/bin/python'
    strict=json.loads((ROOT/'checks/strict_cpu_weight_load.json').read_text())
    assert strict['status']=='STRICT_MODEL_AND_VAE_CPU_LOAD_PASSED'
    full=ROOT/'prepared/alignment_audit/119_rectified_full.png'
    if not full.exists():
        code='''import sys
sys.path.insert(0,'/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/ops')
from prepare_scene_cpu import *
front,_=inputs();p=transform(119,front)
array=np.array(Image.open(DATA/'images/119_0.jpg').convert('RGB'));w,h=p['native_size']
maps=cv2.initUndistortRectifyMap(p['raw_K'],p['distortion'],None,p['rectified_K'],(w,h),cv2.CV_32FC1)
image=cv2.remap(array,*maps,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
folder=ROOT/'prepared/alignment_audit';folder.mkdir(exist_ok=True);Image.fromarray(image).save(folder/'119_rectified_full.png')
'''
        subprocess.run([old,'-c',code],env=env,check=True,timeout=120)
    with (ROOT/'checks/native_preprocess_cpu.log').open('w') as f:
        subprocess.run([native,str(ROOT/'ops/native_preprocess_cpu.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
    with (ROOT/'checks/pip_check.log').open('w') as f:
        subprocess.run([native,'-m','pip','check'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
    sources={}
    for p in (ROOT/'ops').glob('*.py'):
        ast.parse(p.read_text());sources[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    vendors={}
    for name in ['ReCamDriving','StreetCrafter','PRG-Fusion']:
        p=ROOT/'vendor'/name
        commit=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
        diff=subprocess.check_output(['git','-C',str(p),'diff','--name-only'],text=True)
        assert not diff.strip(),(name,diff)
        vendors[name]=dict(commit=commit,tracked_source_diff=False)
    result=dict(status='CPU_READY_GPU_SMOKE_PENDING',scene='scene-065',evaluation_raw=[104,143],evaluation_frames=40,
                context_raw=[64,184],context_frames=121,offsets_right_m=[-1,1,-2,2],
                python_sources_sha256=sources,source_revisions=vendors,
                weight_policy='all model weights and large intermediate states remain remote',
                scene_training_updates=0,video_model_training_updates=0,gpu_forwards=0,
                gpu_conditions_rendered=False,gpu_smoke_passed=False,power_actions=0,
                cpu_memory_limit_bytes=2147483648,full_native_video_tensor_load='pending GPU mode host RAM check',
                keep_on=True,scientific_generation_results=None)
    for path in [ROOT/'checks/final_cpu_status.json',ROOT/'state.json']:
        path.write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'checks/provisioning_state.json').write_text(json.dumps(dict(status='MODEL_RUNTIME_CPU_VERIFIED',gpu_inference_allowed=False,recovered_from_slow_mirror=True),indent=2)+'\n')
    p=ROOT/'checks/runtime_mirror_switch.json';receipt=json.loads(p.read_text())
    receipt['status']='ACCELERATED_RUNTIME_AND_CPU_LOAD_PASSED';receipt['remaining_cuda_measured_mbps']=10.6
    p.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
