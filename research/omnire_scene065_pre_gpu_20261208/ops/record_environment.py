"""保存实际CPU环境、活动依赖与源码身份。"""
from pathlib import Path
import json,os,subprocess,sys
import torch,numpy,gsplat
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
def run(cmd):return subprocess.check_output(cmd,text=True).strip()
def main():
    result=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,numpy=numpy.__version__,gsplat=gsplat.__version__,
        cuda_visible=torch.cuda.is_available(),gpu_count=torch.cuda.device_count(),nvidia_devices=[str(p) for p in Path('/dev').glob('nvidia*')],
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        drive_studio_commit=run(['git','-C',str(ROOT/'vendor/drivestudio'),'rev-parse','HEAD']),
        drive_studio_diff=run(['git','-C',str(ROOT/'vendor/drivestudio'),'diff','--stat']),
        pytorch3d_source='v0.7.5 commit2f11ddc5ee7d6bd56f2fb6744a16776fab6536f7 exported from committed git tree',
        cuda_extensions='partial PyTorch3D objects cached, not installed; gsplat CUDA lazy compile pending',
        pip_check=run([sys.executable,'-m','pip','check']),
        variants={'full_smpl':'fitted humanpose/smpl.pkl and licensed template not present','no_smpl':'official deformable fallback'},
        counts={'gpu_renders':0,'scene_training_updates':0,'diffusion_calls':0},power_actions=0,
        pending=['native CUDA compile','>=600s real GPU scene smoke + cold recovery','5K/40K training and native novel-view diagnosis'])
    assert not result['cuda_visible'] and result['gpu_count']==0 and not result['nvidia_devices']
    assert result['drive_studio_diff']==''
    (ROOT/'environment_cpu.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
