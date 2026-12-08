"""Prepare original entrypoints and isolated affine candidate; do not train."""
from pathlib import Path
import json,shutil,subprocess,sys
from omegaconf import OmegaConf
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from run_queue import ENV
root=ROOT/'repro_prepared';root.mkdir(exist_ok=False);vendor=ROOT/'vendor/drivestudio';candidate=root/'vendor_affine_candidate'
subprocess.run(['git','clone','--shared',str(vendor),str(candidate)],check=True)
target=candidate/'models/modules.py';source=(ROOT/'repro_candidate/modules_affine_fix.py').read_bytes().replace(b'\r\n',b'\n');target.write_bytes(source)
changed=subprocess.check_output(['git','-C',str(candidate),'diff','--name-only']).decode().splitlines();assert changed==['models/modules.py'],changed
subprocess.run(['git','-C',str(candidate),'diff','--check'],check=True)
commands=[]
for name,path in [('original',vendor),('affine_candidate',candidate)]:
    config=OmegaConf.load(ROOT/'configs/omnire_no_smpl.yaml');cfg=root/(name+'.yaml');OmegaConf.save(config,cfg)
    command=[str(ROOT/'env/bin/python'),str(path/'tools/train.py'),'--config_file',str(cfg),'--output_root',str(root/'outputs'),'--project','scene065_repro','--run_name',name+'_seed0']
    result=subprocess.run([str(ROOT/'env/bin/python'),str(path/'tools/train.py'),'--help'],env=ENV,cwd=path,capture_output=True)
    (root/(name+'_help.log')).write_bytes(result.stdout+result.stderr)
    commands.append(dict(name=name,cwd=str(path),argv=command,help_returncode=result.returncode,started_training=False))
record=dict(status='PREPARED_NOT_TRAINED',original_commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD']).decode().strip(),
    candidate_changed_files=changed,commands=commands,environment={k:ENV[k] for k in ['CUDA_HOME','TORCH_CUDA_ARCH_LIST','MAX_JOBS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','PATH']},
    restart_rule='First complete realGPU smoke and native-camera image/gradient/cold-restore acceptance; do not automatically launch either long command while current job is stopped.',
    full_state_rule='Native default checkpoint is model-only. Existing full_state sidecar must be wired and actually tested before a resumable long run; not claimed as completed by --help.')
(root/'stock_entrypoints.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
