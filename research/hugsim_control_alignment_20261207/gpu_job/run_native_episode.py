"""Launch the official closed-loop entry in an owned process group, with bounds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'vendor/HUGSIM'


def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)


def resources():
    gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    current=int(Path('/sys/fs/cgroup/memory.current').read_text());limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
    stat=dict((line.split()[0],int(line.split()[1])) for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return gpu,limit-current+stat.get('inactive_file',0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--level',choices=['easy','medium','hard','extreme'],default='easy')
    p.add_argument('--step-cap',type=int);p.add_argument('--tag',default='native');p.add_argument('--timeout',type=int,default=2400)
    p.add_argument('--scene065',choices=['native','delete_a9']);p.add_argument('--renderer',choices=['hugsim','s1'],default='hugsim')
    p.add_argument('--control',choices=['official','tangent_heading'],default='official')
    p.add_argument('--aligned-control',choices=['official','official_reference','heading_only','heading_time','heading_time_plant','physical_lidar_diagnostic','control_origin_compensated'],default='official')
    p.add_argument('--input-mode',choices=['native','gyro','lidar_pose','gyro_lidar_pose'],default='native')
    a=p.parse_args();from omegaconf import OmegaConf
    free,memory=resources();assert free>16384 and memory>18*(1<<30),(free,memory)
    manifest=json.loads((ROOT/'official_source_manifest.json').read_text())
    for name,digest in manifest.items():assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==digest,name
    run=ROOT/'experiments'/(a.tag+'_'+a.level+'_'+str(time.time_ns()));run.mkdir(parents=True)
    owned={}
    for path in sorted(ROOT.glob('*.py')):
        dest=run/'source'/path.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(path,dest);owned[path.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    write(run/'execution_manifest.json',dict(owned_source_sha256=owned,official_source_sha256=manifest))
    cfg=OmegaConf.load(ROOT/('control/scene065_base.yaml' if a.scene065 else 'control/nuscenes_base.yaml'));cfg.output_dir=str(run/'out_');OmegaConf.save(cfg,run/'base.yaml')
    scenario=ROOT/f'control/scene065_{a.scene065}.yaml' if a.scene065 else REPO/f'configs/benchmark/nuscenes/scene-0383-{a.level}-00.yaml'
    spec=OmegaConf.load(scenario);output=run/'out_uniad'/(spec.scene_name+'_'+spec.mode)
    env=dict(os.environ,PATH=str(ROOT/'bin')+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             HUGSIM_NATIVE_MEMORY_CAP_MIB='8192',HUGSIM_NATIVE_POLICY_CAP_MIB='4096',HUGSIM_NATIVE_SEED='0')
    env.update(HUGSIM_ALIGNED_CONTROL=a.aligned_control,HUGSIM_INPUT_MODE=a.input_mode,HUGSIM_INPUT_RECT_Y='0' if a.scene065 else '.3')
    if a.step_cap:env['HUGSIM_NATIVE_SMOKE_STEP_CAP']=str(a.step_cap)
    if a.control!='official':env['HUGSIM_CONTROL_VARIANT']=a.control
    if a.renderer=='s1':
        assert a.scene065
        env['HUGSIM_UPSTREAM_RENDERER']='s1';env['HUGSIM_SCENE065_VARIANT']=a.scene065
    command=[str(ROOT/'env/bin/python'),'-Bu',str(ROOT/'native_bootstrap.py'),
        '--scenario_path',str(scenario),
        '--base_path',str(run/'base.yaml'),'--camera_path',str(ROOT/'control/scene065_camera.yaml' if a.scene065 else REPO/'configs/sim/nuscenes_camera.yaml'),
        '--kinematic_path',str(REPO/'configs/sim/kinematic.yaml'),'--ad','uniad','--ad_cuda','0']
    started=time.time()
    with (run/'native.log').open('w') as log:
        child=subprocess.Popen(command,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(run/'launch.json',dict(pid=child.pid,command=command,output=str(output),level=a.level,step_cap=a.step_cap,
            official_entry=str(REPO/'closed_loop.py'),official_rules_unchanged=a.control=='official' and a.aligned_control=='official' and a.input_mode=='native',rendering=a.renderer,control_variant=a.aligned_control if a.aligned_control!='official' else a.control,input_mode=a.input_mode,ad='UniAD original head/FIFO; input_mode explicitly recorded',
            compatibility='isolated environment and shell paths; broken client display code disabled; passive tracing',started_unix=started))
        try:
            while child.poll() is None:
                free,memory=resources()
                if free<4096 or memory<6*(1<<30) or time.time()-started>a.timeout:
                    raise RuntimeError('Owned native run resource/time limit: GPU MiB='+str(free)+', host bytes='+str(memory))
                write(run/'progress.json',dict(pid=child.pid,elapsed_wall_s=time.time()-started,free_gpu_mib=free,effective_available_host_bytes=memory))
                time.sleep(3)
            if child.returncode:raise RuntimeError('Native entry failed; see native.log')
            for name in ['data.pkl','infos.pkl','eval.json','video.mp4','trace/state_restore_verification.json']:
                assert (output/name).exists(),'Official output missing: '+name
            assert json.loads((output/'trace/state_restore_verification.json').read_text())['status']=='PASSED'
            for name,digest in manifest.items():assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==digest,name
            policies=list((output/'policy').glob('*.json'));steps=list((output/'trace').glob('step_*.json'));assert len(policies)==len(steps)>0
            result=dict(status='PASSED',path=str(output),run=str(run),level=a.level,steps=len(steps),policy_forwards=len(policies),
                scene_name=spec.scene_name,variant=spec.mode,renderer=a.renderer,control_variant=a.aligned_control if a.aligned_control!='official' else a.control,input_mode=a.input_mode,official_public_preset=a.scene065 is None and a.control=='official' and a.aligned_control=='official' and a.input_mode=='native',
                elapsed_wall_s=time.time()-started,full_native_episode=a.step_cap is None,step_cap=a.step_cap,
                official_score=json.loads((output/'eval.json').read_text()),official_source_hashes_unchanged=True,
                simulation_logic='HUGSIM environment, planner, collision/scorer; controller and input patch explicitly recorded')
            write(run/'complete.json',result);write(ROOT/'latest_native_episode.json',result);print(json.dumps(result),flush=True)
        except Exception as error:
            if child.poll() is None:
                assert str(ROOT/'native_bootstrap.py').encode() in Path('/proc',str(child.pid),'cmdline').read_bytes()
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            write(run/'failure.json',dict(error=repr(error),elapsed_wall_s=time.time()-started));raise


if __name__=='__main__':main()
