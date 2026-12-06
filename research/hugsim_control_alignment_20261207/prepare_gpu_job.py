"""Assemble a new owned GPU job; never modify the archived native job or its vendor."""
import argparse,ast,hashlib,json,os,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD_NAME='hugsim_native_bridge_20261207'


def replace_one(source,old,new):
    assert source.count(old)==1,(old[:80],source.count(old))
    return source.replace(old,new)


def main():
    p=argparse.ArgumentParser();p.add_argument('--assemble-only',action='store_true');a=p.parse_args()
    previous=ROOT.parent/OLD_NAME;job=ROOT/'gpu_job';job.mkdir(exist_ok=True)
    for name in ['native_bootstrap.py','native_client_entry.py','run_native_episode.py','native_trace.py','control_diagnostic.py',
                 'upstream_proxy.py','s1_bridge_service.py','replay_native_client.py','official_source_manifest.json','scene065_adapter_contract.json']:
        shutil.copy2(previous/name,job/name)
    for name in ['alignment.py','runtime_controller.py','input_contract.py','head_probe.py']:
        shutil.copy2(ROOT/name,job/name)
    shutil.copytree(ROOT/'frozen_hugsim',job/'frozen_hugsim',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    control=previous/'control'
    if not control.exists():control=previous/'extracted/b48c882331f69c52/control'
    shutil.copytree(control,job/'control',dirs_exist_ok=True)
    # Existing public scene and native actor/road assets are referenced read-only.
    for name in ['nuscenes_base.yaml','scene065_base.yaml']:
        target=job/'control'/name;text=target.read_text(encoding='utf-8')
        old='/root/autodl-tmp/_wsjob/'+OLD_NAME+'/control/uniad_launch.sh'
        new='/root/autodl-tmp/_wsjob/'+ROOT.name+'/gpu_job/control/uniad_launch.sh'
        target.write_text(replace_one(text,old,new),encoding='utf-8',newline='\n')
    launch=(job/'control/uniad_launch.sh').read_text(encoding='utf-8')
    launch=replace_one(launch,'/root/autodl-tmp/_wsjob/'+OLD_NAME+'/native_client_entry.py',
        '/root/autodl-tmp/_wsjob/'+ROOT.name+'/gpu_job/native_client_entry.py')
    (job/'control/uniad_launch.sh').write_text(launch,encoding='utf-8',newline='\n')
    bootstrap=(job/'native_bootstrap.py').read_text(encoding='utf-8')
    bootstrap=replace_one(bootstrap,'from native_trace import install,verify_restoration',
        'from runtime_controller import install as install_aligned_controller\ninstall_aligned_controller()\nfrom native_trace import install,verify_restoration')
    (job/'native_bootstrap.py').write_text(bootstrap,encoding='utf-8',newline='\n')
    entry=(job/'native_client_entry.py').read_text(encoding='utf-8')
    entry=replace_one(entry,"    result=original_parse(raw,*args,**kwargs)",
        "    result=original_parse(raw,*args,**kwargs)\n    from input_contract import patch_result\n    mode=os.environ.get('HUGSIM_INPUT_MODE','native')\n    patch_result(result,raw[1],mode,float(os.environ.get('HUGSIM_INPUT_RECT_Y','0')))\n    last['input_fields']=dict(mode=mode,can_bus=result['img_metas']['can_bus'].tolist(),l2g_r_mat=result['l2g_r_mat'].detach().cpu().numpy().tolist(),l2g_t=result['l2g_t'].detach().cpu().numpy().tolist())")
    entry=replace_one(entry,'        result=super().__call__(*args,**kwargs)',
        "        if not hasattr(self,'alignment_head_snapshot'):\n            from head_probe import attach\n            self.alignment_head_snapshot=attach(self.module)\n        result=super().__call__(*args,**kwargs)")
    entry=replace_one(entry,"if os.environ.get('HUGSIM_NATIVE_DISABLE_TAP') != '1':\n    dataparser.parse_raw=traced_parse",
        "if os.environ.get('HUGSIM_NATIVE_DISABLE_TAP') != '1' or os.environ.get('HUGSIM_INPUT_MODE','native')!='native':\n    dataparser.parse_raw=traced_parse")
    entry=replace_one(entry,"            source='actual official UniAD result; plan/FIFO/parser unchanged',fabricated=False,",
        "            source='actual UniAD result; head and FIFO unchanged; input patch explicitly recorded',fabricated=False,\n            input_fields=last['input_fields'],head_probe=self.alignment_head_snapshot(),")
    (job/'native_client_entry.py').write_text(entry,encoding='utf-8',newline='\n')
    runner=(job/'run_native_episode.py').read_text(encoding='utf-8')
    runner=replace_one(runner,"    a=p.parse_args();from omegaconf import OmegaConf",
        "    p.add_argument('--aligned-control',choices=['official','official_reference','heading_only','heading_time','heading_time_plant','physical_lidar_diagnostic','control_origin_compensated'],default='official')\n    p.add_argument('--input-mode',choices=['native','gyro','lidar_pose','gyro_lidar_pose'],default='native')\n    a=p.parse_args();from omegaconf import OmegaConf")
    runner=replace_one(runner,"    if a.step_cap:env['HUGSIM_NATIVE_SMOKE_STEP_CAP']=str(a.step_cap)",
        "    env.update(HUGSIM_ALIGNED_CONTROL=a.aligned_control,HUGSIM_INPUT_MODE=a.input_mode,HUGSIM_INPUT_RECT_Y='0' if a.scene065 else '.3')\n    if a.step_cap:env['HUGSIM_NATIVE_SMOKE_STEP_CAP']=str(a.step_cap)")
    runner=runner.replace("control_variant=a.control","control_variant=a.aligned_control if a.aligned_control!='official' else a.control,input_mode=a.input_mode")
    runner=runner.replace("official_rules_unchanged=a.control=='official'","official_rules_unchanged=a.control=='official' and a.aligned_control=='official' and a.input_mode=='native'")
    runner=runner.replace("a.scene065 is None and a.control=='official'","a.scene065 is None and a.control=='official' and a.aligned_control=='official' and a.input_mode=='native'")
    runner=runner.replace("ad='official UniAD parser/model/FIFO'","ad='UniAD original head/FIFO; input_mode explicitly recorded'")
    runner=runner.replace("simulation_logic='official HUGSIM environment, planner, iLQR, collision and scorer'","simulation_logic='HUGSIM environment, planner, collision/scorer; controller and input patch explicitly recorded'")
    (job/'run_native_episode.py').write_text(runner,encoding='utf-8',newline='\n')
    service=(job/'s1_bridge_service.py').read_text(encoding='utf-8')
    service=replace_one(service,"ROOT.parent/'s1_multiview_a9_20261204/code'","ROOT.parents[1]/'s1_multiview_a9_20261204/code'")
    (job/'s1_bridge_service.py').write_text(service,encoding='utf-8',newline='\n')
    # Launch helper asks for zsh but each launcher is a bash script, as in the previous job.
    binary=job/'bin';binary.mkdir(exist_ok=True)
    (binary/'zsh').write_text('#!/bin/bash\nexec /bin/bash "$@"\n',encoding='utf-8',newline='\n')
    if not a.assemble_only:
        assert os.name=='posix' and str(ROOT).startswith('/root/autodl-tmp/_wsjob/')
        for name,target in [('env',previous/'env'),('vendor',previous/'vendor')]:
            if not (job/name).exists():(job/name).symlink_to(target,target_is_directory=True)
        (binary/'zsh').chmod(0o755);(job/'control/uniad_launch.sh').chmod(0o755)
    files={}
    for file in job.rglob('*'):
        if file.is_file() and not any(p in ['__pycache__','env','vendor'] for p in file.relative_to(job).parts):
            if file.suffix=='.py':ast.parse(file.read_text(encoding='utf-8'),filename=str(file))
            files[file.relative_to(job).as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
    virtual_job=Path('/root/autodl-tmp/_wsjob')/ROOT.name/'gpu_job'
    assert virtual_job.parents[1]/'s1_multiview_a9_20261204/code'==Path('/root/autodl-tmp/_wsjob/s1_multiview_a9_20261204/code')
    receipt=dict(status='CPU_ASSEMBLED_GPU_PENDING',files=files,old_job_modified=False,remote_executed=False,nested_s1_dependency_path_verified=True,
                 entry='gpu_job/run_native_episode.py',neural_forwards=0,vendor='read-only pinned native dependency',assembled_only=a.assemble_only)
    (ROOT/'gpu_job_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))


if __name__=='__main__':main()
