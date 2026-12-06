"""Freeze exact existing simulator files and primary model-contract sources."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'hugsim_native_bridge_20261207'
PIN='5fb279e39912a5ac7f58e00d56b065cadcd0a749'


def main():
    manifest=json.loads((NATIVE/'official_source_manifest.json').read_text(encoding='utf-8'))
    selected=['sim/ilqr/lqr.py','sim/ilqr/lqr_solver.py','sim/ilqr/utils.py',
              'sim/utils/sim_utils.py','sim/hugsim_env/envs/hug_sim.py','configs/sim/kinematic.yaml']
    records=[]
    for name in selected:
        src=NATIVE/'extracted/b48c882331f69c52/vendor/HUGSIM'/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==manifest[name]
        dst=ROOT/'frozen_hugsim'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        records.append(dict(path=str(dst.relative_to(ROOT)).replace('\\','/'),sha256=manifest[name],origin='previous verified native archive'))
    proxy='http://127.0.0.1:10808'
    result=subprocess.run(['git','-c','http.proxy='+proxy,'ls-remote','https://github.com/OpenDriveLab/UniAD.git','refs/tags/v1.0','refs/tags/v1.0^{}'],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    refs=dict(line.split()[::-1] for line in result.stdout.splitlines());official=refs.get('refs/tags/v1.0^{}',refs['refs/tags/v1.0'])
    files={
      'sim_planning_head.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py',
      'sim_transformer.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/mmdet3d_plugin/uniad/modules/transformer.py',
      'sim_trajectory_api.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/mmdet3d_plugin/datasets/data_utils/trajectory_api.py',
      'sim_dataset.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/mmdet3d_plugin/datasets/nuscenes_e2e_dataset.py',
      'sim_converter.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/tools/data_converter/uniad_nuscenes_converter.py',
      'sim_config.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/configs/stage2_e2e/base_e2e.py',
      'sim_track.py':f'https://raw.githubusercontent.com/hyzhou404/UniAD_SIM/{PIN}/projects/mmdet3d_plugin/uniad/detectors/uniad_track.py',
      'official_v1_planning_head.py':f'https://raw.githubusercontent.com/OpenDriveLab/UniAD/{official}/projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py',
    }
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))
    for name,url in files.items():
        dst=ROOT/'sources'/name;dst.parent.mkdir(exist_ok=True)
        with opener.open(url,timeout=60) as response:data=response.read()
        dst.write_bytes(data);records.append(dict(path=str(dst.relative_to(ROOT)).replace('\\','/'),sha256=hashlib.sha256(data).hexdigest(),source_url=url))
    dst=ROOT/'sources/official_dataparser.py';shutil.copy2(NATIVE/'extracted/b48c882331f69c52/official_client/dataparser.py',dst)
    records.append(dict(path='sources/official_dataparser.py',sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),origin='previous verified native archive; pristine client'))
    (ROOT/'source_manifest.json').write_text(json.dumps(dict(status='PINNED',hugsim_commit='62c690d39fd90020e68a196bd8bcc1c4d4191f2e',uniad_sim_commit=PIN,official_v1_commit=official,files=records),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PINNED',files=len(records),official_v1_commit=official)),flush=True)


if __name__=='__main__':main()
