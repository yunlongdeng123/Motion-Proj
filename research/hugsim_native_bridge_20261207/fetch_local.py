"""Retrieve immutable native evidence, verify original input pixels, then build the workbench."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'driving_bev_pre_gpu_20261206'))
from fetch_resumable import fetch
REMOTE='/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207'
PY=REMOTE+'/env/bin/python'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    code="from pathlib import Path\nprint(Path(%r).read_text())\n"%(REMOTE+'/publication/receipt.json')
    result=subprocess.run(['ssh','wm-vgpu-1011',PY,'-'],input=code,capture_output=True,text=True,timeout=40);assert result.returncode==0,result.stderr
    receipt=json.loads(result.stdout);(ROOT/'remote_archive_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    archive=ROOT/'native_results.tar.gz'
    if not archive.exists() or sha(archive)!=receipt['sha256']:fetch(receipt['archive'],archive,receipt['sha256'])
    assert archive.stat().st_size==receipt['bytes'] and sha(archive)==receipt['sha256'];print('ARCHIVE_VERIFIED',flush=True)
    dest=ROOT/'extracted'/receipt['sha256'][:16];dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tar:
        for item in tar.getmembers():
            target=(dest/item.name).resolve();assert target.is_relative_to(dest.resolve()) and item.isfile(),item.name
        tar.extractall(dest,filter='data')
    manifest=json.loads((dest/'manifest.json').read_text())
    for name,entry in manifest.items():
        path=dest/name;assert path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256'],name
    print('MANIFEST_VERIFIED',len(manifest),flush=True)
    shutil.copytree(dest/'viewer_data',ROOT/'viewer_data',dirs_exist_ok=True)
    for path in dest.glob('*.json'):shutil.copy2(path,ROOT/path.name)
    for name in ['native_smoke_pass.json','formal_summary.json']:shutil.copy2(dest/'queue'/name,ROOT/name)
    pixels=0
    for provenance in json.loads((dest/'viewer_data/provenance.json').read_text()):
        run=provenance['id'];sub=Path(provenance['source']).relative_to(Path(REMOTE));raw=dest/sub
        for path in (raw/'trace').glob('step_*.json'):
            row=json.loads(path.read_text())
            for cam,meta in row['images'].items():
                image=dest/'viewer_data/images'/run/f"{row['step']:04}_{cam}.png";array=np.asarray(Image.open(image).convert('RGB'))
                assert hashlib.sha256(array.tobytes()).hexdigest()==meta['pixel_sha256'],str(image);pixels+=1
    acceptance=dict(status='ARCHIVE_AND_PIXELS_PASSED',archive_sha256=receipt['sha256'],manifest_files=len(manifest),pixel_arrays=pixels,verified_unix=time.time())
    (ROOT/'archive_acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n')
    (ROOT/'status.json').write_text(json.dumps(dict(status='CPU_VALIDATION',phase='CPU_VALIDATION',public_native_episodes=4,scene065_native_rule_episodes=4,control_diagnostic_episodes=5),indent=2)+'\n')
    from build_workbench import main as build
    build();print(json.dumps(acceptance),flush=True)


if __name__=='__main__':main()
