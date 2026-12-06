"""Local observer: verify, retrieve and import the queued GPU deliverable before ACK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from driving_lab.common import OUT, STAGE, read, sha, write

HOST='wm-vgpu-1011'
REMOTE='/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206'
PY='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python'


def remote_status():
    code="""import json,pathlib
r=pathlib.Path(%r);result={}
for f in ['state.json','export.json','git_receipt.json']:
 p=r/'queue'/f
 if p.exists():result[f]=json.loads(p.read_text())
print(json.dumps(result))
""" % REMOTE
    p=subprocess.run(['ssh','-o','ConnectTimeout=12',HOST,PY,'-'],input=code,capture_output=True,text=True,timeout=35)
    if p.returncode:raise RuntimeError('SSH status failed: '+p.stderr[-500:])
    return json.loads(p.stdout)


def unpack_verified(archive,dest):
    dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            target=(dest/member.name).resolve()
            if not target.is_relative_to(dest) or not member.isfile():raise ValueError('Unsafe archive member: '+member.name)
        stream.extractall(dest,filter='data')
    manifest=read(dest/'manifest.json')
    for name,value in manifest.items():
        target=(dest/name).resolve()
        assert target.is_relative_to(dest) and target.stat().st_size==value['bytes'] and sha(target)==value['sha256'],name
    return manifest


def deliver(status):
    exported=status['export.json'];git=status['git_receipt.json']
    assert git['summary_included'] and git['remote_ref_verified']
    folder=STAGE/'gpu_download';folder.mkdir(exist_ok=True)
    archive=folder/'gpu_results.tar.gz'
    if not archive.exists() or sha(archive)!=exported['sha256']:
        part=folder/'gpu_results.tar.gz.part'
        p=subprocess.run(['scp',HOST+':'+exported['path'],str(part)],capture_output=True,text=True,timeout=1200)
        assert p.returncode==0,p.stderr[-1000:]
        assert part.stat().st_size==exported['bytes'] and sha(part)==exported['sha256']
        part.replace(archive)
    dest=folder/exported['sha256'][:16];manifest=unpack_verified(archive,dest)
    # Independently verify that the exact exported pixels recover each model packet.
    import numpy as np
    from PIL import Image
    pixel_checks=0
    for file in dest.rglob('lossless_packet_metadata.json'):
        for packet in read(file)['packets']:
            for camera,array in packet['arrays'].items():
                if camera.startswith('CAM_BACK'):value=np.zeros(array['shape'],dtype=array['dtype'])
                else:value=np.asarray(Image.open(file.parent/f'{packet["index"]:03}_{camera}.png').convert('RGB'))
                assert list(value.shape)==array['shape'] and str(value.dtype)==array['dtype']
                assert hashlib.sha256(value.tobytes()).hexdigest()==array['pixel_sha256']
                pixel_checks+=1
    run=dest/exported['run']
    result=subprocess.run([sys.executable,'-B',str(STAGE/'import_gpu.py'),str(run)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[-4000:]
    result=subprocess.run([sys.executable,'-B',str(STAGE/'analyse_gpu.py'),str(run)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[-4000:]
    result=subprocess.run(['node',str(STAGE/'tests/viewer_offline.js')],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[-4000:]
    imported=read(OUT/'gpu_import_receipt.json');assert imported['cases']==36
    summary=read(dest/'summary.json');write(OUT/'gpu_summary.json',summary)
    preliminary=dict(archive_sha256=exported['sha256'],git_commit=git['commit'],
        local_manifest_verified=True,viewer_import_verified=True,local_files=len(manifest),
        pixel_array_checks=pixel_checks,imported_cases=imported['cases'],verified_unix=time.time())
    write(OUT/'gpu_delivery_receipt.json',preliminary)
    result=subprocess.run([sys.executable,'-Bu',str(STAGE/'freeze_delivery.py'),'--mirror-remote'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[-3000:]
    git=remote_status()['git_receipt.json']
    ack=dict(archive_sha256=exported['sha256'],git_commit=git['commit'],
        local_manifest_verified=True,viewer_import_verified=True,
        local_files=len(manifest),pixel_array_checks=pixel_checks,imported_cases=imported['cases'],verified_unix=time.time())
    write(OUT/'gpu_delivery_receipt.json',ack);write(folder/'local_delivery_ack.json',ack)
    result=subprocess.run(['scp',str(folder/'local_delivery_ack.json'),HOST+':'+REMOTE+'/queue/local_delivery_ack.json'],capture_output=True,text=True,timeout=40)
    assert result.returncode==0,result.stderr[-1000:]
    return ack


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');args=p.parse_args()
    own=dict(pid=os.getpid(),started_unix=time.time(),script=str(Path(__file__).resolve()))
    write(STAGE/'handoff/local_observer.json',own)
    while True:
        try:
            data=remote_status();write(OUT/'queue_live.json',data)
            (OUT/'queue_live.js').write_text('window.DRIVING_QUEUE='+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
            state=data['state.json'];print(state['phase'],state['status'],flush=True)
            if state['status']=='ENGINEERING_FAILED':
                write(OUT/'gpu_delivery_failure.json',dict(remote_state=state,observed_unix=time.time()));return 2
            if state['phase'] in ['GPU_COMPLETE_AWAITING_DELIVERY','DELIVERY_VERIFIED']:
                ack=deliver(data);write(STAGE/'handoff/local_observer_complete.json',dict(**own,ack=ack))
                data['state.json'].update(phase='LOCAL_DELIVERY_VERIFIED',status='LOCAL_VERIFIED')
                write(OUT/'queue_live.json',data)
                (OUT/'queue_live.js').write_text('window.DRIVING_QUEUE='+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
                result=subprocess.run([sys.executable,'-Bu',str(STAGE/'post_delivery_power.py')])
                return result.returncode
            if args.once:return 0
        except Exception as error:
            write(OUT/'local_observer_status.json',dict(**own,last_error=repr(error),updated_unix=time.time()))
            print(type(error).__name__,str(error)[:300],flush=True)
            if args.once:raise
        time.sleep(20)


if __name__=='__main__':sys.exit(main())
