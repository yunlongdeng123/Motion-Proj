"""Bounded parallel SCP, chunk resume, archive SHA and per-file verification."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import tarfile

WORKSPACE=Path(__file__).resolve().parents[3]
HERE=WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'
STAGE=WORKSPACE/'_remote/S1_full_scene_retrain_20261206/transfers'
REMOTE='/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/transfer'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['baseline','added5k','added10k','hugsim','receipts','weights_added5k']);a=p.parse_args()
    is_weights=a.kind.startswith('weights_')
    destination=Path('D:/worldsim_artifacts/S1_full_scene_retrain_20261206') if is_weights else HERE
    stage=destination/'transfers' if is_weights else STAGE
    out=stage/a.kind;out.mkdir(parents=True,exist_ok=True)
    base='wm-vgpu-1011:'+REMOTE+'/'+a.kind+'/'
    subprocess.run(['scp','-o','BatchMode=yes','-o','ConnectTimeout=10',base+'receipt.json',str(out/'receipt.json')],check=True)
    receipt=json.loads((out/'receipt.json').read_text(encoding='utf-8'))
    assert receipt['status']=='READY' and receipt['kind']==a.kind
    def fetch(item):
        assert re.fullmatch(r'part_\d{3}\.bin',item['name'])
        target=out/item['name']
        if target.exists() and sha(target)==item['sha256']:return
        for attempt in range(3):
            result=subprocess.run(['scp','-o','BatchMode=yes','-o','ConnectTimeout=10',base+item['name'],str(target)],capture_output=True)
            if result.returncode==0 and target.stat().st_size==item['bytes'] and sha(target)==item['sha256']:return
        raise RuntimeError(item['name']+' transfer failed')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,receipt['chunks']))
    archive=out/('payload.tar' if is_weights else 'payload.tar.gz')
    with archive.open('wb') as f:
        for item in receipt['chunks']:
            with (out/item['name']).open('rb') as source:
                for block in iter(lambda:source.read(8<<20),b''):f.write(block)
    assert archive.stat().st_size==receipt['archive_bytes'] and sha(archive)==receipt['archive_sha256']
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            path=(destination/m.name).resolve()
            assert m.isfile() and path.is_relative_to(destination.resolve())
            allowed=['weights','recovery','transfer_manifests'] if is_weights else ['results','reference','records','transfer_manifests']
            assert Path(m.name).parts[0] in allowed
            path.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as source,path.open('wb') as target:
                for block in iter(lambda:source.read(8<<20),b''):target.write(block)
    manifest=json.loads((destination/'transfer_manifests'/str(a.kind+'.json')).read_text())
    for row in manifest['files']:
        assert sha(destination/row['path'])==row['sha256'],row['path']
    if is_weights:
        import gzip
        h=hashlib.sha256()
        with gzip.open(destination/'weights/complete_added_005000.pt.gz','rb') as f:
            for block in iter(lambda:f.read(8<<20),b''):h.update(block)
        assert h.hexdigest()==manifest['full_uncompressed_sha256']
        info=dict(status='WEIGHTS_AND_RECOVERY_SHA_VERIFIED',full_checkpoint_gzip=str(destination/'weights/complete_added_005000.pt.gz'),
                  full_uncompressed_sha256=h.hexdigest(),inference_checkpoint=str(destination/'weights/added5k_inference.pt.gz'),
                  inference_sha256=sha(destination/'weights/added5k_inference.pt.gz'),restore_instructions=str(destination/'recovery/RESTORE.txt'),
                  runtime_dependency='frozen original S1 and original scene inputs on AutoDL; not a standalone renderer',local_root=str(destination))
        (HERE/'weights_and_runtime.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'verified.json').write_text(json.dumps(dict(status='SHA_VERIFIED',kind=a.kind,files=len(manifest['files']),
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size),indent=2),encoding='utf-8')
    print('TRANSFER_VERIFIED',a.kind,len(manifest['files']),archive.stat().st_size)


if __name__=='__main__':
    main()
