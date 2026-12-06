"""Bundle only review/replay evidence; full float fields remain in the immutable run."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import tarfile
import sys

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, write, sha


def main():
    p = argparse.ArgumentParser(); p.add_argument('--kind', choices=['baseline', 'added5k', 'added10k', 'hugsim', 'receipts'], required=True)
    a = p.parse_args(); entries = []
    if a.kind in ['baseline', 'added5k', 'added10k']:
        source = ROOT/('formal_added5k/baseline' if a.kind == 'baseline' else f'formal_{a.kind}/evaluation')
        assert (source/'metrics.json').is_file()
        label = 's1' if a.kind == 'baseline' else a.kind
        for f in source.glob('*.png'):
            entries.append((f, 'results/'+label+'/'+f.name))
        entries.append((source/'metrics.json', 'results/'+label+'/metrics.json'))
        for name in ['119_yaw+0_CAM_FRONT_fields.npz', '119_yaw+15_CAM_FRONT_fields.npz', '119_lat+2_CAM_FRONT_fields.npz',
                     '119_orbit+15_CAM_FRONT_fields.npz', '004_orbit-15_CAM_FRONT_fields.npz', '004_orbit+15_CAM_FRONT_fields.npz']:
            entries.append((source/name, 'results/'+label+'/fields/'+name))
        if a.kind == 'baseline':
            # All177 actual-reference images/masks enable an independent RGB metric replay.
            for v in load(ROOT/'prepared/views.json'):
                if v['train']:
                    continue
                stem = f'{v["raw"]:03}_{v["camera"]}'
                for key, suffix in [('image','.png'),('instance','_instance.png'),('semantic','_semantic.npy')]:
                    entries.append((Path(v[key]), 'reference/'+stem+suffix))
            for camera in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:
                original = next(v for v in load(ROOT/'prepared/views.json') if v['camera']==camera)
                entries.append((Path(original['valid']), 'reference/'+camera+'_valid.png'))
            entries.append((ROOT/'prepared/views.json','reference/views.json'))
    elif a.kind == 'hugsim':
        for f in (ROOT/'paired_hugsim/images').glob('*.png'):
            entries.append((f, 'results/hugsim/'+f.name))
        for name in ['complete.json','requests.json']:
            entries.append((ROOT/'paired_hugsim'/name,'results/hugsim/'+name))
    else:
        for folder in ['receipts','queue','smoke','replay','formal_added5k','formal_added10k','api_check_5k','api_check_10k']:
            base=ROOT/folder
            if not base.exists():continue
            for f in base.rglob('*.json'):
                if any(x in f.parts for x in ['runtime','renderer','baseline','evaluation','boundary_evaluation']):continue
                if 'restore_' in str(f) or f.name in ['views.json']:continue
                entries.append((f,'records/'+f.relative_to(ROOT).as_posix()))
        for name in ['gate5k.json','gate10k.json','gpu_work_complete.json','smoke_accepted.json','cpu_metric_replay.json','weights_and_runtime.json']:
            if (ROOT/name).exists():entries.append((ROOT/name,'records/'+name))
        for folder in ['formal_added5k','formal_added10k']:
            if (ROOT/folder/'steps.jsonl').exists():entries.append((ROOT/folder/'steps.jsonl','records/'+folder+'/steps.jsonl'))
            for name in ['evidence_manifest.json','visual_review.json','visual_review.template.json']:
                f=ROOT/folder/'evaluation'/name
                if f.exists():entries.append((f,'records/'+folder+'/evaluation/'+name))
    target = ROOT/'transfer'/a.kind; target.mkdir(parents=True, exist_ok=False)
    rows=[dict(path=dest,sha256=sha(src),bytes=src.stat().st_size) for src,dest in entries]
    write(target/'manifest.json',dict(kind=a.kind,files=rows))
    archive=target/'payload.tar.gz'
    with archive.open('wb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=1,mtime=0) as z:
            with tarfile.open(fileobj=z,mode='w') as t:
                for src,dest in entries:t.add(src,arcname=dest,recursive=False)
                t.add(target/'manifest.json',arcname='transfer_manifests/'+a.kind+'.json',recursive=False)
    # Independent chunks allow bounded parallel transfer and exact resume.
    chunks=[]
    with archive.open('rb') as f:
        index=0
        while True:
            data=f.read(16<<20)
            if not data:break
            part=target/f'part_{index:03}.bin';part.write_bytes(data)
            chunks.append(dict(name=part.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()));index+=1
    receipt=dict(status='READY',kind=a.kind,archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),files=len(rows),chunks=chunks)
    write(target/'receipt.json',receipt);print(json.dumps(receipt))


if __name__ == '__main__':
    main()
