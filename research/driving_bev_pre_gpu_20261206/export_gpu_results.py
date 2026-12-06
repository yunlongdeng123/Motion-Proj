"""Freeze completed GPU observations and full metadata; verify lossless packet recovery."""
import hashlib
import json
import os
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
ALIGN=Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    import cv2
    extension=ALIGN/'extension/driving_bev_pre_gpu_20261206'
    runs=sorted(p for p in extension.glob('formal_*') if (p/'complete.json').exists())
    assert runs,'No completed formal run'
    run=runs[-1];out=ROOT/'export';out.mkdir(exist_ok=True)
    selected={};episodes=[];packet_count=0
    def add(path):
        path=Path(path)
        relative=str(path.relative_to(ALIGN))
        selected[relative]=path
    smoke=extension/'gpu_smoke_pass.json'
    assert smoke.exists()
    add(smoke)
    smoke_receipt=json.loads(smoke.read_text())
    for item in smoke_receipt['rows']:
        ep=Path(item['path'])
        add(ep)
        for ready in ep.parent.glob('policy/ready.json'):add(ready)
    for p in sorted(run.glob('*/episode.json')):
        e=json.loads(p.read_text());score=json.loads((p.parent/'official_score.json').read_text())
        for item in p.parent.rglob('*.json'):
            if 'render' not in item.relative_to(p.parent).parts:add(item)
        for image in p.parent.glob('*_CAM_*.png'):add(image)
        for warm in e['warmup']:
            for image in warm['image_files'].values():add(ALIGN/image)
        metadata=[]
        for packet in sorted(p.parent.glob('packet_*.npz')):
            index=int(packet.stem.split('_')[-1]);with_packet=np.load(packet)
            info=json.loads(str(with_packet['info']));arrays={}
            for name in [k for k in with_packet.files if k.startswith('CAM_')]:
                value=with_packet[name];arrays[name]=dict(shape=list(value.shape),dtype=str(value.dtype),pixel_sha256=hashlib.sha256(value.tobytes()).hexdigest())
                if name.startswith('CAM_BACK'):assert not value.any()
                else:
                    image=p.parent/f'{index:03}_{name}.png';rgb=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
                    assert np.array_equal(rgb,value),str(image)
            metadata.append(dict(index=index,info=info,arrays=arrays,original_npz_sha256=sha(packet)))
            packet_count+=1;with_packet.close()
        meta_path=p.parent/'lossless_packet_metadata.json';write(meta_path,dict(packets=metadata,definition='RGB from lossless PNG plus metadata and zero rear inputs; original NPZ retained remotely'));add(meta_path)
        rows=e['rows'];episodes.append(dict(path=str(p.parent.relative_to(ALIGN)),model=e['model'],
            variant=e['driving_extension'],case=e['case'],traffic=e['traffic'],duration_s=e['duration_s'],
            policy_forwards=e['policy_forwards'],end_reason=e['end_reason'],physical_contacts=e['collision_events'],
            official_score=score,perception_frames=sum(bool(r['policy'].get('perception',{}).get('available')) for r in rows)))
    assert len(episodes)==36,len(episodes)
    manifest={relative:dict(bytes=p.stat().st_size,sha256=sha(p)) for relative,p in sorted(selected.items())}
    saved_responses={}
    for folder in extension.iterdir():
        if not folder.is_dir():continue
        count=sum(p.stem.isdigit() and p.parent.name in ['policy','cold_policy_replay','capture_disabled_plan_equivalence']
                  for p in folder.rglob('*.json'))
        if count:saved_responses[folder.name]=count
    captures=[json.loads(p.read_text()) for p in (ROOT/'recorded_capture').glob('run_*/complete.json')]
    recorded_calls=sum(c['forward_calls'] for c in captures)
    ledger=dict(saved_gpu_response_counts=saved_responses,recorded_input_successful_forwards=recorded_calls,
        first_capture_failed_after_one_real_response=1,total_received_policy_forwards=sum(saved_responses.values())+recorded_calls+1,
        definition='One saved response per real call; repeated captures and engineering history replays included separately')
    summary=dict(status='GPU_EVALUATION_COMPLETE',run=str(run.relative_to(ALIGN)),episodes=episodes,
        episode_count=len(episodes),formal_policy_forwards=sum(e['policy_forwards'] for e in episodes),
        packet_recovery_checks=packet_count,manifest_files=len(manifest),reconstruction_changes=0,
        gpu_smoke=smoke_receipt,
        inference_ledger=ledger,
        completed_unix=time.time(),power_actions=0)
    write(ROOT/'queue/gpu_summary.json',summary);write(out/'manifest.json',manifest);write(out/'summary.json',summary)
    archive=out/'gpu_results.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1,dereference=True) as tar:
        for relative,p in sorted(selected.items()):tar.add(p,arcname=relative,recursive=False)
        tar.add(out/'manifest.json',arcname='manifest.json',recursive=False)
        tar.add(out/'summary.json',arcname='summary.json',recursive=False)
    receipt=dict(status='FROZEN_VERIFIED',path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(manifest),run=summary['run'])
    write(ROOT/'queue/export.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
