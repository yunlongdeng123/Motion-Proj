"""CPU closure: stage accounting, selected restore assets and KEEP_ON receipt."""
import json,subprocess,time,hashlib
from pathlib import Path
from align_common import ROOT,write,sha,power_policy

def main():
    qpath=ROOT/'queue/state.json';q=json.loads(qpath.read_text());assert q['status'].startswith('COMPLETE')
    if not (ROOT/'queue/state_before_artifact_closure.json').exists():write(ROOT/'queue/state_before_artifact_closure.json',q)
    for key,v in q['stages'].items():
        if v['status']=='PENDING':v.update(status='BLOCKED',message='前置训练阶段未通过，按合同不执行依赖阶段')
    q['artifact_closure_unix']=time.time();write(qpath,q)
    import numpy as np,cv2
    raw=[];packets=[]
    for episode in (ROOT/'closed_loop').glob('**/episode.json'):
        folder=episode.parent;raw.extend([episode,*folder.glob('*.png'),*folder.glob('official_score.json'),*folder.glob('policy/ready.json')])
        for packet in sorted(folder.glob('packet_*.npz')):
            with np.load(packet,allow_pickle=False) as value:
                info=json.loads(str(value['info']));checks={};idx=packet.stem.split('_')[-1]
                for camera in [x for x in value.files if x.startswith('CAM_')]:
                    image=value[camera];digest=hashlib.sha256(image.tobytes()).hexdigest()
                    if camera.startswith('CAM_BACK'):assert not np.any(image);checks[camera]=dict(shape=list(image.shape),dtype=str(image.dtype),sha256=digest,source='declared zero camera')
                    else:
                        png=folder/f'{idx}_{camera}.png';decoded=cv2.cvtColor(cv2.imread(str(png)),cv2.COLOR_BGR2RGB);assert np.array_equal(decoded,image);checks[camera]=dict(shape=list(image.shape),dtype=str(image.dtype),sha256=digest,source=str(png.relative_to(ROOT)))
                target=ROOT/'raw_evidence'/packet.relative_to(ROOT).with_suffix('.json');write(target,dict(info=info,images=checks,original_npz_sha256=sha(packet),reconstruction='front3 lossless PNG plus declared zero rear3; original full NPZ remains remote'));packets.append(target)
    raw.extend((ROOT/'raw_inputs/warmup').glob('*.png'));raw.extend(packets)
    selected=[Path(q['final_geometry_checkpoint']),ROOT/'hugsim/formal_ground/inference.pth',ROOT/'hugsim/formal_scene/inference.pth',*sorted((ROOT/'hugsim/formal_scene').glob('dynamic_*.pth')),*sorted((ROOT/'data/geometry').glob('*.npz')),ROOT/'data/geometry/views.json',ROOT/'data/geometry/split.json',ROOT/'data/geometry/receipt.json',ROOT/'data/actor_mapping.json',*sorted((ROOT/'data/physics').glob('*'))]
    selected.extend(raw)
    items=[]
    for p in selected:
        if p.is_file():items.append(dict(relative=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)))
    write(ROOT/'queue/restore_assets.json',dict(schema='hugsim.selected_restore_assets.v2',items=items,bytes=sum(x['bytes'] for x in items),lossless_policy_packets=len(packets),retained_full_training_checkpoints='all original stage files remain remote; final models, inference construction data and lossless policy-input evidence are transferred'))
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,memory.used','--format=csv,noheader'],text=True).strip();apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).strip()
    policy=power_policy();name='final_keep_on_receipt.json' if policy=='KEEP_ON' else 'final_resource_receipt.json'
    write(ROOT/'queue'/name,dict(power_policy=policy,power_actions=0,gpu=gpu,compute_apps=apps,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),unix=time.time(),queue_status=q['status']))
    print('ARTIFACT_CLOSURE',len(items),sum(x['bytes'] for x in items),flush=True)
if __name__=='__main__':main()
