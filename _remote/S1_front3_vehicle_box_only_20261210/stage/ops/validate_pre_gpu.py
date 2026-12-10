"""Read-only CPU entry-point, sampling and evaluation checks on the intended host."""
import argparse
from collections import Counter
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from prepare_boxes import BASE, ROOT, OUT, read, save_json, digest


def check_runtime(source):
    sys.path.insert(0,str(ROOT/'review'))
    from screen_geometry import DIAG, STANDARD, load_pinned
    from export_holdout import export
    from paired_report import build
    from capture_focus import region_mask, read as read_focus
    audit=load_pinned('frozen_diagnostic',DIAG)
    standard=load_pinned('reference_native_camera',STANDARD)
    focus=read_focus(ROOT/'review/capture_focus_queries.json')
    assert all(region_mask(q['region']).sum()==q['region']['pixels'] for q in focus['queries'])
    with TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        from pathlib import Path
        train,_,transform=audit.frozen_runtime(source,Path(tmp))
        original=read(source/'checks/front3_contract.json')['source_sha256']
        actual=train.sources()
        expected={n:v for n,v in original.items() if n.startswith(('code/','base_code/','engine/'))}
        assert actual==expected and transform.shape==(4,4)
        assert callable(export) and callable(build) and callable(standard.physical_camera)
    import torch
    assert not torch.cuda.is_initialized()
    print('PRIVATE_RESTORE_IMPORT_OK',source.name,len(actual))


def check_sampler():
    sys.path.insert(0,str(ROOT/'engine'))
    from utils.hybrid30k_runtime import CameraSampler
    cfg=read(ROOT/'config_C.json')
    history=read(BASE/'state.json')['stages']
    views=read(cfg_path(cfg['front3_views']))
    timeline=read(ROOT/'inputs/explicit_timeline.json')
    fit={r for r in range(199) if r%5!=4}
    cameras=[]
    for v in views:
        raw,name=v['raw'],v['camera']
        if raw not in fit:
            continue
        if name=='CAM_FRONT':
            uid=timeline['frames'][raw]['id']
            path=str(ROOT/'inputs/image/image_0'/(uid+'.png'))
        else:
            uid=f'{raw:03}_{name}'
            path=v['image']
        cameras.append(SimpleNamespace(image_path=path,image_name=uid,raw=raw,camera_name=name))
    sampler=CameraSampler(cfg['seed'],cameras)
    assert len(sampler.ids)==480
    n=0
    counts=Counter()
    maxerr=0.
    for phase in ('formal_0_to_2k','formal_2k_to_5k','formal_5k_to_10k'):
        with (cfg_path(history[phase]['run'])/'steps.jsonl').open() as source:
            for line in source:
                old=json.loads(line)
                cam,shift=sampler.select(cameras,cfg['lambda_self_supervision'],timeline['model_frame_interval'])
                n+=1
                assert (n,cam.raw,cam.camera_name)==(old['step'],old['raw'],old['camera_name'])
                assert (shift is None)==(old['time_shift'] is None)
                if shift is not None:
                    maxerr=max(maxerr,abs(shift-old['time_shift']))
                counts[cam.camera_name]+=1
    assert n==10000 and maxerr<1e-10
    return dict(steps=n,source_camera_counts=dict(counts),maximum_time_shift_error=maxerr,
                active_fit_images=len(cameras),archived_training_flags_in_calibration=sum(bool(v['train']) for v in views))


def cfg_path(name):
    from pathlib import Path
    return Path(name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runtime',choices=('base','trial'))
    args=p.parse_args()
    if args.runtime:
        check_runtime(BASE if args.runtime=='base' else ROOT)
        return
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    modules=read(OUT/'front3_contract.json')['source_sha256']
    for name in modules:
        if name.endswith('.py'):
            compile((ROOT/name).read_bytes(),name,'exec')
    restore=[]
    for arm in ('base','trial'):
        result=subprocess.run([sys.executable,__file__,'--runtime',arm],env=environment,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        restore.append(result.stdout.strip())
    sampler=check_sampler()
    save_json(OUT/'cpu_entrypoints.json',dict(status='PASS_CPU_ENTRYPOINTS',contract_sha256=digest(OUT/'front3_contract.json'),
        verifier_sha256=digest(cfg_path(__file__)),compiled_sources=sum(n.endswith('.py') for n in modules),
        private_runtime_checks=restore,sampler=sampler,optimizer_updates=0,real_gpu_smoke='pending'))
    print(sampler)


if __name__=='__main__':
    main()
