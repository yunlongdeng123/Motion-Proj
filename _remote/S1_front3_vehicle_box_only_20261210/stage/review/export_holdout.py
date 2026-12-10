"""Write full paired-view PNGs from a frozen checkpoint using S1's read-only replay runtime."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

import numpy as np
from PIL import Image

from capture_focus import region_mask, measure
from screen_geometry import DIAG, STANDARD, load_pinned


def export(args):
    import torch
    audit=load_pinned('paired_occlusion',DIAG)
    native=load_pinned('paired_standard',STANDARD)
    source,run=args.source.resolve(),args.run.resolve()
    checkpoint=run/f'complete_{args.step:06}.pt'
    output=args.output
    baseline_review=run/'review'/f'step_{args.step:06}'/'metrics.json'
    original=audit.read(baseline_review)
    cksha=audit.sha(checkpoint)
    assert run.is_relative_to(source/'runs') and cksha==original['checkpoint_sha256']==audit.read(Path(str(checkpoint)+'.json'))['sha256']
    key=dict(step=args.step,phase=args.phase,source_checkpoint_sha256=cksha,review_sha256=audit.sha(baseline_review))
    if output.exists():
        receipt=audit.read(output/'manifest.json')
        assert receipt['binding']==key
        for row in receipt['rows']:
            assert audit.sha(output/row['image'])==row['sha256'] and audit.sha(output/row['actual'])==row['actual_sha256']
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    building=Path(mkdtemp(prefix='.holdout-',dir=output.parent))
    focus=audit.read(Path(__file__).with_name('capture_focus_queries.json'))
    ellipses={(q['raw'],q['camera']):q for q in focus['queries']}
    regions={'39':(140,90,278,183),'119':(262,146,407,183)}
    archived={(r['raw'],r['camera']):r for r in original['heldout'].get('rows',[])}
    keys=[(raw,cam) for raw in range(4,199,5) for cam in native.CAMERAS]
    if args.phase!='formal':
        keys=[(39,'CAM_FRONT_LEFT'),(44,'CAM_FRONT'),(49,'CAM_FRONT'),(119,'CAM_FRONT_LEFT')]
    else:
        assert set(archived)==set(keys)
    rows=[]
    with TemporaryDirectory(dir=output.parent,prefix='.restore-') as scratch:
        scratch=Path(scratch)
        train,isolated,_=audit.frozen_runtime(source,scratch)
        work=scratch/'setup'
        work.mkdir()
        cli=SimpleNamespace(method='SH',phase=args.phase,output=str(work),until=args.step,resume=str(checkpoint),shared=False,
                            min_seconds=0,shadow_geometry='R',shadow_objective='domain',evaluate_only=True,full_interface=False,checkpoint_only=True)
        from phase_barrier import phase
        with isolated:
            _,bundle,_,counters,_,step,_=train.setup(cli,work,write_restore_probe=False)
        assert step==args.step==counters['optimizer_updates']
        bundle.set_step(step)
        for model in [bundle.static,bundle.dynamic]:
            model.optimizer.state.clear()
        with phase(True,'export_frozen_paired_holdout'),torch.no_grad():
            for raw,cam_name in keys:
                cam=bundle.scene.get_physical(raw,cam_name)
                im=native.rgb(bundle.render(cam,aux=False)['render'])
                gt=native.rgb(cam.original_image)
                valid=cam.valid_pixels.cpu().numpy().reshape(im.shape[:2]).astype(bool)
                uid=f'{raw:03}_{cam_name}'
                row=dict(raw=raw,camera=cam_name,image=uid+'.png',actual=uid+'_gt.png',valid_pixels=int(valid.sum()),
                         valid_psnr_db=native.score(im[valid],gt[valid])['psnr_db'],full_psnr_db=native.score(im,gt)['psnr_db'])
                if (raw,cam_name) in archived:
                    prior=archived[raw,cam_name]
                    assert prior['valid_pixels']==row['valid_pixels']
                    row['archived_valid_psnr_db']=prior['valid_psnr_db']
                    row['replay_psnr_abs_delta_db']=abs(row['valid_psnr_db']-prior['valid_psnr_db'])
                if (raw,cam_name) in ellipses:
                    probe=ellipses[raw,cam_name]
                    row['artifact_region']=measure(im,gt,region_mask(probe['region']),focus['strong_magenta_threshold_gray'])
                if str(raw) in regions and cam_name=='CAM_FRONT_LEFT':
                    x0,y0,x1,y1=regions[str(raw)]
                    roi=np.s_[y0:y1,x0:x1]
                    error=np.abs(im.astype(np.int16)-gt.astype(np.int16)).mean(axis=2)
                    info=bundle.scene.inner.physical_views.rows[raw,cam_name]
                    with np.load(info['depth']) as values:
                        measured=values['depth'][roi]>.2
                    row['background_region']=dict(xyxy=[x0,y0,x1,y1],mae=float(error[roi].mean()),
                        measured_pixels=int(measured.sum()),measured_mae=float(error[roi][measured].mean()))
                for field,key_sha,array in [('image','sha256',im),('actual','actual_sha256',gt)]:
                    Image.fromarray(array).save(building/row[field])
                    row[key_sha]=audit.sha(building/row[field])
                rows.append(row)
    assert len(rows)==len(keys)
    audit.seal(building/'manifest.json',dict(binding=key,rows=rows,optimizer_updates_added=0))
    building.rename(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--step',type=int,required=True)
    parser.add_argument('--phase',choices=('formal','replay'),default='formal')
    parser.add_argument('--output',type=Path,required=True)
    export(parser.parse_args())
