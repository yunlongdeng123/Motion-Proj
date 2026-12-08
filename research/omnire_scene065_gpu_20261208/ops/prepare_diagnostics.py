"""CPU-only compact actual rendered fields; no model or dataset mutation."""
from pathlib import Path
import argparse,hashlib,json,zipfile
import numpy as np
from PIL import Image
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')

def main(a):
    source=ROOT/'renders'/a.source;dest=ROOT/'diagnostics'/a.stage
    dest.mkdir(parents=True,exist_ok=False);rows=[]
    for raw in [119,194]:
        for case in ['yaw+0','lat-1','lat+1']:
            p=source/str(raw)/case/'CAM_FRONT';out=dest/str(raw)/case;out.mkdir(parents=True)
            for file in ['native.npz','components.npz','sh0.npz']:
                (out/file).write_bytes((p/file).read_bytes())
            with np.load(p/'native.npz') as d:
                sky={}
                for key in ['rgb_gaussians','rgb_sky','rgb_sky_blend','opacity']:
                    value=d[key]
                    if value.shape[-1]==1:value=np.repeat(value,3,axis=-1)
                    Image.fromarray((np.clip(value,0,1)*255).round().astype('uint8')).save(out/(key+'.png'))
                    sky[key+'_top80_mean']=float(value[:80].mean())
                rows.append(dict(raw=raw,case=case,**sky))
        with np.load(source/str(raw)/'yaw+0/CAM_FRONT/gaussians.npz') as d:
            opacity=d['opacity'].reshape(-1);car=d['a9_mask']&(opacity>.01)
            center=np.median(d['means'][car],axis=0)
            nearby=(d['class_id']==0)&(opacity>.01)&(np.linalg.norm(d['means'][:,:2]-center[:2],axis=1)<12)&(abs(d['means'][:,2]-center[2])<4)
            keep=car|nearby
            np.savez_compressed(dest/f'gaussians_{raw}_subset.npz',**{k:d[k][keep] for k in d.files})
    (dest/'summary.json').write_text(json.dumps(dict(stage=a.stage,source=str(source),fields=rows,gaussian_subset='A9 opacity>.01 plus background within12m horizontally/4m vertically'),indent=2))
    package=ROOT/f'diagnostics_{a.stage}.zip';assert not package.exists()
    manifest=[]
    with zipfile.ZipFile(package,'w',zipfile.ZIP_STORED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():
                b=p.read_bytes();name=p.relative_to(dest).as_posix();z.writestr(name,b)
                manifest.append(dict(path=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(package=str(package),bytes=package.stat().st_size,files=len(manifest),summary=rows)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--stage',required=True);main(p.parse_args())
