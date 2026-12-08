"""Reproduce official mask decoding on six actual evaluated input images."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');data=ROOT/'data/processed/validation/065'
record=json.loads((ROOT/'audit20k/native_views_r2/audit_complete.json').read_text());dest=ROOT/'audit20k/input_masks';dest.mkdir(exist_ok=False);rows=[]
for row in record['views']:
    if row['kind']!='official_loader':continue
    raw,cam=row['raw'],row['camera'];v=np.loadtxt(data/f'intrinsics/{cam}.txt').astype('float32');K=np.eye(3,dtype='float32');K[0,0]=v[0]/2;K[1,1]=v[1]/2;K[0,2]=v[2]/2;K[1,2]=v[3]/2
    def decode(p,method):
        a=np.asarray(Image.open(p).convert('L').resize((960,640),method));a=cv2.undistort(a,K,v[4:]);return (a>0)[::2,::2]
    mask=decode(data/f'sky_masks/{raw}_{cam}.png',Image.NEAREST);assert int(mask.sum())==row['sky_pixels'],(raw,cam,int(mask.sum()),row['sky_pixels'])
    ego_path=ROOT/f'vendor/drivestudio/data/ego_masks/waymo/{cam}.png'
    ego=decode(ego_path,Image.BILINEAR) if ego_path.exists() else np.zeros_like(mask)
    Image.fromarray(mask.astype('uint8')*255).save(dest/f'{raw}_{cam}_sky.png');Image.fromarray(ego.astype('uint8')*255).save(dest/f'{raw}_{cam}_ego.png')
    rois={}
    if cam==0:
        for name,roi in [('left_sky_band',(slice(0,130),slice(0,55))),('right_sky_band',(slice(0,130),slice(380,455)))]:
            rois[name]=dict(sky_fraction=float(mask[roi].mean()),valid_loss_fraction=float((~ego[roi]).mean()))
    rows.append(dict(raw=raw,camera=cam,sky_count_exactly_matches_actual_loader=True,sky_pixels=int(mask.sum()),ignored_on_sky_fraction=float(ego[mask].mean()),rois=rois))
(dest/'mask_audit.json').write_text(json.dumps(dict(rows=rows,weights_or_training_changed=False),indent=2));print(json.dumps(rows))
