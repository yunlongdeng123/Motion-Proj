"""Saved20K layers only: exact RGB error attribution on measured true sky."""
from pathlib import Path
import json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch,cv2
from PIL import Image,ImageDraw
torch.set_num_threads(2)
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
OUT=ROOT/'audit20k/blackspot_cpu_r1';OUT.mkdir(exist_ok=False)
affine=torch.load(ROOT/'audit20k/affine20k_state.pt',map_location='cpu')
luma=np.array([.2126,.7152,.0722],dtype='float32');rows=[]
def save(p,x):Image.fromarray(np.rint(np.clip(x,0,1)*255).astype('uint8')).save(p)
for raw in [119,194]:
 for cam in range(3):
    folder=ROOT/f'audit20k/native_views_r2/official_loader/{raw}/native/{cam}'
    with np.load(folder/'fields.npz') as n:f={k:n[k].copy() for k in n.files}
    gt=np.array(Image.open(folder/'gt.png')).astype('float32')/255
    sky=np.array(Image.open(ROOT/f'audit20k/input_masks/{raw}_{cam}_sky.png'))>0
    ego=np.array(Image.open(ROOT/f'audit20k/input_masks/{raw}_{cam}_ego.png'))>0
    interior=cv2.erode(sky.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)&(~ego)&((gt@luma)>40/255)
    h=affine['embedding.weight'][raw*3+cam];h=torch.relu(torch.nn.functional.linear(h,affine['decoder.0.weight'],affine['decoder.0.bias']))
    matrix=torch.nn.functional.linear(h,affine['decoder.2.weight'],affine['decoder.2.bias']).reshape(3,4).numpy().copy();matrix[:,:3]+=np.eye(3,dtype='float32')
    A,b=matrix[:,:3],matrix[:,3];G,E,a=f['rgb_gaussians'],f['rgb_sky'],f['opacity']
    original=(G+(1-a)*E)@A.T+b;recompose_error=float(abs(original-f['rgb']).max());assert recompose_error<5e-6
    ref=(gt-b)@np.linalg.inv(A).T
    color_error=((1-a)*(E-ref))@A.T
    geometry_error=(G-a*ref)@A.T
    error_identity=float(abs(color_error+geometry_error-(original-gt)).max());assert error_identity<5e-6
    variants={'original':original,'reference_environment_keep_geometry':original.copy(),'remove_sky_geometry_keep_environment':original.copy(),
              'bounded_environment':(G+(1-a)*np.clip(E,0,1))@A.T+b}
    replaced=(G+(1-a)*ref)@A.T+b;no_geometry=E@A.T+b
    variants['reference_environment_keep_geometry'][sky]=replaced[sky]
    variants['remove_sky_geometry_keep_environment'][sky]=no_geometry[sky]
    row=dict(raw=raw,camera=cam,exact_recomposition_max=recompose_error,attribution_identity_max=error_identity,regions={})
    masks={'sky_interior':interior}
    if cam==0:
      for label,(y0,y1,x0,x1) in {'left_band':(0,130,0,55),'right_band':(0,130,380,455),'center_control':(20,110,180,300)}.items():
        m=np.zeros_like(interior);m[y0:y1,x0:x1]=True;masks[label]=m&interior
    for label,m in masks.items():
      assert m.sum()>0
      observed=-((original-gt)@luma)[m]*255;env=-(color_error@luma)[m]*255;geo=-(geometry_error@luma)[m]*255
      record=dict(pixels=int(m.sum()),raw_signed_dark_bias_gray=float(observed.mean()),environment_signed_dark_bias_gray=float(env.mean()),
        geometry_signed_dark_bias_gray=float(geo.mean()),opacity_mean=float(a.squeeze()[m].mean()),opacity_p90=float(np.percentile(a.squeeze()[m],90)),
        depth_median_m=float(np.median(f['depth'].squeeze()[m])),variants={})
      assert abs(record['raw_signed_dark_bias_gray']-record['environment_signed_dark_bias_gray']-record['geometry_signed_dark_bias_gray'])<2e-4
      for name,rgb in variants.items():
        delta=(gt-np.clip(rgb,0,1))@luma*255;absolute=abs(gt-np.clip(rgb,0,1))[m]*255
        record['variants'][name]=dict(dark_over20gray_fraction=float((delta[m]>20).mean()),signed_dark_bias_gray=float(delta[m].mean()),rgb_mae_gray=float(absolute.mean()))
      row['regions'][label]=record
    dest=OUT/f'{raw}_{cam}';dest.mkdir();save(dest/'gt.png',gt)
    for name,rgb in variants.items():save(dest/(name+'.png'),rgb)
    error_map=np.zeros_like(gt);error_map[...,0]=np.clip((gt-original)@luma*255/40,0,1);error_map[~interior]*=.15;save(dest/'dark_error_map.png',error_map)
    rows.append(row)
contact=Image.new('RGB',(2400,700),'#0b141e');draw=ImageDraw.Draw(contact)
for j,raw in enumerate([119,194]):
 for i,(key,label) in enumerate([('gt','Measured RGB'),('original','20K original'),('reference_environment_keep_geometry','Measured-sky color / same geometry'),('remove_sky_geometry_keep_environment','Sky geometry removed / same ENV'),('bounded_environment','ENV clamp only')]):
  contact.paste(Image.open(OUT/f'{raw}_0/{key}.png'),(i*480,j*350+30));draw.text((i*480+10,j*350+8),f'{raw} / {label}',fill='white')
contact.save(OUT/'controlled_composition.png')
result=dict(stage='20K fixed saved fields',scene_training_updates=0,gpu_renders=0,cpu_only=True,rows=rows,
 roles={'measured_rgb':'same recorded fitting image, used only for diagnosis','reference_environment_keep_geometry':'oracle measured-sky color in true sky mask, geometry/opacity unchanged',
 'remove_sky_geometry_keep_environment':'image-layer intervention in measured true sky only, not Gaussian pruning','bounded_environment':'clamp raw environment0..1; geometry and affine unchanged'},
 metric='display metrics use clipped RGB and eroded7x7 true sky; signed attribution uses unclipped floats with exact additive identity',
 attribution='R-GT = (1-alpha)*(ENV-reference_sky)*A^T + (Gaussian-alpha*reference_sky)*A^T; reference_sky=(GT-b)*inverse(A)^T',
 no_generalization_claim=True,user_background_training_untouched=True)
(OUT/'blackspot_attribution.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
