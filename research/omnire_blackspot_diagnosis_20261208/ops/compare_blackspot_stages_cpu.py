"""Compare saved native5K/20K sky layers, no training and no GPU allocation."""
from pathlib import Path
import json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,torch,cv2
from PIL import Image,ImageDraw
from omegaconf import OmegaConf
torch.set_num_threads(2)
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');OUT=ROOT/'audit20k/stage_attribution_cpu_r1';OUT.mkdir(exist_ok=False)
affine20=torch.load(ROOT/'audit20k/affine20k_state.pt',map_location='cpu')
mat20=affine20['decoder.2.bias'].reshape(3,4).numpy().copy();mat20[:,:3]+=np.eye(3,dtype='float32')
mat5=np.array(json.loads((ROOT/'audit20k/affine5k_recorded.json').read_text())['rows'][0]['affine'],dtype='float32')
gt=np.array(Image.open(ROOT/'audit20k/native_views_r2/official_loader/119/native/0/gt.png')).astype('float32')/255
sky=np.array(Image.open(ROOT/'audit20k/input_masks/119_0_sky.png'))>0
mask=cv2.erode(sky.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)
luma=np.array([.2126,.7152,.0722],dtype='float32');rows=[]
def png(p,x):Image.fromarray(np.rint(np.clip(x,0,1)*255).astype('uint8')).save(p)
for stage,mat in [('5k',mat5),('20k',mat20)]:
    with np.load(ROOT/f'audit20k/resolution_r1/{stage}/yaw+0/direct480.npz') as n:f={k:n[k].copy() for k in n.files}
    A,b=mat[:,:3],mat[:,3];G,E,a=f['rgb_gaussians'],f['rgb_sky'],f['opacity']
    R=(G+(1-a)*E)@A.T+b;assert abs(R-f['rgb']).max()<5e-6
    S=(gt-b)@np.linalg.inv(A).T
    ce=((1-a)*(E-S))@A.T;ge=(G-a*S)@A.T
    identity=float(abs(ce+ge-(R-gt)).max());assert identity<5e-6
    variants={'original':R,'measured_sky_color_only':R.copy(),'remove_sky_geometry_only':R.copy(),'environment_clamp':(G+(1-a)*np.clip(E,0,1))@A.T+b}
    variants['measured_sky_color_only'][sky]=((G+(1-a)*S)@A.T+b)[sky]
    variants['remove_sky_geometry_only'][sky]=(E@A.T+b)[sky]
    dark=((gt-R)@luma)>20/255
    row=dict(stage=stage,raw=119,camera=0,identity_max=identity,regions={},native_loader_replay='resolution_complete.json')
    for label,m in [('sky_interior',mask),('observed_dark_pixels',mask&dark),('other_sky_pixels',mask&(~dark))]:
      if not m.any():continue
      item=dict(pixels=int(m.sum()),opacity_mean=float(a.squeeze()[m].mean()),opacity_p90=float(np.percentile(a.squeeze()[m],90)),
       observed_signed_dark_gray=float(-((R-gt)@luma)[m].mean()*255),environment_signed_dark_gray=float(-(ce@luma)[m].mean()*255),geometry_signed_dark_gray=float(-(ge@luma)[m].mean()*255),variants={})
      for name,rgb in variants.items():
        residual=(gt-np.clip(rgb,0,1))@luma*255
        item['variants'][name]=dict(dark_fraction=float((residual[m]>20).mean()),rgb_mae_gray=float(abs(gt-np.clip(rgb,0,1))[m].mean()*255),luma_residual_std_gray=float(np.std(residual[m])))
      row['regions'][label]=item
    row['dark_sky_fraction']=float(dark[mask].mean())
    folder=OUT/stage;folder.mkdir();png(folder/'gt.png',gt);png(folder/'opacity.png',np.repeat(a,3,axis=2))
    for name,rgb in variants.items():png(folder/(name+'.png'),rgb)
    Image.fromarray((mask&dark).astype('uint8')*255).save(folder/'observed_dark_mask.png')
    rows.append(row)
canvas=Image.new('RGB',(2400,410),'#0b141e');draw=ImageDraw.Draw(canvas)
for j,stage in enumerate(['5k','20k']):
 for i,(key,name) in enumerate([('gt','Measured RGB'),('original','Original'),('measured_sky_color_only','Measured-sky color / same geometry'),('remove_sky_geometry_only','Sky geometry removed / same ENV'),('opacity','Opacity')]):
  crop=Image.open(OUT/stage/(key+'.png')).crop((0,0,480,175));canvas.paste(crop,(i*480,j*205+30));draw.text((i*480+8,j*205+9),stage.upper()+' / '+name,fill='white')
canvas.save(OUT/'sky_stage_comparison.png')
config=OmegaConf.load(ROOT/'configs/omnire_no_smpl.yaml');loss_rows=[]
with (ROOT/'runs/formal_continue_40k/train.jsonl').open() as log:
 for line in log:
  r=json.loads(line)
  if 19500<=r['step']<=20500:loss_rows.append(r)
sky_values=[r['losses'].get('sky_loss_opacity') for r in loss_rows]
assert len(loss_rows)==1001 and all(x is not None and np.isfinite(x) for x in sky_values)
evidence=dict(native_model_has_Sky='Sky' in config.model,mask_config=OmegaConf.to_container(config.trainer.losses.mask),steps=[19500,20500],
 records=len(loss_rows),positive_mask_losses=sum(v>0 for v in sky_values),weighted_mask_loss_mean=float(np.mean(sky_values)),weighted_mask_loss_min=float(min(sky_values)),
 example=[dict(step=r['step'],image_id=r['image_id'],losses=r['losses']) for r in loss_rows[::100]],
 learning_rates=dict(Sky=float(config.model.Sky.optim.all.lr),Affine=float(config.model.Affine.optim.all.lr)),
 source='original compute_losses sets occupied target=1-sky_mask; logged original model backward includes sky_loss_opacity',scene_updates=0)
(OUT/'mask_training_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
result=dict(rows=rows,scene_updates=0,gpu_renders=0,raw=119,reference='same recorded actual RGB; true-sky mask eroded7x7',
 attribution='exact unclipped RGB error split into ENV color residual and Gaussian/opacity residual; signed terms may cancel',
 diagnostic_selection='observed_dark_pixels selected from output darkness >20 grayscale for diagnosis, not independent validation',
 oracle='measured_sky_color_only uses same-frame sky ground truth; remove_sky_geometry_only changes image layers within sky mask; neither is a deployable repair',
 baseline='native original RGB retained; resolution audit original-loader replay max1 gray',user_background_training_untouched=True)
(OUT/'stage_attribution.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
