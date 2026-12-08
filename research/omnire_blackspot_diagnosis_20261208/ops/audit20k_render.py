"""Direct official model/loader20K views, without allocating Adam on GPU."""
from pathlib import Path
import copy,json,sys,time
import numpy as np
import torch
from omegaconf import OmegaConf
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'));sys.path.insert(0,str(ROOT/'vendor/drivestudio'))
from render_queries import inputs,png
from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str

@torch.no_grad()
def main():
    checkpoint=ROOT/'runs/formal_continue_40k/full_020000.pt';state=torch.load(checkpoint,map_location='cpu');cfg=OmegaConf.create(state['config'])
    dataset=DrivingDataset(data_cfg=cfg.data)
    trainer=import_str(cfg.trainer.type)(**cfg.trainer,num_timesteps=dataset.num_img_timesteps,model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),num_full_images=len(dataset.full_image_set),test_set_indices=dataset.test_timesteps,
        scene_aabb=state['scene_aabb'],device=torch.device('cuda'))
    def device(x):
        if torch.is_tensor(x):return x.cuda()
        if isinstance(x,dict):return {k:device(v) for k,v in x.items()}
        if isinstance(x,list):return [device(v) for v in x]
        return copy.deepcopy(x)
    trainer.load_state_dict(device(state['model']));trainer.set_eval();trainer.render_each_class=False
    root=ROOT/'audit20k/native_views_r2';root.mkdir(parents=True,exist_ok=False);rows=[]
    def save(kind,raw,cam,case,im,ci,novel):
        out=trainer(im,ci,novel_view=novel);folder=root/kind/str(raw)/case/str(cam);folder.mkdir(parents=True)
        for key in ['rgb','rgb_gaussians','rgb_sky','rgb_sky_blend','opacity']:
            t=out[key]
            if t.shape[-1]==1:t=t.repeat(1,1,3)
            png(folder/(key+'.png'),t)
        if 'pixels' in im:png(folder/'gt.png',im['pixels'])
        np.savez_compressed(folder/'fields.npz',**{k:out[k].cpu().numpy() for k in ['rgb','rgb_gaussians','rgb_sky','rgb_sky_blend','opacity','depth']})
        row=dict(kind=kind,raw=raw,camera=cam,case=case,path=str(folder.relative_to(root)),camera_refinement=not novel)
        if 'pixels' in im:
            row['psnr']=float(-10*torch.log10((out['rgb']-im['pixels']).square().mean()))
            mask=im['sky_masks'].bool();row['sky_pixels']=int(mask.sum());row['mean_opacity_on_true_sky']=float(out['opacity'].squeeze()[mask].mean())
        rows.append(row);print(json.dumps(row),flush=True)
    for raw in [119,194]:
        for cam in range(3):
            im,ci=dataset.full_image_set.get_image(raw*3+cam,2);im=device(im);ci=device(ci);save('official_loader',raw,cam,'native',im,ci,False)
    packets=json.loads((ROOT/'query_packets.json').read_text())['packets']
    for p in packets:
        if p['raw'] not in [119,194] or p['case'] not in ['yaw+0','lat-1','lat+1']:continue
        im,ci=inputs(p['cameras'][0],p['raw'],'native');save('physical_query',p['raw'],0,p['case'],im,ci,True)
    (root/'audit_complete.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),training_updates=0,views=rows,role='original official loader and forward, plus unchanged physical-query inputs; no optimizer allocation or color fixes'),indent=2))
if __name__=='__main__':main()
