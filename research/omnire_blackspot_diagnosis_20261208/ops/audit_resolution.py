"""Read-only native-resolution vs low-resolution controls, identical weights."""
from pathlib import Path
import copy,json,sys
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from omegaconf import OmegaConf
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'));sys.path.insert(0,str(ROOT/'vendor/drivestudio'))
from render_queries import inputs,png
from utils.misc import import_str
def device(x):
    if torch.is_tensor(x):return x.cuda()
    if isinstance(x,dict):return {k:device(v) for k,v in x.items()}
    if isinstance(x,list):return [device(v) for v in x]
    return copy.deepcopy(x)
def down(t):
    return F.interpolate(t.clamp(0,1).permute(2,0,1)[None],size=(320,480),mode='area')[0].permute(1,2,0)
@torch.no_grad()
def main():
    packets=json.loads((ROOT/'query_packets.json').read_text())['packets'];root=ROOT/'audit20k/resolution_r1';root.mkdir(parents=True,exist_ok=False);rows=[]
    for stage,checkpoint in [('5k',ROOT/'runs/formal_r1/full_005000.pt'),('20k',ROOT/'runs/formal_continue_40k/full_020000.pt')]:
        state=torch.load(checkpoint,map_location='cpu');cfg=OmegaConf.create(state['config'])
        trainer=import_str(cfg.trainer.type)(**cfg.trainer,num_timesteps=199,model_config=cfg.model,num_train_images=597,num_full_images=597,test_set_indices=[],scene_aabb=state['scene_aabb'],device=torch.device('cuda'))
        trainer.load_state_dict(device(state['model']));trainer.set_eval();trainer.render_each_class=False
        for packet in packets:
            if packet['raw']!=119 or packet['case'] not in ['yaw+0','lat-1','lat+1']:continue
            case=packet['case'];folder=root/stage/case;folder.mkdir(parents=True)
            for scale in [1,2]:
                spec=copy.deepcopy(packet['cameras'][0]);spec['width']*=scale;spec['height']*=scale
                spec['K']=(np.diag([scale,scale,1])@np.array(spec['K'])).tolist()
                im,cam=inputs(spec,119,'native');result=trainer(im,cam,novel_view=case!='yaw+0')
                name='direct480' if scale==1 else 'native960';png(folder/(name+'.png'),result['rgb'])
                png(folder/(name+'_alpha.png'),result['opacity'].repeat(1,1,3))
                png(folder/(name+'_sky.png'),result['rgb_sky']);png(folder/(name+'_gaussians.png'),result['rgb_gaussians'])
                np.savez_compressed(folder/(name+'.npz'),**{k:result[k].cpu().numpy() for k in ['rgb','opacity','rgb_gaussians','rgb_sky','rgb_sky_blend']})
                if scale==2:
                    png(folder/'native960_to480.png',down(result['rgb']));png(folder/'native960_to480_alpha.png',down(result['opacity']).repeat(1,1,3))
                if scale==1 and case=='yaw+0':
                    ref=(ROOT/'renders/5k_native_r2/native_factual/119_0/rgb.png') if stage=='5k' else (ROOT/'audit20k/native_views_r2/official_loader/119/native/0/rgb.png')
                    a=np.asarray(Image.open(ref),dtype=np.int16);b=np.asarray(Image.open(folder/(name+'.png')),dtype=np.int16)
                    error=int(abs(a-b).max());assert error<=1,(stage,error);rows.append(dict(stage=stage,kind='original_loader_replay',max_gray=error))
            trainer.render_cfg.antialiased=True
            spec=packet['cameras'][0];im,cam=inputs(spec,119,'native');aa=trainer(im,cam,novel_view=case!='yaw+0');png(folder/'antialiased480.png',aa['rgb']);png(folder/'antialiased480_alpha.png',aa['opacity'].repeat(1,1,3));trainer.render_cfg.antialiased=False
            rows.append(dict(stage=stage,case=case,role='native960 original classic raster; direct480 original classic; antialiased480 diagnostic only; same pose and weight'))
            print(json.dumps(rows[-1]),flush=True)
        del trainer,state;torch.cuda.empty_cache()
    (root/'resolution_complete.json').write_text(json.dumps(dict(rows=rows,training_updates=0,baseline_modified=False),indent=2))
if __name__=='__main__':main()
