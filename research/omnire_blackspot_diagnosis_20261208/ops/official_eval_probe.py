"""Original evaluation function, fixed18 recorded views, capture-only I/O."""
from pathlib import Path
import copy,json,sys,random
import numpy as np
import torch
from omegaconf import OmegaConf
from types import SimpleNamespace
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'vendor/drivestudio'))
from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str
import tools.eval as official
from PIL import Image
@torch.no_grad()
def main():
    torch.manual_seed(0);np.random.seed(0);random.seed(0)
    source=ROOT/'runs/formal_continue_40k/full_020000.pt';state=torch.load(source,map_location='cpu');cfg=OmegaConf.create(state['config'])
    root=ROOT/'audit20k/official_eval_probe_r2';root.mkdir(parents=True,exist_ok=False);cfg.log_dir=str(root);cfg.render.render_test=False;cfg.render.render_full=True;cfg.render.render_novel=None
    for name in ['metrics_eval','videos_eval']: (root/name).mkdir()
    data=DrivingDataset(data_cfg=cfg.data)
    trainer=import_str(cfg.trainer.type)(**cfg.trainer,num_timesteps=data.num_img_timesteps,model_config=cfg.model,num_train_images=len(data.train_image_set),num_full_images=len(data.full_image_set),test_set_indices=data.test_timesteps,scene_aabb=state['scene_aabb'],device=torch.device('cuda'))
    def dev(x):
        if torch.is_tensor(x):return x.cuda()
        if isinstance(x,dict):return {k:dev(v) for k,v in x.items()}
        if isinstance(x,list):return [dev(v) for v in x]
        return copy.deepcopy(x)
    native=root/'checkpoint_20000.pth';torch.save(dev(state['model']),native);OmegaConf.save(cfg,root/'config.yaml')
    trainer.resume_from_checkpoint(str(native),load_only_model=True)
    raws=[4,39,119,134,170,194];indices=[raw*3+c for raw in raws for c in range(3)];captures=[]
    class Selected:
        split='full'
        def __len__(self):return len(indices)
        def get_image(self,i,downscale):return data.full_image_set.get_image(indices[i],downscale)
    class EvaluationData:
        def __getattr__(self,k):return getattr(data,k)
    selected=EvaluationData();selected.full_image_set=Selected();selected.num_img_timesteps=len(raws);selected.test_image_set=None
    def capture(results,*args,**kwargs):
        for i,(raw,cam) in enumerate((r,c) for r in raws for c in range(3)):
            folder=root/f'{raw:03}_{cam}';folder.mkdir()
            for key in ['rgbs','gt_rgbs','rgb_sky','rgb_sky_blend']:
                if key not in results or len(results[key])!=18:continue
                value=np.asarray(results[key][i]);Image.fromarray(np.rint(np.clip(value,0,1)*255).astype('uint8')).save(folder/(key+'.png'))
            captures.append(dict(raw=raw,camera=cam,path=folder.name))
        return {}
    official.save_videos=capture
    official.do_evaluation(step=trainer.step,cfg=cfg,trainer=trainer,dataset=selected,args=SimpleNamespace(enable_wandb=False,render_video_postfix=None),render_keys=['gt_rgbs','rgbs','rgb_sky','rgb_sky_blend'],post_fix='_eval')
    (root/'official_eval_complete.json').write_text(json.dumps(dict(entry='tools.eval.do_evaluation + original render_images',views=captures,resolution=[960,640],source_checkpoint=str(source),native_checkpoint=str(native),scene_training_updates=0,
        adaptation='read-only fixed18 index selection, original timestamps and image IDs retained; save_videos replaced only with lossless PNG capture'),indent=2));print('OFFICIAL_EVALUATION_CAPTURE_COMPLETE',flush=True)
if __name__=='__main__':main()
