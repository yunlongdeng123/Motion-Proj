"""Frozen Cityscapes semantic preprocessing, isolated historical SegFormer overlay."""
import os,sys,json,time
from pathlib import Path
import numpy as np
from align_common import ROOT,write,sha
def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory)
    overlay='/root/autodl-tmp/envs/dggt_segformer/overlay';repo='/root/autodl-tmp/external/dggt_segformer';sys.path[:0]=[repo,overlay]
    if 'np' not in globals():raise RuntimeError('numpy missing')
    from mmseg.apis import init_segmentor,inference_segmentor
    config=repo+'/local_configs/segformer/B5/segformer.b5.1024x1024.city.160k.py';weight='/root/autodl-tmp/drivingeditor_repro/weights/segformer.b5.1024x1024.city.160k.pth'
    model=init_segmentor(config,weight,device='cuda');model.cfg.data.test.pipeline[1]['img_scale']=(960,640)
    root=ROOT/'data/hugsim';frames=json.loads((root/'meta_data.json').read_text())['frames'];start=time.time()
    for i,f in enumerate(frames):
        target=root/f['rgb_path'].replace('images/','semantics/').replace('.png','.npy');target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():continue
        result=inference_segmentor(model,str(root/f['rgb_path']))[0];assert result.shape==(f['height'],f['width']);np.save(target,result.astype('uint8'))
        if i%30==0:print('SEMANTICS',i,len(frames),flush=True)
    write(root/'semantics_receipt.json',dict(status='COMPLETE',images=len(frames),model_sha256=sha(weight),config_sha256=sha(config),label_space='Cityscapes trainId, road0,sidewalk1,car13',backend='SegFormer-B5 frozen; not original InverseForm',elapsed_s=time.time()-start,new_training_updates=0))
if __name__=='__main__':main()
