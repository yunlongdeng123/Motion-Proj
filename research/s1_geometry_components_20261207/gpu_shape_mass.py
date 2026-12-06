"""以完整遮挡下的 alpha-T 验证厚/长道路高斯是否实际参与成像。"""
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import sys
import time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
import torch

ROOT=Path('/root/autodl-tmp/_wsjob/S1_geometry_components_20261207')
OLD=Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0,str(OLD/'ops'))
from fs_common import load,write,sha,ATTRS,ACTOR_IDS
from gpu_components import png,array


def measure(r,model,packets):
    from components import rotation
    from gaussian_renderer import merge_kwargs
    from native_runtime import SOURCE
    data=np.load(OLD/'prepared/supports.npz');sel=data['road_candidate']
    M=np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
    road=data['xyz_world'][sel]@M[:3,:3].T+M[:3,3]
    normal=data['normal_world'][sel]@(M[:3,:3]/r.scale).T
    tree=cKDTree(road);rows=[];passes=0
    for p in packets:
        raw,case=p['raw'],p['case'];c=p['cameras'][0];stem=f'{raw:03}_{case}'
        cam=r.camera(raw,np.array(c['K']),np.array(c['T_source_world_from_camera']),c['width'],c['height'],c['model_timestamp'])
        s,d=r.bundle.states(cam);both=merge_kwargs(s,d)
        full=r.bundle._pass(cam,both);passes+=1
        prior=np.load(ROOT/model/f'{stem}_full.npz')
        assert np.array_equal(array(full[0]),prior['raw_rgb']) and np.array_equal(array(full[3][0]),prior['alpha'])
        dist,near=tree.query(array(s['means3D']),workers=2)
        rot=rotation(s['rotations']);sigma=s['scales']/r.scale
        normal_axes=(rot.transpose(1,2)@torch.tensor(normal[near],device='cuda',dtype=torch.float32)[:,:,None])[:,:,0]
        normal_sigma=(normal_axes*sigma).square().sum(1).sqrt()
        road_near=torch.tensor(dist<.3*r.scale,device='cuda')
        masks=dict(thick_road=road_near&(normal_sigma>.05),large_road=road_near&(sigma.max(1).values>.5),
                   elongated_road=road_near&(sigma.max(1).values/sigma.min(1).values.clamp_min(1e-8)>10))
        st_alpha=full[1][4];a10=full[1][5+list(ACTOR_IDS).index(10)]
        values=dict(static_alphaT=array(st_alpha),actor10_alphaT=array(a10))
        old=np.load(Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')/model/f'{stem}_CAM_FRONT_fields.npz')
        known=(old['measured_road_depth_m']>0)&(old['measured_static_depth_m']>0)&(abs(old['measured_road_depth_m']-old['measured_static_depth_m'])<.1)
        row=dict(model=model,raw=raw,case=case,road_support_pixels=int(known.sum()),groups={})
        for name,mask in masks.items():
            all_mask=torch.cat((mask,torch.zeros(len(d['means3D']),device='cuda',dtype=torch.bool)))
            result=r.bundle._pass(cam,dict(both,colors_precomp=all_mask[:,None].expand(-1,3).float()));passes+=1
            mass=array(result[0][0]);values[name+'_alphaT']=mass
            row['groups'][name]=dict(active_rows=int((mask&s['mask']).sum()),
                mean_alphaT=float(mass[known].mean()),static_mass_share=float(mass[known].sum()/max(array(st_alpha)[known].sum(),1e-12)))
            png(ROOT/model/f'{stem}_{name}_mass.png',np.repeat(mass[:,:,None],3,axis=2))
        independent=np.load(ROOT/model/f'{stem}_actor10_only.npz')['alpha']
        core=binary_erosion(independent>.95,iterations=2);fringe=(independent>.05)&(independent<.95)
        row['white_car']=dict(core_pixels=int(core.sum()),fringe_pixels=int(fringe.sum()),
            static_alphaT_core_mean=float(array(st_alpha)[core].mean()),static_alphaT_core_p90=float(np.quantile(array(st_alpha)[core].astype(float),.9)),
            static_alphaT_fringe_mean=float(array(st_alpha)[fringe].mean()),actor_alphaT_core_mean=float(array(a10)[core].mean()))
        np.savez_compressed(ROOT/model/f'{stem}_shape_mass.npz',**values)
        rows.append(row);print('MASS',model,stem,flush=True)
    write(ROOT/model/'shape_mass_metrics.json',dict(rows=rows,raster_passes=passes,optimizer_updates=0))
    return passes


def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4)
    from native_runtime import Runtime
    from fs_model import FullScene
    from fs_checkpoint import sources
    origin=np.array
    def bounded(v,*a,**k):
        if isinstance(v,Image.Image) and v.mode=='RGB' and not a and 'dtype' not in k:return origin(v,dtype=np.float32,**k)
        return origin(v,*a,**k)
    start=time.time()
    with patch.object(np,'array',bounded):r=Runtime(ROOT/'shape_mass_runtime')
    for o in [r.bundle.static.optimizer,r.bundle.dynamic.optimizer,r.bundle.bank.optimizer,r.bundle.env.optimizer]:o.state.clear()
    packets=load(ROOT/'packets.json')
    with torch.no_grad():passes=measure(r,'s1',packets)
    m=FullScene(r,OLD/'prepared',load(OLD/'plan.json'));checkpoint=OLD/'weights/added5k_inference.pt.gz'
    with gzip.open(checkpoint,'rb') as f:state=torch.load(f,map_location='cpu',weights_only=False)
    assert state['code_sha256']==sources() and sha(checkpoint)=='9d65aa6d72d97a437492e8068b305872243b54665f52a1ca8ce29cd004b39818'
    with torch.no_grad():
        for role,field in [('static',r.bundle.static),('dynamic',r.bundle.dynamic)]:
            for key,attr in ATTRS.items():getattr(field,attr).copy_(state['model']['native'][role][key].to('cuda'))
        r.bundle.env.load_state_dict(state['model']['environment'],strict=True);m.extra.load_state_dict(state['model']['extra'],strict=True)
    del state;r.bundle.step=15000
    with torch.no_grad():passes+=measure(r,'added5k',packets)
    write(ROOT/'shape_mass_complete.json',dict(status='COMPLETE',seconds=time.time()-start,raster_passes=passes,
        exact_full_float_replays=12,optimizer_updates=0,source_sha256=sha(__file__)))


if __name__=='__main__':main()
