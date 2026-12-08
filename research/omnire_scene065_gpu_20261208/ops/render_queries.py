"""官方前向的同位姿查询及四项分量诊断；仅 GPU 阶段执行。"""
from pathlib import Path
import argparse,copy,json,sys
from contextlib import contextmanager
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from gpu_engine import ROOT,VENDOR,construct,write
sys.path.insert(0,str(VENDOR))

def inputs(spec,raw,time_mode,device='cuda'):
    from datasets.base.pixel_source import get_rays
    h,w=spec['height'],spec['width']
    T=torch.tensor(spec['T_omnire_from_camera'],dtype=torch.float32,device=device)
    K=torch.tensor(spec['K'],dtype=torch.float32,device=device)
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    o,d,n=get_rays(x.flatten(),y.flatten(),T,K)
    norm=spec['native_frame_normed_time'] if time_mode=='native' else spec['exposure_normed_time']
    im=dict(origins=o.reshape(h,w,3),viewdirs=d.reshape(h,w,3),direction_norm=n.reshape(h,w,1),
        pixel_coords=torch.stack((y/h,x/w),-1),normed_time=torch.full((h,w),norm,device=device),
        img_idx=torch.full((h,w),spec['image_index'],dtype=torch.long,device=device),
        frame_idx=torch.full((h,w),raw,dtype=torch.long,device=device))
    cam=dict(camera_to_world=T,intrinsics=K,height=torch.tensor(h,device=device),width=torch.tensor(w,device=device),
        cam_id=torch.full((h,w),spec['image_index']%3,dtype=torch.long,device=device),cam_name=spec['camera'])
    return im,cam

@contextmanager
def exposure_poses(trainer,norm,enabled):
    saved=[]
    if enabled:
        from models.gaussians.basics import interpolate_quats
        f=float(np.clip(norm,0,1)*198);a=int(np.floor(f));b=min(a+1,198);q=f-a
        target=int(torch.argmin(abs(trainer.normalized_timestamps-float(norm))))
        for name in ['RigidNodes','DeformableNodes']:
            m=trainer.models.get(name)
            if m is None:continue
            saved.append((m,target,m.instances_trans[target].clone(),m.instances_quats[target].clone()))
            valid=m.instances_fv[a]&m.instances_fv[b]
            trans=m.instances_trans[a]*(1-q)+m.instances_trans[b]*q
            quat=interpolate_quats(m.instances_quats[a].clone(),m.instances_quats[b].clone(),q)
            m.instances_trans[target].copy_(torch.where(valid[:,None],trans,m.instances_trans[target]))
            m.instances_quats[target].copy_(torch.where(valid[:,None],quat,m.instances_quats[target]))
    try:yield
    finally:
        for m,i,t,q in saved:m.instances_trans[i].copy_(t);m.instances_quats[i].copy_(q)

def png(path,t):Image.fromarray((t.detach().cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)).save(path)
def raster(gs,cam,trainer,colors=None,opacity=None,mode='RGB+ED'):
    from gsplat.rendering import rasterization
    r,a,_=rasterization(means=gs.means,quats=gs.quats,scales=gs.scales,
        opacities=gs.opacities.squeeze() if opacity is None else opacity,
        colors=gs.rgbs if colors is None else colors,
        viewmats=torch.linalg.inv(cam.camtoworlds)[None],Ks=cam.Ks[None],width=int(cam.W),height=int(cam.H),
        packed=trainer.render_cfg.packed,absgrad=trainer.render_cfg.absgrad,sparse_grad=trainer.render_cfg.sparse_grad,
        rasterize_mode='antialiased' if trainer.render_cfg.antialiased else 'classic',
        near_plane=trainer.render_cfg.near_plane,far_plane=trainer.render_cfg.far_plane,render_mode=mode,
        radius_clip=trainer.render_cfg.get('radius_clip',0.))
    return r[0],a[0]

def decomposition(trainer,state,im,cam,out,folder):
    processed=trainer.process_camera(cam,im['img_idx'].flatten()[0],novel_view=True)
    gs=trainer.collect_gaussians(processed,im['img_idx'].flatten()[0]);labels=trainer.pts_labels
    ref,alpha=raster(gs,processed,trainer)
    rgb_error=float((ref[...,:3].clamp(max=1)-out['rgb_gaussians']).abs().max())
    alpha_error=float((alpha-out['opacity']).abs().max())
    assert rgb_error<1e-5 and alpha_error<1e-6,'feature renderer does not reproduce official forward'
    info=json.loads((ROOT/'data/processed/validation/065/instances/instances_info.json').read_text())
    a9id=int(next(k for k,v in info.items() if v['id']=='NTjq-OhZ_97OMJ4xwJAxXg'))
    roster=state['roster'].get('RigidNodes',[])
    mapped=[r['model_instance'] for r in roster if r['true_instance']==a9id]
    assert len(mapped)==1,'A9 must be an actual separately initialized rigid instance'
    a9=torch.zeros_like(labels,dtype=torch.bool)
    rigid=trainer.models['RigidNodes'];is_rigid=labels==trainer.gaussian_classes['RigidNodes']
    ids=rigid.point_ids[rigid.filter_mask,0];assert int(is_rigid.sum())==len(ids)
    a9[is_rigid]=ids==mapped[0]
    masks={'background':labels==trainer.gaussian_classes['Background'],'a9':a9}
    inv=torch.linalg.inv(processed.camtoworlds);z=(gs.means@inv[:3,:3].T+inv[:3,3])[:,2:3]
    # Feature colors retain every original opacity, yielding complete-scene
    # visibility contribution alphaT. Independent renders instead zero opacity.
    features=torch.cat([z,z.square(),masks['background'][:,None].float(),a9[:,None].float()],-1)
    moments,am=raster(gs,processed,trainer,colors=features,mode='RGB')
    assert float((am-alpha).abs().max())<1e-6
    ed=moments[...,:1]/alpha.clamp_min(1e-8)
    variance=(moments[...,1:2]/alpha.clamp_min(1e-8)-ed.square()).clamp_min(0)
    supported=alpha[...,0]>.05
    ed_error=float((ed[...,0][supported]-out['depth'][...,0][supported]).abs().max())
    relative=(ed[...,0]-out['depth'][...,0]).abs()/(1+out['depth'][...,0].abs())
    assert float(relative[supported].max())<1e-4,'depth moment convention differs from official ED'
    arrays=dict(alpha=alpha.cpu().numpy(),depth=out['depth'].cpu().numpy(),depth_std=variance.sqrt().cpu().numpy(),
        background_alphaT=moments[...,2].cpu().numpy(),a9_alphaT=moments[...,3].cpu().numpy())
    for name,mask in masks.items():
        independent,ind_a=raster(gs,processed,trainer,opacity=gs.opacities.squeeze()*mask)
        visible,va=raster(gs,processed,trainer,colors=gs.rgbs*mask[:,None])
        assert float((va-alpha).abs().max())<1e-6
        arrays[name+'_independent_alpha']=ind_a.cpu().numpy()
        arrays[name+'_independent_depth']=independent[...,3:].cpu().numpy()
        arrays[name+'_visible_rgb']=visible[...,:3].cpu().numpy()
        png(folder/(name+'_independent.png'),independent[...,:3]);png(folder/(name+'_visible.png'),visible[...,:3])
    np.savez_compressed(folder/'components.npz',**arrays)
    # World means/quaternions/standard-deviation scales define complete 3D
    # covariance; these are not mislabeled as Gaussian ellipsoid diameters.
    np.savez_compressed(folder/'gaussians.npz',means=gs.means.cpu().numpy(),quats_wxyz=gs.quats.cpu().numpy(),
        sigma_xyz=gs.scales.cpu().numpy(),opacity=gs.opacities.cpu().numpy(),class_id=labels.cpu().numpy(),a9_mask=a9.cpu().numpy())
    saved=[]
    for m in trainer.models.values():
        if hasattr(m,'_features_rest'):
            saved.append((m,m._features_rest.detach().clone()));m._features_rest.zero_()
    try:sh0=trainer(im,cam,novel_view=True)
    finally:
        for m,v in saved:m._features_rest.copy_(v)
    assert torch.equal(out['opacity'],sh0['opacity']) and torch.equal(out['depth'],sh0['depth'])
    png(folder/'sh0.png',sh0['rgb'])
    np.savez_compressed(folder/'sh0.npz',rgb=sh0['rgb'].cpu().numpy(),alpha=sh0['opacity'].cpu().numpy(),depth=sh0['depth'].cpu().numpy())
    return dict(native_rgb_max_error=rgb_error,native_alpha_max_error=alpha_error,moment_ed_max_error_m=ed_error,
        a9_dataset_instance=a9id,a9_model_instance=mapped[0],time_model='rigid linear translation + quaternion interpolation only in exposure mode')

@torch.no_grad()
def main(args):
    assert torch.cuda.is_available(),'CPU preparation does not render OmniRe'
    state=torch.load(args.checkpoint,map_location='cpu');cfg=OmegaConf.create(state['config'])
    trainer,dataset,roster=construct(cfg,state);trainer.set_eval();trainer.render_each_class=False
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False);rows=[]
    packets=json.loads((ROOT/'query_packets.json').read_text())['packets']
    if args.limit:packets=[p for p in packets if p['raw']==119 and p['case']=='yaw+0']
    if not args.limit:
        factual=[]
        for raw in [4,39,119,134,170,194]:
            for c in range(3):
                im,cam=dataset.full_image_set.get_image(raw*3+c,2)
                im={k:v.cuda() if torch.is_tensor(v) else v for k,v in im.items()}
                cam={k:v.cuda() if torch.is_tensor(v) else v for k,v in cam.items()}
                result=trainer(im,cam,novel_view=False)
                f=root/'native_factual'/f'{raw:03}_{c}';f.mkdir(parents=True)
                png(f/'rgb.png',result['rgb']);png(f/'gt.png',im['pixels'])
                factual.append(dict(raw=raw,camera=c,role='native loader factual + learned CamPose',
                    psnr_db=float(-10*torch.log10((result['rgb']-im['pixels']).square().mean()))))
        write(root/'factual_native.json',dict(views=factual,role='in-sample; separate from same-physical-pose query'))
    for p in packets:
        for spec in p['cameras']:
            im,cam=inputs(spec,p['raw'],args.time_mode)
            folder=root/str(p['raw'])/p['case']/spec['camera'];folder.mkdir(parents=True,exist_ok=False)
            with exposure_poses(trainer,spec['exposure_normed_time'],args.time_mode=='exposure'):
                result=trainer(im,cam,novel_view=True)
                png(folder/'rgb.png',result['rgb'])
                np.savez_compressed(folder/'native.npz',**{k:v.cpu().numpy() for k,v in result.items()
                    if k in ['rgb','rgb_gaussians','rgb_sky','rgb_sky_blend','depth','opacity']})
                diag=None
                if p['raw'] in [119,194] and spec['camera']=='CAM_FRONT' and (
                    p['case']=='yaw+0' or abs(p.get('lateral_m') or 0)==1):
                    diag=decomposition(trainer,state,im,cam,result,folder)
            rows.append(dict(raw=p['raw'],case=p['case'],camera=spec['camera'],path=str(folder.relative_to(root)),
                time_mode=args.time_mode,diagnostic=diag))
            if args.limit and len(rows)>=args.limit:break
        if args.limit and len(rows)>=args.limit:break
    write(root/'render_complete.json',dict(status='NATIVE_RENDER_COMPLETE',checkpoint=str(args.checkpoint),views=rows,
        time_mode=args.time_mode,camera_refinement=False,diffusion=False,geometry_edits=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--time-mode',choices=['native','exposure'],default='native');p.add_argument('--limit',type=int,default=0)
    main(p.parse_args())
