import torch
import torch.nn.functional as F
import kornia
from utils.loss_utils import ssim, create_window
from utils.hybrid30k_losses import compose_hybrid_loss
from utils.paper_losses import sky_loss, sparse_inverse_depth_loss, boundary_distance, nps_loss
from utils.paper_masks import load_dynamic_mask

def erode(mask,radius):
    mask=mask.float();x=mask[None] if mask.ndim==3 else mask[None,None]
    return (1-F.max_pool2d(1-x,2*radius+1,1,radius))[0]

def labels_of(cam):return torch.as_tensor(cam.objects,device='cuda',dtype=torch.long).reshape(1,cam.image_height,cam.image_width)

def photo(image,target):return .8*F.l1_loss(image,target)+.2*(1-ssim(image,target))

def masked_photo(image,target,mask):
    """L1 on valid pixels, SSIM only with an entirely valid 11x11 support.

    Full-image denominator retains the native objective's region weighting.
    Inactive neighbors have exactly zero influence on static RGB gradients.
    """
    mask=mask.to(image.dtype)
    l1=((image-target).abs()*mask).mean()
    window=create_window(11,3).to(device=image.device,dtype=image.dtype)
    x=image[None];y=target[None]
    mx=F.conv2d(x,window,padding=5,groups=3);my=F.conv2d(y,window,padding=5,groups=3)
    vx=F.conv2d(x*x,window,padding=5,groups=3)-mx*mx
    vy=F.conv2d(y*y,window,padding=5,groups=3)-my*my
    cov=F.conv2d(x*y,window,padding=5,groups=3)-mx*my
    score=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))
    centers=erode(mask,5)
    centers[:,:5]=0;centers[:,-5:]=0;centers[:,:,:5]=0;centers[:,:,-5:]=0
    return .8*l1+.2*((1-score[0])*centers).mean()

def charbonnier(image,target,mask):
    return ((torch.sqrt((image-target).square()+1e-6)-.001)*mask).sum()/(3*mask.sum()).clamp_min(1)

def base_loss(cam,pkg,args,iteration):
    gt=cam.original_image.cuda();labels=labels_of(cam)
    valid=None
    if hasattr(cam,'observed_dynamic_mask'):
        md=cam.observed_dynamic_mask.cuda()
        valid=cam.valid_pixels.cuda()
        gt=gt*valid
    else:
        md=load_dynamic_mask(args.source_path,cam)
    alpha=pkg['alpha'];feature=pkg['feature']/alpha.clamp_min(1e-5)
    static_feature=pkg['static_feature']/pkg['static_alpha'].clamp_min(1e-5)
    legacy=pkg['static_feature']/alpha.clamp_min(1e-5)
    sky=cam.sky_mask.cuda().float();dynamic=pkg['render_d']*md
    depth=pkg['depth']/alpha.clamp_min(1e-5)
    if args.depth_blend_mode==0:depth=1/(alpha/depth.clamp_min(1e-5)+(1-alpha)/900).clamp_min(1e-5)
    else:depth=alpha*depth+(1-alpha)*900
    if not hasattr(cam,'_pair_nps'):cam._pair_nps=boundary_distance(md)
    rgb=pkg['render'] if valid is None else pkg['render']*valid
    static_rgb=pkg['render_s'] if valid is None else pkg['render_s']*valid
    rgbs={'global_rgb':photo(rgb,gt),'dynamic_rgb':photo(dynamic,gt*md),
        'static_rgb':photo(static_rgb*(1-md),gt*(1-md)),
        'sky_rgb':photo(pkg['render_s']*sky,gt*sky)}
    state=dict(iteration=iteration,**rgbs,sky=sky_loss(pkg['static_alpha'],sky),
        depth=sparse_inverse_depth_loss(depth,cam.pts_depth.cuda()),
        inverse_depth_smoothness=kornia.losses.inverse_depth_smoothness_loss((1/(depth+1e-5))[None],gt[None]),
        velocity_smoothness=kornia.losses.inverse_depth_smoothness_loss(feature[1:4][None],gt[None]),
        dynamic_alpha=pkg['dynamic_alpha'],dynamic_mask=md,static_t_map=legacy[:1],static_v_map=legacy[1:4],
        alpha=alpha,nps_features=static_feature[1:4],nps_distances=cam._pair_nps)
    if args.editable_arm=='G1':
        # Visible union, after shared depth ordering. Hidden legitimate vehicle
        # geometry is not forced to equal the visible segmentation silhouette.
        state['dynamic_alpha']=pkg['feature'][5:].sum(0,keepdim=True)
    if valid is not None:
        state['dynamic_alpha']=state['dynamic_alpha']*valid
    result=compose_hybrid_loss(state,args,nps_fn=nps_loss)
    rgb=sum(result.weighted[k] for k in rgbs)
    non_rgb=sum(value for key,value in result.weighted.items() if key not in rgbs)
    return result.total,rgb,result,dict(gt=gt,labels=labels,md=md,sky=sky,depth=depth,non_rgb=non_rgb)

def identity_loss(pkg,labels,actor_ids):
    weights=pkg['feature'][4:];values=[];coverage={}
    for j,a in enumerate(actor_ids):
        core=erode((labels==a).float(),2).bool()
        if core.sum()<8:continue
        w=weights[j+1:j+2][core]
        values.append(-torch.log((w+.001)/1.001).mean())
        coverage[str(a)]=float(w.detach().mean())
    return (torch.stack(values).mean() if values else weights.sum()*0),coverage

def routed_rgb_losses(pkg,info,args):
    gt=info['gt'];background=(info['labels']==0).float();bg=erode(background,2)
    sky=erode(info['sky']*background,2)
    routed=masked_photo(pkg['render'],gt,bg)+args.hybrid_lambda_static_rgb*masked_photo(pkg['render_s'],gt,bg)
    routed+=args.hybrid_lambda_sky_rgb*masked_photo(pkg['render_s'],gt,sky)
    env=masked_photo(pkg['render'],gt,sky)+(args.hybrid_lambda_static_rgb+args.hybrid_lambda_sky_rgb)*masked_photo(pkg['render_s'],gt,sky)
    return routed,env,bg

def backward_with_rgb_routing(loss,rgb_unrestricted,rgb_static,rgb_env,static,env,pkg,non_rgb=None):
    """Assign direct static/environment gradients, avoiding FP32 cancellation.

    Tiny subtraction residues are material under the native Adam eps=1e-15.
    Dynamic and pose gradients still use the unchanged full objective.
    """
    sp=[getattr(static,k) for k in ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']]
    ep=list(env.parameters());screen=pkg['viewspace_points']
    if non_rgb is None:
        if loss is not rgb_unrestricted:raise ValueError('Pass the explicit sum of non-RGB terms; never recover it by gradient subtraction')
        non_rgb=loss*0
    direct=torch.autograd.grad(non_rgb+rgb_static,sp+[screen],retain_graph=True,allow_unused=True)
    eright=torch.autograd.grad(rgb_env,ep,retain_graph=True,allow_unused=True)
    screen.grad=None
    loss.backward()
    with torch.no_grad():
        for p,new in zip(sp,direct[:-1]):p.grad=new.clone() if new is not None else torch.zeros_like(p)
        for p,new in zip(ep,eright):p.grad=new.clone() if new is not None else torch.zeros_like(p)
        ns=len(static.get_xyz)
        screen.grad[:ns]=direct[-1][:ns] if direct[-1] is not None else 0
    return {'static_direct_objective_xyz_l2':float(direct[0].norm()) if direct[0] is not None else 0.,
        'static_rgb_route_mode':'direct_gradients_no_subtraction'}
